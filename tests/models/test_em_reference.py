"""One EM iteration of a detector against a float64 reference.

The E-step is the float64 forward-backward of ``_detector_reference`` over the
whole 4 s recording (200 bins of 20 ms, decoding the encoding spikes), with
the likelihood and transitions built from their definitions. Each M-step is
then computed independently:

- stationary discrete transitions: the Dirichlet MAP in closed form,
  ``(counts + alpha - 1)`` normalized over each row;
- covariate discrete transitions: ``scipy.optimize`` minimizing the
  documented objective, the expected log-likelihood of each row plus the
  Dirichlet prior counted once and the L2 penalty on the slopes;
- the encoding refit: sorted KDE place fields, or the clusterless KDE
  marked intensity, weighted by the Local state's posterior at each position
  sample.

``estimate_parameters(max_iter=1)`` runs one E-step, one M-step and a final
E-step, so the detector's parameters afterwards are the first M-step's, and
the results are the forward-backward under them.

The discrete M-steps run four ways (``EM_MODES``): dense or structured
transitions, each held in memory and written to a result store, which runs
every E-step in checkpoint chunks of 64 bins.
"""

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import log_softmax

from non_local_detector import (
    NonLocalClusterlessDetector,
    NonLocalSortedSpikesDetector,
    time_edges_from_centers,
)
from non_local_detector.discrete_state_transitions import (
    DiscreteNonStationaryCustom,
    DiscreteStationaryCustom,
)
from tests.conftest import em_stops_at_max_iter
from tests.models._detector_reference import (
    BIN_CENTERS,
    CLUSTERLESS_ENCODING_MARKS,
    CLUSTERLESS_ENCODING_TIMES,
    CLUSTERLESS_TOLERANCE,
    NO_SPIKE_RATE,
    NON_LOCAL_TRANSITIONS,
    POSITION,
    POSITION_STD,
    POSITION_TIME,
    SAMPLING_FREQUENCY,
    SORTED_ENCODING_SPIKES,
    SORTED_TOLERANCE,
    WAVEFORM_STD,
    assert_matches_reference,
    clusterless_kde_log_likelihoods,
    environment,
    expected_transitions,
    forward_backward,
    joint_transition,
    non_local_reference,
    sorted_kde_log_likelihoods,
    sorted_kde_rates,
    time_centers,
    uniform_block,
    uniform_density_random_walk,
)

pytestmark = em_stops_at_max_iter

# One decode bin per position sample, centred on it.
EM_TIME_EDGES = time_edges_from_centers(POSITION_TIME)
CONCENTRATION = 1.5
STICKINESS = np.array([2.0, 1.0, 3.0, 0.5])
REGULARIZATION = 0.1
# A covariate of order one: the animal's speed, in units of 10 cm/s.
SPEED = 0.55 * np.pi * np.abs(np.cos(np.pi * time_centers(EM_TIME_EDGES)))

# The expected counts come from float32 posteriors, about 1e-6 relative for
# probabilities of order one, so the closed-form transitions agree to about
# that (measured: 1.9e-8). The M-step moves them by up to 0.09 from the start.
STATIONARY_ATOL = 1e-6
# The covariate M-step optimizes on float32 responses: its optimum moves with
# their 1e-6 relative rounding, scaled by the curvature (measured: 1.1e-6 in
# probability).
COVARIATE_ATOL = 1e-5
# Place fields: float32 KDE rates (about 1e-6 relative) from weights that are
# float32 posteriors (measured: 6.9e-7). The weighting moves them by 16%.
PLACE_FIELD_RTOL = 1e-5

# (transition_representation, whether a result store is written)
EM_MODES = {
    "dense": ("dense", False),
    "structured": ("structured", False),
    "dense-store": ("dense", True),
    "structured-store": ("structured", True),
}
# Bins per checkpoint chunk of a stored fit: the 200 bins make four chunks.
CHUNK_SIZE = 64


def _settings() -> dict:
    """Detector settings shared by the sorted and clusterless fits."""
    return {
        "environments": environment(),
        "infer_track_interior": False,
        "sampling_frequency": SAMPLING_FREQUENCY,
        "discrete_initial_conditions": np.array([0.4, 0.1, 0.2, 0.3]),
        "discrete_transition_concentration": CONCENTRATION,
        "discrete_transition_stickiness": STICKINESS,
        "discrete_transition_regularization": REGULARIZATION,
        "frozen_discrete_transition_rows": None,
        "no_spike_rate": NO_SPIKE_RATE,
    }


def _detector(**kwargs) -> NonLocalSortedSpikesDetector:
    return NonLocalSortedSpikesDetector(
        **_settings(),
        sorted_spikes_algorithm_params={
            "position_std": POSITION_STD,
            "disable_progress_bar": True,
        },
        **kwargs,
    )


def _estimate(detector, **kwargs):
    return detector.estimate_parameters(
        POSITION_TIME,
        POSITION,
        SORTED_ENCODING_SPIKES,
        time_edges=EM_TIME_EDGES,
        max_iter=1,
        **kwargs,
    )


def _mode_arguments(mode: str, tmp_path) -> dict:
    """``estimate_parameters`` arguments of one of ``EM_MODES``."""
    representation, stored = EM_MODES[mode]
    arguments = {"transition_representation": representation}
    if stored:
        arguments.update(result_path=tmp_path / "store", chunk_size=CHUNK_SIZE)
    return arguments


def reference_e_step(
    log_likelihoods: dict[str, np.ndarray] | None = None,
) -> tuple[dict, np.ndarray, list[int]]:
    """Forward-backward and per-bin expected transitions under the initial model.

    Parameters
    ----------
    log_likelihoods : dict, optional
        Per-state log likelihoods of the 200 bins, by default the sorted KDE's
        of the encoding spikes.

    Returns
    -------
    reference : dict
        ``forward_backward`` output.
    responses : np.ndarray, shape (n_time - 1, n_states, n_states)
    sizes : list of int
    """
    if log_likelihoods is None:
        log_likelihoods = sorted_kde_log_likelihoods(
            decoding_spikes=SORTED_ENCODING_SPIKES, time_edges=EM_TIME_EDGES
        )
    initial, transition, log_likelihood, sizes = non_local_reference(
        log_likelihoods, local_position_std=None
    )
    reference = forward_backward(initial, transition, log_likelihood)
    responses = expected_transitions(transition, log_likelihood, reference, sizes)
    return reference, responses, sizes


def dirichlet_alpha() -> np.ndarray:
    """``concentration`` everywhere, plus ``stickiness`` on the diagonal."""
    return CONCENTRATION + np.diag(STICKINESS)


def reference_stationary_m_step() -> np.ndarray:
    """The Dirichlet MAP transitions from the reference expected counts."""
    _, responses, _ = reference_e_step()
    pseudo_counts = responses.sum(axis=0) + dirichlet_alpha() - 1.0
    return pseudo_counts / pseudo_counts.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("mode", list(EM_MODES))
def test_stationary_m_step_is_the_closed_form_dirichlet_map(mode, tmp_path):
    """One M-step from the reference expected counts, in closed form.

    The structured fit, and a fit written to a result store, accumulate the
    counts in the checkpointed replay.
    """
    detector = _detector(
        discrete_transition_type=DiscreteStationaryCustom(values=NON_LOCAL_TRANSITIONS)
    )
    _estimate(detector, **_mode_arguments(mode, tmp_path))

    np.testing.assert_allclose(
        detector.discrete_state_transitions_,
        reference_stationary_m_step(),
        rtol=0,
        atol=STATIONARY_ATOL,
    )


@pytest.mark.parametrize("mode", list(EM_MODES))
def test_final_e_step_is_the_forward_backward_under_the_m_step(mode, tmp_path):
    """The results EM returns, held in memory or read from its result store,
    are the float64 forward-backward under the reference M-step's transitions
    (which differ from the initial ones by up to 0.09)."""
    detector = _detector(
        discrete_transition_type=DiscreteStationaryCustom(values=NON_LOCAL_TRANSITIONS)
    )
    results = _estimate(
        detector, return_outputs="all", **_mode_arguments(mode, tmp_path)
    )

    initial, _, log_likelihood, sizes = non_local_reference(
        sorted_kde_log_likelihoods(
            decoding_spikes=SORTED_ENCODING_SPIKES, time_edges=EM_TIME_EDGES
        ),
        local_position_std=None,
    )
    blocks = [[uniform_block(n_from, n_to) for n_to in sizes] for n_from in sizes]
    blocks[2][2] = uniform_density_random_walk()
    reference = forward_backward(
        initial, joint_transition(reference_stationary_m_step(), blocks), log_likelihood
    )
    assert_matches_reference(
        results, log_likelihood, reference, sizes, SORTED_TOLERANCE, mode
    )


def _covariate_row_objective(
    coefficients: np.ndarray,
    design: np.ndarray,
    responses: np.ndarray,
    alpha: np.ndarray,
) -> float:
    """Negative log posterior of one covariate transition row, in float64.

    ``-sum_t (r_t + (alpha - 1) / n) . log p_t + regularization * |slopes|^2``
    with ``p_t = softmax([design_t @ beta, 0])``: the last state is the
    reference category, and the first design column is the intercept.
    """
    beta = coefficients.reshape(design.shape[1], -1)
    logits = np.column_stack([design @ beta, np.zeros(design.shape[0])])
    log_probability = log_softmax(logits, axis=1)
    weights = responses + (alpha - 1.0) / responses.shape[0]
    penalty = REGULARIZATION * np.sum(beta[1:] ** 2)
    return float(-np.sum(weights * log_probability) + penalty)


@pytest.mark.parametrize("mode", list(EM_MODES))
def test_covariate_m_step_minimizes_the_documented_objective(mode, tmp_path):
    """One M-step of ``1 + speed`` transitions against ``scipy.optimize``.

    The initial coefficients have zero slopes and intercepts from
    ``NON_LOCAL_TRANSITIONS``, so the E-step is the stationary reference. The
    transition from bin ``t`` to ``t + 1`` uses the covariate at bin ``t``.
    """
    detector = _detector(
        discrete_transition_type=DiscreteNonStationaryCustom(
            values=NON_LOCAL_TRANSITIONS, formula="1 + speed"
        )
    )
    _estimate(
        detector,
        discrete_transition_covariate_data={"speed": SPEED},
        **_mode_arguments(mode, tmp_path),
    )

    _, responses, _ = reference_e_step()
    design = np.column_stack([np.ones(SPEED.size - 1), SPEED[:-1]])
    alpha = dirichlet_alpha()
    n_states = alpha.shape[0]
    expected = np.empty((SPEED.size - 1, n_states, n_states))
    for row in range(n_states):
        fit = minimize(
            _covariate_row_objective,
            np.zeros(2 * (n_states - 1)),
            args=(design, responses[:, row], alpha[row]),
            method="BFGS",
            options={"gtol": 1e-10},
        )
        beta = fit.x.reshape(2, -1)
        logits = np.column_stack([design @ beta, np.zeros(design.shape[0])])
        expected[:, row] = np.exp(log_softmax(logits, axis=1))
    np.testing.assert_allclose(
        detector.discrete_state_transitions_[:-1],
        expected,
        rtol=0,
        atol=COVARIATE_ATOL,
    )


# Weighting the shared encoding model by the Local state alone is not an exact
# M-step (see ``estimate_parameters``), so the final E-step can score lower.
@pytest.mark.filterwarnings("ignore:Final E-step penalized log-likelihood")
def test_encoding_refit_is_the_local_posterior_weighted_kde():
    """One encoding M-step: sorted KDE place fields weighted by the Local
    state's smoothed posterior at each position sample (each sample is a
    decode bin's centre, so no interpolation is needed)."""
    detector = _detector(
        discrete_transition_type=DiscreteStationaryCustom(values=NON_LOCAL_TRANSITIONS)
    )
    _estimate(
        detector, estimate_discrete_transition=False, estimate_encoding_model=True
    )

    reference, _, sizes = reference_e_step()
    local_weights = reference["smoothed"][:, 0]
    assert sizes[0] == 1
    expected = sorted_kde_rates(
        BIN_CENTERS, SORTED_ENCODING_SPIKES, sample_weights=local_weights
    )
    place_fields = np.asarray(detector.encoding_model_[("", 0)]["place_fields"])
    np.testing.assert_allclose(place_fields.T, expected, rtol=PLACE_FIELD_RTOL)


@pytest.mark.filterwarnings("ignore:Final E-step penalized log-likelihood")
def test_clusterless_encoding_refit_is_the_local_posterior_weighted_kde():
    """One encoding M-step of the clusterless KDE, read through the final E-step.

    The Local state's smoothed posterior at each decode bin is the weight of
    the position sample at its centre. Weighted by it are the occupancy, each
    electrode's ground process and mean rate, and the joint mark KDE, whose
    encoding spikes take the weight interpolated to their times and the
    share-weighted position. The mark reference stays the initial fit's. The
    final E-step decodes with the refit model, so its log likelihood and
    posterior must equal the reference built from those weights (which move
    the log likelihood by up to 0.33 nats).
    """
    detector = NonLocalClusterlessDetector(
        **_settings(),
        discrete_transition_type=DiscreteStationaryCustom(values=NON_LOCAL_TRANSITIONS),
        clusterless_algorithm="clusterless_kde",
        clusterless_algorithm_params={
            "position_std": POSITION_STD,
            "waveform_std": WAVEFORM_STD,
            "disable_progress_bar": True,
        },
    )
    results = detector.estimate_parameters(
        POSITION_TIME,
        POSITION,
        CLUSTERLESS_ENCODING_TIMES,
        CLUSTERLESS_ENCODING_MARKS,
        time_edges=EM_TIME_EDGES,
        max_iter=1,
        estimate_discrete_transition=False,
        estimate_encoding_model=True,
        return_outputs="all",
    )

    def log_likelihoods(sample_weights=None):
        return clusterless_kde_log_likelihoods(
            decoding_times=CLUSTERLESS_ENCODING_TIMES,
            decoding_marks=CLUSTERLESS_ENCODING_MARKS,
            time_edges=EM_TIME_EDGES,
            sample_weights=sample_weights,
        )

    e_step, _, sizes = reference_e_step(log_likelihoods())
    assert sizes[0] == 1
    initial, transition, log_likelihood, sizes = non_local_reference(
        log_likelihoods(e_step["smoothed"][:, 0]), local_position_std=None
    )
    reference = forward_backward(initial, transition, log_likelihood)
    assert_matches_reference(
        results, log_likelihood, reference, sizes, CLUSTERLESS_TOLERANCE
    )
