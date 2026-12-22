"""End-to-end reference tests: a detector's ``predict`` against float64 NumPy.

Each component of a detector (likelihood, transitions, HMM) has its own
reference test; these check how a detector puts them together. For a problem
small enough to write out by hand -- six place bins, eight decode bins -- the
reference side (``tests/models/_detector_reference.py``) builds every piece
from the documented definitions in float64 NumPy/SciPy, never from the
package's kernels, transition classes or fitted ``state_space_``:

- the likelihood of each state from the algorithm's definition (KDE place
  fields or the marked Poisson intensity, the No-Spike rate, and the Local
  position kernel);
- the joint initial distribution and transition matrix over state bins, from
  the discrete matrix and the documented continuous blocks;
- the posterior, filter and evidence by a plain forward-backward, itself
  checked against exhaustive path enumeration.

Every detector runs four ways: dense or structured transitions, each on the
dense and the checkpointed driver. A structured fit gives the dense driver the
block operator's dense view and the checkpointed driver its fused operator,
here with the Gaussian blocks kept as separable products (the fused operator
stores small ones dense, from the same entries as the dense view). The
checkpointed driver runs in chunks of three bins, so the replay crosses chunk
boundaries. The detector's float32 outputs must match within float32 rounding.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from scipy.special import logsumexp

from non_local_detector import (
    ClusterlessDecoder,
    ContFragClusterlessClassifier,
    ContFragSortedSpikesClassifier,
    MultiEnvironmentClusterlessClassifier,
    MultiEnvironmentSortedSpikesClassifier,
    NonLocalClusterlessDetector,
    NonLocalSortedSpikesDetector,
    NoSpikeContFragClusterlessClassifier,
    NoSpikeContFragSortedSpikesClassifier,
    SortedSpikesDecoder,
    transition_operators,
)
from non_local_detector.continuous_state_transitions import RandomWalk, Uniform
from non_local_detector.discrete_state_transitions import (
    DiscreteNonStationaryCustom,
    DiscreteStationaryCustom,
)
from non_local_detector.observation_models import ObservationModel
from tests.conftest import FLOAT64_RELATIVE
from tests.core.test_conditioning_reference import enumerate_reference
from tests.models._detector_reference import (
    BIN_CENTERS,
    CLUSTERLESS_DECODING_MARKS,
    CLUSTERLESS_DECODING_TIMES,
    CLUSTERLESS_ENCODING_MARKS,
    CLUSTERLESS_ENCODING_TIMES,
    CLUSTERLESS_TOLERANCE,
    LOCAL_POSITION_STD,
    N_BINS,
    NO_SPIKE_RATE,
    NON_LOCAL_INITIAL,
    NON_LOCAL_TRANSITIONS,
    POSITION,
    POSITION_STD,
    POSITION_TIME,
    SAMPLING_FREQUENCY,
    SORTED_DECODING_SPIKES,
    SORTED_ENCODING_SPIKES,
    SORTED_TOLERANCE,
    TIME_EDGES,
    WAVEFORM_STD,
    Tolerance,
    assert_environment_matches,
    assert_matches_reference,
    clusterless_kde_log_likelihoods,
    environment,
    forward_backward,
    interpolated_position,
    joint_initial,
    joint_transition,
    non_local_reference,
    pixellated_rates,
    row_normalized_random_walk,
    sorted_kde_log_likelihoods,
    sorted_log_likelihoods,
    time_centers,
    uniform_block,
    uniform_density_random_walk,
)

CONT_FRAG_TRANSITIONS = np.array([[0.85, 0.15], [0.35, 0.65]])
CONT_FRAG_INITIAL = np.array([0.3, 0.7])
# A non-zero mean step makes the random walk row-normalized and asymmetric.
CONT_FRAG_MOVEMENT_MEAN = 1.5
NO_SPIKE_CONT_FRAG_TRANSITIONS = np.array(
    [[0.70, 0.20, 0.10], [0.05, 0.80, 0.15], [0.12, 0.25, 0.63]]
)
NO_SPIKE_CONT_FRAG_INITIAL = np.array([0.2, 0.5, 0.3])
MULTI_ENVIRONMENT_TRANSITIONS = np.array([[0.9, 0.1], [0.3, 0.7]])
MULTI_ENVIRONMENT_INITIAL = np.array([0.35, 0.65])
# The second environment covers the same track in four 3 cm bins.
SECOND_BIN_CENTERS = np.array([1.5, 4.5, 7.5, 10.5])
# The first half of the recording is in env1, the second in env2. The switch
# falls between the samples at 2.00 and 2.02 s, so the encoding spike at
# 2.011 s has one bracketing sample in each environment.
IN_FIRST_ENVIRONMENT = POSITION_TIME < 2.01
CLUSTERLESS_FIT_DATA = (
    POSITION_TIME,
    POSITION,
    CLUSTERLESS_ENCODING_TIMES,
    CLUSTERLESS_ENCODING_MARKS,
)
CLUSTERLESS_PREDICT_DATA = (CLUSTERLESS_DECODING_TIMES, CLUSTERLESS_DECODING_MARKS)

# (transition_representation, inference_mode)
MODES = {
    "dense": ("dense", "dense"),
    "dense-checkpointed": ("dense", "checkpointed"),
    "structured": ("structured", "dense"),
    "structured-checkpointed": ("structured", "checkpointed"),
}


# Bins per checkpoint chunk: the eight decode bins make three chunks.
CHUNK_SIZE = 3


@pytest.fixture(params=list(MODES))
def mode(request, monkeypatch) -> str:
    """The run's mode; structured runs keep their Gaussian blocks separable."""
    if MODES[request.param][0] == "structured":
        monkeypatch.setattr(transition_operators, "_DENSE_GAUSSIAN_BLOCK_BYTES", 0)
    return request.param


def fit_and_predict(
    detector, fit_args: tuple, predict_args: tuple, mode: str, tmp_path: Path, **fit
):
    """Fit with the mode's transitions and predict on its driver, every output."""
    fit_in_mode(detector, fit_args, mode, **fit)
    return predict_in_mode(detector, predict_args, mode, tmp_path)


def fit_in_mode(detector, fit_args: tuple, mode: str, **fit) -> None:
    """Fit with the mode's transition representation."""
    representation, _ = MODES[mode]
    detector.fit(*fit_args, transition_representation=representation, **fit)
    if representation == "structured":
        assert detector.state_space_.transition_operator is not None


def predict_in_mode(
    detector, predict_args: tuple, mode: str, tmp_path: Path, **predict
):
    """Predict every output on the mode's driver."""
    _, inference = MODES[mode]
    # A result_path alone selects the checkpointed driver, which writes every
    # output to the store and returns it lazily.
    checkpointed = (
        {"result_path": tmp_path / "results", "chunk_size": CHUNK_SIZE}
        if inference == "checkpointed"
        else {}
    )
    return detector.predict(
        *predict_args,
        time_edges=TIME_EDGES,
        position=POSITION,
        position_time=POSITION_TIME,
        return_outputs="all",
        **checkpointed,
        **predict,
    )


def _sorted_params() -> dict:
    return {"position_std": POSITION_STD, "disable_progress_bar": True}


def _clusterless_params() -> dict:
    return {
        "position_std": POSITION_STD,
        "waveform_std": WAVEFORM_STD,
        "disable_progress_bar": True,
    }


def _clusterless_kde() -> dict:
    return {
        "clusterless_algorithm": "clusterless_kde",
        "clusterless_algorithm_params": _clusterless_params(),
    }


def cont_frag_reference(
    non_local: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Reference inputs of Continuous / Fragmented with a mean-step walk."""
    blocks = [
        [
            row_normalized_random_walk(CONT_FRAG_MOVEMENT_MEAN),
            uniform_block(N_BINS, N_BINS),
        ],
        [uniform_block(N_BINS, N_BINS), uniform_block(N_BINS, N_BINS)],
    ]
    return (
        joint_initial(CONT_FRAG_INITIAL, [N_BINS, N_BINS]),
        joint_transition(CONT_FRAG_TRANSITIONS, blocks),
        np.concatenate([non_local, non_local], axis=1),
        [N_BINS, N_BINS],
    )


def _cont_frag_kwargs() -> dict:
    return {
        "environments": environment(),
        "infer_track_interior": False,
        "sampling_frequency": SAMPLING_FREQUENCY,
        "discrete_transition_type": DiscreteStationaryCustom(
            values=CONT_FRAG_TRANSITIONS
        ),
        "discrete_initial_conditions": CONT_FRAG_INITIAL,
        "continuous_transition_types": [
            [RandomWalk(movement_mean=CONT_FRAG_MOVEMENT_MEAN), Uniform()],
            [Uniform(), Uniform()],
        ],
    }


def test_forward_backward_matches_path_enumeration():
    """The forward-backward reference equals exhaustive path enumeration.

    Checked on the first four bins of the sorted-spikes problem (14 state
    bins, 14**4 paths), where enumeration is affordable.
    """
    initial, transition, log_likelihood, _ = non_local_reference(
        sorted_kde_log_likelihoods(), local_position_std=None
    )
    expected = enumerate_reference(initial, transition, log_likelihood[:4])
    actual = forward_backward(initial, transition, log_likelihood[:4])
    for key in ("filtered", "predicted", "smoothed"):
        np.testing.assert_allclose(actual[key], expected[key], **FLOAT64_RELATIVE)
    np.testing.assert_allclose(
        actual["log_evidence"], expected["log_evidence"], **FLOAT64_RELATIVE
    )


@pytest.mark.parametrize("local_position_std", [None, LOCAL_POSITION_STD])
def test_non_local_sorted_spikes_detector_matches_reference(
    local_position_std, mode, tmp_path
):
    """The four-state sorted-spikes detector, with a one-bin or a kernel Local.

    Continuous transitions are the detector's defaults; the discrete matrix
    and initial conditions are given, with no symmetric pair.
    """
    detector = NonLocalSortedSpikesDetector(
        environments=environment(),
        infer_track_interior=False,
        sampling_frequency=SAMPLING_FREQUENCY,
        discrete_transition_type=DiscreteStationaryCustom(values=NON_LOCAL_TRANSITIONS),
        discrete_initial_conditions=NON_LOCAL_INITIAL,
        no_spike_rate=NO_SPIKE_RATE,
        local_position_std=local_position_std,
        sorted_spikes_algorithm_params=_sorted_params(),
    )
    results = fit_and_predict(
        detector,
        (POSITION_TIME, POSITION, SORTED_ENCODING_SPIKES),
        (SORTED_DECODING_SPIKES,),
        mode,
        tmp_path,
    )
    assert_environment_matches(detector)

    initial, transition, log_likelihood, sizes = non_local_reference(
        sorted_kde_log_likelihoods(), local_position_std
    )
    reference = forward_backward(initial, transition, log_likelihood)
    assert_matches_reference(
        results, log_likelihood, reference, sizes, SORTED_TOLERANCE, mode
    )


@pytest.mark.parametrize("local_position_std", [None, LOCAL_POSITION_STD])
def test_non_local_clusterless_detector_matches_reference(
    local_position_std, mode, tmp_path
):
    """The four-state clusterless KDE detector, with a one-bin or a kernel Local.

    No-Spike scores each spike's mark with the mark reference density, and
    every active state adds its background.
    """
    detector = NonLocalClusterlessDetector(
        environments=environment(),
        infer_track_interior=False,
        sampling_frequency=SAMPLING_FREQUENCY,
        discrete_transition_type=DiscreteStationaryCustom(values=NON_LOCAL_TRANSITIONS),
        discrete_initial_conditions=NON_LOCAL_INITIAL,
        no_spike_rate=NO_SPIKE_RATE,
        local_position_std=local_position_std,
        clusterless_algorithm="clusterless_kde",
        clusterless_algorithm_params=_clusterless_params(),
    )
    results = fit_and_predict(
        detector,
        (
            POSITION_TIME,
            POSITION,
            CLUSTERLESS_ENCODING_TIMES,
            CLUSTERLESS_ENCODING_MARKS,
        ),
        (CLUSTERLESS_DECODING_TIMES, CLUSTERLESS_DECODING_MARKS),
        mode,
        tmp_path,
    )
    assert_environment_matches(detector)

    initial, transition, log_likelihood, sizes = non_local_reference(
        clusterless_kde_log_likelihoods(), local_position_std
    )
    reference = forward_backward(initial, transition, log_likelihood)
    assert_matches_reference(
        results, log_likelihood, reference, sizes, CLUSTERLESS_TOLERANCE, mode
    )


def test_cont_frag_sorted_spikes_classifier_matches_reference(mode, tmp_path):
    """Continuous / Fragmented, with an asymmetric (mean-step) random walk."""
    detector = ContFragSortedSpikesClassifier(
        **_cont_frag_kwargs(), sorted_spikes_algorithm_params=_sorted_params()
    )
    results = fit_and_predict(
        detector,
        (POSITION_TIME, POSITION, SORTED_ENCODING_SPIKES),
        (SORTED_DECODING_SPIKES,),
        mode,
        tmp_path,
    )
    assert_environment_matches(detector)

    initial, transition, log_likelihood, sizes = cont_frag_reference(
        sorted_kde_log_likelihoods()["non_local"]
    )
    reference = forward_backward(initial, transition, log_likelihood)
    assert_matches_reference(
        results, log_likelihood, reference, sizes, SORTED_TOLERANCE, mode
    )


def test_cont_frag_clusterless_classifier_matches_reference(mode, tmp_path):
    """Continuous / Fragmented on the clusterless KDE likelihood."""
    detector = ContFragClusterlessClassifier(
        **_cont_frag_kwargs(),
        clusterless_algorithm="clusterless_kde",
        clusterless_algorithm_params=_clusterless_params(),
    )
    results = fit_and_predict(
        detector,
        (
            POSITION_TIME,
            POSITION,
            CLUSTERLESS_ENCODING_TIMES,
            CLUSTERLESS_ENCODING_MARKS,
        ),
        (CLUSTERLESS_DECODING_TIMES, CLUSTERLESS_DECODING_MARKS),
        mode,
        tmp_path,
    )
    assert_environment_matches(detector)

    initial, transition, log_likelihood, sizes = cont_frag_reference(
        clusterless_kde_log_likelihoods()["non_local"]
    )
    reference = forward_backward(initial, transition, log_likelihood)
    assert_matches_reference(
        results, log_likelihood, reference, sizes, CLUSTERLESS_TOLERANCE, mode
    )


def _no_spike_cont_frag_kwargs() -> dict:
    return {
        "environments": environment(),
        "infer_track_interior": False,
        "sampling_frequency": SAMPLING_FREQUENCY,
        "discrete_transition_type": DiscreteStationaryCustom(
            values=NO_SPIKE_CONT_FRAG_TRANSITIONS
        ),
        "discrete_initial_conditions": NO_SPIKE_CONT_FRAG_INITIAL,
        "no_spike_rate": NO_SPIKE_RATE,
    }


def no_spike_cont_frag_reference(
    log_likelihoods: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Reference inputs of No-Spike / Continuous / Fragmented, default blocks."""
    sizes = [1, N_BINS, N_BINS]
    blocks = [[uniform_block(n_from, n_to) for n_to in sizes] for n_from in sizes]
    blocks[1][1] = uniform_density_random_walk()
    log_likelihood = np.concatenate(
        [
            log_likelihoods["no_spike"],
            log_likelihoods["non_local"],
            log_likelihoods["non_local"],
        ],
        axis=1,
    )
    return (
        joint_initial(NO_SPIKE_CONT_FRAG_INITIAL, sizes),
        joint_transition(NO_SPIKE_CONT_FRAG_TRANSITIONS, blocks),
        log_likelihood,
        sizes,
    )


def test_no_spike_cont_frag_classifier_matches_reference(mode, tmp_path):
    """No-Spike / Continuous / Fragmented, the detector's default blocks.

    Entering No-Spike lands on its one bin; leaving it, or entering
    Fragmented, lands uniformly; Continuous moves by the random walk.
    """
    detector = NoSpikeContFragSortedSpikesClassifier(
        **_no_spike_cont_frag_kwargs(),
        sorted_spikes_algorithm_params=_sorted_params(),
    )
    results = fit_and_predict(
        detector,
        (POSITION_TIME, POSITION, SORTED_ENCODING_SPIKES),
        (SORTED_DECODING_SPIKES,),
        mode,
        tmp_path,
    )
    assert_environment_matches(detector)

    initial, transition, log_likelihood, sizes = no_spike_cont_frag_reference(
        sorted_kde_log_likelihoods()
    )
    reference = forward_backward(initial, transition, log_likelihood)
    assert_matches_reference(
        results, log_likelihood, reference, sizes, SORTED_TOLERANCE, mode
    )


def test_no_spike_cont_frag_clusterless_classifier_matches_reference(mode, tmp_path):
    """No-Spike / Continuous / Fragmented on the clusterless KDE likelihood.

    No-Spike scores each spike's mark with the mark reference density.
    """
    detector = NoSpikeContFragClusterlessClassifier(
        **_no_spike_cont_frag_kwargs(), **_clusterless_kde()
    )
    results = fit_and_predict(
        detector, CLUSTERLESS_FIT_DATA, CLUSTERLESS_PREDICT_DATA, mode, tmp_path
    )
    assert_environment_matches(detector)

    initial, transition, log_likelihood, sizes = no_spike_cont_frag_reference(
        clusterless_kde_log_likelihoods()
    )
    reference = forward_backward(initial, transition, log_likelihood)
    assert_matches_reference(
        results, log_likelihood, reference, sizes, CLUSTERLESS_TOLERANCE, mode
    )


def _multi_environment_kwargs() -> dict:
    return {
        "environments": [
            environment("env1"),
            environment("env2", place_bin_size=3.0),
        ],
        "infer_track_interior": False,
        "sampling_frequency": SAMPLING_FREQUENCY,
        "discrete_transition_type": DiscreteStationaryCustom(
            values=MULTI_ENVIRONMENT_TRANSITIONS
        ),
        "discrete_initial_conditions": MULTI_ENVIRONMENT_INITIAL,
    }


def multi_environment_reference(
    log_likelihoods: Callable[..., dict[str, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Reference inputs of the two-environment classifier.

    ``log_likelihoods`` is ``sorted_kde_log_likelihoods`` or
    ``clusterless_kde_log_likelihoods``: each environment's encoding is that
    model weighted by the environment's labels, on its own bins.
    """
    first = log_likelihoods(
        BIN_CENTERS, sample_weights=IN_FIRST_ENVIRONMENT.astype(float)
    )["non_local"]
    second = log_likelihoods(
        SECOND_BIN_CENTERS, sample_weights=(~IN_FIRST_ENVIRONMENT).astype(float)
    )["non_local"]
    sizes = [N_BINS, SECOND_BIN_CENTERS.size]
    blocks = [
        [uniform_density_random_walk(), uniform_block(*sizes)],
        [
            uniform_block(*sizes[::-1]),
            uniform_density_random_walk(bin_centers=SECOND_BIN_CENTERS),
        ],
    ]
    return (
        joint_initial(MULTI_ENVIRONMENT_INITIAL, sizes),
        joint_transition(MULTI_ENVIRONMENT_TRANSITIONS, blocks),
        np.concatenate([first, second], axis=1),
        sizes,
    )


def assert_environments_match(detector) -> None:
    """env1 has the reference's six 2 cm bins, env2 its four 3 cm bins."""
    assert_environment_matches(detector, BIN_CENTERS, index=0)
    assert_environment_matches(detector, SECOND_BIN_CENTERS, index=1)


def test_multi_environment_classifier_matches_reference(mode, tmp_path):
    """Two environments, each with its own grid and encoding model.

    env1 (six 2 cm bins) is fit on the first half of the recording and env2
    (four 3 cm bins) on the second; each moves by its random walk, and
    switching lands uniformly on the other environment's bins.
    """
    detector = MultiEnvironmentSortedSpikesClassifier(
        **_multi_environment_kwargs(),
        sorted_spikes_algorithm_params=_sorted_params(),
    )
    results = fit_and_predict(
        detector,
        (POSITION_TIME, POSITION, SORTED_ENCODING_SPIKES),
        (SORTED_DECODING_SPIKES,),
        mode,
        tmp_path,
        environment_labels=np.where(IN_FIRST_ENVIRONMENT, "env1", "env2"),
    )
    assert_environments_match(detector)

    initial, transition, log_likelihood, sizes = multi_environment_reference(
        sorted_kde_log_likelihoods
    )
    reference = forward_backward(initial, transition, log_likelihood)
    assert_matches_reference(
        results, log_likelihood, reference, sizes, SORTED_TOLERANCE, mode
    )


def test_multi_environment_clusterless_classifier_matches_reference(mode, tmp_path):
    """Two environments on the clusterless KDE likelihood.

    Each environment's occupancy, ground process, mean rate and joint mark
    KDE are weighted by its labels; a spike between two samples of different
    environments takes the documented share-weighted weight and position.
    Both environments share one mark reference, fit on every training spike.
    """
    detector = MultiEnvironmentClusterlessClassifier(
        **_multi_environment_kwargs(), **_clusterless_kde()
    )
    results = fit_and_predict(
        detector,
        CLUSTERLESS_FIT_DATA,
        CLUSTERLESS_PREDICT_DATA,
        mode,
        tmp_path,
        environment_labels=np.where(IN_FIRST_ENVIRONMENT, "env1", "env2"),
    )
    assert_environments_match(detector)

    initial, transition, log_likelihood, sizes = multi_environment_reference(
        clusterless_kde_log_likelihoods
    )
    reference = forward_backward(initial, transition, log_likelihood)
    assert_matches_reference(
        results, log_likelihood, reference, sizes, CLUSTERLESS_TOLERANCE, mode
    )


def _decoder_kwargs() -> dict:
    return {
        "environments": environment(),
        "infer_track_interior": False,
        "sampling_frequency": SAMPLING_FREQUENCY,
        "observation_models": [ObservationModel()],
    }


def assert_decoder_matches_reference(
    results, non_local: np.ndarray, tolerance: Tolerance, mode: str
) -> None:
    """One state, starting uniform and moving by the random walk."""
    reference = forward_backward(
        np.full(N_BINS, 1 / N_BINS), uniform_density_random_walk(), non_local
    )
    assert_matches_reference(results, non_local, reference, [N_BINS], tolerance, mode)


def test_sorted_spikes_decoder_matches_reference(mode, tmp_path):
    """One state, starting uniform and moving by the random walk."""
    detector = SortedSpikesDecoder(
        **_decoder_kwargs(), sorted_spikes_algorithm_params=_sorted_params()
    )
    results = fit_and_predict(
        detector,
        (POSITION_TIME, POSITION, SORTED_ENCODING_SPIKES),
        (SORTED_DECODING_SPIKES,),
        mode,
        tmp_path,
    )
    assert_environment_matches(detector)

    assert_decoder_matches_reference(
        results, sorted_kde_log_likelihoods()["non_local"], SORTED_TOLERANCE, mode
    )


def test_clusterless_decoder_matches_reference(mode, tmp_path):
    """One state on the clusterless KDE likelihood."""
    detector = ClusterlessDecoder(**_decoder_kwargs(), **_clusterless_kde())
    results = fit_and_predict(
        detector, CLUSTERLESS_FIT_DATA, CLUSTERLESS_PREDICT_DATA, mode, tmp_path
    )
    assert_environment_matches(detector)

    assert_decoder_matches_reference(
        results,
        clusterless_kde_log_likelihoods()["non_local"],
        CLUSTERLESS_TOLERANCE,
        mode,
    )


# Speed in each decode bin: it changes every bin, so each three-bin chunk of
# the checkpointed driver, and each boundary between chunks, crosses changes.
COVARIATE_SPEED = np.array([0.2, 1.6, 0.1, 2.0, 0.5, 1.8, 0.0, 1.2])
# Coefficients of ``1 + speed``, each row ``i`` for moving from state ``i`` to
# states 0-2 against the last state: intercepts from NON_LOCAL_TRANSITIONS,
# ``log(P[i, j] / P[i, -1])``, and speed slopes.
COVARIATE_INTERCEPTS = np.log(
    NON_LOCAL_TRANSITIONS[:, :-1] / NON_LOCAL_TRANSITIONS[:, -1:]
)
COVARIATE_SLOPES = np.array(
    [
        [-0.8, 0.6, 0.3],
        [0.5, -0.7, 0.9],
        [0.4, 0.2, -1.0],
        [-0.3, 0.8, 0.6],
    ]
)


def covariate_discrete_transitions(speed: np.ndarray) -> np.ndarray:
    """``softmax([b0 + b1 * speed, 0])`` over each row, the last state the reference.

    ``b0`` is ``COVARIATE_INTERCEPTS`` and ``b1`` ``COVARIATE_SLOPES``.

    Returns
    -------
    transitions : np.ndarray, shape (n_time, n_states, n_states)
    """
    logits = COVARIATE_INTERCEPTS[None] + speed[:, None, None] * COVARIATE_SLOPES[None]
    logits = np.concatenate([logits, np.zeros((*logits.shape[:-1], 1))], axis=-1)
    return np.exp(logits - logsumexp(logits, axis=-1, keepdims=True))


def test_covariate_transitions_match_reference(mode, tmp_path):
    """Discrete transitions of ``1 + speed`` with known coefficients.

    The reference applies the joint matrix of bin ``t``'s discrete
    transitions (each block times ``D_t[i, j]``) to the step from bin ``t``
    to ``t + 1``. The speed slopes move the transitions by up to 0.5.
    """
    detector = NonLocalSortedSpikesDetector(
        environments=environment(),
        infer_track_interior=False,
        sampling_frequency=SAMPLING_FREQUENCY,
        discrete_transition_type=DiscreteNonStationaryCustom(
            values=NON_LOCAL_TRANSITIONS, formula="1 + speed"
        ),
        discrete_initial_conditions=NON_LOCAL_INITIAL,
        no_spike_rate=NO_SPIKE_RATE,
        sorted_spikes_algorithm_params=_sorted_params(),
    )
    fit_in_mode(
        detector,
        (POSITION_TIME, POSITION, SORTED_ENCODING_SPIKES),
        mode,
        discrete_transition_covariate_data={"speed": np.linspace(0.0, 2.0, 200)},
    )
    detector.discrete_transition_coefficients_ = np.stack(
        [COVARIATE_INTERCEPTS, COVARIATE_SLOPES]
    )
    results = predict_in_mode(
        detector,
        (SORTED_DECODING_SPIKES,),
        mode,
        tmp_path,
        discrete_transition_covariate_data={"speed": COVARIATE_SPEED},
    )
    assert_environment_matches(detector)

    initial, _, log_likelihood, sizes = non_local_reference(
        sorted_kde_log_likelihoods(), local_position_std=None
    )
    blocks = [[uniform_block(n_from, n_to) for n_to in sizes] for n_from in sizes]
    blocks[2][2] = uniform_density_random_walk()
    transitions = np.stack(
        [
            joint_transition(discrete, blocks)
            for discrete in covariate_discrete_transitions(COVARIATE_SPEED[:-1])
        ]
    )
    reference = forward_backward(initial, transitions, log_likelihood)
    assert_matches_reference(
        results, log_likelihood, reference, sizes, SORTED_TOLERANCE, mode
    )


# Encoding spikes for the MRF: the place cells plus a spike every fourth
# sample, so every bin holds spikes of every cell and its unpenalized rate is
# finite.
MRF_ENCODING_SPIKES = [
    np.sort(np.concatenate([spikes, POSITION_TIME[1::4] + 0.005]))
    for spikes in SORTED_ENCODING_SPIKES
]


def test_non_local_detector_with_mrf_likelihood_matches_reference():
    """The four-state detector on the MRF likelihood, unpenalized at full rank.

    The fit is then each bin's spike count over its exposure, computed from
    the documented pixellation. Non-local states score those rates at the bin
    centres; Local interpolates them linearly between bin centres at the
    animal's position.
    """
    detector = NonLocalSortedSpikesDetector(
        environments=environment(),
        infer_track_interior=False,
        sampling_frequency=SAMPLING_FREQUENCY,
        discrete_transition_type=DiscreteStationaryCustom(values=NON_LOCAL_TRANSITIONS),
        discrete_initial_conditions=NON_LOCAL_INITIAL,
        no_spike_rate=NO_SPIKE_RATE,
        sorted_spikes_algorithm="sorted_spikes_mrf",
        sorted_spikes_algorithm_params={
            "penalty": 0.0,
            "rank": N_BINS,
            "disable_progress_bar": True,
        },
    )
    detector.fit(POSITION_TIME, POSITION, MRF_ENCODING_SPIKES)
    assert_environment_matches(detector)
    results = detector.predict(
        SORTED_DECODING_SPIKES,
        time_edges=TIME_EDGES,
        position=POSITION,
        position_time=POSITION_TIME,
        return_outputs="all",
    )

    bin_rates = pixellated_rates(MRF_ENCODING_SPIKES)
    animal = interpolated_position(time_centers(TIME_EDGES))
    local_rates = np.stack(
        [np.interp(animal, BIN_CENTERS, rates) for rates in bin_rates.T], axis=1
    )
    initial, transition, log_likelihood, sizes = non_local_reference(
        sorted_log_likelihoods(bin_rates, local_rates), local_position_std=None
    )
    reference = forward_backward(initial, transition, log_likelihood)
    assert_matches_reference(
        results, log_likelihood, reference, sizes, SORTED_TOLERANCE
    )
