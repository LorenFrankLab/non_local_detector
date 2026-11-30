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

from pathlib import Path

import numpy as np
import pytest

from non_local_detector import (
    ContFragClusterlessClassifier,
    ContFragSortedSpikesClassifier,
    MultiEnvironmentSortedSpikesClassifier,
    NonLocalClusterlessDetector,
    NonLocalSortedSpikesDetector,
    NoSpikeContFragSortedSpikesClassifier,
    SortedSpikesDecoder,
    transition_operators,
)
from non_local_detector.continuous_state_transitions import RandomWalk, Uniform
from non_local_detector.discrete_state_transitions import DiscreteStationaryCustom
from non_local_detector.observation_models import ObservationModel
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
    POSITION,
    POSITION_STD,
    POSITION_TIME,
    SAMPLING_FREQUENCY,
    SORTED_DECODING_SPIKES,
    SORTED_ENCODING_SPIKES,
    SORTED_TOLERANCE,
    TIME_EDGES,
    WAVEFORM_STD,
    assert_environment_matches,
    assert_matches_reference,
    clusterless_kde_log_likelihoods,
    environment,
    forward_backward,
    interpolated_position,
    joint_initial,
    joint_transition,
    local_position_log_kernel,
    pixellated_rates,
    row_normalized_random_walk,
    sorted_kde_log_likelihoods,
    sorted_log_likelihoods,
    time_centers,
    uniform_block,
    uniform_density_random_walk,
)

pytestmark = pytest.mark.integration

# Every off-diagonal pair differs (P[i, j] != P[j, i]) and every initial
# probability differs, so a transposed block or a permuted state changes the
# answer.
NON_LOCAL_TRANSITIONS = np.array(
    [
        [0.80, 0.03, 0.12, 0.05],
        [0.10, 0.70, 0.04, 0.16],
        [0.06, 0.09, 0.75, 0.10],
        [0.15, 0.02, 0.18, 0.65],
    ]
)
NON_LOCAL_INITIAL = np.array([0.4, 0.1, 0.2, 0.3])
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
# The first half of the recording is in env1, the second in env2.
IN_FIRST_ENVIRONMENT = POSITION_TIME < 2.0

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
    representation, inference = MODES[mode]
    detector.fit(*fit_args, transition_representation=representation, **fit)
    if representation == "structured":
        assert detector.state_space_.transition_operator is not None
    checkpointed = (
        {
            "inference_mode": "checkpointed",
            "output_mode": "spatial",
            "result_path": tmp_path / "results",
            "chunk_size": CHUNK_SIZE,
        }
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
    )


def _sorted_params() -> dict:
    return {"position_std": POSITION_STD, "disable_progress_bar": True}


def _clusterless_params() -> dict:
    return {
        "position_std": POSITION_STD,
        "waveform_std": WAVEFORM_STD,
        "disable_progress_bar": True,
    }


def non_local_reference(
    log_likelihoods: dict[str, np.ndarray], local_position_std: float | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Reference inputs of the four-state detector from per-state likelihoods.

    States Local, No-Spike, Non-Local Continuous and Non-Local Fragmented.
    Entering Local or No-Spike lands on their bins uniformly (one bin each,
    or Local's bins when it has a position kernel); Non-Local Continuous moves
    by the random walk; every other entry into a Non-Local state is uniform.

    Parameters
    ----------
    log_likelihoods : dict
        ``sorted_kde_log_likelihoods()`` or ``clusterless_kde_log_likelihoods()``.
    local_position_std : float or None
        None for a one-bin Local state; otherwise Local spans every bin and
        scores the Non-Local likelihood plus its position kernel.

    Returns
    -------
    initial : np.ndarray, shape (n_state_bins,)
    transition : np.ndarray, shape (n_state_bins, n_state_bins)
    log_likelihood : np.ndarray, shape (n_time, n_state_bins)
    sizes : list of int
    """
    local = (
        log_likelihoods["local"]
        if local_position_std is None
        else log_likelihoods["non_local"] + local_position_log_kernel()
    )
    log_likelihood = np.concatenate(
        [
            local,
            log_likelihoods["no_spike"],
            log_likelihoods["non_local"],
            log_likelihoods["non_local"],
        ],
        axis=1,
    )
    sizes = [local.shape[1], 1, N_BINS, N_BINS]
    blocks = [[uniform_block(n_from, n_to) for n_to in sizes] for n_from in sizes]
    blocks[2][2] = uniform_density_random_walk()
    return (
        joint_initial(NON_LOCAL_INITIAL, sizes),
        joint_transition(NON_LOCAL_TRANSITIONS, blocks),
        log_likelihood,
        sizes,
    )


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
        np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(
        actual["log_evidence"], expected["log_evidence"], rtol=1e-12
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


def test_no_spike_cont_frag_classifier_matches_reference(mode, tmp_path):
    """No-Spike / Continuous / Fragmented, the detector's default blocks.

    Entering No-Spike lands on its one bin; leaving it, or entering
    Fragmented, lands uniformly; Continuous moves by the random walk.
    """
    detector = NoSpikeContFragSortedSpikesClassifier(
        environments=environment(),
        infer_track_interior=False,
        sampling_frequency=SAMPLING_FREQUENCY,
        discrete_transition_type=DiscreteStationaryCustom(
            values=NO_SPIKE_CONT_FRAG_TRANSITIONS
        ),
        discrete_initial_conditions=NO_SPIKE_CONT_FRAG_INITIAL,
        no_spike_rate=NO_SPIKE_RATE,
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

    log_likelihoods = sorted_kde_log_likelihoods()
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
    reference = forward_backward(
        joint_initial(NO_SPIKE_CONT_FRAG_INITIAL, sizes),
        joint_transition(NO_SPIKE_CONT_FRAG_TRANSITIONS, blocks),
        log_likelihood,
    )
    assert_matches_reference(
        results, log_likelihood, reference, sizes, SORTED_TOLERANCE, mode
    )


def test_multi_environment_classifier_matches_reference(mode, tmp_path):
    """Two environments, each with its own grid and encoding model.

    env1 (six 2 cm bins) is fit on the first half of the recording and env2
    (four 3 cm bins) on the second; each moves by its random walk, and
    switching lands uniformly on the other environment's bins.
    """
    detector = MultiEnvironmentSortedSpikesClassifier(
        environments=[
            environment("env1"),
            environment("env2", place_bin_size=3.0),
        ],
        infer_track_interior=False,
        sampling_frequency=SAMPLING_FREQUENCY,
        discrete_transition_type=DiscreteStationaryCustom(
            values=MULTI_ENVIRONMENT_TRANSITIONS
        ),
        discrete_initial_conditions=MULTI_ENVIRONMENT_INITIAL,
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
    assert_environment_matches(detector, BIN_CENTERS, index=0)
    assert_environment_matches(detector, SECOND_BIN_CENTERS, index=1)

    first = sorted_kde_log_likelihoods(
        sample_weights=IN_FIRST_ENVIRONMENT.astype(float)
    )["non_local"]
    second = sorted_kde_log_likelihoods(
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
    log_likelihood = np.concatenate([first, second], axis=1)
    reference = forward_backward(
        joint_initial(MULTI_ENVIRONMENT_INITIAL, sizes),
        joint_transition(MULTI_ENVIRONMENT_TRANSITIONS, blocks),
        log_likelihood,
    )
    assert_matches_reference(
        results, log_likelihood, reference, sizes, SORTED_TOLERANCE, mode
    )


def test_sorted_spikes_decoder_matches_reference(mode, tmp_path):
    """One state, starting uniform and moving by the random walk."""
    detector = SortedSpikesDecoder(
        environments=environment(),
        infer_track_interior=False,
        sampling_frequency=SAMPLING_FREQUENCY,
        observation_models=[ObservationModel()],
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

    log_likelihood = sorted_kde_log_likelihoods()["non_local"]
    reference = forward_backward(
        np.full(N_BINS, 1 / N_BINS), uniform_density_random_walk(), log_likelihood
    )
    assert_matches_reference(
        results, log_likelihood, reference, [N_BINS], SORTED_TOLERANCE, mode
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
