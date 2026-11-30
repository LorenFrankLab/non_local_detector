"""End-to-end reference tests: a detector's ``predict`` against float64 NumPy.

Each component of a detector (likelihood, transitions, HMM) has its own
reference test; these check how a detector puts them together. For a problem
small enough to write out by hand -- six place bins, eight decode bins -- the
reference side builds every piece from the documented definitions in float64
NumPy/SciPy, never from the package's kernels, transition classes or fitted
``state_space_``:

- the likelihood of each state from the algorithm's definition (KDE place
  fields or the marked Poisson intensity, the No-Spike rate, and the Local
  position kernel);
- the joint initial distribution and transition matrix over state bins, from
  the discrete matrix and the documented continuous blocks;
- the posterior, filter and evidence by a plain forward-backward, itself
  checked against exhaustive path enumeration.

The detector's float32 outputs must match within float32 rounding.
"""

from typing import NamedTuple

import numpy as np
import pytest
import xarray as xr
from scipy.special import logsumexp
from scipy.stats import norm
from scipy.stats import t as student_t

from non_local_detector import (
    ContFragSortedSpikesClassifier,
    Environment,
    NonLocalClusterlessDetector,
    NonLocalSortedSpikesDetector,
)
from non_local_detector.continuous_state_transitions import RandomWalk, Uniform
from non_local_detector.discrete_state_transitions import DiscreteStationaryCustom
from non_local_detector.likelihoods.common import RATE_EPS_HZ
from tests.core.test_conditioning_reference import enumerate_reference
from tests.likelihoods._kde_reference import (
    reference_log_joint_mark_intensity,
    reference_log_position_kernel,
)

pytestmark = pytest.mark.integration

# The problem: a 12 cm track in six 2 cm bins, position sampled at 50 Hz, and
# eight 20 ms decode bins.
DT = 0.02
SAMPLING_FREQUENCY = 1 / DT
BIN_EDGES = np.arange(0.0, 13.0, 2.0)
BIN_CENTERS = 0.5 * (BIN_EDGES[:-1] + BIN_EDGES[1:])
N_BINS = BIN_CENTERS.size
POSITION_TIME = np.arange(200) * DT
POSITION = 6.0 + 5.5 * np.sin(np.pi * POSITION_TIME)
TIME_EDGES = 1.0 + DT * np.arange(9)
TIME_CENTERS = 0.5 * (TIME_EDGES[:-1] + TIME_EDGES[1:])
POSITION_STD = 2.0  # KDE bandwidth of position, cm
WAVEFORM_STD = 8.0  # KDE bandwidth of each waveform feature
LOCAL_POSITION_STD = 2.0
NO_SPIKE_RATE = 1.0  # Hz: high enough for No-Spike to hold mass in silent bins
# RandomWalk's documented default step variance, cm**2.
DEFAULT_MOVEMENT_VAR = 6.0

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


class Tolerance(NamedTuple):
    """Float32 rounding allowed against the float64 reference.

    ``log_likelihood`` is absolute, in nats; ``rtol`` and ``atol`` apply to
    probabilities, ``atol`` covering those far below one, whose rounding is
    absolute; ``rtol`` also applies to the marginal log likelihood.
    """

    log_likelihood: float
    rtol: float
    atol: float


# Sorted spikes: the log likelihoods are O(10) nats and float32 holds them to
# about 1e-6 nats (measured: 1.7e-6). A posterior probability moves by about
# the change in log likelihood, so it is float32-accurate to a few 1e-6
# relative (measured: 2e-6). A composition mistake moves probabilities by
# 1e-2 or more.
SORTED_TOLERANCE = Tolerance(log_likelihood=1e-5, rtol=1e-5, atol=1e-6)
# Clusterless KDE: the float32 scaled GEMM holds each spike's log intensity to
# a few 1e-5 nats (measured: 1.8e-5 per bin; the estimator's own reference
# tests allow 3e-5 to 1e-4), and the posterior inherits that relative error
# (measured: 1.8e-5).
CLUSTERLESS_TOLERANCE = Tolerance(log_likelihood=1e-4, rtol=5e-5, atol=5e-6)


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


def _place_cell_spikes(center: float, offset: float) -> np.ndarray:
    """Every third position sample within 1.5 cm of ``center``, shifted in time."""
    near = np.flatnonzero(np.abs(POSITION - center) < 1.5)[::3]
    return POSITION_TIME[near] + offset


# Encoding spikes of three place cells, inside the tracked interval.
SORTED_ENCODING_SPIKES = [
    _place_cell_spikes(2.5, 0.007),
    _place_cell_spikes(6.0, 0.011),
    _place_cell_spikes(9.5, 0.013),
]
# Decoding spikes: bins with zero, one and several spikes, from cells near and
# far from the animal (which moves from 6 cm to 3.4 cm).
SORTED_DECODING_SPIKES = [
    np.array([1.003, 1.009, 1.047, 1.121]),
    np.array([1.025, 1.066, 1.071, 1.141]),
    np.array([1.083, 1.088, 1.094, 1.152, 1.158]),
]


def _clusterless_recording() -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Encoding spike times and 2-feature marks of two electrodes.

    Electrode 0 carries two units (fields at 2.5 and 9.5 cm, distinct marks);
    electrode 1 one unit at 6 cm. Marks are deterministic around each unit's
    centre.
    """
    units = [
        (0, 2.5, 0.007, (40.0, 10.0)),
        (0, 9.5, 0.013, (10.0, 40.0)),
        (1, 6.0, 0.011, (30.0, 30.0)),
    ]
    times: list[list[np.ndarray]] = [[], []]
    marks: list[list[np.ndarray]] = [[], []]
    for electrode, center, offset, mark in units:
        spike_times = _place_cell_spikes(center, offset)
        phase = np.arange(spike_times.size)
        times[electrode].append(spike_times)
        marks[electrode].append(
            np.column_stack(
                (mark[0] + 3.0 * np.sin(phase), mark[1] + 3.0 * np.cos(1.3 * phase))
            )
        )
    sorted_times, sorted_marks = [], []
    for electrode_times, electrode_marks in zip(times, marks, strict=True):
        all_times = np.concatenate(electrode_times)
        order = np.argsort(all_times)
        sorted_times.append(all_times[order])
        sorted_marks.append(np.concatenate(electrode_marks)[order])
    return sorted_times, sorted_marks


CLUSTERLESS_ENCODING_TIMES, CLUSTERLESS_ENCODING_MARKS = _clusterless_recording()
CLUSTERLESS_DECODING_TIMES = [
    np.array([1.003, 1.047, 1.083, 1.094, 1.121, 1.158]),
    np.array([1.025, 1.066, 1.071, 1.141]),
]
CLUSTERLESS_DECODING_MARKS = [
    np.array(
        [
            [41.0, 9.0],
            [38.0, 12.0],
            [11.0, 41.0],
            [9.0, 38.0],
            [39.0, 11.0],
            [12.0, 39.0],
        ]
    ),
    np.array([[31.0, 29.0], [28.0, 32.0], [30.0, 30.0], [33.0, 27.0]]),
]


# ---------------------------------------------------------------------------
# Reference likelihoods
# ---------------------------------------------------------------------------


def _interpolated_position(times: np.ndarray) -> np.ndarray:
    """Linearly interpolated animal position at ``times``."""
    return np.interp(times, POSITION_TIME, POSITION)


def _gaussian_kde(points: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Normalized 1-D Gaussian KDE of ``samples`` at ``points``."""
    return norm.pdf(points[:, None], samples[None, :], POSITION_STD).mean(axis=1)


def _mean_rate(n_spikes: int) -> float:
    """Spikes per second of tracked time: each 50 Hz sample covers ``DT``."""
    return n_spikes / (POSITION_TIME.size * DT)


def _spike_counts(spike_times: list[np.ndarray]) -> np.ndarray:
    """Counts per decode bin, shape (n_time, n_cells).

    Bins are left-closed and right-open, the last one closed, as
    ``np.histogram`` counts them.
    """
    return np.stack(
        [np.histogram(times, bins=TIME_EDGES)[0] for times in spike_times], axis=1
    )


def _sorted_kde_rates(points: np.ndarray) -> np.ndarray:
    """Place-field rates in Hz, ``mean_rate * spike density / occupancy``.

    Returns shape (n_points, n_cells).
    """
    occupancy = _gaussian_kde(points, POSITION)
    return np.stack(
        [
            _mean_rate(times.size)
            * _gaussian_kde(points, _interpolated_position(times))
            / occupancy
            for times in SORTED_ENCODING_SPIKES
        ],
        axis=1,
    )


def _poisson_log_likelihood(counts: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """``sum_cells count * log(rate * dt) - rate * dt`` (no ``log count!``).

    ``counts`` (n_time, n_cells) and ``rates`` (n_time, n_points, n_cells)
    give shape (n_time, n_points).
    """
    expected = rates * DT
    return np.sum(counts[:, None, :] * np.log(expected) - expected, axis=-1)


def sorted_kde_log_likelihoods() -> dict[str, np.ndarray]:
    """Per-state log likelihoods of the sorted-spikes KDE model.

    Returns
    -------
    dict
        ``non_local`` (n_time, n_bins) at the bin centres, ``local``
        (n_time, 1) at the animal's position, ``no_spike`` (n_time, 1).
    """
    counts = _spike_counts(SORTED_DECODING_SPIKES)
    non_local = _poisson_log_likelihood(
        counts,
        np.broadcast_to(_sorted_kde_rates(BIN_CENTERS), (counts.shape[0], N_BINS, 3)),
    )
    local_rates = _sorted_kde_rates(_interpolated_position(TIME_CENTERS))[:, None, :]
    local = _poisson_log_likelihood(counts, local_rates)
    no_spike = _poisson_log_likelihood(
        counts, np.full((counts.shape[0], 1, counts.shape[1]), NO_SPIKE_RATE)
    )
    return {"non_local": non_local, "local": local, "no_spike": no_spike}


def _mark_reference_log_density(electrode: int, marks: np.ndarray) -> np.ndarray:
    """Log ``q(m)``: per-feature Student-t, 3 degrees of freedom.

    Centred on the training marks' mean, with scale ``sqrt(training variance
    + waveform_std**2)``.
    """
    training = CLUSTERLESS_ENCODING_MARKS[electrode]
    scale = np.sqrt(training.var(axis=0) + WAVEFORM_STD**2)
    return student_t.logpdf(marks, df=3.0, loc=training.mean(axis=0), scale=scale).sum(
        axis=1
    )


def _log_marked_intensity(
    electrode: int, marks: np.ndarray, points: np.ndarray
) -> np.ndarray:
    """``log(lambda(x, m) + RATE_EPS_HZ * q(m))`` in Hz.

    ``lambda(x, m) = mean_rate * joint KDE(x, m) / occupancy(x)``, from
    ``_kde_reference``. ``marks`` (n_spikes, 2) and ``points`` (n_points,)
    give shape (n_spikes, n_points).
    """
    encoding_positions = _interpolated_position(CLUSTERLESS_ENCODING_TIMES[electrode])
    return reference_log_joint_mark_intensity(
        marks,
        CLUSTERLESS_ENCODING_MARKS[electrode],
        np.full(2, WAVEFORM_STD),
        _gaussian_kde(points, POSITION),
        _mean_rate(encoding_positions.size),
        reference_log_position_kernel(
            points[:, None], encoding_positions[:, None], [POSITION_STD]
        ),
        log_background=np.log(RATE_EPS_HZ)
        + _mark_reference_log_density(electrode, marks),
    )


def _ground_intensity(electrode: int, points: np.ndarray) -> np.ndarray:
    """``mean_rate * gpi(x) / occupancy(x) + RATE_EPS_HZ`` in Hz, shape (n_points,)."""
    encoding_positions = _interpolated_position(CLUSTERLESS_ENCODING_TIMES[electrode])
    return (
        _mean_rate(encoding_positions.size)
        * _gaussian_kde(points, encoding_positions)
        / _gaussian_kde(points, POSITION)
        + RATE_EPS_HZ
    )


def clusterless_kde_log_likelihoods() -> dict[str, np.ndarray]:
    """Per-state log likelihoods of the clusterless KDE model.

    Each spike scores ``log(dt * (lambda(x, m) + RATE_EPS_HZ * q(m)))`` and
    each bin subtracts ``dt * sum_electrodes (mean_rate * gpi(x) /
    occupancy(x) + RATE_EPS_HZ)``. The Local state scores each spike at the
    animal's position at the spike's time and its expected count at the
    position at the bin centre. No-Spike scores ``count * log(rate * dt) -
    rate * dt`` per electrode plus ``log q(m)`` per spike.

    Returns
    -------
    dict
        ``non_local`` (n_time, n_bins), ``local`` (n_time, 1), ``no_spike``
        (n_time, 1).
    """
    n_time = TIME_CENTERS.size
    animal = _interpolated_position(TIME_CENTERS)
    non_local = np.zeros((n_time, N_BINS))
    local = np.zeros(n_time)
    no_spike = np.zeros(n_time)
    for electrode, (times, marks) in enumerate(
        zip(CLUSTERLESS_DECODING_TIMES, CLUSTERLESS_DECODING_MARKS, strict=True)
    ):
        counts = np.histogram(times, bins=TIME_EDGES)[0]
        row = np.repeat(np.arange(n_time), counts)
        non_local -= DT * _ground_intensity(electrode, BIN_CENTERS)
        np.add.at(
            non_local,
            row,
            _log_marked_intensity(electrode, marks, BIN_CENTERS) + np.log(DT),
        )
        local -= DT * _ground_intensity(electrode, animal)
        at_spikes = _interpolated_position(times)
        np.add.at(
            local,
            row,
            np.diag(_log_marked_intensity(electrode, marks, at_spikes)) + np.log(DT),
        )
        no_spike += counts * np.log(NO_SPIKE_RATE * DT) - NO_SPIKE_RATE * DT
        np.add.at(no_spike, row, _mark_reference_log_density(electrode, marks))
    return {
        "non_local": non_local,
        "local": local[:, None],
        "no_spike": no_spike[:, None],
    }


def local_position_log_kernel() -> np.ndarray:
    """Log Local position kernel plus ``log(n_bins)``, shape (n_time, n_bins).

    A Gaussian of ``LOCAL_POSITION_STD`` in the distance from the centre of
    the bin holding the animal to each bin centre, normalized over the bins
    to sum to ``n_bins``.
    """
    animal_bin = np.digitize(_interpolated_position(TIME_CENTERS), BIN_EDGES) - 1
    distance = BIN_CENTERS[None, :] - BIN_CENTERS[animal_bin][:, None]
    log_kernel = -0.5 * (distance / LOCAL_POSITION_STD) ** 2
    return log_kernel - logsumexp(log_kernel, axis=1, keepdims=True) + np.log(N_BINS)


# ---------------------------------------------------------------------------
# Reference transitions
# ---------------------------------------------------------------------------


def _gaussian_step_kernel(mean: float, variance: float) -> np.ndarray:
    """``K[i, j]``: density of the step from bin centre i to bin centre j."""
    step = BIN_CENTERS[None, :] - BIN_CENTERS[:, None]
    return norm.pdf(step, loc=mean, scale=np.sqrt(variance))


def uniform_density_random_walk(variance: float) -> np.ndarray:
    """``diag(d) K diag(d)`` with unit row sums, by Sinkhorn balancing.

    A random walk with no mean step keeps a uniform density on a grid: its
    transition is the symmetric scaling of the Gaussian kernel whose rows (and
    so columns) sum to one. The doubly stochastic scaling of a positive matrix
    is unique (Sinkhorn's theorem), so alternating row and column
    normalization finds it.
    """
    transition = _gaussian_step_kernel(0.0, variance)
    for _ in range(10_000):
        transition = transition / transition.sum(axis=1, keepdims=True)
        transition = transition / transition.sum(axis=0, keepdims=True)
        if np.allclose(transition.sum(axis=1), 1.0, rtol=0.0, atol=1e-14):
            break
    return transition


def row_normalized_random_walk(mean: float, variance: float) -> np.ndarray:
    """A random walk with a mean step: the Gaussian kernel over row sums."""
    kernel = _gaussian_step_kernel(mean, variance)
    return kernel / kernel.sum(axis=1, keepdims=True)


def uniform_block(n_from: int, n_to: int) -> np.ndarray:
    """Every destination bin equally likely."""
    return np.full((n_from, n_to), 1.0 / n_to)


def joint_transition(
    discrete: np.ndarray, blocks: list[list[np.ndarray]]
) -> np.ndarray:
    """``P[i, j] * C_ij`` assembled over every pair of states."""
    return np.block(
        [
            [discrete[i, j] * block for j, block in enumerate(row)]
            for i, row in enumerate(blocks)
        ]
    )


def joint_initial(discrete: np.ndarray, sizes: list[int]) -> np.ndarray:
    """Each state's probability spread uniformly over its bins."""
    return np.concatenate(
        [np.full(size, p / size) for p, size in zip(discrete, sizes, strict=True)]
    )


def non_local_state_space(n_local: int) -> tuple[np.ndarray, np.ndarray]:
    """Initial distribution and transition of the four-state detector.

    States Local (``n_local`` bins), No-Spike (one bin), Non-Local Continuous
    and Non-Local Fragmented (``N_BINS`` each). Entering Local or No-Spike
    lands on their bins uniformly (one bin each, or Local's bins when it has
    a position kernel); Non-Local Continuous moves by the random walk; every
    other entry into a Non-Local state is uniform.
    """
    sizes = [n_local, 1, N_BINS, N_BINS]
    walk = uniform_density_random_walk(DEFAULT_MOVEMENT_VAR)
    blocks = [[uniform_block(n_from, n_to) for n_to in sizes] for n_from in sizes]
    blocks[2][2] = walk
    return joint_initial(NON_LOCAL_INITIAL, sizes), joint_transition(
        NON_LOCAL_TRANSITIONS, blocks
    )


def cont_frag_state_space() -> tuple[np.ndarray, np.ndarray]:
    """Initial distribution and transition of Continuous / Fragmented."""
    walk = row_normalized_random_walk(CONT_FRAG_MOVEMENT_MEAN, DEFAULT_MOVEMENT_VAR)
    blocks = [
        [walk, uniform_block(N_BINS, N_BINS)],
        [uniform_block(N_BINS, N_BINS), uniform_block(N_BINS, N_BINS)],
    ]
    return joint_initial(CONT_FRAG_INITIAL, [N_BINS, N_BINS]), joint_transition(
        CONT_FRAG_TRANSITIONS, blocks
    )


# ---------------------------------------------------------------------------
# Reference posterior
# ---------------------------------------------------------------------------


def forward_backward(
    initial: np.ndarray, transition: np.ndarray, log_likelihood: np.ndarray
) -> dict[str, np.ndarray | float]:
    """Filtered, predicted and smoothed marginals and log evidence, in float64.

    Parameters
    ----------
    initial : np.ndarray, shape (n_states,)
    transition : np.ndarray, shape (n_states, n_states)
    log_likelihood : np.ndarray, shape (n_time, n_states)

    Returns
    -------
    dict with keys ``filtered``, ``predicted``, ``smoothed`` (each
    ``(n_time, n_states)``) and ``log_evidence`` (float), as
    ``enumerate_reference`` returns them.
    """
    with np.errstate(divide="ignore"):
        log_transition = np.log(transition)
        log_initial = np.log(initial)
    n_time = log_likelihood.shape[0]
    log_predicted = np.empty_like(log_likelihood)
    log_filtered = np.empty_like(log_likelihood)
    log_evidence = 0.0
    for t in range(n_time):
        log_predicted[t] = (
            log_initial
            if t == 0
            else logsumexp(log_filtered[t - 1][:, None] + log_transition, axis=0)
        )
        log_joint = log_predicted[t] + log_likelihood[t]
        # log p(y_t | y_1..t-1): the filter's normalizer.
        log_normalizer = logsumexp(log_joint)
        log_evidence += float(log_normalizer)
        log_filtered[t] = log_joint - log_normalizer
    log_backward = np.zeros_like(log_likelihood)
    for t in range(n_time - 2, -1, -1):
        log_backward[t] = logsumexp(
            log_transition + (log_likelihood[t + 1] + log_backward[t + 1])[None, :],
            axis=1,
        )
    log_smoothed = log_filtered + log_backward
    log_smoothed -= logsumexp(log_smoothed, axis=1, keepdims=True)
    return {
        "filtered": np.exp(log_filtered),
        "predicted": np.exp(log_predicted),
        "smoothed": np.exp(log_smoothed),
        "log_evidence": log_evidence,
    }


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def _state_sums(values: np.ndarray, sizes: list[int]) -> np.ndarray:
    """Sum (n_time, n_state_bins) values within each state's bins."""
    return np.add.reduceat(values, np.cumsum([0, *sizes[:-1]]), axis=1)


def assert_matches_reference(
    results: xr.Dataset,
    log_likelihood: np.ndarray,
    reference: dict,
    sizes: list[int],
    tolerance: Tolerance,
) -> None:
    """Compare every predict output with the float64 reference.

    Parameters
    ----------
    results : xr.Dataset
        ``predict`` output with ``return_outputs="all"``.
    log_likelihood : np.ndarray, shape (n_time, n_state_bins)
        Reference log likelihood of every state bin.
    reference : dict
        ``forward_backward`` output.
    sizes : list of int, length n_states
        Number of bins of each state.
    tolerance : Tolerance
    """
    np.testing.assert_allclose(
        results.log_likelihood.values,
        log_likelihood,
        rtol=0,
        atol=tolerance.log_likelihood,
    )
    probability_outputs = {
        "acausal_posterior": reference["smoothed"],
        "causal_posterior": reference["filtered"],
        "predictive_posterior": reference["predicted"],
        "acausal_state_probabilities": _state_sums(reference["smoothed"], sizes),
        "causal_state_probabilities": _state_sums(reference["filtered"], sizes),
    }
    for name, expected in probability_outputs.items():
        np.testing.assert_allclose(
            results[name].values,
            expected,
            rtol=tolerance.rtol,
            atol=tolerance.atol,
            err_msg=name,
        )
    np.testing.assert_allclose(
        results.attrs["marginal_log_likelihoods"][0],
        reference["log_evidence"],
        rtol=tolerance.rtol,
    )


def _environment() -> Environment:
    return Environment(place_bin_size=2.0, position_range=((0.0, 12.0),))


def _assert_environment_matches(detector) -> None:
    """The reference's bins are the detector's bins, all on the track."""
    environment = detector.environments_[0]
    np.testing.assert_array_equal(environment.place_bin_centers_.ravel(), BIN_CENTERS)
    assert environment.is_track_interior_.all()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def non_local_reference(
    log_likelihoods: dict[str, np.ndarray], local_position_std: float | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """Reference inputs of the four-state detector from per-state likelihoods.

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
        Bins of Local, No-Spike, Non-Local Continuous and Non-Local Fragmented.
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
    initial, transition = non_local_state_space(n_local=local.shape[1])
    return initial, transition, log_likelihood, [local.shape[1], 1, N_BINS, N_BINS]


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
def test_non_local_sorted_spikes_detector_matches_reference(local_position_std):
    """The four-state sorted-spikes detector, with a one-bin or a kernel Local.

    Continuous transitions are the detector's defaults; the discrete matrix
    and initial conditions are given, with no symmetric pair.
    """
    detector = NonLocalSortedSpikesDetector(
        environments=_environment(),
        infer_track_interior=False,
        sampling_frequency=SAMPLING_FREQUENCY,
        discrete_transition_type=DiscreteStationaryCustom(values=NON_LOCAL_TRANSITIONS),
        discrete_initial_conditions=NON_LOCAL_INITIAL,
        no_spike_rate=NO_SPIKE_RATE,
        local_position_std=local_position_std,
        sorted_spikes_algorithm_params={
            "position_std": POSITION_STD,
            "disable_progress_bar": True,
        },
    )
    detector.fit(POSITION_TIME, POSITION, SORTED_ENCODING_SPIKES)
    _assert_environment_matches(detector)
    results = detector.predict(
        SORTED_DECODING_SPIKES,
        time_edges=TIME_EDGES,
        position=POSITION,
        position_time=POSITION_TIME,
        return_outputs="all",
    )

    initial, transition, log_likelihood, sizes = non_local_reference(
        sorted_kde_log_likelihoods(), local_position_std
    )
    reference = forward_backward(initial, transition, log_likelihood)
    assert_matches_reference(
        results, log_likelihood, reference, sizes, SORTED_TOLERANCE
    )


@pytest.mark.parametrize("local_position_std", [None, LOCAL_POSITION_STD])
def test_non_local_clusterless_detector_matches_reference(local_position_std):
    """The four-state clusterless KDE detector, with a one-bin or a kernel Local.

    No-Spike scores each spike's mark with the mark reference density, and
    every active state adds its background.
    """
    detector = NonLocalClusterlessDetector(
        environments=_environment(),
        infer_track_interior=False,
        sampling_frequency=SAMPLING_FREQUENCY,
        discrete_transition_type=DiscreteStationaryCustom(values=NON_LOCAL_TRANSITIONS),
        discrete_initial_conditions=NON_LOCAL_INITIAL,
        no_spike_rate=NO_SPIKE_RATE,
        local_position_std=local_position_std,
        clusterless_algorithm="clusterless_kde",
        clusterless_algorithm_params={
            "position_std": POSITION_STD,
            "waveform_std": WAVEFORM_STD,
            "disable_progress_bar": True,
        },
    )
    detector.fit(
        POSITION_TIME, POSITION, CLUSTERLESS_ENCODING_TIMES, CLUSTERLESS_ENCODING_MARKS
    )
    _assert_environment_matches(detector)
    results = detector.predict(
        CLUSTERLESS_DECODING_TIMES,
        CLUSTERLESS_DECODING_MARKS,
        time_edges=TIME_EDGES,
        position=POSITION,
        position_time=POSITION_TIME,
        return_outputs="all",
    )

    initial, transition, log_likelihood, sizes = non_local_reference(
        clusterless_kde_log_likelihoods(), local_position_std
    )
    reference = forward_backward(initial, transition, log_likelihood)
    assert_matches_reference(
        results, log_likelihood, reference, sizes, CLUSTERLESS_TOLERANCE
    )


def test_cont_frag_sorted_spikes_classifier_matches_reference():
    """Continuous / Fragmented, with an asymmetric (mean-step) random walk."""
    detector = ContFragSortedSpikesClassifier(
        environments=_environment(),
        infer_track_interior=False,
        sampling_frequency=SAMPLING_FREQUENCY,
        discrete_transition_type=DiscreteStationaryCustom(values=CONT_FRAG_TRANSITIONS),
        discrete_initial_conditions=CONT_FRAG_INITIAL,
        continuous_transition_types=[
            [RandomWalk(movement_mean=CONT_FRAG_MOVEMENT_MEAN), Uniform()],
            [Uniform(), Uniform()],
        ],
        sorted_spikes_algorithm_params={
            "position_std": POSITION_STD,
            "disable_progress_bar": True,
        },
    )
    detector.fit(POSITION_TIME, POSITION, SORTED_ENCODING_SPIKES)
    _assert_environment_matches(detector)
    results = detector.predict(
        SORTED_DECODING_SPIKES, time_edges=TIME_EDGES, return_outputs="all"
    )

    non_local = sorted_kde_log_likelihoods()["non_local"]
    log_likelihood = np.concatenate([non_local, non_local], axis=1)
    initial, transition = cont_frag_state_space()
    reference = forward_backward(initial, transition, log_likelihood)
    assert_matches_reference(
        results, log_likelihood, reference, [N_BINS, N_BINS], SORTED_TOLERANCE
    )
