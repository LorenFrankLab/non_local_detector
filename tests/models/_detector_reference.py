"""Float64 references for detector-level tests, built from the definitions.

Everything here is NumPy/SciPy evaluated from the documented models, never
the package's kernels, transition classes or fitted ``state_space_``:

- a small recording: a 12 cm track in six 2 cm bins, position at 50 Hz for
  4 s, eight 20 ms decode bins;
- the log likelihood of each state (sorted and clusterless KDE, No-Spike,
  the Local position kernel);
- continuous transition blocks (the uniform-density random walk by
  Sinkhorn balancing, the row-normalized walk, uniform blocks) and their
  assembly with the discrete matrix;
- a float64 forward-backward, with the expected discrete transitions.
"""

from typing import NamedTuple

import numpy as np
import xarray as xr
from scipy.special import logsumexp
from scipy.stats import norm
from scipy.stats import t as student_t

from non_local_detector import Environment
from non_local_detector.likelihoods.common import RATE_EPS_HZ
from tests.conftest import FLOAT32_ROUNDING
from tests.likelihoods._kde_reference import (
    reference_log_joint_mark_intensity,
    reference_log_position_kernel,
)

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
POSITION_STD = 2.0  # KDE bandwidth of position, cm
# The balancing reference stops once its rows sum to the volumes to about
# float64 rounding.
BALANCED_ROW_SUM_STOP = {"rtol": 1e-14, "atol": 0.0}
WAVEFORM_STD = 8.0  # KDE bandwidth of each waveform feature
LOCAL_POSITION_STD = 2.0
NO_SPIKE_RATE = 1.0  # Hz: high enough for No-Spike to hold mass in silent bins
# RandomWalk's documented default step variance, cm**2.
DEFAULT_MOVEMENT_VAR = 6.0


class Tolerance(NamedTuple):
    """Bounds against the float64 reference, one per kind of output.

    ``log_likelihood`` applies to the per-bin log likelihoods, ``probability``
    to the posteriors and state probabilities, ``evidence`` to the marginal
    log likelihood; each is an ``rtol``/``atol`` dict.
    """

    log_likelihood: dict[str, float]
    probability: dict[str, float]
    evidence: dict[str, float]


# Sorted spikes: the log likelihoods are O(10) nats and float32 holds them to
# about 1e-6 nats (measured: 1.7e-6). A posterior probability moves by about
# the change in log likelihood, so it is float32-accurate to a few 1e-6
# relative (measured: 2e-6). A composition mistake moves probabilities by
# 1e-2 or more.
SORTED_TOLERANCE = Tolerance(
    {"rtol": 0.0, "atol": 1e-5}, {"rtol": 1e-5, "atol": 1e-6}, FLOAT32_ROUNDING
)
# Clusterless KDE, model-level: the float32 scaled GEMM holds each spike's log
# intensity to a few 1e-5 nats (measured: 1.8e-5 per bin; the estimator's own
# reference tests allow 3e-5 to 1e-4), and the posterior inherits that
# relative error (measured: 1.8e-5), past FLOAT32_ROUNDING.
CLUSTERLESS_TOLERANCE = Tolerance(
    log_likelihood={"rtol": 0.0, "atol": 1e-4},
    probability={"rtol": 5e-5, "atol": 5e-6},
    evidence={"rtol": 5e-5, "atol": 0.0},
)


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

# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


def place_cell_spikes(center: float, offset: float) -> np.ndarray:
    """Every third position sample within 1.5 cm of ``center``, shifted in time."""
    near = np.flatnonzero(np.abs(POSITION - center) < 1.5)[::3]
    return POSITION_TIME[near] + offset


# Encoding spikes of three place cells, inside the tracked interval.
SORTED_ENCODING_SPIKES = [
    place_cell_spikes(2.5, 0.007),
    place_cell_spikes(6.0, 0.011),
    place_cell_spikes(9.5, 0.013),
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
        spike_times = place_cell_spikes(center, offset)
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


def environment(
    name: str = "", upper: float = 12.0, place_bin_size: float = 2.0
) -> Environment:
    """A 1-D grid from 0 to ``upper`` cm."""
    return Environment(
        environment_name=name,
        place_bin_size=place_bin_size,
        position_range=((0.0, upper),),
    )


def assert_environment_matches(
    detector, bin_centers: np.ndarray = BIN_CENTERS, index: int = 0
) -> None:
    """The reference's bins are the detector's bins, all on the track."""
    fitted = detector.environments_[index]
    np.testing.assert_array_equal(fitted.place_bin_centers_.ravel(), bin_centers)
    assert fitted.is_track_interior_.all()


# ---------------------------------------------------------------------------
# Reference likelihoods
# ---------------------------------------------------------------------------


def interpolated_position(times: np.ndarray) -> np.ndarray:
    """Linearly interpolated animal position at ``times``."""
    return np.interp(times, POSITION_TIME, POSITION)


def time_centers(time_edges: np.ndarray) -> np.ndarray:
    """Centre of each decode bin."""
    return 0.5 * (time_edges[:-1] + time_edges[1:])


def gaussian_kde(
    points: np.ndarray, samples: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """Normalized 1-D Gaussian KDE of ``samples`` at ``points``, optionally weighted."""
    return np.average(
        norm.pdf(points[:, None], samples[None, :], POSITION_STD),
        axis=1,
        weights=weights,
    )


def weighted_encoding_spikes(
    spike_times: np.ndarray, sample_weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Position and weight of each encoding spike of a weighted fit.

    A spike at fraction ``f`` between samples ``a`` and ``b`` has weight
    ``(1 - f) w_a + f w_b`` (the weight interpolated to its time) and sits at
    the mean of ``x_a`` and ``x_b`` weighted by those two shares, which is its
    interpolated position when ``w_a == w_b``.

    Returns
    -------
    positions, weights : np.ndarray, each shape (n_spikes,)
    """
    right = np.searchsorted(POSITION_TIME, spike_times, side="right")
    left = right - 1
    fraction = (spike_times - POSITION_TIME[left]) / DT
    left_share = (1.0 - fraction) * sample_weights[left]
    right_share = fraction * sample_weights[right]
    total = left_share + right_share
    with np.errstate(invalid="ignore", divide="ignore"):
        position = (left_share * POSITION[left] + right_share * POSITION[right]) / total
    return position, total


def mean_rate(spike_weights: np.ndarray, sample_weights: np.ndarray) -> float:
    """Weighted spikes per second of weighted tracked time (each sample covers ``DT``)."""
    return float(spike_weights.sum() / (sample_weights.sum() * DT))


def spike_counts(spike_times: list[np.ndarray], time_edges: np.ndarray) -> np.ndarray:
    """Counts per decode bin, shape (n_time, n_cells).

    Bins are left-closed and right-open, the last one closed, as
    ``np.histogram`` counts them.
    """
    return np.stack(
        [np.histogram(times, bins=time_edges)[0] for times in spike_times], axis=1
    )


def sorted_kde_rates(
    points: np.ndarray,
    encoding_spikes: list[np.ndarray] = SORTED_ENCODING_SPIKES,
    sample_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Place-field rates in Hz, ``mean_rate * spike density / occupancy``.

    With ``sample_weights``, the occupancy and spike densities and the mean
    rate are weighted (see ``weighted_encoding_spikes``).

    Returns shape (n_points, n_cells).
    """
    weights = np.ones(POSITION.size) if sample_weights is None else sample_weights
    occupancy = gaussian_kde(points, POSITION, weights)
    rates = []
    for times in encoding_spikes:
        positions, spike_weights = weighted_encoding_spikes(times, weights)
        kept = spike_weights > 0
        rates.append(
            mean_rate(spike_weights, weights)
            * gaussian_kde(points, positions[kept], spike_weights[kept])
            / occupancy
        )
    return np.stack(rates, axis=1)


def pixellated_rates(encoding_spikes: list[np.ndarray]) -> np.ndarray:
    """Spikes per second of exposure in each bin: the unpenalized MRF fit.

    Each position sample adds ``DT`` of exposure to the bin of its position;
    each spike is split between its two bracketing samples by its
    interpolation fraction and added to their bins. With a full-rank basis
    and no penalty the MRF's maximum-likelihood rate of each bin is its spike
    count over its exposure.

    Returns
    -------
    rates : np.ndarray, shape (n_bins, n_cells)
    """
    sample_bin = np.digitize(POSITION, BIN_EDGES) - 1
    exposure = np.bincount(sample_bin, minlength=N_BINS) * DT
    rates = []
    for times in encoding_spikes:
        right = np.searchsorted(POSITION_TIME, times, side="right")
        left = right - 1
        fraction = (times - POSITION_TIME[left]) / DT
        counts = np.bincount(
            sample_bin[left], weights=1.0 - fraction, minlength=N_BINS
        ) + np.bincount(sample_bin[right], weights=fraction, minlength=N_BINS)
        rates.append(counts / exposure)
    return np.stack(rates, axis=1)


def poisson_log_likelihood(counts: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """``sum_cells count * log(rate * dt) - rate * dt`` (no ``log count!``).

    ``counts`` (n_time, n_cells) and ``rates`` (n_time, n_points, n_cells)
    give shape (n_time, n_points).
    """
    expected = rates * DT
    return np.sum(counts[:, None, :] * np.log(expected) - expected, axis=-1)


def sorted_kde_log_likelihoods(
    bin_centers: np.ndarray = BIN_CENTERS,
    decoding_spikes: list[np.ndarray] = SORTED_DECODING_SPIKES,
    time_edges: np.ndarray = TIME_EDGES,
    encoding_spikes: list[np.ndarray] = SORTED_ENCODING_SPIKES,
    sample_weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Per-state log likelihoods of the sorted-spikes KDE model.

    Returns
    -------
    dict
        ``non_local`` (n_time, n_bins) at the bin centres, ``local``
        (n_time, 1) at the animal's position at each bin centre, ``no_spike``
        (n_time, 1).
    """
    return sorted_log_likelihoods(
        sorted_kde_rates(bin_centers, encoding_spikes, sample_weights),
        sorted_kde_rates(
            interpolated_position(time_centers(time_edges)),
            encoding_spikes,
            sample_weights,
        ),
        decoding_spikes,
        time_edges,
    )


def sorted_log_likelihoods(
    bin_rates: np.ndarray,
    local_rates: np.ndarray,
    decoding_spikes: list[np.ndarray] = SORTED_DECODING_SPIKES,
    time_edges: np.ndarray = TIME_EDGES,
) -> dict[str, np.ndarray]:
    """Per-state Poisson log likelihoods of sorted spikes from given rates.

    Parameters
    ----------
    bin_rates : np.ndarray, shape (n_bins, n_cells)
        Rates in Hz at the bin centres.
    local_rates : np.ndarray, shape (n_time, n_cells)
        Rates in Hz at the animal's position in each decode bin.
    decoding_spikes : list of np.ndarray
    time_edges : np.ndarray, shape (n_time + 1,)

    Returns
    -------
    dict
        ``non_local`` (n_time, n_bins), ``local`` (n_time, 1) and ``no_spike``
        (n_time, 1).
    """
    counts = spike_counts(decoding_spikes, time_edges)
    n_time, n_cells = counts.shape
    non_local = poisson_log_likelihood(
        counts, np.broadcast_to(bin_rates, (n_time, *bin_rates.shape))
    )
    local = poisson_log_likelihood(counts, local_rates[:, None, :])
    no_spike = poisson_log_likelihood(
        counts, np.full((n_time, 1, n_cells), NO_SPIKE_RATE)
    )
    return {"non_local": non_local, "local": local, "no_spike": no_spike}


def mark_reference_log_density(electrode: int, marks: np.ndarray) -> np.ndarray:
    """Log ``q(m)``: per-feature Student-t, 3 degrees of freedom.

    Centred on the training marks' mean, with scale ``sqrt(training variance
    + waveform_std**2)``.
    """
    training = CLUSTERLESS_ENCODING_MARKS[electrode]
    scale = np.sqrt(training.var(axis=0) + WAVEFORM_STD**2)
    return student_t.logpdf(marks, df=3.0, loc=training.mean(axis=0), scale=scale).sum(
        axis=1
    )


def clusterless_encoding(
    electrode: int, sample_weights: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """An electrode's encoding spikes as a weighted fit places them.

    Each spike's position and weight follow ``weighted_encoding_spikes``;
    spikes of zero weight are left out.

    Returns
    -------
    positions : np.ndarray, shape (n_kept,)
    marks : np.ndarray, shape (n_kept, 2)
    weights : np.ndarray, shape (n_kept,)
    mean_rate : float
        Weighted spikes per second of weighted tracked time.
    """
    weights = np.ones(POSITION.size) if sample_weights is None else sample_weights
    positions, spike_weights = weighted_encoding_spikes(
        CLUSTERLESS_ENCODING_TIMES[electrode], weights
    )
    kept = spike_weights > 0
    return (
        positions[kept],
        CLUSTERLESS_ENCODING_MARKS[electrode][kept],
        spike_weights[kept],
        mean_rate(spike_weights, weights),
    )


def _log_marked_intensity(
    electrode: int,
    marks: np.ndarray,
    points: np.ndarray,
    sample_weights: np.ndarray | None = None,
) -> np.ndarray:
    """``log(lambda(x, m) + RATE_EPS_HZ * q(m))`` in Hz.

    ``lambda(x, m) = mean_rate * joint KDE(x, m) / occupancy(x)``, from
    ``_kde_reference``, each part weighted by ``sample_weights`` (see
    ``clusterless_encoding``). ``marks`` (n_spikes, 2) and ``points``
    (n_points,) give shape (n_spikes, n_points).
    """
    weights = np.ones(POSITION.size) if sample_weights is None else sample_weights
    positions, encoding_marks, spike_weights, rate = clusterless_encoding(
        electrode, sample_weights
    )
    return reference_log_joint_mark_intensity(
        marks,
        encoding_marks,
        np.full(2, WAVEFORM_STD),
        gaussian_kde(points, POSITION, weights),
        rate,
        reference_log_position_kernel(
            points[:, None], positions[:, None], [POSITION_STD]
        ),
        encoding_weights=spike_weights,
        log_background=np.log(RATE_EPS_HZ)
        + mark_reference_log_density(electrode, marks),
    )


def _ground_intensity(
    electrode: int, points: np.ndarray, sample_weights: np.ndarray | None = None
) -> np.ndarray:
    """``mean_rate * gpi(x) / occupancy(x) + RATE_EPS_HZ`` in Hz, shape (n_points,).

    Each part is weighted by ``sample_weights`` (see ``clusterless_encoding``).
    """
    weights = np.ones(POSITION.size) if sample_weights is None else sample_weights
    positions, _, spike_weights, rate = clusterless_encoding(electrode, sample_weights)
    return (
        rate
        * gaussian_kde(points, positions, spike_weights)
        / gaussian_kde(points, POSITION, weights)
        + RATE_EPS_HZ
    )


def clusterless_kde_log_likelihoods(
    bin_centers: np.ndarray = BIN_CENTERS,
    decoding_times: list[np.ndarray] = CLUSTERLESS_DECODING_TIMES,
    decoding_marks: list[np.ndarray] = CLUSTERLESS_DECODING_MARKS,
    time_edges: np.ndarray = TIME_EDGES,
    sample_weights: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Per-state log likelihoods of the clusterless KDE model.

    Each spike scores ``log(dt * (lambda(x, m) + RATE_EPS_HZ * q(m)))`` and
    each bin subtracts ``dt * sum_electrodes (mean_rate * gpi(x) /
    occupancy(x) + RATE_EPS_HZ)``. The Local state scores each spike at the
    animal's position at the spike's time and its expected count at the
    position at the bin centre. No-Spike scores ``count * log(rate * dt) -
    rate * dt`` per electrode plus ``log q(m)`` per spike. With
    ``sample_weights`` the encoding model is the weighted fit (see
    ``clusterless_encoding``); the mark reference ``q`` is not weighted.

    Returns
    -------
    dict
        ``non_local`` (n_time, n_bins) at ``bin_centers``, ``local``
        (n_time, 1), ``no_spike`` (n_time, 1).
    """
    n_time = time_edges.size - 1
    animal = interpolated_position(time_centers(time_edges))
    non_local = np.zeros((n_time, bin_centers.size))
    local = np.zeros(n_time)
    no_spike = np.zeros(n_time)
    for electrode, (times, marks) in enumerate(
        zip(decoding_times, decoding_marks, strict=True)
    ):
        counts = np.histogram(times, bins=time_edges)[0]
        row = np.repeat(np.arange(n_time), counts)
        non_local -= DT * _ground_intensity(electrode, bin_centers, sample_weights)
        np.add.at(
            non_local,
            row,
            _log_marked_intensity(electrode, marks, bin_centers, sample_weights)
            + np.log(DT),
        )
        local -= DT * _ground_intensity(electrode, animal, sample_weights)
        at_spikes = interpolated_position(times)
        np.add.at(
            local,
            row,
            np.diag(_log_marked_intensity(electrode, marks, at_spikes, sample_weights))
            + np.log(DT),
        )
        no_spike += counts * np.log(NO_SPIKE_RATE * DT) - NO_SPIKE_RATE * DT
        np.add.at(no_spike, row, mark_reference_log_density(electrode, marks))
    return {
        "non_local": non_local,
        "local": local[:, None],
        "no_spike": no_spike[:, None],
    }


def local_position_log_kernel(time_edges: np.ndarray = TIME_EDGES) -> np.ndarray:
    """Log Local position kernel plus ``log(n_bins)``, shape (n_time, n_bins).

    A Gaussian of ``LOCAL_POSITION_STD`` in the distance from the centre of
    the bin holding the animal to each bin centre, normalized over the bins
    to sum to ``n_bins``.
    """
    animal = interpolated_position(time_centers(time_edges))
    animal_bin = np.digitize(animal, BIN_EDGES) - 1
    distance = BIN_CENTERS[None, :] - BIN_CENTERS[animal_bin][:, None]
    log_kernel = -0.5 * (distance / LOCAL_POSITION_STD) ** 2
    return log_kernel - logsumexp(log_kernel, axis=1, keepdims=True) + np.log(N_BINS)


# ---------------------------------------------------------------------------
# Reference transitions
# ---------------------------------------------------------------------------


def gaussian_step_kernel(
    bin_centers: np.ndarray, mean: float, variance: float | np.ndarray
) -> np.ndarray:
    """``K[i, j]``: density of the step from bin centre i to bin centre j.

    Parameters
    ----------
    bin_centers : np.ndarray, shape (n_bins,) or (n_bins, n_dims)
    mean : float
        Mean step along every axis.
    variance : float or np.ndarray, shape (n_dims,)
        Step variance of each axis (a diagonal covariance).

    Returns
    -------
    kernel : np.ndarray, shape (n_bins, n_bins)
        The product over axes of the Gaussian density of each axis's step.
    """
    centers = bin_centers.reshape(len(bin_centers), -1)
    step = centers[None, :, :] - centers[:, None, :]
    return np.prod(norm.pdf(step, loc=mean, scale=np.sqrt(variance)), axis=-1)


def balanced_kernel(kernel: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    """``T = diag(1 / w) A`` with ``A = D K D'`` symmetric and ``A 1 = w``.

    The walk that keeps a uniform density: ``w_i T_ij`` is symmetric and every
    row of ``T`` sums to one. For a positive symmetric kernel the scaling of
    ``K`` to row and column sums ``w`` is unique (Sinkhorn's theorem), so
    alternating row and column normalization finds it.

    Parameters
    ----------
    kernel : np.ndarray, shape (n_bins, n_bins)
        Positive symmetric kernel over the bins on the track.
    volumes : np.ndarray, shape (n_bins,)
        Positive bin volumes.

    Returns
    -------
    transition : np.ndarray, shape (n_bins, n_bins)
    """
    row_scale = np.ones(len(volumes))
    column_scale = np.ones(len(volumes))
    for _ in range(100_000):
        row_scale = volumes / (kernel @ column_scale)
        column_scale = volumes / (kernel.T @ row_scale)
        # Columns now sum to ``volumes`` exactly; stop when the rows do too.
        row_sums = row_scale * (kernel @ column_scale)
        if np.allclose(row_sums, volumes, **BALANCED_ROW_SUM_STOP):
            break
    balanced = row_scale[:, None] * kernel * column_scale[None, :]
    return balanced / volumes[:, None]


def uniform_density_random_walk(
    variance: float | np.ndarray = DEFAULT_MOVEMENT_VAR,
    bin_centers: np.ndarray = BIN_CENTERS,
) -> np.ndarray:
    """A zero-mean random walk on an equal-bin grid: ``balanced_kernel`` with unit volumes."""
    return balanced_kernel(
        gaussian_step_kernel(bin_centers, 0.0, variance), np.ones(len(bin_centers))
    )


def row_normalized_random_walk(
    mean: float,
    variance: float | np.ndarray = DEFAULT_MOVEMENT_VAR,
    bin_centers: np.ndarray = BIN_CENTERS,
) -> np.ndarray:
    """A random walk with a mean step: the Gaussian kernel over row sums."""
    kernel = gaussian_step_kernel(bin_centers, mean, variance)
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


def non_local_reference(
    log_likelihoods: dict[str, np.ndarray],
    local_position_std: float | None,
    discrete_transitions: np.ndarray = NON_LOCAL_TRANSITIONS,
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
    discrete_transitions : np.ndarray, shape (4, 4), optional
        Transitions between the states, by default ``NON_LOCAL_TRANSITIONS``.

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
        joint_transition(discrete_transitions, blocks),
        log_likelihood,
        sizes,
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
    transition : np.ndarray, shape (n_states, n_states) or (n_time - 1, n_states, n_states)
        One matrix for every step, or one per step: ``transition[t]`` takes
        bin ``t`` to bin ``t + 1``.
    log_likelihood : np.ndarray, shape (n_time, n_states)

    Returns
    -------
    dict with keys ``filtered``, ``predicted``, ``smoothed`` (each
    ``(n_time, n_states)``) and ``log_evidence`` (float), as
    ``enumerate_reference`` returns them, and ``log_backward`` (the
    normalized backward messages, ``(n_time, n_states)``).
    """
    n_time = log_likelihood.shape[0]
    with np.errstate(divide="ignore"):
        log_transition = np.log(
            np.broadcast_to(transition, (n_time - 1, *transition.shape[-2:]))
        )
        log_initial = np.log(initial)
    log_predicted = np.empty_like(log_likelihood)
    log_filtered = np.empty_like(log_likelihood)
    log_evidence = 0.0
    for t in range(n_time):
        log_predicted[t] = (
            log_initial
            if t == 0
            else logsumexp(log_filtered[t - 1][:, None] + log_transition[t - 1], axis=0)
        )
        log_joint = log_predicted[t] + log_likelihood[t]
        # log p(y_t | y_1..t-1): the filter's normalizer.
        log_normalizer = logsumexp(log_joint)
        log_evidence += float(log_normalizer)
        log_filtered[t] = log_joint - log_normalizer
    log_backward = np.zeros_like(log_likelihood)
    for t in range(n_time - 2, -1, -1):
        log_backward[t] = logsumexp(
            log_transition[t] + (log_likelihood[t + 1] + log_backward[t + 1])[None, :],
            axis=1,
        )
        log_backward[t] -= logsumexp(log_backward[t])
    log_smoothed = log_filtered + log_backward
    log_smoothed -= logsumexp(log_smoothed, axis=1, keepdims=True)
    return {
        "filtered": np.exp(log_filtered),
        "predicted": np.exp(log_predicted),
        "smoothed": np.exp(log_smoothed),
        "log_evidence": log_evidence,
        "log_backward": log_backward,
    }


def expected_transitions(
    transition: np.ndarray,
    log_likelihood: np.ndarray,
    reference: dict,
    sizes: list[int],
) -> np.ndarray:
    """Expected discrete transitions between consecutive bins.

    ``xi_t(a, b) ∝ filtered_t(a) T(a, b) exp(ll_{t+1}(b)) backward_{t+1}(b)``,
    normalized over every pair and summed over the bins of each state.

    Returns
    -------
    responses : np.ndarray, shape (n_time - 1, n_states, n_states)
    """
    with np.errstate(divide="ignore"):
        log_transition = np.log(transition)
    log_filtered = np.log(reference["filtered"])
    aggregation = np.repeat(np.eye(len(sizes)), sizes, axis=0)
    responses = []
    for t in range(log_likelihood.shape[0] - 1):
        log_xi = (
            log_filtered[t][:, None]
            + log_transition
            + (log_likelihood[t + 1] + reference["log_backward"][t + 1])[None, :]
        )
        xi = np.exp(log_xi - logsumexp(log_xi))
        responses.append(aggregation.T @ xi @ aggregation)
    return np.stack(responses)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def state_sums(values: np.ndarray, sizes: list[int]) -> np.ndarray:
    """Sum (n_time, n_state_bins) values within each state's bins."""
    return np.add.reduceat(values, np.cumsum([0, *sizes[:-1]]), axis=1)


def assert_matches_reference(
    results: xr.Dataset,
    log_likelihood: np.ndarray,
    reference: dict,
    sizes: list[int],
    tolerance: Tolerance,
    label: str = "",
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
    label : str, optional
        Prefix of the failure messages.
    """
    np.testing.assert_allclose(
        np.asarray(results.log_likelihood),
        log_likelihood,
        **tolerance.log_likelihood,
        err_msg=f"{label} log_likelihood",
    )
    probability_outputs = {
        "acausal_posterior": reference["smoothed"],
        "causal_posterior": reference["filtered"],
        "predictive_posterior": reference["predicted"],
        "acausal_state_probabilities": state_sums(reference["smoothed"], sizes),
        "causal_state_probabilities": state_sums(reference["filtered"], sizes),
    }
    for name, expected in probability_outputs.items():
        # A one-state decoder returns its state probabilities without the
        # state dimension.
        np.testing.assert_allclose(
            np.asarray(results[name]).reshape(expected.shape),
            expected,
            **tolerance.probability,
            err_msg=f"{label} {name}",
        )
    np.testing.assert_allclose(
        results.attrs["marginal_log_likelihoods"][-1],
        reference["log_evidence"],
        **tolerance.evidence,
        err_msg=f"{label} marginal_log_likelihoods",
    )
