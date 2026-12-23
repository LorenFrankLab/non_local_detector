"""Density-correctness, weighted-EM, and degeneracy contracts for clusterless_diffusion.

These are the executable numerical contracts for the ``clusterless_diffusion``
likelihood (fit + non-local predict). The diffusion likelihood estimates the same
marked-point-process intensity as ``clusterless_kde`` but replaces the Gaussian
*position* kernel with the environment's graph heat kernel ``exp(-t L)``
(``t = position_std**2 / 2``); the *mark* kernel stays a Gaussian over waveform
features (``compute_log_mark_kernel_gemm``).

The joint mark density is

    p_e(x, m_j) = (H_t D_e)[x, j] / ( (sum_i w_i) * dV(x) )
    D_e[:, j]   = sum_i w_i * K_mark(m_j, m_i) * onehot(bin(x_i))

where ``H_t`` is the mass-conserving heat kernel, ``sum_i w_i`` is the weighted
encoding count, and ``dV(x) = bin_sizes`` the per-bin measure. There is NO
per-column normalization to unit integral, and the mark Gaussian normalizer lives
only in the mark kernel. Getting any of those constants wrong yields a
spatially-constant likelihood error that rank/argmax posterior tests cannot catch;
the absolute-value tests below (uniform and non-uniform ``dV``) pin them.
"""

import warnings
from functools import cache, partial

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import pytest
import scipy.linalg
from scipy import stats
from scipy.integrate import trapezoid
from scipy.spatial import cKDTree
from scipy.special import logsumexp

from non_local_detector import time_edges_from_centers
from non_local_detector.environment import Environment
from non_local_detector.exceptions import DataError, ValidationError
from non_local_detector.likelihoods import clusterless_kde
from non_local_detector.likelihoods.clusterless_diffusion import (
    _add_electrode_diffusion_terms,
    _dense_kernel_fits,
    _electrode_layout,
    _kernel_bounds,
    _log_marked_field,
    _log_source_marks,
    _source_tile_size,
    _tile_columns,
    fit_clusterless_diffusion_encoding_model,
    predict_clusterless_diffusion_log_likelihood,
    spatial_kernel_columns,
)
from non_local_detector.likelihoods.clusterless_kde import log_kde_distance
from non_local_detector.likelihoods.common import (
    EPS,
    LOG_RATE_EPS_HZ,
    RATE_EPS_HZ,
    full_to_local_index,
    get_position_at_time,
    interior_bin_indices,
    interpolate_weights_at_spike_times,
)
from non_local_detector.likelihoods.diffusion import (
    DIFFUSION_OPERATOR,
    FIELD_RESOLUTION,
    cached_eigenbasis,
    connected_component_labels,
    environment_graph,
    get_device_point_source_basis,
    heat_kernel_apply,
    n_connected_components,
    resolved_occupancy,
)
from tests.conftest import FLOAT32_ROUNDING, FLOAT64_ROUNDING
from tests.likelihoods._sorted_spikes_helpers import (
    make_two_room_env,
    make_two_width_env,
    make_w_track_env,
    simulate_sparse_uniform_tracking,
)
from tests.likelihoods.conftest import training_mark_references
from tests.models._helpers import make_two_arm_track

# Split spike weights sum back to the spike count: identical on CPU (JAX 0.9.0
# and 0.12.1) and the A100 here, but a float64 sum of fractions need not be
# exact.
SPLIT_WEIGHT_RTOL = 1e-7

WAVEFORM_STD = 6.0
POSITION_STD = 1.5

# The ground intensity is a ratio of two heat-kernel fields that the two unit
# systems round differently (~2e-7 of the peak), so bins at 1e-4 of the peak
# occupancy differ by far more than float32 rounding of the intensity itself.
UNIT_SYSTEM_INTENSITY_RTOL = 1e-4
# Entries near the float32 underflow boundary may be finite in one unit
# system and not the other.
UNDERFLOW_AGREEMENT_FRACTION = 0.999
# Trapezoid quadrature over a finite mark grid approximates the mark integral.
MARK_QUADRATURE_RTOL = 1e-4
# Documented floor of the median per-time-bin Spearman correlation between
# the diffusion and KDE posteriors on barrier-free geometry.
DIFFUSION_KDE_SPEARMAN_MIN = 0.6
# Posterior mass diffusion may leak across a barrier, and the least KDE must
# leak for the fixture to discriminate the two.
DIFFUSION_BARRIER_LEAK_MAX = 0.01
KDE_BARRIER_LEAK_MIN = 0.05
# Grid stability: expected-position drift between a coarse (4.0 bin) and a
# fine grid, median and worst case, in position units, and the median
# per-time-bin Spearman correlation of the posteriors.
GRID_DRIFT_MEDIAN_MAX = 1.0
GRID_DRIFT_MAX = 2.0
GRID_SPEARMAN_MIN = 0.85
# Statistical recovery of a simulated 40 Hz uniform rate under sparse tracking.
RATE_RECOVERY_RTOL = 0.1
# A wide bandwidth spreads occupancy only approximately uniformly over a
# finite track: narrow- to wide-bin density ratio near 1.
OCCUPANCY_DENSITY_RATIO_ATOL = 0.01


def _decode_bin(spike_times, time_edges):
    """Decode bin owning each spike: bin i is [edges[i], edges[i + 1]) and the
    final bin also owns edges[-1]. Every spike must lie within the edges."""
    spike_times = np.asarray(spike_times)
    time_edges = np.asarray(time_edges)
    assert np.all((spike_times >= time_edges[0]) & (spike_times <= time_edges[-1]))
    bins = np.searchsorted(time_edges, spike_times, side="right") - 1
    return np.minimum(bins, time_edges.shape[0] - 2)


def _make_1d_env(bin_size=1.0, lo=0.0, hi=8.0):
    """1D linear environment with every bin interior (connected graph)."""
    env = Environment(
        environment_name="line", place_bin_size=bin_size, position_range=((lo, hi),)
    )
    dummy = np.linspace(lo, hi, 41)[:, None]
    return env.fit_place_grid(position=dummy, infer_track_interior=False)


def _sim(seed=0, hi=8.0, n_pos=200, n_elec=2, n_features=2, weights=None):
    """Simulated 1D clusterless data: wandering position + random marks/spikes."""
    rng = np.random.default_rng(seed)
    dt = 0.02
    n_time = 40
    time = np.arange(n_time) * dt
    t_end = float(time[-1])
    position_time = np.linspace(0.0, t_end, n_pos)
    position = (np.sin(np.linspace(0.0, 3.0 * np.pi, n_pos)) * 0.5 + 0.5) * hi
    position = np.clip(position, 0.01, hi - 0.01)[:, None]
    enc_t = [np.sort(rng.uniform(0.0, t_end, 30)) for _ in range(n_elec)]
    enc_f = [
        rng.standard_normal((t.size, n_features)).astype(np.float32) for t in enc_t
    ]
    dec_t = [np.sort(rng.uniform(0.0, t_end, 12)) for _ in range(n_elec)]
    dec_f = [
        rng.standard_normal((t.size, n_features)).astype(np.float32) for t in dec_t
    ]
    env = _make_1d_env(1.0, 0.0, hi)
    return {
        "time_edges": time_edges_from_centers(time),
        "position_time": position_time,
        "position": position,
        "enc_t": enc_t,
        "enc_f": enc_f,
        "dec_t": dec_t,
        "dec_f": dec_f,
        "env": env,
        "weights": weights,
    }


def _fit(s, **overrides):
    kwargs = {
        "position_std": POSITION_STD,
        "waveform_std": WAVEFORM_STD,
        "weights": s["weights"],
        "disable_progress_bar": True,
    }
    kwargs.update(overrides)
    return fit_clusterless_diffusion_encoding_model(
        s["position_time"],
        s["position"],
        [jnp.asarray(t) for t in s["enc_t"]],
        [jnp.asarray(f) for f in s["enc_f"]],
        s["env"],
        **kwargs,
    )


def _predict(s, enc, is_local=False, mark_reference=None, **overrides):
    encoding = dict(enc)
    encoding.update(overrides)
    if mark_reference is None:
        mark_reference = training_mark_references(
            s["position_time"],
            s["enc_t"],
            s["enc_f"],
            encoding["waveform_std"],
            s["weights"],
        )
    return predict_clusterless_diffusion_log_likelihood(
        s["position_time"],
        s["position"],
        [jnp.asarray(t) for t in s["dec_t"]],
        [jnp.asarray(f) for f in s["dec_f"]],
        time_edges=jnp.asarray(s["time_edges"]),
        is_local=is_local,
        mark_reference=mark_reference,
        **encoding,
    )


# ----------------------------------------------------------------------------
# fit encoding model
# ----------------------------------------------------------------------------


def test_fit_densities_are_finite_and_nonnegative():
    enc = _fit(_sim(seed=0))
    for key in ("occupancy", "summed_ground_process_intensity"):
        density = np.asarray(enc[key])
        assert np.all(np.isfinite(density)), key
        assert np.all(density >= 0.0), key


def test_fit_does_not_depend_on_the_position_units():
    """Rescaling positions, bins and ``position_std`` together leaves the fit.

    Occupancy is a density in 1 / length**d, so its values scale with the
    units. Flooring it at the absolute ``EPS`` (1e-15) gave unvisited bins of a
    1.2 m arena in micrometres (peak density ~4e-12 per um**2) an occupancy
    above ``FIELD_RESOLUTION`` (1e-6) of the peak, so they passed as resolved and got
    intensities; in metres they were unresolved.
    """
    rng = np.random.default_rng(0)
    n_pos = 2000
    position_time = np.linspace(0.0, 20.0, n_pos)
    # A walk confined to the lower-left quarter of a 1.2 m x 1.2 m arena.
    position = 0.3 + 0.2 * np.sin(
        np.outer(position_time, [0.7, 1.1]) + np.array([0.0, 1.0])
    )
    spike_times = [np.sort(rng.uniform(0.0, 20.0, 150)) for _ in range(2)]
    marks = [rng.standard_normal((t.size, 2)).astype(np.float32) for t in spike_times]

    def fit(scale):
        env = Environment(
            environment_name="arena",
            place_bin_size=0.1 * scale,
            position_range=((0.0, 1.2 * scale), (0.0, 1.2 * scale)),
        ).fit_place_grid(position=position * scale, infer_track_interior=False)
        return fit_clusterless_diffusion_encoding_model(
            position_time,
            position * scale,
            [jnp.asarray(t) for t in spike_times],
            [jnp.asarray(m) for m in marks],
            env,
            position_std=0.15 * scale,
            waveform_std=WAVEFORM_STD,
            disable_progress_bar=True,
        )

    metres, micrometres = fit(1.0), fit(1e6)
    occupancy = np.asarray(metres["occupancy"])
    relative = occupancy / occupancy.max()
    # The two unit systems round the heat kernel differently (~2e-7 of the peak),
    # so a bin within a factor 2 of the resolution threshold may fall either
    # side of it; every other bin must be resolved alike.
    clear = (relative > 2 * FIELD_RESOLUTION) | (relative < FIELD_RESOLUTION / 2)
    resolved = np.asarray(resolved_occupancy(occupancy))
    assert 0 < resolved[clear].sum() < clear.sum()  # the walk leaves bins unvisited
    np.testing.assert_array_equal(
        np.asarray(resolved_occupancy(np.asarray(micrometres["occupancy"])))[clear],
        resolved[clear],
    )
    # Near the resolution floor the intensity is a ratio of two fields at the
    # heat kernel's noise level, whose rounding differs between unit systems
    # (5e-4 relative at 5e-6 of the peak occupancy); compare it where resolved
    # well, and check the unresolved bins have none in either unit system.
    well_resolved = relative > 1e-4
    np.testing.assert_allclose(
        np.asarray(micrometres["summed_ground_process_intensity"])[well_resolved],
        np.asarray(metres["summed_ground_process_intensity"])[well_resolved],
        rtol=UNIT_SYSTEM_INTENSITY_RTOL,
    )
    unresolved = clear & ~resolved
    np.testing.assert_array_equal(
        np.asarray(micrometres["summed_ground_process_intensity"])[unresolved], 0.0
    )


# ----------------------------------------------------------------------------
# density correctness
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(("n_features", "offset"), [(4, 7.2), (16, 3.0)])
def test_diffused_field_keeps_each_spike_scale_in_any_units(n_features, offset):
    """Microvolts against millivolts, several bandwidths from every training mark.

    There a mark kernel exponentiated with its normalizer underflows float32 in
    one unit system and not the other (the normalizer alone differs by
    ``n_features * log(1e3)`` nats). Scaling each spike's kernels by their own
    largest value keeps every spike's field, and the fields differ by exactly
    the log Jacobian.
    """
    s = _sim(seed=4, n_features=n_features)
    far = s["dec_f"][0] + offset * WAVEFORM_STD
    fields = []
    for factor in (1.0, 1e-3):
        enc = _fit(
            {**s, "enc_f": [f * factor for f in s["enc_f"]]},
            waveform_std=WAVEFORM_STD * factor,
        )
        n_bins = len(enc["bin_sizes"])
        marks, weights, sources, source_index, tile = _electrode_layout(
            enc["encoding_bin_indices"][0],
            enc["encoding_marks"][0],
            enc["encoding_weights"][0],
            n_bins,
            8,
        )
        eigvals, eigvecs, labels, n_components = get_device_point_source_basis(
            s["env"], enc["resolved_rank"]
        )
        log_source = _log_source_marks(
            jnp.asarray(far * factor),
            marks,
            weights,
            source_index,
            jnp.full(n_features, WAVEFORM_STD * factor),
            sources.shape[0],
        )
        fields.append(
            np.asarray(
                _log_marked_field(
                    log_source,
                    None,
                    partial(
                        _tile_columns,
                        (eigvals, eigvecs, labels),
                        sources,
                        None,
                        position_std=enc["position_std"],
                        n_components=n_components,
                        tile=tile,
                    ),
                    sources.shape[0] // tile,
                    tile,
                    (jnp.zeros(sources.shape[0]), jnp.zeros(sources.shape[0])),
                    jnp.full(far.shape[0], -jnp.inf),
                )
            )
        )
    original, millivolts = fields
    assert np.all(np.isfinite(original.max(axis=0)))  # no spike underflows
    finite = np.isfinite(original)
    assert np.mean(finite == np.isfinite(millivolts)) > UNDERFLOW_AGREEMENT_FRACTION
    both = finite & np.isfinite(millivolts)
    np.testing.assert_allclose(
        millivolts[both] + n_features * np.log(1e-3),
        original[both],
        **FLOAT32_ROUNDING,
    )


def test_predicted_intensity_integrates_over_marks_to_the_expected_count():
    """The spike term and the compensator describe one marked process.

    One electrode with one waveform feature: decoding one spike per bin on a
    fine mark grid gives each bin's marked intensity ``lambda(x, m) + beta q``.
    Integrated over the marks it must equal the fitted expected count
    ``Lambda(x) + beta`` at every position. (The local path reads the same
    intensity at the animal's bin; see test_local_equals_nonlocal_per_spike.)
    """
    s = _sim(seed=3, n_elec=1, n_features=1)
    enc = _fit(s)
    reference = training_mark_references(
        s["position_time"], s["enc_t"], s["enc_f"], WAVEFORM_STD
    )
    marks = np.arange(-12 * WAVEFORM_STD, 12 * WAVEFORM_STD, WAVEFORM_STD / 40)
    dt = 0.002
    edges = np.arange(marks.size + 1) * dt + s["position_time"][0]
    centers = 0.5 * (edges[:-1] + edges[1:])

    def predict(spike_times, spike_marks):
        return np.asarray(
            predict_clusterless_diffusion_log_likelihood(
                s["position_time"],
                s["position"],
                spike_times,
                spike_marks,
                time_edges=edges,
                **enc,
                mark_reference=reference,
                is_local=False,
            ),
            dtype=float,
        )

    with_spike = predict([centers], [marks[:, None].astype(np.float32)])
    silent = predict([np.array([])], [np.zeros((0, 1), np.float32)])
    intensity = np.exp(with_spike - silent - np.log(dt))  # (n_marks, n_bins)
    np.testing.assert_allclose(
        trapezoid(intensity, marks, axis=0),
        np.asarray(enc["summed_ground_process_intensity"]),
        rtol=MARK_QUADRATURE_RTOL,
    )


def _finite_volume_heat_kernel(
    env: Environment, position_std: float
) -> tuple[np.ndarray, np.ndarray]:
    """Independent float64 mass kernel of a 1-D environment, from its definition.

    Bin ``i`` has the volume ``m_i`` of its width, from the environment's bin
    edges. Consecutive bins on the track exchange mass through the
    conductance ``1 / h``, ``h`` the distance between their centres: the face
    conductance ``A / h`` of a grid (``A = 1`` in 1-D), and also the series
    conductance through a vertex joining two arms of a linear track, where
    ``h`` is the sum of each end bin's distance to the vertex. Bins separated
    by bins off the track are not joined. The masses evolve as
    ``dp/dt = -(D - C) M^-1 p``, so the kernel is
    ``scipy.linalg.expm(-t (D - C) M^-1)`` with ``t = position_std**2 / 2``.

    Returns
    -------
    kernel : np.ndarray, shape (n_interior_bins, n_interior_bins)
        Diffused masses of each source bin's unit mass, by column.
    volumes : np.ndarray, shape (n_interior_bins,)
        Width of each bin on the track, in flat order.
    """
    edges = np.asarray(env.place_bin_edges_, dtype=float).ravel()
    centers = 0.5 * (edges[:-1] + edges[1:])
    on_track = np.flatnonzero(env.is_track_interior_.ravel())
    volumes = np.diff(edges)[on_track]
    joined = np.flatnonzero(np.diff(on_track) == 1)
    conductance = np.zeros((on_track.size, on_track.size))
    conductance[joined, joined + 1] = conductance[joined + 1, joined] = 1.0 / (
        centers[on_track[joined + 1]] - centers[on_track[joined]]
    )
    generator = (np.diag(conductance.sum(axis=1)) - conductance) / volumes[None, :]
    return scipy.linalg.expm(-(position_std**2) / 2.0 * generator), volumes


def _hand_log_likelihood(
    env,
    position_time,
    position,
    weights,
    enc_times,
    enc_marks,
    dec_times,
    dec_marks,
    time_edges,
    position_std,
    waveform_std,
    mark_reference,
):
    """Independent numpy non-local log-likelihood of one electrode.

    Implements the hand derivation in
    :func:`test_absolute_log_likelihood_small_fixture` with the exact heat
    kernel (``_finite_volume_heat_kernel``), so the fit it is compared with must
    use the full basis, ``heat_kernel_rank == n_interior_bins``. Interior bins
    are taken in flat order. Position samples must be uniformly
    spaced (each sample's exposure is ``weight * dt``), and encoding spikes should
    fall on position samples: each is binned at its interpolated position, while
    the fit splits a spike between two bracketing samples in different bins.

    Returns
    -------
    expected : np.ndarray, shape (n_time_bins, n_interior_bins)
    enc_bins : np.ndarray, shape (n_enc,)
        Interior-bin index of each encoding spike.
    """
    heat_kernel, dV = _finite_volume_heat_kernel(env, position_std)
    n_bins = dV.size
    exposure = weights * (position_time[1] - position_time[0])
    sum_w_pos = float(exposure.sum())

    # bins of encoding spikes via interpolation (independent of production internals)
    is_interior = env.is_track_interior_.ravel()
    f2l = np.where(is_interior, np.cumsum(is_interior) - 1, -1)
    enc_pos = get_position_at_time(position_time, position, enc_times, env)
    enc_bins = interior_bin_indices(env, enc_pos, f2l)
    w_enc = interpolate_weights_at_spike_times(enc_times, position_time, weights)
    w_total = float(w_enc.sum())
    mean_rate = w_total / sum_w_pos

    # explicit single-normalizer Gaussian mark kernel, (n_enc, n_dec)
    z = (dec_marks[None, :, :] - enc_marks[:, None, :]) / waveform_std
    K = (
        np.exp(-0.5 * (z**2).sum(axis=-1))
        / (waveform_std * np.sqrt(2.0 * np.pi)) ** (enc_marks.shape[1])
    )

    D = np.zeros((n_bins, dec_marks.shape[0]))
    S = np.zeros((n_bins, 1))
    for i, b in enumerate(enc_bins):
        D[b] += w_enc[i] * K[i]
        S[b, 0] += w_enc[i]

    occ_pos = get_position_at_time(position_time, position, position_time, env)
    occ_bins = interior_bin_indices(env, occ_pos, f2l)
    occ_field = np.bincount(occ_bins, weights=exposure, minlength=n_bins)[:, None]

    P = heat_kernel @ D
    Shat = heat_kernel @ S
    Ohat = heat_kernel @ occ_field

    pi = np.clip(Ohat[:, 0] / (sum_w_pos * dV), EPS, None)
    p_e = P / (w_total * dV[:, None])
    p_gpi = Shat[:, 0] / (w_total * dV)
    background = LOG_RATE_EPS_HZ + mark_reference.log_density(dec_marks)  # (n_dec,)
    lc = np.logaddexp(
        np.log(mean_rate * p_e / pi[:, None]), background[None, :]
    )  # (n_bins, n_dec)
    summed_gpi = mean_rate * p_gpi / pi + RATE_EPS_HZ

    dt = np.diff(time_edges)
    expected = -dt[:, None] * summed_gpi[None, :]
    for j, t_bin in enumerate(_decode_bin(dec_times, time_edges)):
        expected[t_bin] += lc[:, j] + np.log(dt[t_bin])
    return expected, enc_bins


def test_absolute_log_likelihood_small_fixture():
    """Absolute log-intensity on a hand-computable 3-bin / 2-encoding fixture.

    Hand derivation (interior bins x0=0.5, x1=1.5, x2=2.5; dV=[1,1,1]):

      mark kernel (2 features, std s = WAVEFORM_STD, single Gaussian normalizer):
        K[i, j] = prod_d N(dec_m[j, d]; enc_m[i, d], s)
      encoding histogram, weighted, scattered to bins b_i with weight w_i:
        D[:, j] = sum_i w_i K[i, j] onehot(b_i)
        S[b]    = sum_i w_i onehot(b_i)               (mark-marginalized)
      heat kernel H = expm(-t (D - C) M^-1), t = POSITION_STD**2 / 2 (mass
      kernel of the finite-volume operator; see _finite_volume_heat_kernel):
        P = H @ D ,  Shat = H @ S ,  Ohat = H @ O
      densities (divide by weighted count * dV, NOT unit-integral):
        pi          = clip(Ohat / (sum_w_pos * dV), EPS)
        p_e[:, j]   = P[:, j] / (w_total * dV)
        p_gpi       = Shat / (w_total * dV)
        mean_rate   = w_total / sum_w_pos
      intensity and ground process, with the background beta * q(m):
        lc[:, j]    = logaddexp(log(mean_rate * p_e[:, j] / pi), log(beta q(m_j)))
        summed_gpi  = mean_rate * p_gpi / pi + beta
        ll[t, x]    = -summed_gpi[x] + sum_{j in bin t} lc[x, j]

    This pins every constant Z: the single mark normalizer, /w_total (not /n_enc,
    since weights are non-uniform), /dV, /pi, and *mean_rate.
    """
    env = _make_1d_env(1.0, 0.0, 3.0)
    _, node_order, bin_sizes = environment_graph(env)
    n_bins = node_order.shape[0]
    assert n_bins == 3
    assert np.allclose(bin_sizes, 1.0, **FLOAT64_ROUNDING)

    # position: pos(t) = 0.5 + 2.0 t over t in [0, 1] -> t=0 -> bin0, t=1 -> bin2
    n_pos = 101
    position_time = np.linspace(0.0, 1.0, n_pos)
    position = (0.5 + 2.0 * position_time)[:, None]
    # Non-uniform ramp whose endpoints (the encoding-spike weights) sum to 3.0 != n_enc
    # (2), so this test also pins /sum_w_i rather than /n_enc.
    weights = np.linspace(0.5, 2.5, n_pos)

    enc_times = np.array([0.0, 1.0])  # -> positions 0.5, 2.5 -> bins 0, 2
    enc_marks = np.array([[0.3, -0.4], [1.1, 0.7]], dtype=np.float32)
    dec_times = np.array([0.2, 0.7])
    dec_marks = np.array([[0.0, 0.0], [0.9, 0.5]], dtype=np.float32)
    time_edges = np.array([0.0, 0.5, 1.0])  # 2 time bins: dec 0.2 -> 0, dec 0.7 -> 1

    enc = fit_clusterless_diffusion_encoding_model(
        position_time,
        position,
        [jnp.asarray(enc_times)],
        [jnp.asarray(enc_marks)],
        env,
        position_std=POSITION_STD,
        waveform_std=WAVEFORM_STD,
        weights=weights,
        heat_kernel_rank=n_bins,  # force full basis for exact hand math
        disable_progress_bar=True,
    )
    reference = training_mark_references(
        position_time, [enc_times], [enc_marks], WAVEFORM_STD, weights
    )
    ll = np.asarray(
        predict_clusterless_diffusion_log_likelihood(
            position_time,
            position,
            [jnp.asarray(dec_times)],
            [jnp.asarray(dec_marks)],
            time_edges=jnp.asarray(time_edges),
            is_local=False,
            mark_reference=reference,
            **enc,
        )
    )

    expected, enc_bins = _hand_log_likelihood(
        env,
        position_time,
        position,
        weights,
        enc_times,
        enc_marks,
        dec_times,
        dec_marks,
        time_edges,
        POSITION_STD,
        WAVEFORM_STD,
        reference[0],
    )
    assert list(enc_bins) == [0, 2]
    assert _decode_bin(dec_times, time_edges).tolist() == [0, 1]
    assert ll.shape == expected.shape == (len(time_edges) - 1, n_bins)
    # Measured max|diff| 3.5e-7 at |ll| ~ 6.5; a 2% dV mis-scale is ~2e-2 nats.
    assert np.allclose(ll, expected, **FLOAT32_ROUNDING), (
        f"absolute log-likelihood mismatch: max|diff|={np.abs(ll - expected).max():.3e}"
    )


def test_mass_invariance_across_ranks():
    """Integrated diffused mass sum_x (H D_e)[:, j] is rank-invariant (mass rescale).

    Not pointwise: the density legitimately changes with rank. Only the integrated
    mass must stay put -- the property that fails if heat_kernel_apply clips without
    the per-component mass-rescale.
    """
    s = _sim(seed=2, hi=12.0)
    env = s["env"]
    _graph, node_order, _bin_sizes = environment_graph(env)
    n_bins = node_order.shape[0]
    full_rank = n_bins
    half_rank = max(1, n_bins // 2)

    enc = _fit(s)
    e = 0
    enc_bins = jnp.asarray(enc["encoding_bin_indices"][e])
    enc_marks = jnp.asarray(enc["encoding_marks"][e])
    w = jnp.asarray(enc["encoding_weights"][e])

    rng = np.random.default_rng(9)
    dec_marks = jnp.asarray(
        rng.standard_normal((4, enc_marks.shape[1])).astype(np.float32)
    )
    K = jnp.exp(
        log_kde_distance(
            dec_marks, enc_marks, jnp.full(enc_marks.shape[1], WAVEFORM_STD)
        )
    )
    D = jnp.zeros((n_bins, dec_marks.shape[0])).at[enc_bins].add(w[:, None] * K)

    masses = {}
    labels = jnp.asarray(connected_component_labels(_graph))
    for rank in (full_rank, half_rank):
        Lam, Q = cached_eigenbasis(env, rank)
        P = heat_kernel_apply(
            jnp.asarray(Lam, jnp.float32),
            jnp.asarray(Q, jnp.float32),
            enc["position_std"],
            D,
            labels,
        )
        masses[rank] = np.asarray(P.sum(axis=0))

    assert np.allclose(masses[full_rank], masses[half_rank], **FLOAT32_ROUNDING), (
        f"integrated mass changed with rank: "
        f"max|diff|={np.abs(masses[full_rank] - masses[half_rank]).max():.3e}"
    )
    # sanity: the mass equals the input column mass (sum_i w_i K)
    input_mass = np.asarray(D.sum(axis=0))
    assert np.allclose(masses[full_rank], input_mass, **FLOAT32_ROUNDING)


# ----------------------------------------------------------------------------
# weighted EM + degeneracy
# ----------------------------------------------------------------------------


def test_binary_weights_match_hard_subset():
    """A binary-weight fit equals a fit on the hard subset (zero-weight spikes dropped).

    Mirrors test_clusterless_weights: weight 1.0 on the position block [3, 7];
    encoding spikes at 4/5/6 fall inside (weight 1), 1/9 outside (weight 0). The
    weighted fit and the subset fit must decode to the same log-likelihood.
    """
    env = _make_1d_env(1.0, 0.0, 10.0)
    position_time = np.linspace(0.0, 10.0, 101)
    position = np.linspace(0.0, 10.0, 101)[:, None]

    all_spike_times = np.array([1.0, 4.0, 5.0, 6.0, 9.0])
    all_feats = np.array(
        [[2.0, 2.0], [0.0, 0.0], [1.0, -1.0], [0.5, 0.5], [-2.0, -2.0]],
        dtype=np.float32,
    )
    in_block = np.array([False, True, True, True, False])

    t_np = position_time
    weights = np.where((t_np >= 3.0) & (t_np <= 7.0), 1.0, 0.0)
    block = (t_np >= 3.0) & (t_np <= 7.0)

    common = {
        "position_std": POSITION_STD,
        "waveform_std": WAVEFORM_STD,
        "disable_progress_bar": True,
    }
    weighted = fit_clusterless_diffusion_encoding_model(
        position_time,
        position,
        [jnp.asarray(all_spike_times)],
        [jnp.asarray(all_feats)],
        env,
        weights=weights,
        **common,
    )
    subset = fit_clusterless_diffusion_encoding_model(
        position_time[block],
        position[block],
        [jnp.asarray(all_spike_times[in_block])],
        [jnp.asarray(all_feats[in_block])],
        env,
        weights=None,
        **common,
    )

    time = np.linspace(0.0, 10.0, 6)
    dec_spike_times = [jnp.asarray(np.array([4.2, 5.6]))]
    dec_feats = [jnp.asarray(np.array([[0.1, 0.05], [0.9, -0.8]], dtype=np.float32))]

    def predict(enc, pt, pos, mark_reference):
        return np.asarray(
            predict_clusterless_diffusion_log_likelihood(
                pt,
                pos,
                dec_spike_times,
                dec_feats,
                time_edges=np.asarray(time),
                is_local=False,
                mark_reference=mark_reference,
                **enc,
            )
        )

    ll_weighted = predict(
        weighted,
        position_time,
        position,
        training_mark_references(
            position_time, [all_spike_times], [all_feats], WAVEFORM_STD, weights
        ),
    )
    ll_subset = predict(
        subset,
        position_time[block],
        position[block],
        training_mark_references(
            position_time[block],
            [all_spike_times[in_block]],
            [all_feats[in_block]],
            WAVEFORM_STD,
        ),
    )

    assert np.allclose(ll_weighted, ll_subset, **FLOAT32_ROUNDING), (
        f"binary-weighted fit != subset fit; max|diff|="
        f"{np.abs(ll_weighted - ll_subset).max():.3e}"
    )


def test_nonlocal_finite_and_zero_rate():
    """Non-local output is finite; a zero-weight electrode scores each decode
    spike at the rate floor, ``LOG_RATE_EPS_HZ + log(dt)``."""
    env = _make_1d_env(1.0, 0.0, 10.0)
    position_time = np.linspace(0.0, 10.0, 201)
    position = np.linspace(0.0, 10.0, 201)[:, None]
    # left electrode fires in the weighted half, right electrode in the zero half
    enc_times = [np.array([1.0, 2.0, 3.0, 4.0]), np.array([6.0, 7.0, 8.0, 9.0])]
    enc_feats = [
        np.array([[0.0, 0.0], [0.2, 0.1], [-0.1, 0.3], [0.4, -0.2]], dtype=np.float32),
        np.array(
            [[1.0, -1.0], [0.9, -0.8], [1.1, -1.2], [0.8, -0.9]], dtype=np.float32
        ),
    ]
    weights = np.where(position_time < 5.0, 1.0, 0.0)

    with pytest.warns(UserWarning, match="zero total encoding weight"):
        enc = fit_clusterless_diffusion_encoding_model(
            position_time,
            position,
            [jnp.asarray(t) for t in enc_times],
            [jnp.asarray(f) for f in enc_feats],
            env,
            weights=weights,
            position_std=POSITION_STD,
            waveform_std=WAVEFORM_STD,
            disable_progress_bar=True,
        )

    assert enc["weight_total"][1] == 0.0
    assert enc["mean_rates"][1] == 0.0

    # decode: only the zero-rate electrode has spikes, so its contribution is isolated
    time_edges = np.linspace(0.0, 10.0, 6)
    dec_times = [np.array([]), np.array([2.5, 7.5])]
    dec_feats = [
        np.zeros((0, 2), dtype=np.float32),
        np.array([[1.0, -1.0], [0.9, -0.9]], dtype=np.float32),
    ]
    ll = np.asarray(
        predict_clusterless_diffusion_log_likelihood(
            position_time,
            position,
            [jnp.asarray(t) for t in dec_times],
            [jnp.asarray(f) for f in dec_feats],
            time_edges=jnp.asarray(time_edges),
            is_local=False,
            mark_reference=training_mark_references(
                position_time, enc_times, enc_feats, WAVEFORM_STD, weights
            ),
            **enc,
        )
    )

    assert np.all(np.isfinite(ll))
    gpi = np.asarray(enc["summed_ground_process_intensity"])
    seg = _decode_bin(dec_times[1], time_edges)
    for t_bin in seg:
        # only the zero-rate electrode contributed at this bin -> exactly the
        # rate floor LOG_RATE_EPS_HZ + log(dt), minus dt * gpi
        assert np.allclose(
            ll[t_bin] + np.diff(time_edges)[t_bin] * gpi,
            LOG_RATE_EPS_HZ + np.log(np.diff(time_edges)[t_bin]),
            **FLOAT32_ROUNDING,
        ), f"zero-rate electrode did not floor to the rate floor at time bin {t_bin}"


def test_zero_rate_fit_and_predict_finite_and_warn():
    """All-zero weights: both the occupancy and per-electrode warnings fire; predict
    stays finite and scores every decode spike at the rate floor,
    ``LOG_RATE_EPS_HZ + log(dt)``."""
    env = _make_1d_env(1.0, 0.0, 6.0)
    position_time = np.linspace(0.0, 6.0, 101)
    position = np.linspace(0.0, 6.0, 101)[:, None]
    enc_times = [np.array([1.0, 2.5, 4.0])]
    enc_feats = [np.array([[0.0, 0.0], [1.0, -1.0], [0.5, 0.5]], dtype=np.float32)]
    weights = np.zeros(101)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        enc = fit_clusterless_diffusion_encoding_model(
            position_time,
            position,
            [jnp.asarray(t) for t in enc_times],
            [jnp.asarray(f) for f in enc_feats],
            env,
            weights=weights,
            position_std=POSITION_STD,
            waveform_std=WAVEFORM_STD,
            disable_progress_bar=True,
        )
    messages = [str(w.message) for w in record if issubclass(w.category, UserWarning)]
    assert any("zero training exposure" in m for m in messages), messages
    assert any("zero total encoding weight" in m for m in messages), messages

    assert np.all(np.isfinite(np.asarray(enc["occupancy"])))
    assert np.all(np.isfinite(np.asarray(enc["summed_ground_process_intensity"])))
    assert enc["weight_total"][0] == 0.0
    assert enc["mean_rates"][0] == 0.0

    time_edges = np.array([0.0, 2.0, 4.0, 6.0])  # 3 time bins
    dec_times = [np.array([1.0, 3.0])]  # -> time bins 0 and 1
    dec_feats = [np.array([[0.1, 0.1], [0.9, -0.8]], dtype=np.float32)]
    ll = np.asarray(
        predict_clusterless_diffusion_log_likelihood(
            position_time,
            position,
            [jnp.asarray(t) for t in dec_times],
            [jnp.asarray(f) for f in dec_feats],
            time_edges=jnp.asarray(time_edges),
            is_local=False,
            mark_reference=training_mark_references(
                position_time, enc_times, enc_feats, WAVEFORM_STD, weights
            ),
            **enc,
        )
    )
    assert np.all(np.isfinite(ll))
    gpi = np.asarray(enc["summed_ground_process_intensity"])
    # All electrodes have zero rate, so the ground intensity is exactly 0.
    assert np.all(gpi == 0)
    seg = _decode_bin(dec_times[0], time_edges)
    assert seg.tolist() == [0, 1]
    for t_bin in seg:
        assert np.allclose(
            ll[t_bin],
            LOG_RATE_EPS_HZ
            + np.log(np.diff(time_edges)[t_bin])
            - np.diff(time_edges)[t_bin] * RATE_EPS_HZ,
            **FLOAT32_ROUNDING,
        )


# ----------------------------------------------------------------------------
# local predict path
# ----------------------------------------------------------------------------


def test_local_equals_nonlocal_per_spike():
    """Per-spike identity (local path): local predict's contribution at a
    single decode spike must reconstruct the non-local predict's cell at that
    spike's ``(time_bin, animal_bin)``.

    Both paths build the identical diffused column ``P = heat_kernel_apply(D_e)``
    for a decode spike; non-local returns the whole column (all interior bins),
    local indexes just ``bin(x_a(t_j))``. On a fixture with exactly ONE decode
    spike (isolating one electrode's one column -- no other spike/electrode
    contributes to the compared cell) and an animal that is stationary ONLY
    within the single decode-time-bin window containing that spike (so the
    animal's bin is the same at the decode spike's exact time AND at that
    bin's center ``time[t_bin]``, which is all the identity needs), it
    holds exactly::

        ll_local[t_bin, 0] == ll_nonlocal[t_bin, animal_bin]

    because both sides equal ``-summed_gpi[animal_bin] + lc[animal_bin]`` for the
    same ``lc`` (same D_e, same heat_kernel_apply call, same electrode).

    Position is NOT held constant for the whole session: it ramps linearly
    across all 6 interior bins for t in [0, 2) (carrying the 3 encoding spikes
    through 3 distinct bins), then holds at ``x_c`` (bin 3) for t in [2, 5],
    covering both the decode spike (t=3.3) and its time bin's center
    (time[3]=3.0). This matters: if position were constant for the ENTIRE
    session, both the encoding spikes AND the occupancy samples would land in
    a single bin ``bin0``, so every bin's diffused value in the compared row
    would be ``H[bin, bin0] * (same per-electrode scalar)`` -- the ``H[bin,
    bin0]`` heat-kernel column cancels identically between ``p_e(bin, j)`` and
    ``occupancy(bin)`` in the ``lc`` ratio, making the row bin-INVARIANT by
    construction. Such a fixture cannot tell a correct animal-bin lookup from a
    wrong one: the assertion would pass even if the local branch indexed the
    wrong bin. The ``np.ptp`` guard below makes that degenerate case a hard
    failure rather than a silent false pass.
    """
    env = _make_1d_env(1.0, 0.0, 6.0)  # 6 interior bins, centers 0.5..5.5
    position_time = np.linspace(0.0, 5.0, 101)
    x_c = 3.2  # bin 3 ([3, 4))
    # Ramp through bins 0-5 for t < 2, then stationary at x_c (bin 3) for t >= 2.
    position = np.where(position_time <= 2.0, 0.5 + 2.5 * position_time, x_c)[:, None]

    # Encoding spikes during the ramp -> land in 3 distinct interior bins (1, 2, 4).
    enc_times = [np.array([0.3, 0.9, 1.5])]
    enc_feats = [np.array([[0.0, 0.0], [0.4, -0.3], [-0.2, 0.5]], dtype=np.float32)]

    enc = fit_clusterless_diffusion_encoding_model(
        position_time,
        position,
        [jnp.asarray(t) for t in enc_times],
        [jnp.asarray(f) for f in enc_feats],
        env,
        position_std=1.0,
        waveform_std=WAVEFORM_STD,
        weights=None,
        disable_progress_bar=True,
    )

    time = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])  # decode bin centers
    time_edges = time_edges_from_centers(time)
    # Single decode spike, single electrode, inside the stationary window [2, 5].
    dec_times = [np.array([3.3])]
    dec_feats = [np.array([[0.3, -0.2]], dtype=np.float32)]
    mark_reference = training_mark_references(
        position_time, enc_times, enc_feats, WAVEFORM_STD
    )

    ll_nonlocal = np.asarray(
        predict_clusterless_diffusion_log_likelihood(
            position_time,
            position,
            [jnp.asarray(t) for t in dec_times],
            [jnp.asarray(f) for f in dec_feats],
            time_edges=jnp.asarray(time_edges),
            is_local=False,
            mark_reference=mark_reference,
            **enc,
        )
    )
    ll_local = np.asarray(
        predict_clusterless_diffusion_log_likelihood(
            position_time,
            position,
            [jnp.asarray(t) for t in dec_times],
            [jnp.asarray(f) for f in dec_feats],
            time_edges=jnp.asarray(time_edges),
            is_local=True,
            mark_reference=mark_reference,
            **enc,
        )
    )

    assert ll_local.shape == (time.shape[0], 1)
    n_bins = np.asarray(enc["node_order"]).shape[0]
    assert ll_nonlocal.shape == (time.shape[0], n_bins)
    assert np.all(np.isfinite(ll_local))

    n_total_bins = env.is_track_interior_.ravel().shape[0]
    full_to_local = full_to_local_index(np.asarray(enc["node_order"]), n_total_bins)
    animal_position = get_position_at_time(position_time, position, dec_times[0], env)
    animal_bin = int(interior_bin_indices(env, animal_position, full_to_local)[0])
    t_bin = int(_decode_bin(dec_times[0], time_edges)[0])
    assert t_bin == 3  # [2.5, 3.5) owns t=3.3; its center is time[3]=3.0
    assert animal_bin == 3  # bin containing x_c = 3.2

    # Regression guard: if a future fixture edit collapses this row back to
    # (near-)flat, the identity below would pass vacuously even for a WRONG
    # animal-bin index. Fail loudly instead of silently losing discrimination.
    row_ptp = float(np.ptp(ll_nonlocal[t_bin]))
    assert row_ptp > 0.5, (
        f"non-local row at t_bin={t_bin} is nearly flat (ptp={row_ptp:.3e} bits); "
        "fixture no longer discriminates the animal's bin"
    )

    assert np.allclose(
        ll_local[t_bin, 0], ll_nonlocal[t_bin, animal_bin], **FLOAT32_ROUNDING
    ), (
        f"local != nonlocal at the spike's (time_bin, animal_bin) cell: "
        f"local={ll_local[t_bin, 0]:.6f} nonlocal={ll_nonlocal[t_bin, animal_bin]:.6f}"
    )


def test_local_finite_and_zero_rate():
    """Local output is finite, shape (n_time, 1); a zero-rate electrode's decode
    spikes each contribute exactly ``LOG_RATE_EPS_HZ + log(dt)`` (isolated by
    giving only that electrode decode spikes, mirroring
    test_nonlocal_finite_and_zero_rate)."""
    env = _make_1d_env(1.0, 0.0, 10.0)
    position_time = np.linspace(0.0, 10.0, 201)
    position = np.linspace(0.0, 10.0, 201)[:, None]
    # left electrode fires in the weighted half, right electrode in the zero half
    enc_times = [np.array([1.0, 2.0, 3.0, 4.0]), np.array([6.0, 7.0, 8.0, 9.0])]
    enc_feats = [
        np.array([[0.0, 0.0], [0.2, 0.1], [-0.1, 0.3], [0.4, -0.2]], dtype=np.float32),
        np.array(
            [[1.0, -1.0], [0.9, -0.8], [1.1, -1.2], [0.8, -0.9]], dtype=np.float32
        ),
    ]
    weights = np.where(position_time < 5.0, 1.0, 0.0)

    with pytest.warns(UserWarning, match="zero total encoding weight"):
        enc = fit_clusterless_diffusion_encoding_model(
            position_time,
            position,
            [jnp.asarray(t) for t in enc_times],
            [jnp.asarray(f) for f in enc_feats],
            env,
            weights=weights,
            position_std=POSITION_STD,
            waveform_std=WAVEFORM_STD,
            disable_progress_bar=True,
        )

    assert enc["weight_total"][1] == 0.0
    assert enc["mean_rates"][1] == 0.0

    # decode: only the zero-rate electrode has spikes, so its contribution is isolated
    time = np.linspace(0.0, 10.0, 6)  # decode bin centers
    time_edges = time_edges_from_centers(time)
    dec_times = [np.array([]), np.array([2.5, 7.5])]
    dec_feats = [
        np.zeros((0, 2), dtype=np.float32),
        np.array([[1.0, -1.0], [0.9, -0.9]], dtype=np.float32),
    ]
    ll = np.asarray(
        predict_clusterless_diffusion_log_likelihood(
            position_time,
            position,
            [jnp.asarray(t) for t in dec_times],
            [jnp.asarray(f) for f in dec_feats],
            time_edges=jnp.asarray(time_edges),
            is_local=True,
            mark_reference=training_mark_references(
                position_time, enc_times, enc_feats, WAVEFORM_STD, weights
            ),
            **enc,
        )
    )

    assert ll.shape == (time.shape[0], 1)
    assert np.all(np.isfinite(ll))

    n_total_bins = env.is_track_interior_.ravel().shape[0]
    full_to_local = full_to_local_index(np.asarray(enc["node_order"]), n_total_bins)
    interpolated_position = get_position_at_time(position_time, position, time, env)
    animal_bins = interior_bin_indices(env, interpolated_position, full_to_local)
    gpi = np.asarray(enc["summed_ground_process_intensity"])
    local_gpi = gpi[animal_bins]

    seg = _decode_bin(dec_times[1], time_edges)
    dt = np.diff(time_edges)[seg]
    # only the zero-rate electrode contributed at these bins -> exactly
    # LOG_RATE_EPS_HZ + log(dt) - dt * local_gpi[t_bin]
    np.testing.assert_allclose(
        ll[seg, 0] + dt * local_gpi[seg],
        LOG_RATE_EPS_HZ + np.log(dt),
        **FLOAT32_ROUNDING,
        err_msg="zero-rate electrode did not floor to the rate floor",
    )


# ----------------------------------------------------------------------------
# Input validation (fit + predict)
# ----------------------------------------------------------------------------


# small position_std is incidental to this test.
@pytest.mark.filterwarnings("ignore:position_std \\(:UserWarning")
def test_validation_fit():
    """Every fit-time input contract raises ValidationError, and the
    in-window / out-of-window encoding-feature split matches clusterless_kde."""
    s = _sim(seed=10)

    # heat_kernel_rank: float, bool, zero, negative.
    for bad_rank in (3.0, True, 0, -1):
        with pytest.raises(ValidationError, match="heat_kernel_rank must be"):
            _fit(s, heat_kernel_rank=bad_rank)
    # A NumPy integer is an integer. SciPy would size its workspace,
    # rank * (rank + 8), in the dtype given it, which overflows an int8.
    _fit(_sim(hi=40.0), heat_kernel_rank=np.int8(13))

    # heat_kernel_rank < n_components: a disconnected (>= 2 component) environment,
    # rank below that count must raise (surfaced via cached_eigenbasis ->
    # _require_rank_covers_components; not re-implemented here, just exercised).
    disconnected_env = make_two_arm_track()
    n_components = n_connected_components(disconnected_env)
    assert n_components >= 2, "fixture must be graph-disconnected to test this path"
    with pytest.raises(ValidationError, match="rank is too small"):
        fit_clusterless_diffusion_encoding_model(
            np.linspace(0.0, 1.0, 10),
            np.zeros((10, 1)),
            [],
            [],
            disconnected_env,
            heat_kernel_rank=1,
            disable_progress_bar=True,
        )

    # memory_budget: non-finite, zero, negative, non-int.
    for bad_budget in (float("inf"), 0, -1, 1.5):
        with pytest.raises(
            ValidationError, match="memory_budget must be a positive integer"
        ):
            _fit(s, memory_budget=bad_budget)

    # block_size: non-positive, non-int, bool.
    for bad_block in (0, -1, 1.5, True):
        with pytest.raises(
            ValidationError, match="block_size must be a positive integer"
        ):
            _fit(s, block_size=bad_block)

    # position_std / waveform_std: non-positive OR non-finite (inf position_std makes
    # exp(-t*lambda) hit inf*0 = NaN on the null mode -> a non-finite model).
    for bad_std in (0.0, -1.0, np.inf):
        with pytest.raises(
            ValidationError, match="position_std must be a finite positive"
        ):
            _fit(s, position_std=bad_std)
    # position_std must be a scalar: the graph heat kernel is isotropic in graph
    # distance, so a per-dimension array (which clusterless_kde accepts) is rejected
    # rather than silently mis-broadcast -- a realistic port-from-kde mistake.
    with pytest.raises(ValidationError, match="position_std must be a scalar"):
        _fit(s, position_std=[POSITION_STD, POSITION_STD])
    for bad_std in (0.0, np.inf):
        with pytest.raises(
            ValidationError, match="waveform_std must be finite and positive"
        ):
            _fit(s, waveform_std=bad_std)

    # waveform_std dimensionality: fit never evaluates the mark kernel, so an
    # ill-shaped bandwidth must be caught here (not later in the mark kernel). The
    # fixture has 2-feature marks; an empty array and a length-3 vector are wrong.
    for bad_std in ([], [1.0, 2.0, 3.0]):
        with pytest.raises(
            ValidationError, match="waveform_std must be a scalar or a 1-D array"
        ):
            _fit(s, waveform_std=bad_std)
    # A matching (n_features,) vector and a scalar are both accepted.
    _fit(s, waveform_std=[24.0, 24.0])
    _fit(s, waveform_std=24.0)

    # weights (via common.validate_weights): wrong length, non-finite, negative.
    n_pos = s["position"].shape[0]
    with pytest.raises(ValidationError, match=r"weights must have shape \(200,\)"):
        _fit(s, weights=np.ones(n_pos + 1))
    bad_weights = np.ones(n_pos)
    bad_weights[0] = np.nan
    with pytest.raises(ValidationError, match="weights must contain only finite"):
        _fit(s, weights=bad_weights)
    bad_weights = np.ones(n_pos)
    bad_weights[0] = -1.0
    with pytest.raises(ValidationError, match="weights must be non-negative"):
        _fit(s, weights=bad_weights)

    # non-finite position.
    bad_position = np.array(s["position"], copy=True)
    bad_position[0, 0] = np.inf
    s_bad_position = dict(s)
    s_bad_position["position"] = bad_position
    with pytest.raises(DataError, match="position contains infinite values"):
        _fit(s_bad_position)

    # Non-finite IN-window encoding spike_waveform_features raises; a non-finite
    # feature on an OUT-of-window encoding spike does NOT raise.
    env = _make_1d_env(1.0, 0.0, 8.0)
    position_time = np.linspace(0.0, 4.0, 101)
    position = np.linspace(0.0, 8.0, 101)[:, None]

    with pytest.raises(
        ValidationError, match="spike_waveform_features must contain only finite"
    ):
        fit_clusterless_diffusion_encoding_model(
            position_time,
            position,
            [jnp.asarray([2.0])],  # in-window: [position_time[0], position_time[-1]]
            [jnp.asarray([[np.nan, 0.0]], dtype=np.float32)],
            env,
            position_std=POSITION_STD,
            waveform_std=WAVEFORM_STD,
            disable_progress_bar=True,
        )

    # One in-window (finite) spike keeps the electrode non-zero-rate; the second
    # spike, with a non-finite feature, is clipped out by is_in_bounds and must not
    # be validated.
    enc_out_of_window = fit_clusterless_diffusion_encoding_model(
        position_time,
        position,
        [jnp.asarray([2.0, 10.0])],
        [jnp.asarray([[0.1, 0.2], [np.nan, 0.0]], dtype=np.float32)],
        env,
        position_std=POSITION_STD,
        waveform_std=WAVEFORM_STD,
        disable_progress_bar=True,
    )
    assert np.all(np.isfinite(np.asarray(enc_out_of_window["occupancy"])))
    assert np.all(
        np.isfinite(np.asarray(enc_out_of_window["summed_ground_process_intensity"]))
    )


def test_numpy_integer_execution_settings_fit_like_python_ints():
    """A NumPy integer memory budget and block size pass validation, so the
    fit accepts them, gives the same model as the same Python ints and stores
    Python ints."""
    s = _sim(n_elec=1)
    expected = _fit(s, memory_budget=16384, block_size=64)
    model = _fit(s, memory_budget=np.int64(16384), block_size=np.int64(64))
    np.testing.assert_array_equal(
        model["summed_ground_process_intensity"],
        expected["summed_ground_process_intensity"],
    )
    assert type(model["memory_budget"]) is int
    assert type(model["block_size"]) is int


def test_validation_predict():
    """Every predict-time input contract raises (DataError for non-finite time
    edges, ValidationError otherwise), and a non-finite feature on an
    out-of-window decode spike does NOT raise."""
    s = _sim(seed=11)
    enc = _fit(s)

    # non-finite time edges.
    bad_time_edges = np.array(s["time_edges"], copy=True)
    bad_time_edges[0] = np.nan
    with pytest.raises(DataError, match="non-finite"):
        _predict(dict(s, time_edges=bad_time_edges), enc)

    # non-finite decoding position raises for the LOCAL path (which reads position);
    # the non-local path never reads position (see the positionless case below).
    bad_position = np.array(s["position"], copy=True)
    bad_position[0, 0] = np.inf
    with pytest.raises(ValidationError, match="position must contain only finite"):
        _predict(dict(s, position=bad_position), enc, is_local=True)

    # Non-local decoding accepts position/position_time = None (the documented
    # positionless API, matching clusterless_kde): it must not raise or require them.
    # The mark reference is fit from the training data, which keeps its times.
    ll_positionless = _predict(
        dict(s, position=None, position_time=None),
        enc,
        mark_reference=training_mark_references(
            s["position_time"], s["enc_t"], s["enc_f"], WAVEFORM_STD
        ),
    )
    assert np.all(np.isfinite(np.asarray(ll_positionless)))

    # non-finite IN-window decode spike_waveform_features on a valid (non-zero-rate)
    # electrode raises.
    bad_feats = [np.array(f, copy=True) for f in s["dec_f"]]
    bad_feats[0][0, 0] = np.nan  # s["dec_t"][0][0] lies within the time edges
    with pytest.raises(
        ValidationError, match="non-finite waveform features for electrode 0"
    ):
        _predict(dict(s, dec_f=bad_feats), enc)

    # A non-finite feature on an OUT-of-window decode spike must not raise.
    time_edges = s["time_edges"]
    out_of_window_dec_t = [
        np.array([time_edges[-1] + 10.0, time_edges[-1] + 20.0]),
        s["dec_t"][1],
    ]
    out_of_window_dec_f = [
        np.array([[np.nan, 0.0], [0.0, np.nan]], dtype=np.float32),
        s["dec_f"][1],
    ]
    ll = _predict(dict(s, dec_t=out_of_window_dec_t, dec_f=out_of_window_dec_f), enc)
    assert np.all(np.isfinite(np.asarray(ll)))


def test_validation_predict_local():
    """LOCAL-branch mirror of ``test_validation_predict``'s decode-feature checks.

    The local path (``clusterless_diffusion.py`` ~523) duplicates the same
    in-window ``validate_finite(decode_features, ...)`` call as the
    non-local path (~640) by hand, rather than sharing it. Nothing in the
    committed suite calls ``predict_clusterless_diffusion_log_likelihood`` with
    ``is_local=True`` and a non-finite decode feature, so the local branch's
    copy of the check is unverified without this test.
    """
    s = _sim(seed=11)
    enc = _fit(s)

    # non-finite IN-window decode spike_waveform_features on a valid (non-zero-rate)
    # electrode raises.
    bad_feats = [np.array(f, copy=True) for f in s["dec_f"]]
    bad_feats[0][0, 0] = np.nan  # s["dec_t"][0][0] lies within the time edges
    with pytest.raises(
        ValidationError, match="non-finite waveform features for electrode 0"
    ):
        _predict(dict(s, dec_f=bad_feats), enc, is_local=True)

    # A non-finite feature on an OUT-of-window decode spike must not raise.
    time_edges = s["time_edges"]
    out_of_window_dec_t = [
        np.array([time_edges[-1] + 10.0, time_edges[-1] + 20.0]),
        s["dec_t"][1],
    ]
    out_of_window_dec_f = [
        np.array([[np.nan, 0.0], [0.0, np.nan]], dtype=np.float32),
        s["dec_f"][1],
    ]
    ll = _predict(
        dict(s, dec_t=out_of_window_dec_t, dec_f=out_of_window_dec_f),
        enc,
        is_local=True,
    )
    assert np.all(np.isfinite(np.asarray(ll)))


@pytest.mark.parametrize("is_local", [False, True])
def test_validation_predict_zero_rate_precedence(is_local):
    """Decode-feature validation must run BEFORE the zero-rate ``continue``
    guard, in both predict branches.

    ``clusterless_diffusion.py`` slices ``decode_features`` and calls
    ``validate_finite`` on it, THEN checks ``if electrode_weight_total == 0:
    ... continue`` (local ~517-538, non-local ~634-655). If that order were
    ever reversed, a zero-rate electrode's non-finite in-window decode feature
    would be silently skipped (the ``continue`` fires before validation) and
    the spike would floor to ``LOG_RATE_EPS_HZ + log(dt)`` instead of raising. This test pins the
    current (correct) ordering: a zero-rate electrode with a non-finite
    in-window decode feature must raise ``ValidationError``, not floor.
    """
    env = _make_1d_env(1.0, 0.0, 10.0)
    position_time = np.linspace(0.0, 10.0, 201)
    position = np.linspace(0.0, 10.0, 201)[:, None]
    # left electrode fires in the weighted half, right electrode in the zero half
    enc_times = [np.array([1.0, 2.0, 3.0, 4.0]), np.array([6.0, 7.0, 8.0, 9.0])]
    enc_feats = [
        np.array([[0.0, 0.0], [0.2, 0.1], [-0.1, 0.3], [0.4, -0.2]], dtype=np.float32),
        np.array(
            [[1.0, -1.0], [0.9, -0.8], [1.1, -1.2], [0.8, -0.9]], dtype=np.float32
        ),
    ]
    weights = np.where(position_time < 5.0, 1.0, 0.0)

    with pytest.warns(UserWarning, match="zero total encoding weight"):
        enc = fit_clusterless_diffusion_encoding_model(
            position_time,
            position,
            [jnp.asarray(t) for t in enc_times],
            [jnp.asarray(f) for f in enc_feats],
            env,
            weights=weights,
            position_std=POSITION_STD,
            waveform_std=WAVEFORM_STD,
            disable_progress_bar=True,
        )
    assert enc["weight_total"][1] == 0.0  # electrode 1 is the zero-rate electrode

    time = np.linspace(0.0, 10.0, 6)
    # Only the zero-rate electrode (1) gets a decode spike, and it is IN-window
    # ([time[0], time[-1]] = [0, 10]) so it reaches validate_finite before the
    # zero-rate `continue`.
    dec_times = [np.array([]), np.array([7.5])]
    dec_feats = [
        np.zeros((0, 2), dtype=np.float32),
        np.array([[np.nan, -1.0]], dtype=np.float32),
    ]
    with pytest.raises(
        ValidationError, match="non-finite waveform features for electrode 1"
    ):
        predict_clusterless_diffusion_log_likelihood(
            position_time,
            position,
            [jnp.asarray(t) for t in dec_times],
            [jnp.asarray(f) for f in dec_feats],
            time_edges=np.asarray(time),
            is_local=is_local,
            mark_reference=training_mark_references(
                position_time, enc_times, enc_feats, WAVEFORM_STD, weights
            ),
            **enc,
        )


# ----------------------------------------------------------------------------
# scientific validation: KDE agreement, geometry win (no barrier leak),
# grid-independence, and non-uniform-dV density correctness.
#
# These validate the *feature*, not the constants: that clusterless_diffusion
# tracks clusterless_kde on barrier-free geometry (agreement), that its heat
# kernel refuses to cross an impassable barrier where the Euclidean KDE leaks
# (the whole point of the feature), that a physical position_std makes the
# decoded posterior grid-independent, and that the non-uniform-dV code path
# (which every uniform-grid test misses) integrates to a proper density.
# ----------------------------------------------------------------------------

# clusterless_kde's default waveform bandwidth; agreement/geometry match it so the
# two algorithms differ *only* in the position smoother (heat kernel vs Gaussian).
GEOM_WAVEFORM_STD = 24.0


def _fit_diffusion(position_time, position, enc_t, enc_f, env, position_std):
    return fit_clusterless_diffusion_encoding_model(
        jnp.asarray(position_time),
        jnp.asarray(position),
        [jnp.asarray(t) for t in enc_t],
        [jnp.asarray(f) for f in enc_f],
        env,
        position_std=position_std,
        waveform_std=GEOM_WAVEFORM_STD,
        disable_progress_bar=True,
    )


def _fit_kde(position_time, position, enc_t, enc_f, env, position_std):
    return clusterless_kde.fit_clusterless_kde_encoding_model(
        jnp.asarray(position_time),
        jnp.asarray(position),
        [jnp.asarray(t) for t in enc_t],
        [jnp.asarray(f) for f in enc_f],
        env,
        position_std=position_std,
        waveform_std=GEOM_WAVEFORM_STD,
        disable_progress_bar=True,
    )


def _predict_diffusion_nonlocal(
    time, position_time, position, dec_t, dec_f, enc, mark_reference
):
    return np.asarray(
        predict_clusterless_diffusion_log_likelihood(
            jnp.asarray(position_time),
            jnp.asarray(position),
            [jnp.asarray(t) for t in dec_t],
            [jnp.asarray(f) for f in dec_f],
            time_edges=np.asarray(time),
            is_local=False,
            mark_reference=mark_reference,
            **enc,
        )
    )


def _predict_kde_nonlocal(
    time, position_time, position, dec_t, dec_f, enc, mark_reference
):
    return np.asarray(
        clusterless_kde.predict_clusterless_kde_log_likelihood(
            jnp.asarray(position_time),
            jnp.asarray(position),
            [jnp.asarray(t) for t in dec_t],
            [jnp.asarray(f) for f in dec_f],
            time_edges=np.asarray(time),
            is_local=False,
            mark_reference=mark_reference,
            **enc,
        )
    )


def _clusterless_sim(
    position, n_time=40, n_elec=2, n_features=2, n_enc=40, n_dec=15, seed=0
):
    """Random clusterless encoding/decoding spikes over a given trajectory.

    Diffusion and KDE both consume the SAME spikes; only their position smoother
    differs, so per-time-bin rank agreement isolates the smoother.
    """
    rng = np.random.default_rng(seed)
    dt = 0.02
    time = np.arange(n_time) * dt
    t_end = float(time[-1])
    position_time = np.linspace(0.0, t_end, position.shape[0])
    enc_t = [np.sort(rng.uniform(0.0, t_end, n_enc)) for _ in range(n_elec)]
    enc_f = [
        rng.standard_normal((t.size, n_features)).astype(np.float32) for t in enc_t
    ]
    dec_t = [np.sort(rng.uniform(0.0, t_end, n_dec)) for _ in range(n_elec)]
    dec_f = [
        rng.standard_normal((t.size, n_features)).astype(np.float32) for t in dec_t
    ]
    return time, position_time, enc_t, enc_f, dec_t, dec_f


def _median_per_timebin_spearman(ll_a, ll_b):
    """Median over time bins of Spearman(ll_a[t], ll_b[t]); skips flat KDE rows."""
    rhos = [
        stats.spearmanr(ll_a[t], ll_b[t]).statistic
        for t in range(ll_a.shape[0])
        if np.ptp(ll_b[t]) > 0
    ]
    return float(np.nanmedian(rhos))


def test_agreement_with_kde_simple_geometry():
    """On barrier-free geometry the decoded non-local posterior of
    clusterless_diffusion tracks clusterless_kde by per-time-bin rank correlation.

    Geometry-agreement anchor: with a matched waveform
    bandwidth the two algorithms share every input and differ only in the position
    smoother (graph heat kernel vs Euclidean Gaussian), so on a wall-less 1D track
    and a wall-less 2D open field the posteriors must rank-agree. Threshold is the
    documented floor (median per-time-bin Spearman > 0.6; measured agreement is
    ~1.000). Both diffusion and KDE non-local predict return interior bins in the
    same natural (``np.where(is_track_interior)``) order, so the rows compare
    bin-for-bin.
    """
    # --- 1D linear track (every bin interior) ---
    env_1d = Environment(
        environment_name="agree_line",
        place_bin_size=1.0,
        position_range=((0.0, 15.0),),
    ).fit_place_grid(np.linspace(0.0, 15.0, 61)[:, None], infer_track_interior=False)
    pos_1d = np.clip(
        (np.sin(np.linspace(0.0, 3.0 * np.pi, 250)) * 0.5 + 0.5) * 15.0, 0.1, 14.9
    )[:, None]
    time, pt, et, ef, dt_, df = _clusterless_sim(pos_1d, seed=0)
    enc_d = _fit_diffusion(pt, pos_1d, et, ef, env_1d, position_std=3.0)
    enc_k = _fit_kde(pt, pos_1d, et, ef, env_1d, position_std=3.0)
    ref = training_mark_references(pt, et, ef, GEOM_WAVEFORM_STD)
    ll_d = _predict_diffusion_nonlocal(time, pt, pos_1d, dt_, df, enc_d, ref)
    ll_k = _predict_kde_nonlocal(time, pt, pos_1d, dt_, df, enc_k, ref)
    assert ll_d.shape == ll_k.shape
    median_1d = _median_per_timebin_spearman(ll_d, ll_k)
    assert median_1d > DIFFUSION_KDE_SPEARMAN_MIN, (
        f"1D diffusion posterior does not track KDE: median Spearman={median_1d:.3f}"
    )

    # --- 2D open field (inferred interior, no barriers) ---
    rng = np.random.default_rng(1)
    env_2d = Environment(
        environment_name="agree_of",
        place_bin_size=2.0,
        position_range=((0.0, 20.0), (0.0, 20.0)),
    ).fit_place_grid(rng.uniform(1.0, 19.0, size=(4000, 2)), infer_track_interior=True)
    pos_2d = np.column_stack(
        [
            (np.sin(np.linspace(0.0, 3.0 * np.pi, 300)) * 0.5 + 0.5) * 18.0 + 1.0,
            (np.cos(np.linspace(0.0, 2.0 * np.pi, 300)) * 0.5 + 0.5) * 18.0 + 1.0,
        ]
    )
    time, pt, et, ef, dt_, df = _clusterless_sim(pos_2d, seed=2)
    enc_d = _fit_diffusion(pt, pos_2d, et, ef, env_2d, position_std=4.0)
    enc_k = _fit_kde(pt, pos_2d, et, ef, env_2d, position_std=4.0)
    ref = training_mark_references(pt, et, ef, GEOM_WAVEFORM_STD)
    ll_d = _predict_diffusion_nonlocal(time, pt, pos_2d, dt_, df, enc_d, ref)
    ll_k = _predict_kde_nonlocal(time, pt, pos_2d, dt_, df, enc_k, ref)
    assert ll_d.shape == ll_k.shape
    median_2d = _median_per_timebin_spearman(ll_d, ll_k)
    assert median_2d > DIFFUSION_KDE_SPEARMAN_MIN, (
        f"2D diffusion posterior does not track KDE: median Spearman={median_2d:.3f}"
    )


# synthetic tracking jumps are incidental to this test.
@pytest.mark.filterwarnings("ignore:Tracking moves up to:UserWarning")
def test_geometry_no_barrier_leak():
    """THE headline geometry test: a decode spike's mark evidence must not cross an
    impassable barrier.

    Two disconnected rooms; ALL encoding spikes are in the LEFT room (a place cell
    near the barrier, hard-masked to zero for x > 16 so there are exactly zero
    right-room encoding spikes). For one decode spike whose mark matches the
    left-room encoding marks, the non-local posterior ``softmax(ll_row)`` over
    interior bins is measured for leaked mass in the RIGHT room.

    Diffusion's right room is a disconnected graph component with zero encoding
    spikes, so its joint mark density floors there (LOG_EPS) and the posterior
    assigns it ~no mass. The Euclidean KDE smooths across the physical gap, leaking
    a material fraction. This is the estimator-level proof that fit -> pixellate ->
    diffuse -> predict respects the barrier where KDE cannot.
    """
    env, position = make_two_room_env()
    graph, _, _ = environment_graph(env)
    assert nx.number_connected_components(graph) == 2  # a genuine barrier

    sampling_frequency = 100
    time = np.arange(position.shape[0]) / sampling_frequency
    # Left-room place cell near the barrier (center x=14): Gaussian tuning hard-masked
    # to zero for x > 16, so there are exactly zero right-room encoding spikes.
    center = np.array([14.0, 20.0])
    rng = np.random.default_rng(2)
    rate = 50.0 * np.exp(-((position - center) ** 2).sum(axis=1) / (2 * 4.0**2))
    rate[position[:, 0] > 16.0] = 0.0
    spike_mask = rng.random(position.shape[0]) < rate / sampling_frequency
    assert (position[spike_mask][:, 0] > 16.0).sum() == 0  # zero right-room spikes
    enc_t = [time[spike_mask]]
    # Encoding marks centered at the origin; the decode spike's mark matches.
    enc_f = [rng.normal(0.0, 1.0, size=(int(spike_mask.sum()), 2)).astype(np.float32)]

    position_std = 8.0
    enc_d = _fit_diffusion(time, position, enc_t, enc_f, env, position_std)
    enc_k = _fit_kde(time, position, enc_t, enc_f, env, position_std)

    # One decode spike, mark = [0, 0] (matches the left-room encoding marks), in a
    # single time bin.
    decode_center = time[position.shape[0] // 2]
    decode_time_edges = np.array([decode_center - 0.001, decode_center + 0.001])
    dec_t = [np.array([time[position.shape[0] // 2]])]
    dec_f = [np.array([[0.0, 0.0]], dtype=np.float32)]
    ref = training_mark_references(time, enc_t, enc_f, GEOM_WAVEFORM_STD)
    ll_d = _predict_diffusion_nonlocal(
        decode_time_edges, time, position, dec_t, dec_f, enc_d, ref
    )
    ll_k = _predict_kde_nonlocal(
        decode_time_edges, time, position, dec_t, dec_f, enc_k, ref
    )

    interior = env.is_track_interior_.ravel()
    interior_centers = env.place_bin_centers_[interior]
    right_room = interior_centers[:, 0] > 20.0
    seg = int(_decode_bin(dec_t[0], decode_time_edges)[0])

    def _posterior_right_room_mass(ll_row):
        post = np.exp(ll_row - ll_row.max())
        post /= post.sum()
        return float(post[right_room].sum())

    diffusion_leak = _posterior_right_room_mass(ll_d[seg])
    kde_leak = _posterior_right_room_mass(ll_k[seg])
    # Diffusion cannot cross the disconnected component; KDE leaks a material fraction.
    assert diffusion_leak < DIFFUSION_BARRIER_LEAK_MAX, (
        f"diffusion leaked across barrier: {diffusion_leak:.3e}"
    )
    assert kde_leak > KDE_BARRIER_LEAK_MIN, (
        f"KDE did not leak enough to be discriminating: {kde_leak:.3e}"
    )
    assert kde_leak > 10 * diffusion_leak, (
        f"KDE must leak materially more than diffusion: "
        f"kde={kde_leak:.3e} diffusion={diffusion_leak:.3e}"
    )


def _make_open_field_env(name, place_bin_size, seed=99):
    rng = np.random.default_rng(seed)
    return Environment(
        environment_name=name,
        place_bin_size=place_bin_size,
        position_range=((0.0, 20.0), (0.0, 20.0)),
    ).fit_place_grid(rng.uniform(1.0, 19.0, size=(4000, 2)), infer_track_interior=True)


def _decode_diffusion_posterior(env, position, position_std, seed=5):
    time, pt, et, ef, dt_, df = _clusterless_sim(
        position, n_time=30, n_elec=3, n_enc=60, n_dec=25, seed=seed
    )
    enc = _fit_diffusion(pt, position, et, ef, env, position_std=position_std)
    ref = training_mark_references(pt, et, ef, GEOM_WAVEFORM_STD)
    ll = _predict_diffusion_nonlocal(time, pt, position, dt_, df, enc, ref)
    interior = env.is_track_interior_.ravel()
    centers = env.place_bin_centers_[interior]
    post = np.exp(ll - ll.max(axis=1, keepdims=True))
    post /= post.sum(axis=1, keepdims=True)
    return post, centers


def test_spike_term_is_the_background_where_the_exact_intensity_is_zero():
    """The marked intensity is the process the expected count describes.

    With every encoding spike in the left room, the right room is a separate
    graph component: its exact marked intensity is zero and its expected count
    is the background alone. A spike's term there must then be the background,
    the same in every right-room bin, not a fraction of the spike's left-room
    peak scaled by each bin's occupancy.
    """
    env, position = make_two_room_env()
    sampling_frequency = 100
    time = np.arange(position.shape[0]) / sampling_frequency
    center = np.array([14.0, 20.0])
    rng = np.random.default_rng(2)
    rate = 50.0 * np.exp(-((position - center) ** 2).sum(axis=1) / (2 * 4.0**2))
    rate[position[:, 0] > 16.0] = 0.0
    spike_mask = rng.random(position.shape[0]) < rate / sampling_frequency
    enc_t = [time[spike_mask]]
    enc_f = [rng.normal(0.0, 1.0, size=(int(spike_mask.sum()), 2)).astype(np.float32)]
    enc = _fit_diffusion(time, position, enc_t, enc_f, env, 8.0)
    ref = training_mark_references(time, enc_t, enc_f, GEOM_WAVEFORM_STD)

    decode_center = time[position.shape[0] // 2]
    edges = np.array([decode_center - 0.001, decode_center + 0.001])
    with_spike = _predict_diffusion_nonlocal(
        edges,
        time,
        position,
        [np.array([decode_center])],
        [np.array([[0.0, 0.0]], dtype=np.float32)],
        enc,
        ref,
    )[0]
    silent = _predict_diffusion_nonlocal(
        edges, time, position, [np.array([])], [np.zeros((0, 2), np.float32)], enc, ref
    )[0]
    interior_centers = env.place_bin_centers_[env.is_track_interior_.ravel()]
    right_room = interior_centers[:, 0] > 20.0
    term = with_spike - silent
    assert right_room.sum() > 10
    np.testing.assert_array_equal(term[right_room], term[right_room][0])
    assert term[~right_room].max() > term[right_room][0] + 10.0


def test_a_far_weak_source_alone_in_its_component_is_not_lost():
    """Per-spike scaling must not erase the only source reaching a component.

    Right-room marks are 112.5 nats weaker than the left-room match, which
    float32 cannot represent next to it. In the right room that source alone
    sets the intensity, well above the background, so the spike's term there
    must follow it.
    """
    env, position, time, enc, reference = _two_room_weak_source_model(
        112.5, position_std=8.0
    )
    center = time[position.shape[0] // 2]
    dt = 0.002
    edges = np.array([center - dt / 2, center + dt / 2])
    decode_mark = np.zeros((1, 16), np.float32)
    with_spike = _predict_diffusion_nonlocal(
        edges, time, position, [np.array([center])], [decode_mark], enc, reference
    )[0]
    silent = _predict_diffusion_nonlocal(
        edges,
        time,
        position,
        [np.array([])],
        [np.zeros((0, 16), np.float32)],
        enc,
        reference,
    )[0]
    term = with_spike - silent - np.log(dt)
    oracle = _oracle_terms(env, enc, reference, decode_mark, 8.0)[0]
    background = LOG_RATE_EPS_HZ + reference[0].log_density(decode_mark)[0]
    right_room = env.place_bin_centers_[env.is_track_interior_.ravel()][:, 0] > 20.0
    assert np.all(oracle[right_room] > background + 5.0)
    np.testing.assert_allclose(term[right_room], oracle[right_room], **FLOAT32_ROUNDING)


@cache
def _two_room_weak_source_model(weak_nats, position_std, corner_only=False):
    """Two disconnected rooms, 16 features, unit mark bandwidth.

    Left-room marks are 0, or 1000 in 15 features (which broadens the
    reference); right-room marks lie ``sqrt(2 * weak_nats)`` away in one
    feature, so for a zero query they are ``weak_nats`` weaker than the
    left-room match.

    Cached, since several tests decode the same fit; callers must not mutate
    the returned environment, arrays or encoding model.
    """
    env, position = make_two_room_env()
    time = np.arange(position.shape[0]) / 100
    rng = np.random.default_rng(5)
    in_left = position[:, 0] < 16.0
    in_right = position[:, 0] > 24.0
    right = (
        np.flatnonzero(in_right & (position[:, 0] > 36) & (position[:, 1] > 36))[:1]
        if corner_only
        else rng.choice(np.flatnonzero(in_right), 40, replace=False)
    )
    picks = np.sort(
        np.r_[rng.choice(np.flatnonzero(in_left), 80, replace=False), right]
    )
    marks = np.zeros((picks.size, 16))
    marks[in_right[picks], 0] = np.sqrt(2 * weak_nats)
    left = np.flatnonzero(~in_right[picks])
    marks[left[::2], 1:] = 1000.0
    enc_t = [time[picks]]
    enc_f = [marks.astype(np.float32)]
    enc = fit_clusterless_diffusion_encoding_model(
        jnp.asarray(time),
        jnp.asarray(position),
        [jnp.asarray(t) for t in enc_t],
        [jnp.asarray(f) for f in enc_f],
        env,
        position_std=position_std,
        waveform_std=1.0,
        disable_progress_bar=True,
    )
    reference = training_mark_references(time, enc_t, enc_f, 1.0)
    return env, position, time, enc, reference


def _oracle_terms(env, enc, reference, decode_marks, position_std):
    """Float64 ``logaddexp(log lambda, log background)``, shape (n_spikes, n_bins)."""
    sources = np.asarray(enc["encoding_bin_indices"][0])
    columns = np.asarray(
        spatial_kernel_columns(env, enc["resolved_rank"], position_std, sources), float
    )
    marks = np.asarray(enc["encoding_marks"][0], float)
    weights = np.asarray(enc["encoding_weights"][0], float)
    occupancy = np.asarray(enc["occupancy"], float)
    log_scale = np.log(enc["mean_rates"][0]) - np.log(
        enc["weight_total"][0] * np.asarray(enc["bin_sizes"]) * occupancy
    )
    terms = []
    for mark in np.asarray(decode_marks, float):
        log_kernel = -0.5 * np.sum((marks - mark) ** 2, axis=1) - 8 * np.log(2 * np.pi)
        with np.errstate(divide="ignore"):
            log_field = logsumexp(
                np.log(columns) + (np.log(weights) + log_kernel)[None, :], axis=1
            )
        background = LOG_RATE_EPS_HZ + reference[0].log_density(mark[None])[0]
        terms.append(np.logaddexp(log_scale + log_field, background))
    return np.asarray(terms)


@pytest.mark.parametrize("weak_nats", [72.0, 76.0, 79.0])
def test_a_weak_source_whose_kernel_tail_underflows_is_not_lost(weak_nats):
    """A source within the scaled product's range can still underflow there.

    Scaled by the spike's strongest source, a source ``weak_nats`` weaker
    times a kernel entry down to 1e-6 of its column's peak falls below
    float32's smallest normal number. Bins reached only by that tail must
    still get its intensity where it exceeds the background.
    """
    env, position, time, enc, reference = _two_room_weak_source_model(
        weak_nats, position_std=4.0, corner_only=True
    )
    center = time[position.shape[0] // 2]
    dt = 0.002
    edges = np.array([center - dt / 2, center + dt / 2])
    decode_mark = np.zeros((1, 16), np.float32)
    with_spike = _predict_diffusion_nonlocal(
        edges, time, position, [np.array([center])], [decode_mark], enc, reference
    )[0]
    silent = _predict_diffusion_nonlocal(
        edges,
        time,
        position,
        [np.array([])],
        [np.zeros((0, 16), np.float32)],
        enc,
        reference,
    )[0]
    term = with_spike - silent - np.log(dt)
    oracle = _oracle_terms(env, enc, reference, decode_mark, 4.0)[0]
    background = LOG_RATE_EPS_HZ + reference[0].log_density(decode_mark)[0]
    right_room = env.place_bin_centers_[env.is_track_interior_.ravel()][:, 0] > 20.0
    assert np.sum(right_room & (oracle > background + 1.0)) > 0
    np.testing.assert_allclose(term[right_room], oracle[right_room], **FLOAT32_ROUNDING)


# off-grid positions are the test input.
@pytest.mark.filterwarnings(
    "ignore:\\d+ position\\(s\\) snapped to the nearest interior bin:UserWarning"
)
@pytest.mark.parametrize("n_flagged", [3, 40])
@pytest.mark.parametrize("streamed", [False, True], ids=["dense", "streamed"])
@pytest.mark.parametrize("is_local", [False, True])
def test_exact_repair_scores_flagged_spikes_among_others(n_flagged, streamed, is_local):
    """Flagged and unflagged spikes in one block, each against a float64 oracle.

    Zero marks need the exact repair (their right-room sources underflow in
    the scaled product); marks at 1000 in 15 features match a left-room
    group and do not. 40 flagged spikes exceed the block's repair slots, so
    every spike is visited; with a small ``memory_budget`` the kernel
    columns stream in tiles.
    """
    env, position, time, enc, reference = _two_room_weak_source_model(
        112.5, position_std=8.0
    )
    rng = np.random.default_rng(9)
    n_spikes = 48
    flagged = np.zeros(n_spikes, bool)
    flagged[rng.choice(n_spikes, n_flagged, replace=False)] = True
    decode_marks = np.zeros((n_spikes, 16), np.float32)
    decode_marks[~flagged, 1:] = 1000.0
    dt = 0.002
    edges = time[1000] + np.arange(n_spikes + 1) * dt
    centers = 0.5 * (edges[:-1] + edges[1:])
    n_bins = len(enc["bin_sizes"])
    if streamed:
        enc = {**enc, "memory_budget": 2 * 4 * 8 * (3 * n_bins + enc["resolved_rank"])}
        assert not _dense_kernel_fits(n_bins, enc["memory_budget"])

    def predict(spike_times, spike_marks):
        return np.asarray(
            predict_clusterless_diffusion_log_likelihood(
                jnp.asarray(time),
                jnp.asarray(position),
                spike_times,
                spike_marks,
                time_edges=edges,
                is_local=is_local,
                mark_reference=reference,
                **enc,
            ),
            dtype=float,
        )

    with_spikes = predict([centers], [decode_marks])
    silent = predict([np.array([])], [np.zeros((0, 16), np.float32)])
    terms = with_spikes - silent - np.log(dt)
    oracle = _oracle_terms(env, enc, reference, decode_marks, 8.0)
    if is_local:
        interior = np.flatnonzero(env.is_track_interior_.ravel())
        full_to_local = np.full(env.is_track_interior_.size, -1)
        full_to_local[interior] = np.arange(interior.size)
        bins = full_to_local[
            env.get_bin_ind(get_position_at_time(time, position, centers, env))
        ]
        oracle = oracle[np.arange(n_spikes), bins][:, None]
    np.testing.assert_allclose(terms, oracle, **FLOAT32_ROUNDING)


def test_dense_scorer_stays_within_its_memory_budget():
    """The dense kernel is an input; the exact repair reduces it in tiles, so
    the scorer's own workspace fits the budget."""
    n_bins, rank, n_samples, block = 4096, 64, 4096, 16
    budget = 128 * 2**20
    assert _dense_kernel_fits(n_bins, budget)
    # The layout production uses for a dense kernel.
    _, _, sources, _, tile = _electrode_layout(
        np.arange(n_samples) % n_bins,
        np.zeros((n_samples, 4)),
        np.ones(n_samples),
        n_bins,
        _source_tile_size(budget, n_bins, rank),
        dense=True,
    )
    n_sources = sources.shape[0]
    f32, i32 = jnp.float32, jnp.int32
    compiled = _add_electrode_diffusion_terms.lower(
        jax.ShapeDtypeStruct((8, n_bins), f32),
        jax.ShapeDtypeStruct((block, 4), f32),
        jax.ShapeDtypeStruct((block,), i32),
        None,
        jax.ShapeDtypeStruct((n_samples, 4), f32),
        jax.ShapeDtypeStruct((n_samples,), f32),
        jax.ShapeDtypeStruct((n_samples,), i32),
        jax.ShapeDtypeStruct((n_sources,), i32),
        jax.ShapeDtypeStruct((4,), f32),
        jax.ShapeDtypeStruct((rank,), f32),
        jax.ShapeDtypeStruct((n_bins, rank), f32),
        jax.ShapeDtypeStruct((n_bins,), i32),
        jax.ShapeDtypeStruct((n_bins, n_sources), f32),
        jax.ShapeDtypeStruct((n_bins,), f32),
        (jax.ShapeDtypeStruct((n_sources,), f32),) * 2,
        jax.ShapeDtypeStruct((block,), f32),
        position_std=1.0,
        n_components=1,
        tile=tile,
        block_size=block,
        indices_are_sorted=True,
    ).compile()
    workspace = compiled.memory_analysis().temp_size_in_bytes
    assert workspace <= budget, f"{workspace / 2**20:.0f} MiB"


def test_scorer_workspace_does_not_grow_with_the_square_of_the_bins():
    """A 20,000-bin grid compiles within a bounded workspace.

    A dense spatial kernel alone would take 1.6 GB here; kernel columns are
    built in tiles sized from ``memory_budget``.
    """
    n_bins, rank, n_samples, n_sources, block = 20_000, 64, 4096, 2048, 16
    budget = 64 * 2**20
    tile = min(_source_tile_size(budget, n_bins, rank), n_sources)
    assert not _dense_kernel_fits(n_bins, budget)
    f32, i32 = jnp.float32, jnp.int32
    compiled = _add_electrode_diffusion_terms.lower(
        jax.ShapeDtypeStruct((8, n_bins), f32),
        jax.ShapeDtypeStruct((block, 4), f32),
        jax.ShapeDtypeStruct((block,), i32),
        None,
        jax.ShapeDtypeStruct((n_samples, 4), f32),
        jax.ShapeDtypeStruct((n_samples,), f32),
        jax.ShapeDtypeStruct((n_samples,), i32),
        jax.ShapeDtypeStruct((n_sources,), i32),
        jax.ShapeDtypeStruct((4,), f32),
        jax.ShapeDtypeStruct((rank,), f32),
        jax.ShapeDtypeStruct((n_bins, rank), f32),
        jax.ShapeDtypeStruct((n_bins,), i32),
        None,
        jax.ShapeDtypeStruct((n_bins,), f32),
        (jax.ShapeDtypeStruct((n_sources,), f32),) * 2,
        jax.ShapeDtypeStruct((block,), f32),
        position_std=1.0,
        n_components=1,
        tile=tile,
        block_size=block,
        indices_are_sorted=True,
    ).compile()
    workspace = compiled.memory_analysis().temp_size_in_bytes
    assert workspace < 256 * 2**20, f"{workspace / 2**20:.0f} MiB"

    # The repair-gate bounds of every bin, once per prediction, also go tile
    # by tile.
    bounds_tile = _source_tile_size(budget, n_bins, rank)
    n_padded = -(-n_bins // bounds_tile) * bounds_tile
    compiled = _kernel_bounds.lower(
        jax.ShapeDtypeStruct((rank,), f32),
        jax.ShapeDtypeStruct((n_bins, rank), f32),
        jax.ShapeDtypeStruct((n_bins,), i32),
        None,
        jax.ShapeDtypeStruct((n_padded,), i32),
        jax.ShapeDtypeStruct((n_bins,), f32),
        tile=bounds_tile,
        position_std=1.0,
        n_components=1,
    ).compile()
    workspace = compiled.memory_analysis().temp_size_in_bytes
    assert workspace < 256 * 2**20, f"{workspace / 2**20:.0f} MiB"


def test_grid_independence():
    """A physical ``position_std`` makes the decoded posterior stable across bin sizes.

    The SAME open-field data is decoded on a coarse (bin 4.0) and a fine (bin 2.0)
    grid at the SAME physical ``position_std``. Because the heat-kernel time
    ``t = position_std**2 / 2`` is in coordinate units (not bins), the decoded
    posterior as a function of PHYSICAL position must agree: the per-time-bin
    expected (center-of-mass) position tracks within a fraction of the coarse bin,
    and the coarse posterior resampled onto the fine grid rank-correlates with the
    fine posterior. (argmax is intentionally NOT used -- the weakly-informative
    per-spike posterior is multimodal, so argmax jumps between near-equal peaks; the
    center-of-mass and rank-correlation metrics are the robust physical comparisons.)
    If ``position_std`` were grid-relative, the coarse grid would smooth over 2x the
    physical distance of the fine grid and these would diverge.
    """
    position = np.column_stack(
        [
            (np.sin(np.linspace(0.0, 3.0 * np.pi, 300)) * 0.5 + 0.5) * 18.0 + 1.0,
            (np.cos(np.linspace(0.0, 2.0 * np.pi, 300)) * 0.5 + 0.5) * 18.0 + 1.0,
        ]
    )
    position_std = 6.0
    env_coarse = _make_open_field_env("grid_coarse", 4.0)
    env_fine = _make_open_field_env("grid_fine", 2.0)
    post_c, cen_c = _decode_diffusion_posterior(env_coarse, position, position_std)
    post_f, cen_f = _decode_diffusion_posterior(env_fine, position, position_std)

    # Decoded physical expected position per time bin agrees across grids.
    exp_c = post_c @ cen_c
    exp_f = post_f @ cen_f
    dist = np.linalg.norm(exp_c - exp_f, axis=1)

    # Resample the coarse posterior onto the fine centers (nearest coarse bin) and
    # rank-correlate the two posteriors per time bin (posterior SHAPE in physical space).
    nn = cKDTree(cen_c).query(cen_f)[1]
    rhos = [
        stats.spearmanr(post_c[t][nn], post_f[t]).statistic
        for t in range(post_f.shape[0])
        if np.ptp(post_c[t][nn]) > 0 and np.ptp(post_f[t]) > 0
    ]
    median_rho = float(np.nanmedian(rhos))
    # Sanity: the expected position genuinely moves, so the agreement is non-vacuous.
    assert np.ptp(exp_f[:, 0]) > 1.0 or np.ptp(exp_f[:, 1]) > 1.0

    assert np.median(dist) < GRID_DRIFT_MEDIAN_MAX, (
        f"expected position not grid-stable: median dist={np.median(dist):.3f}"
    )
    assert dist.max() < GRID_DRIFT_MAX, (
        f"worst-case grid drift too large: {dist.max():.3f}"
    )
    assert median_rho > GRID_SPEARMAN_MIN, (
        f"posterior shape not grid-stable: median Spearman={median_rho:.3f}"
    )


def _make_nonuniform_dv_env():
    """Linearized two-segment track with ``edge_spacing > 0`` -> gap bins (a
    2-component graph) AND genuinely non-uniform interior ``bin_sizes``: edge 0
    (length 20) splits into 4 bins of 5.0, edge 1 (length 22) into 5 bins of 4.4,
    so ``ptp(bin_sizes) = 0.6``. Every uniform-grid test in this file has
    ``bin_sizes == 1.0`` and so never exercises the ``dV`` path.
    """
    g = nx.Graph()
    g.add_node(0, pos=(0.0, 0.0))
    g.add_node(1, pos=(20.0, 0.0))
    g.add_node(2, pos=(23.0, 0.0))
    g.add_node(3, pos=(45.0, 0.0))
    g.add_edge(0, 1, distance=20.0, edge_id=0)
    g.add_edge(2, 3, distance=22.0, edge_id=1)
    env = Environment(
        environment_name="nonuniform_dv",
        place_bin_size=5.0,
        track_graph=g,
        edge_order=[(0, 1), (2, 3)],
        edge_spacing=10.0,
    )
    position_1d = np.concatenate(
        [np.linspace(0.0, 20.0, 60), np.linspace(23.0, 45.0, 60)]
    )
    return env.fit_place_grid(position_1d, infer_track_interior=True)


def _make_connected_nonuniform_dv_env():
    """The same two segments joined at a node: one component whose 4 bins of
    5.0 and 5 bins of 4.4 diffuse into each other, so the kernel columns
    depend on the bin volumes (on the two-component track each component's
    bins are equal and the volumes cancel from its normalized columns)."""
    g = nx.Graph()
    g.add_node(0, pos=(0.0, 0.0))
    g.add_node(1, pos=(20.0, 0.0))
    g.add_node(2, pos=(42.0, 0.0))
    g.add_edge(0, 1, distance=20.0, edge_id=0)
    g.add_edge(1, 2, distance=22.0, edge_id=1)
    env = Environment(
        environment_name="connected_nonuniform_dv",
        place_bin_size=5.0,
        track_graph=g,
        edge_order=[(0, 1), (1, 2)],
        edge_spacing=0.0,
    )
    return env.fit_place_grid(np.linspace(0.0, 42.0, 120), infer_track_interior=True)


@pytest.mark.parametrize(
    ("make_env", "segments"),
    [
        (_make_nonuniform_dv_env, ((0.5, 19.5), (23.5, 44.5))),
        (_make_connected_nonuniform_dv_env, ((0.5, 19.5), (20.5, 41.5))),
    ],
    ids=["two_components", "connected"],
)
def test_nonuniform_dv_log_likelihood_matches_hand_computation(make_env, segments):
    """Absolute non-local log-likelihood on a NON-UNIFORM ``dV`` grid.

    ``dV`` enters the fit twice -- the occupancy ``pi = H O / (sum w_pos * dV)`` and
    the intensity scale ``mean_rate / (sum_i w_i * dV * pi)`` -- and the two
    cancel, so dropping both is invisible. Dropping it from only one rescales
    the intensity by ``dV`` per bin, which a uniform grid (``dV == 1``, as in
    :func:`test_absolute_log_likelihood_small_fixture`) cannot detect. Here ``dV``
    is 5.0 on one segment and 4.4 on the other, so ``bin_sizes`` must equal the
    geometric bin widths and the predicted log-likelihood must match the
    independent hand computation. On the connected track it also pins the
    heat kernel's columns across bins of unequal width.
    """
    env = make_env()
    _, node_order, bin_sizes = environment_graph(env)
    bin_sizes = np.asarray(bin_sizes)
    n_bins = node_order.shape[0]
    is_interior = env.is_track_interior_.ravel()
    # Independent geometric bin widths straight from the environment grid.
    independent_widths = np.diff(env.place_bin_edges_.ravel())[is_interior]

    assert np.ptp(bin_sizes) > 0.0, "fixture must have non-uniform dV"
    assert np.allclose(bin_sizes, independent_widths, **FLOAT64_ROUNDING), (
        "bin_sizes must carry the true non-uniform geometry, not a dropped-to-1.0 dV"
    )

    # Weighted encoding on the track (2D position on y = 0).
    n_pos = 200
    position_time = np.linspace(0.0, 1.0, n_pos)
    x = np.concatenate(
        [
            np.linspace(*segments[0], n_pos // 2),
            np.linspace(*segments[1], n_pos - n_pos // 2),
        ]
    )
    position = np.column_stack([x, np.zeros_like(x)])
    rng = np.random.default_rng(11)
    weights = 0.5 + np.linspace(0.0, 1.0, n_pos)  # smooth, strictly positive
    enc_t = np.sort(rng.choice(position_time, 40, replace=False))  # on samples
    enc_f = rng.standard_normal((enc_t.size, 2)).astype(np.float32)
    dec_t = np.sort(rng.uniform(0.0, 1.0, 6))
    dec_f = rng.standard_normal((dec_t.size, 2)).astype(np.float32)
    time_edges = np.linspace(0.0, 1.0, 5)
    position_std = waveform_std = 6.0
    enc = fit_clusterless_diffusion_encoding_model(
        jnp.asarray(position_time),
        jnp.asarray(position),
        [jnp.asarray(enc_t)],
        [jnp.asarray(enc_f)],
        env,
        position_std=position_std,
        waveform_std=waveform_std,
        weights=weights,
        heat_kernel_rank=n_bins,  # full basis for exact hand math
        disable_progress_bar=True,
    )
    reference = training_mark_references(
        position_time, [enc_t], [enc_f], waveform_std, weights
    )
    ll = np.asarray(
        predict_clusterless_diffusion_log_likelihood(
            position_time,
            position,
            [jnp.asarray(dec_t)],
            [jnp.asarray(dec_f)],
            time_edges=jnp.asarray(time_edges),
            is_local=False,
            mark_reference=reference,
            **enc,
        )
    )
    expected, _ = _hand_log_likelihood(
        env,
        position_time,
        position,
        weights,
        enc_t,
        enc_f,
        dec_t,
        dec_f,
        time_edges,
        position_std,
        waveform_std,
        reference[0],
    )

    assert ll.shape == expected.shape == (len(time_edges) - 1, n_bins)
    # Measured max|diff| 2.0e-6 (two components) and 3.1e-6 (connected) at
    # |ll| ~ 22; a 2% dV mis-scale is ~2e-2 nats.
    assert np.allclose(ll, expected, **FLOAT32_ROUNDING), (
        f"non-uniform-dV log-likelihood mismatch: "
        f"max|diff|={np.abs(ll - expected).max():.3e}"
    )


def test_encoding_spikes_are_bin_sorted_and_legacy_unsorted_models_still_predict(
    reduction_path,
):
    """Fit stores bin-sorted encoding spikes; older unsorted models agree.

    The segmented scan requires the sorted ids that predict re-sorts legacy
    models into; CPU's sequential scatter does not.
    """
    s = _sim(seed=4)
    encoding = _fit(s)
    for bins in encoding["encoding_bin_indices"]:
        assert np.all(np.diff(np.asarray(bins)) >= 0)
    legacy = dict(encoding)
    rng = np.random.default_rng(3)
    orders = [rng.permutation(len(bins)) for bins in encoding["encoding_bin_indices"]]
    for key in ("encoding_bin_indices", "encoding_marks", "encoding_weights"):
        legacy[key] = [
            np.asarray(array)[order]
            for array, order in zip(encoding[key], orders, strict=True)
        ]
    for is_local in (False, True):
        np.testing.assert_allclose(
            _predict(s, legacy, is_local=is_local),
            _predict(s, encoding, is_local=is_local),
            **FLOAT32_ROUNDING,
        )


def test_uniform_rate_is_recovered_under_sparse_tracking():
    """A uniform-rate electrode tracked 2 bins per sample has a uniform ground process.

    Exposure sits at each tracking sample's bin, so each encoding spike must be
    split between its bracketing samples' bins (the encoding support's event
    rule), not placed at its interpolated position in a bin the samples skip.
    """
    time, position, spike_times, env = simulate_sparse_uniform_tracking(rate=40.0)
    rng = np.random.default_rng(0)
    marks = [rng.normal(0.0, 30.0, (len(spike_times[0]), 4)).astype(np.float32)]
    encoding = fit_clusterless_diffusion_encoding_model(
        time,
        position,
        spike_times,
        marks,
        env,
        position_std=2.5,
        waveform_std=WAVEFORM_STD,
        disable_progress_bar=True,
    )
    ground = np.asarray(encoding["summed_ground_process_intensity"])
    assert np.max(np.abs(ground / 40.0 - 1.0)) < RATE_RECOVERY_RTOL
    # Splitting conserves each spike's weight.
    np.testing.assert_allclose(
        np.sum(encoding["encoding_weights"][0]),
        len(spike_times[0]),
        rtol=SPLIT_WEIGHT_RTOL,
    )


def test_occupancy_spreads_to_uniform_density_across_unequal_bins():
    """With a bandwidth far wider than the track, the fitted occupancy density
    is the same over 2.0 cm and 1.05 cm bins, wherever the animal was."""
    env = make_two_width_env()
    position_time = np.linspace(0.0, 10.0, 1001)
    position = np.linspace(10.0, 50.0, position_time.size)[:, None]  # wide bins
    rng = np.random.default_rng(0)
    spike_times = np.sort(rng.uniform(0.0, 10.0, 20))

    encoding = fit_clusterless_diffusion_encoding_model(
        position_time,
        position,
        [spike_times],
        [rng.standard_normal((spike_times.size, 2))],
        env,
        position_std=2000.0,
        waveform_std=WAVEFORM_STD,
        disable_progress_bar=True,
    )

    _, _, bin_sizes = environment_graph(env)
    narrow = bin_sizes < 1.5
    occupancy = encoding["occupancy"]
    np.testing.assert_allclose(
        occupancy[narrow].mean() / occupancy[~narrow].mean(),
        1.0,
        atol=OCCUPANCY_DENSITY_RATIO_ATOL,
    )


def test_encoding_model_without_its_diffusion_operator_asks_for_a_refit():
    """A model fitted before encoding models recorded their diffusion operator
    holds occupancy and intensities from an earlier operator; predict rebuilds
    the kernel from the environment, so decoding it would mix the two."""
    s = _sim(seed=0)
    encoding = _fit(s)
    assert encoding["diffusion_operator"] == DIFFUSION_OPERATOR
    del encoding["diffusion_operator"]

    with pytest.raises(ValidationError, match="diffusion operator") as error:
        _predict(s, encoding)
    assert "Refit the model" in str(error.value)


@pytest.mark.parametrize(
    "make_env", [make_w_track_env, make_two_width_env], ids=["w_track", "two_widths"]
)
def test_kernel_columns_are_the_mass_kernel_on_unequal_bins(make_env):
    """Each spatial kernel column is the diffusion of a unit mass under
    ``dp/dt = -(D - C) M^-1 p``, at the default bandwidth, on tracks whose bins
    differ in width: an independent float64 ``expm`` of that operator, cut
    below ``FIELD_RESOLUTION`` of its peak and normalized like the columns,
    matches the float32 columns to 1e-5 of each column's peak."""
    env = make_env()
    graph, _, bin_sizes = environment_graph(env)
    assert np.ptp(bin_sizes) > 0.05
    n_bins = bin_sizes.size
    position_std = float(np.sqrt(12.5))
    conductance = np.zeros((n_bins, n_bins))
    for u, v, data in graph.edges(data=True):
        conductance[u, v] = conductance[v, u] = data["conductance"]
    mass_operator = (np.diag(conductance.sum(axis=1)) - conductance) / bin_sizes
    expected = scipy.linalg.expm(-(position_std**2) / 2.0 * mass_operator)
    expected = np.where(
        expected >= FIELD_RESOLUTION * expected.max(axis=0), expected, 0.0
    )
    expected = expected / expected.sum(axis=0)

    columns = np.asarray(
        spatial_kernel_columns(env, n_bins, position_std, np.arange(n_bins)),
        dtype=float,
    )

    error_of_peak = np.abs(columns - expected) / expected.max(axis=0)
    np.testing.assert_array_less(error_of_peak, 1e-5)
