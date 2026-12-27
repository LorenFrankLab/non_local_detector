"""The mark-mixture likelihoods cap each component's rate at its training maximum.

A component's log-rate map is a basis expansion; at positions the fit never
saw (an unvisited region inside the environment) it can extrapolate far above
any rate the data supported. The fit stores, per component, the largest fitted
rate over the position cells with training exposure, and every rate the model
reports (the bin-center maps and the Local state's rates at the animal's
position) is clamped to it, as are the held-out rates that choose the probe
mixture's EM iteration count.
"""

import sys

import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector.environment import Environment
from non_local_detector.likelihoods.clusterless_mark_glm import (
    fit_clusterless_mark_glm_encoding_model,
    predict_clusterless_mark_glm_log_likelihood,
)
from non_local_detector.likelihoods.clusterless_probe_mixture import (
    fit_clusterless_probe_mixture_encoding_model,
    predict_clusterless_probe_mixture_log_likelihood,
)
from non_local_detector.likelihoods.sorted_spikes_glm import (
    MIN_TRAINING_CELL_WEIGHT,
    RATE_EPS_HZ,
    capped_rates,
    glm_rates,
    make_spline_predict_matrix,
    training_rate_caps,
)
from tests.conftest import FLOAT32_RELATIVE, FLOAT32_ROUNDING
from tests.likelihoods.conftest import training_mark_references

DT = 0.004
HOLE = (18.0, 42.0)  # the unvisited square, in cm, on both axes

# The caps are means or maxima over the fit's position cells, which average
# the log rate's variation within a cell (1/16 of the knot spacing).
FIT_CELL_LOG_RATE_VARIATION = 0.1
# Fits with and without a 1e-6 weight inside the square differ by its exposure.
SMALL_WEIGHT_CAP_RTOL = 0.02
# The inner validation fit and the public-API first-block fit are separate
# fits, not one computation rounded twice.
SEPARATE_FIT_RTOL = 1e-3

ALGORITHMS = {
    "clusterless_mark_glm": (
        fit_clusterless_mark_glm_encoding_model,
        predict_clusterless_mark_glm_log_likelihood,
        {},
    ),
    "clusterless_probe_mixture": (
        fit_clusterless_probe_mixture_encoding_model,
        predict_clusterless_probe_mixture_log_likelihood,
        # The ridge alone: these tests need rates far above the cap in the
        # unvisited square, which the default smoothness prior prevents.
        {
            "n_em_iterations": 2,
            "em_validation_blocks": 0,
            "log_rate_smoothness_length": None,
        },
    ),
}


def _in_hole(position: np.ndarray) -> np.ndarray:
    return np.all((position > HOLE[0]) & (position < HOLE[1]), axis=1)


def _walk_around_a_hole(rng: np.random.Generator, n_samples: int) -> np.ndarray:
    """A smooth random walk in a 60 cm box that never enters the central square."""
    position = np.empty((n_samples, 2))
    current = np.array([5.0, 5.0])
    velocity = np.zeros(2)
    for sample in range(n_samples):
        velocity = 0.9 * velocity + rng.normal(0.0, 0.6, 2)
        proposal = current + velocity
        for dim in range(2):
            if not 1.0 < proposal[dim] < 59.0:
                velocity[dim] *= -1.0
                proposal[dim] = current[dim] + velocity[dim]
        if _in_hole(proposal[None])[0]:
            velocity *= -1.0
            proposal = current + velocity
            if _in_hole(proposal[None])[0]:
                proposal = current
        current = proposal
        position[sample] = current
    return position


def _spikes_rising_toward_the_hole(
    rng: np.random.Generator, time: np.ndarray, position: np.ndarray
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """One tetrode with two units whose rates rise steeply toward the square,
    one of them sparse. Returns its spike times and marks."""
    outside = np.maximum(np.maximum(HOLE[0] - position, position - HOLE[1]), 0.0)
    ramp = np.exp(-np.linalg.norm(outside, axis=1) / 3.0)
    unit_times, unit_marks = [], []
    for mark_mean, peak in ((100.0, 60.0), (60.0, 4.0)):
        is_spike = rng.random(time.size) < (0.2 + peak * ramp) * DT
        unit_times.append(time[is_spike] + rng.uniform(-DT / 2, DT / 2, is_spike.sum()))
        unit_marks.append(mark_mean + 4.0 * rng.standard_normal((is_spike.sum(), 4)))
    order = np.argsort(np.concatenate(unit_times))
    return [np.concatenate(unit_times)[order]], [np.concatenate(unit_marks)[order]]


def _uncapped_rates(encoding: dict, position: np.ndarray) -> np.ndarray:
    """Electrode 0's fitted rates at ``position``, unclamped.

    Shape (n_positions, n_components), in Hz.
    """
    return np.asarray(
        glm_rates(
            make_spline_predict_matrix(encoding["emission_design_info"], position),
            np.asarray(encoding["rate_coefficients"][0]),
        )
    )


@pytest.fixture(scope="module")
def hole_recording():
    """The animal walks around the square for 30,000 samples, then stays
    inside it, without a spike, for as many."""
    n_block = 30_000
    rng = np.random.default_rng(2)
    time = np.arange(2 * n_block) * DT
    around = _walk_around_a_hole(rng, n_block)
    inside = 30.0 + 8.0 * np.column_stack(
        [
            np.sin(2 * np.pi * time[:n_block] / 7.0),
            np.cos(2 * np.pi * time[:n_block] / 11.0),
        ]
    )
    assert np.all(_in_hole(inside))
    position = np.concatenate([around, inside])
    spike_times, features = _spikes_rising_toward_the_hole(rng, time[:n_block], around)
    environment = Environment(
        place_bin_size=3.0, position_range=((0, 60), (0, 60))
    ).fit_place_grid(position, infer_track_interior=False)
    return {
        "time": time,
        "position": position,
        "spike_times": spike_times,
        "features": features,
        "environment": environment,
        "inside": inside,
        "is_around": np.arange(time.size) < n_block,
    }


@pytest.fixture(scope="module", params=sorted(ALGORITHMS))
def hole_fit(request, hole_recording):
    """A fit to the walk around the unvisited square.

    A weak log-rate prior lets the basis carry the units' rise toward the
    square into it, far above any rate on the trajectory.
    """
    fit, predict, fit_kwargs = ALGORITHMS[request.param]
    is_around = hole_recording["is_around"]
    time = hole_recording["time"][is_around]
    position = hole_recording["position"][is_around]
    spike_times = hole_recording["spike_times"]
    features = hole_recording["features"]
    environment = Environment(
        place_bin_size=3.0, position_range=((0, 60), (0, 60))
    ).fit_place_grid(position, infer_track_interior=False)
    encoding = fit(
        time,
        position,
        spike_times,
        features,
        environment,
        log_rate_prior_std=10.0,
        disable_progress_bar=True,
        **fit_kwargs,
    )
    centers = environment.place_bin_centers_[environment.is_track_interior_.ravel()]
    return {
        "fit": lambda *a, **k: fit(
            *a, log_rate_prior_std=10.0, disable_progress_bar=True, **fit_kwargs, **k
        ),
        "environment": environment,
        "predict": predict,
        "time": time,
        "position": position,
        "spike_times": spike_times,
        "features": features,
        "encoding": encoding,
        "centers": centers,
        # (n_interior_bins, n_components)
        "uncapped_log_rates": np.log(_uncapped_rates(encoding, centers)),
        "mark_reference": training_mark_references(time, spike_times, features, 1.0),
    }


def _without_caps(encoding: dict) -> dict:
    """``encoding`` as a model stored before fits kept caps."""
    return {key: value for key, value in encoding.items() if key != "rate_caps"}


def _dwell(hole_fit, columns):
    """The animal sits at the given bin centers for whole decoding bins.

    Returns position_time, position, time_edges (only even rows are dwells),
    spike_times and features (three training spikes per dwell).
    """
    rng = np.random.default_rng(1)
    samples_per_dwell = 20
    position = np.repeat(hole_fit["centers"][columns], samples_per_dwell, axis=0)
    position_time = 500.0 + np.arange(len(position)) * DT
    dwell_start = position_time[::samples_per_dwell]
    time_edges = np.empty(2 * len(columns))
    time_edges[0::2] = dwell_start + 2 * DT
    time_edges[1::2] = dwell_start + (samples_per_dwell - 3) * DT
    spike_times = [
        np.sort(
            np.concatenate(
                [
                    rng.uniform(lo, hi, 3)
                    for lo, hi in zip(time_edges[0::2], time_edges[1::2], strict=True)
                ]
            )
        )
    ]
    features = [np.asarray(hole_fit["features"][0][: spike_times[0].size])]
    return position_time, position, time_edges, spike_times, features


def _predict(hole_fit, encoding, position_time, position, time_edges, spikes, marks):
    return [
        np.asarray(
            hole_fit["predict"](
                position_time,
                position,
                spikes,
                marks,
                time_edges=time_edges,
                mark_reference=hole_fit["mark_reference"],
                is_local=is_local,
                **encoding,
            )
        )
        for is_local in (False, True)
    ]


def test_cap_binds_in_the_unvisited_region_only(hole_fit):
    encoding = hole_fit["encoding"]
    caps = np.log(np.asarray(encoding["rate_caps"][0]))
    uncapped = hole_fit["uncapped_log_rates"]
    hole = _in_hole(hole_fit["centers"])
    assert caps.shape == (uncapped.shape[1],)

    # The basis extrapolates into the unvisited square, beyond 10x the cap.
    assert np.max(uncapped[hole] - caps) > np.log(10.0)

    # The stored maps are clamped at the cap: they are the cap inside the
    # square and the fitted rates, bit for bit, wherever the cap does not bind.
    stored = np.asarray(encoding["log_rate_maps"][0])
    binds = uncapped > caps
    np.testing.assert_array_equal(
        stored[binds], np.broadcast_to(caps, stored.shape)[binds]
    )
    np.testing.assert_array_equal(stored[~binds], uncapped[~binds])
    np.testing.assert_allclose(
        encoding["summed_ground_process_intensity"],
        np.exp(stored.astype(float)).sum(axis=1),
        **FLOAT32_RELATIVE,
    )

    # On the training trajectory the cap binds only by the rate's variation
    # within one fit cell (1/16 of the knot spacing), which the cap's fit-cell
    # means average over: measured 0.067 nats on these steep, weakly
    # regularized maps, against more than log(10) inside the square.
    trajectory = np.log(_uncapped_rates(encoding, hole_fit["position"]))
    assert np.max(trajectory - caps) < FIT_CELL_LOG_RATE_VARIATION


def test_local_state_uses_the_capped_rates(hole_fit):
    """Dwelling at a bin center, the Local likelihood equals that bin's non-local
    one, also where the cap binds."""
    binding_columns = np.argsort(
        np.max(
            hole_fit["uncapped_log_rates"]
            - np.log(hole_fit["encoding"]["rate_caps"][0]),
            axis=1,
        )
    )[-4:]
    visited_columns = np.flatnonzero(~_in_hole(hole_fit["centers"]))[:4]
    columns = np.concatenate([binding_columns, visited_columns])
    position_time, position, time_edges, spikes, marks = _dwell(hole_fit, columns)
    nonlocal_ll, local_ll = _predict(
        hole_fit,
        hole_fit["encoding"],
        position_time,
        position,
        time_edges,
        spikes,
        marks,
    )
    dwell_rows = np.arange(0, len(time_edges) - 1, 2)
    np.testing.assert_allclose(
        local_ll[dwell_rows, 0], nonlocal_ll[dwell_rows, columns], **FLOAT32_ROUNDING
    )


def test_caps_that_bind_nowhere_change_no_prediction(hole_fit):
    encoding = hole_fit["encoding"]
    position_time, position, time_edges, spikes, marks = _dwell(
        hole_fit, np.arange(0, len(hole_fit["centers"]), 25)
    )
    unbound = dict(
        encoding,
        rate_caps=[np.full_like(np.asarray(encoding["rate_caps"][0]), np.inf)],
    )
    without = _without_caps(encoding)
    for capped, uncapped in zip(
        _predict(hole_fit, unbound, position_time, position, time_edges, spikes, marks),
        _predict(hole_fit, without, position_time, position, time_edges, spikes, marks),
        strict=True,
    ):
        np.testing.assert_array_equal(capped, uncapped)


def test_model_without_caps_is_not_clamped(hole_fit):
    """An encoding model fit before caps were stored decodes with its unclamped
    rates, at the Local state too."""
    uncapped = hole_fit["uncapped_log_rates"]
    old = dict(
        _without_caps(hole_fit["encoding"]),
        log_rate_maps=[uncapped.astype(np.float32)],
        summed_ground_process_intensity=np.exp(uncapped).sum(axis=1, dtype=np.float32),
    )
    column = int(
        np.argmax(
            np.max(uncapped - np.log(hole_fit["encoding"]["rate_caps"][0]), axis=1)
        )
    )
    position_time, position, time_edges, spikes, marks = _dwell(
        hole_fit, np.array([column])
    )
    nonlocal_ll, local_ll = _predict(
        hole_fit, old, position_time, position, time_edges, spikes, marks
    )
    np.testing.assert_allclose(
        local_ll[0, 0], nonlocal_ll[0, column], **FLOAT32_ROUNDING
    )
    capped_nonlocal, _ = _predict(
        hole_fit,
        hole_fit["encoding"],
        position_time,
        position,
        time_edges,
        spikes,
        marks,
    )
    # The extrapolated rate's expected count makes the unclamped bin far less likely.
    assert nonlocal_ll[0, column] < capped_nonlocal[0, column] - 1.0


@pytest.mark.filterwarnings("ignore:.*no effective encoding spikes")
def test_each_electrode_gets_its_own_caps(hole_fit):
    """Caps follow each electrode's components, with None for a zero-rate one,
    and the Local state clamps every electrode with its own caps."""
    spikes, marks = hole_fit["spike_times"][0], hole_fit["features"][0]
    dense = marks[:, 0] > 80.0  # the dense unit's spikes alone
    spike_times = [spikes, np.zeros(0), spikes[dense]]
    features = [marks, np.zeros((0, 4)), marks[dense]]
    encoding = hole_fit["fit"](
        hole_fit["time"],
        hole_fit["position"],
        spike_times,
        features,
        hole_fit["environment"],
    )
    caps = encoding["rate_caps"]
    assert caps[1] is None
    for electrode in (0, 2):
        n_components = np.asarray(encoding["rate_coefficients"][electrode]).shape[0]
        assert np.shape(caps[electrode]) == (n_components,)
        assert np.all(
            np.asarray(encoding["log_rate_maps"][electrode])
            <= np.log(np.asarray(caps[electrode]))
        )
    multi = dict(
        hole_fit,
        spike_times=spike_times,
        features=features,
        mark_reference=training_mark_references(
            hole_fit["time"], spike_times, features, 1.0
        ),
    )
    binding = _in_hole(hole_fit["centers"])
    columns = np.flatnonzero(binding)[:: max(1, binding.sum() // 4)]
    position_time, position, time_edges, _, _ = _dwell(hole_fit, columns)
    rng = np.random.default_rng(3)
    dwell_spikes = [
        np.sort(rng.uniform(time_edges[0], time_edges[-1], n)) for n in (12, 0, 12)
    ]
    dwell_marks = [features[0][:12], np.zeros((0, 4)), features[2][:12]]
    nonlocal_ll, local_ll = _predict(
        multi, encoding, position_time, position, time_edges, dwell_spikes, dwell_marks
    )
    dwell_rows = np.arange(0, len(time_edges) - 1, 2)
    np.testing.assert_allclose(
        local_ll[dwell_rows, 0], nonlocal_ll[dwell_rows, columns], **FLOAT32_ROUNDING
    )


def test_cap_changes_no_rate_at_a_training_cell():
    """The cap is the largest training-cell rate itself, so clamping at it
    returns every training-cell rate bit for bit, each map's maximum included.
    A training cell is one whose samples carry at least half a sample of
    weight, in units of the largest sample weight.
    """
    rng = np.random.default_rng(0)
    cell_rates = np.exp(
        rng.uniform(np.log(1e-3), np.log(5e3), size=(400, 64)), dtype=np.float32
    )
    # A quarter of the cells have no weight, a quarter less than half a sample.
    cell_weight = np.concatenate(
        [np.zeros(100), rng.uniform(1e-9, 0.49, 100), [0.5], rng.uniform(0.5, 40, 199)]
    )
    trained = cell_weight >= MIN_TRAINING_CELL_WEIGHT
    assert trained.sum() == 200
    caps = training_rate_caps(cell_rates, cell_weight)
    np.testing.assert_array_equal(caps, cell_rates[trained].max(axis=0))

    clamped = np.asarray(capped_rates(jnp.asarray(cell_rates), jnp.asarray(caps)))
    np.testing.assert_array_equal(clamped[trained], cell_rates[trained])
    # The other cells are clamped, and some of their rates exceed the cap.
    np.testing.assert_array_equal(clamped, np.minimum(cell_rates, caps))
    assert np.any(cell_rates[~trained] > caps)

    # Without a training cell the cap is the floor every rate has.
    np.testing.assert_array_equal(
        training_rate_caps(cell_rates, np.zeros(400)),
        np.full(64, RATE_EPS_HZ, dtype=np.float32),
    )


@pytest.mark.parametrize("algorithm", sorted(ALGORITHMS))
def test_near_zero_weight_does_not_make_a_training_position(algorithm, hole_recording):
    """Positions the fit saw only at near-zero weight, as a posterior-weighted
    refit gives them, do not raise the cap: it stays that of the fit that never
    saw them."""
    recording = hole_recording
    fit, _, fit_kwargs = ALGORITHMS[algorithm]
    caps = [
        np.asarray(
            fit(
                recording["time"],
                recording["position"],
                recording["spike_times"],
                recording["features"],
                recording["environment"],
                weights=np.where(recording["is_around"], 1.0, weight_inside),
                log_rate_prior_std=10.0,
                disable_progress_bar=True,
                **fit_kwargs,
            )["rate_caps"][0]
        )
        for weight_inside in (0.0, 1e-6)
    ]
    # The fits differ by the little exposure inside the square (under 1% here).
    np.testing.assert_allclose(caps[1], caps[0], rtol=SMALL_WEIGHT_CAP_RTOL)


def test_training_positions_do_not_depend_on_the_weights_scale(hole_fit):
    """Multiplying every weight by one constant keeps the same training
    positions: weights that sum to 1 still cap each map at its largest rate on
    the training trajectory, not at the floor."""
    n_samples = hole_fit["time"].size
    encoding = hole_fit["fit"](
        hole_fit["time"],
        hole_fit["position"],
        hole_fit["spike_times"],
        hole_fit["features"],
        hole_fit["environment"],
        weights=np.full(n_samples, 1.0 / n_samples),
    )
    caps = np.asarray(encoding["rate_caps"][0])
    trajectory_peak = _uncapped_rates(encoding, hole_fit["position"]).max(axis=0)
    # The caps are maxima over the fit's position cells, which average the
    # rate's variation within a cell, as on the unweighted trajectory above.
    np.testing.assert_allclose(
        np.log(caps), np.log(trajectory_peak), atol=FIT_CELL_LOG_RATE_VARIATION
    )


def test_inner_validation_scores_the_capped_rates(hole_recording):
    """The held-out score that picks the probe mixture's EM iteration count is
    of the rates prediction uses: each map clamped at its training maximum.

    The animal walks around the square for the first validation block and
    stays inside it, without a spike, for the second. Scoring the second block
    under the first block's fit is then minus its expected spike count (the
    spikeless first-block-held-out fit has no rate maps to score).
    """
    recording = hole_recording
    inside = recording["inside"]

    def fit(**kwargs):
        return fit_clusterless_probe_mixture_encoding_model(
            recording["time"],
            recording["position"],
            recording["spike_times"],
            recording["features"],
            recording["environment"],
            log_rate_prior_std=10.0,
            # The ridge alone, so that the maps rise far above their caps.
            log_rate_smoothness_length=None,
            disable_progress_bar=True,
            **kwargs,
        )

    validation_score = fit(n_em_iterations=1, em_validation_blocks=2)["em_diagnostics"][
        "validation_log_likelihood"
    ][0]

    # The first block's fit, from the public API, and its expected count over
    # the second block's trajectory.
    first_block = fit(
        weights=recording["is_around"].astype(float),
        n_em_iterations=0,
        em_validation_blocks=0,
    )
    rates = _uncapped_rates(first_block, inside)
    capped_count = DT * np.minimum(rates, first_block["rate_caps"][0]).sum()
    # Inside the square the maps extrapolate several times above their caps.
    assert DT * rates.sum() > 3.0 * capped_count
    # No held-out spike, so the score per spike is the score.
    np.testing.assert_allclose(validation_score, -capped_count, rtol=SEPARATE_FIT_RTOL)


def test_model_checking_rates_are_capped(hole_fit):
    """The model-checking adapters report the rates predict scores: at the bin
    centers, the stored clamped maps, also inside the unvisited square."""
    module = sys.modules[hole_fit["predict"].__module__]
    encoding, centers = hole_fit["encoding"], hole_fit["centers"]
    stored = np.asarray(encoding["log_rate_maps"][0])
    assert np.any(hole_fit["uncapped_log_rates"] > stored + np.log(10.0))
    np.testing.assert_allclose(
        module.electrode_component_log_rates(encoding, 0, centers),
        stored,
        **FLOAT32_ROUNDING,
    )
    np.testing.assert_allclose(
        module.electrode_ground_intensity(encoding, 0, centers),
        encoding["summed_ground_process_intensity"],
        **FLOAT32_RELATIVE,
    )
