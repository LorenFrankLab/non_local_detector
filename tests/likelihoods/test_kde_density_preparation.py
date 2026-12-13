"""True KDE densities share only immutable, bounded prediction preparation."""

import jax.numpy as jnp
import numpy as np
import pytest

import non_local_detector.likelihoods.clusterless_kde as clusterless_kde_module
import non_local_detector.likelihoods.common.kernel_density as kde_module
from non_local_detector.environment import Environment
from non_local_detector.likelihoods import (
    common,
    fit_clusterless_kde_encoding_model,
    fit_sorted_spikes_kde_encoding_model,
    predict_clusterless_kde_log_likelihood,
    predict_sorted_spikes_kde_log_likelihood,
)
from non_local_detector.likelihoods.common import spike_rows
from non_local_detector.likelihoods.mark_reference import fit_mark_references
from non_local_detector.time_edges import _DecodeTimeGrid


def test_local_density_preparation_reuses_geometry_and_invalidates_model_leaves(
    monkeypatch,
):
    time = np.arange(5.0)
    position = np.arange(5.0)[:, None]
    environment = Environment(place_bin_size=1.0).fit_place_grid(position)
    model = common.KDEModel(std=1.0).fit(jnp.asarray(position))
    grid = _DecodeTimeGrid(np.arange(5.0))
    order = common.SpikeTimeOrder()
    interpolations, densities = [], []
    original_position = common.get_position_at_time
    original_density = common.kde_log_density

    def interpolate(*args, **kwargs):
        interpolations.append(1)
        return original_position(*args, **kwargs)

    def density(*args, **kwargs):
        densities.append(1)
        return original_density(*args, **kwargs)

    monkeypatch.setattr(kde_module, "get_position_at_time", interpolate)
    monkeypatch.setattr(kde_module, "kde_log_density", density)

    def prepare(active_order=order, start=0, stop=4):
        return common.prepare_kde_local_inputs(
            model, time, position, environment, grid, start, stop, active_order
        )

    first_points, first_density = prepare()
    second_points, second_density = prepare()
    assert first_points is second_points
    assert first_density is second_density
    assert len(interpolations) == len(densities) == 1
    model.weights_ = jnp.asarray([1.0, 0.0, 0.0, 0.0, 0.0])
    _, updated_density = prepare()
    assert len(interpolations) == 1
    assert len(densities) == 2
    assert not np.allclose(updated_density, first_density)
    prepare(start=1, stop=4)
    prepare(common.SpikeTimeOrder())
    assert len(interpolations) == 3
    assert len(densities) == 4


def test_prediction_density_preparation_respects_its_byte_budget(monkeypatch):
    monkeypatch.setattr(spike_rows, "_KDE_PREPARATION_BYTES", 64)
    order = common.SpikeTimeOrder()
    sources = [object() for _ in range(20)]
    for source in sources:
        order.memo_kde("density", (source,), lambda: jnp.zeros(8, jnp.float32))
        assert order._kde_prepared_bytes <= 64
    assert len(order._kde_prepared) <= 2


def test_replaced_fitted_leaves_are_included_in_the_preparation_budget(monkeypatch):
    monkeypatch.setattr(spike_rows, "_KDE_PREPARATION_BYTES", 128)
    model = common.KDEModel(std=1.0).fit(jnp.zeros((12, 1)))
    points = jnp.zeros((1, 1))
    order = common.SpikeTimeOrder()
    for number in range(5):
        model.weights_ = jnp.full(12, number + 1.0)
        common.prepared_kde_log_density(model, points, order)
        assert len(order._kde_prepared) <= 1
        assert order._kde_prepared_bytes <= 128
        retained_sources = sum(
            int(getattr(source, "nbytes", 0))
            for sources, _, _ in order._kde_prepared.values()
            for source in sources
        )
        assert retained_sources <= order._kde_prepared_bytes


def test_prepared_batched_densities_recompute_after_a_block_size_change(
    monkeypatch,
):
    models = [common.KDEModel(std=1.0).fit(jnp.arange(5.0)[:, None]) for _ in range(2)]
    points = np.arange(3.0)[:, None]
    order = common.SpikeTimeOrder()
    calls = []
    original = kde_module.kde_log_densities

    def record(density_models, density_points):
        calls.append([model.block_size for model in density_models])
        return original(density_models, density_points)

    monkeypatch.setattr(kde_module, "kde_log_densities", record)
    first = common.prepared_kde_log_densities(models, points, order)
    assert common.prepared_kde_log_densities(models, points, order) is first
    models[0].block_size = 2
    common.prepared_kde_log_densities(models, points, order)
    assert calls == [[None, None], [2, None]]


@pytest.mark.parametrize("block_size", [None, 2])
def test_true_density_with_no_evaluation_points_is_empty(block_size):
    model = common.KDEModel(std=1.0, block_size=block_size).fit(jnp.zeros((3, 1)))
    assert common.kde_log_density(model, jnp.zeros((0, 1))).shape == (0,)


def test_kde_true_density_keeps_custom_prediction_and_unfitted_errors():
    class Custom(common.KDEModel):
        def predict_log(self, points):
            return jnp.full(points.shape[0], -17.0)

    model = Custom(std=1.0).fit(jnp.zeros((2, 1)))
    np.testing.assert_array_equal(
        common.kde_log_density(model, jnp.ones((3, 1))), -17.0
    )
    with pytest.raises(RuntimeError, match="not fitted"):
        common.kde_log_density(common.KDEModel(std=1.0), jnp.ones((3, 1)))


@pytest.mark.parametrize(
    ("fit", "predict", "clusterless"),
    [
        (
            fit_sorted_spikes_kde_encoding_model,
            predict_sorted_spikes_kde_log_likelihood,
            False,
        ),
        (
            fit_clusterless_kde_encoding_model,
            predict_clusterless_kde_log_likelihood,
            True,
        ),
    ],
)
def test_public_local_kde_paths_share_prediction_geometry(
    fit, predict, clusterless, monkeypatch
):
    time = np.arange(5.0)
    position = np.arange(5.0)[:, None]
    environment = Environment(place_bin_size=1.0).fit_place_grid(position)
    args = [time, position, [time], environment]
    options = {"position_std": 1.0, "disable_progress_bar": True}
    if clusterless:
        args.insert(3, [np.zeros((5, 1))])
        options["waveform_std"] = 1.0
    model = fit(*args, **options)
    if clusterless:
        model["mark_reference"] = fit_mark_references(args[3], kernel_scale=1.0)
    grid = _DecodeTimeGrid(np.arange(5.0))
    order = common.SpikeTimeOrder()
    interpolations = []
    original = common.get_position_at_time

    def interpolate(*args, **kwargs):
        interpolations.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(kde_module, "get_position_at_time", interpolate)
    decode_args = [time, position, [np.empty(0)]]
    if clusterless:
        decode_args.append([np.empty((0, 1))])
    kwargs = dict(
        time_edges=grid.edges,
        _time_grid=grid,
        _spike_time_order=order,
        is_local=True,
        **model,
    )
    first = predict(*decode_args, **kwargs)
    second = predict(*decode_args, **kwargs)
    np.testing.assert_array_equal(first, second)
    assert len(interpolations) == 1
    kwargs["_spike_time_order"] = common.SpikeTimeOrder()
    predict(*decode_args, **kwargs)
    assert len(interpolations) == 2


@pytest.mark.parametrize("is_local", [True, False])
def test_clusterless_prediction_evaluates_fitted_densities_in_its_block_size(
    is_local, monkeypatch
):
    """A block size given at predict also blocks the fitted occupancy and
    ground-process densities, without changing the stored models."""
    rng = np.random.default_rng(0)
    time = np.arange(0.0, 20.0, 0.01)
    position = (10.0 + 9.0 * np.sin(time))[:, None]
    environment = Environment(place_bin_size=1.0).fit_place_grid(position)
    spike_times = [np.sort(rng.uniform(0.0, 20.0, 200))]
    marks = [rng.normal(size=(200, 2))]
    model = fit_clusterless_kde_encoding_model(
        time,
        position,
        spike_times,
        marks,
        environment=environment,
        position_std=1.0,
        waveform_std=1.0,
        block_size=10_000,
        disable_progress_bar=True,
    )
    model["mark_reference"] = fit_mark_references(marks, kernel_scale=1.0)
    if not is_local:
        model["log_occupancy"] = None  # computed from the occupancy model
    blocks = []
    original = kde_module.kde_log_density

    def record(density_model, points):
        blocks.append(density_model.block_size)
        return original(density_model, points)

    original_batch = kde_module.kde_log_densities

    def record_batch(density_models, points):
        blocks.extend(density_model.block_size for density_model in density_models)
        return original_batch(density_models, points)

    monkeypatch.setattr(kde_module, "kde_log_density", record)
    monkeypatch.setattr(clusterless_kde_module, "kde_log_density", record)
    # The Local path evaluates the ground-process models together.
    monkeypatch.setattr(kde_module, "kde_log_densities", record_batch)
    edges = np.arange(0.0, 20.0 + 1e-9, 0.02)

    def predict(**settings):
        return np.asarray(
            predict_clusterless_kde_log_likelihood(
                time,
                position,
                spike_times,
                marks,
                time_edges=edges,
                is_local=is_local,
                **{**model, **settings},
            )
        )

    fitted = predict()
    assert set(blocks) == {10_000}
    blocks.clear()
    blocked = predict(block_size=7)
    assert set(blocks) == {7}
    assert model["occupancy_model"].block_size == 10_000
    assert {gpi.block_size for gpi in model["gpi_models"]} == {10_000}
    np.testing.assert_allclose(blocked, fitted, rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize("dtype", [np.int16, np.int32, np.int64])
def test_integer_samples_with_a_zero_weight_match_float_samples(dtype):
    """A zero-weight sample's 1D key is inf, which the samples' integer dtype
    cannot hold; the keys are kept in a floating dtype instead."""
    points = np.array([[0.0], [2.0], [5.5], [100.0]], dtype=np.float32)
    weights = np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32)
    samples = np.array([[1], [2], [3], [10]])
    expected = common.kde_log_density(
        common.KDEModel(std=1.0).fit(samples.astype(np.float32), weights), points
    )
    actual = common.kde_log_density(
        common.KDEModel(std=1.0).fit(samples.astype(dtype), weights), points
    )
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def _sorted_local_fit(n_dims, weighted, seed=0):
    """Three sorted units fitted on a 20 s random walk, and 300 decode rows."""
    rng = np.random.default_rng(seed)
    time = np.arange(0.0, 20.0, 0.01)
    position = np.abs(np.cumsum(rng.normal(0.0, 0.5, (time.size, n_dims)), axis=0))
    position = 100.0 - np.abs(100.0 - position % 200.0)
    environment = Environment(
        place_bin_size=5.0, position_range=((0.0, 100.0),) * n_dims
    ).fit_place_grid(position, infer_track_interior=False)
    spike_times = [
        np.sort(rng.uniform(0.0, 20.0, n_spikes)) for n_spikes in (40, 150, 400)
    ]
    model = fit_sorted_spikes_kde_encoding_model(
        time,
        position,
        spike_times,
        environment,
        weights=(position[:, 0] < 70.0).astype(float) if weighted else None,
        disable_progress_bar=True,
    )
    return model, time, position, spike_times, np.arange(301) * 0.01


def _record_unit_tile_builds(monkeypatch, n_units):
    """Count the units' group tile builds (not the occupancy model's)."""
    builds = []
    build = kde_module._GroupTiles.build

    def record_build(samples, *args, **kwargs):
        if len(samples) == n_units:
            builds.append(1)
        return build(samples, *args, **kwargs)

    monkeypatch.setattr(kde_module._GroupTiles, "build", record_build)
    return builds


def _predict_local_chunks(model, time, position, spike_times, edges, order):
    """Local rows in chunks of 64; a None ``order`` gives each chunk its own."""
    n_rows = edges.size - 1
    chunks = [slice(start, min(start + 64, n_rows)) for start in range(0, n_rows, 64)]
    return np.concatenate(
        [
            np.asarray(
                predict_sorted_spikes_kde_log_likelihood(
                    time,
                    position,
                    spike_times,
                    time_edges=edges,
                    is_local=True,
                    row_slice=rows,
                    _spike_time_order=order,
                    **model,
                )
            )
            for rows in chunks
        ]
    )


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("n_dims", [1, 2])
def test_local_sample_tiles_are_built_once_per_prediction(
    n_dims, weighted, monkeypatch
):
    """Chunks sharing a prediction's order reuse the units' sample tiles, with
    the same values as chunks that each build their own."""
    model, time, position, spike_times, edges = _sorted_local_fit(n_dims, weighted)
    builds = _record_unit_tile_builds(monkeypatch, len(spike_times))
    separate = _predict_local_chunks(model, time, position, spike_times, edges, None)
    assert len(builds) == 5
    builds.clear()
    shared = _predict_local_chunks(
        model, time, position, spike_times, edges, common.SpikeTimeOrder()
    )
    assert len(builds) == 1
    np.testing.assert_array_equal(shared, separate)


def test_local_sample_tiles_are_kept_per_encoding_model(monkeypatch):
    """Two encoding models predicted with one order each get their own tiles."""
    first, time, position, first_spikes, edges = _sorted_local_fit(1, False)
    rng = np.random.default_rng(1)
    second_spikes = [np.sort(rng.uniform(0.0, 20.0, s.size)) for s in first_spikes]
    second = fit_sorted_spikes_kde_encoding_model(
        time, position, second_spikes, first["environment"], disable_progress_bar=True
    )
    expected = [
        _predict_local_chunks(first, time, position, first_spikes, edges, None),
        _predict_local_chunks(second, time, position, second_spikes, edges, None),
    ]
    assert not np.array_equal(*expected)
    builds = _record_unit_tile_builds(monkeypatch, len(first_spikes))
    order = common.SpikeTimeOrder()
    for _ in range(2):
        np.testing.assert_array_equal(
            _predict_local_chunks(first, time, position, first_spikes, edges, order),
            expected[0],
        )
        np.testing.assert_array_equal(
            _predict_local_chunks(second, time, position, second_spikes, edges, order),
            expected[1],
        )
    assert len(builds) == 2
