"""Public performance modes preserve the original conditioned prediction."""

import numpy as np
import pytest

from non_local_detector import (
    DiscreteNonStationaryDiagonal,
    RandomWalk,
)
from non_local_detector.core import row_slice_aware
from non_local_detector.exceptions import ValidationError
from tests.conftest import FLOAT32_ROUNDING


@pytest.mark.parametrize("family", ["sorted", "clusterless"])
@pytest.mark.parametrize("representation", ["dense", "structured", "auto"])
def test_compact_prediction_matches_full_conditioning(
    checkpoint_recording, tmp_path, family, representation
):
    model, fit, predict = checkpoint_recording(family)
    model.fit(**fit)
    reference = model.predict(**predict, return_outputs="all")
    model.fit(**fit, transition_representation=representation)
    compact = model.predict(
        **predict,
        inference_mode="checkpointed",
        output_mode="compact",
        chunk_size=13,
        checkpoint_dir=tmp_path / "checkpoints",
        return_outputs=["filter", "predictive"],
    )
    assert "state_bins" not in compact.dims
    for name in [
        "acausal_state_probabilities",
        "causal_state_probabilities",
        "predictive_state_probabilities",
    ]:
        np.testing.assert_allclose(compact[name], reference[name], **FLOAT32_ROUNDING)
    for name in ["time", "time_bin_start", "time_bin_end", "is_missing"]:
        np.testing.assert_array_equal(compact[name], reference[name])
    np.testing.assert_allclose(
        compact.attrs["marginal_log_likelihoods"],
        reference.attrs["marginal_log_likelihoods"],
        **FLOAT32_ROUNDING,
    )


@pytest.mark.parametrize("family", ["sorted", "clusterless"])
def test_incremental_selected_rows_keep_entire_recording_context(
    checkpoint_recording, tmp_path, family
):
    model, fit, predict = checkpoint_recording(family)
    model.fit(**fit)
    reference = model.predict(**predict, return_outputs="all")
    model.fit(**fit, transition_representation="structured")
    result = model.predict(
        **predict,
        inference_mode="checkpointed",
        output_mode="spatial",
        result_path=tmp_path / "result",
        chunk_size=13,
        selected_intervals=[[0.1, 0.3], [1.1, 1.4]],
        return_outputs="all",
    )
    selected = reference.sel(time=result.time)
    for name in [
        "acausal_posterior",
        "causal_posterior",
        "predictive_posterior",
        "log_likelihood",
    ]:
        np.testing.assert_allclose(
            result[name].values, selected[name].values, **FLOAT32_ROUNDING
        )
    assert (tmp_path / "result" / "manifest.json").exists()
    assert result.attrs["conditioning"] == "whole_recording"
    loaded = model.load_results(tmp_path / "result")
    for name in result.data_vars:
        np.testing.assert_allclose(
            loaded[name].values, result[name].values, **FLOAT32_ROUNDING
        )
    assert loaded.indexes["state_bins"].equals(result.indexes["state_bins"])
    for name in [
        "time_bin_start",
        "time_bin_end",
        "time_bin_end_inclusive",
        "is_missing",
    ]:
        np.testing.assert_array_equal(loaded[name], result[name])


def _placed_prediction(model, predict, tmp_path, output_mode, budgets):
    """Checkpointed predict with ``(device, host)`` row budgets in chunks.

    Compact output keeps filtered and predicted rows, two chunks of bytes
    per kept chunk; spatial output with every output keeps likelihood rows.
    Returns the results and one chunk of rows' bytes.
    """
    from non_local_detector import checkpointed_inference

    chunk_bytes = 20 * int(model.state_space_.is_track_interior.sum()) * 4
    device_chunks, host_chunks = budgets
    extra = (
        {"result_path": tmp_path / f"{device_chunks}-{host_chunks}"}
        if output_mode == "spatial"
        else {}
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            checkpointed_inference,
            "default_device_cache_bytes",
            lambda nbytes: device_chunks * nbytes,
        )
        results = model.predict(
            **predict,
            inference_mode="checkpointed",
            output_mode=output_mode,
            chunk_size=20,
            replay_cache_bytes=int(host_chunks * chunk_bytes),
            return_outputs="all" if output_mode == "spatial" else None,
            **extra,
        )
    return results, chunk_bytes


@pytest.mark.parametrize("family", ["sorted", "clusterless"])
@pytest.mark.parametrize("dims", [1, 2])
@pytest.mark.parametrize("output_mode", ["compact", "spatial"])
def test_checkpointed_prediction_row_placement_does_not_change_results(
    checkpoint_recording, tmp_path, family, dims, output_mode
):
    """Rows kept on the device, in host memory or recomputed give identical outputs.

    Rows go on the device while they fit its budget, then in host memory while
    they fit that one, and are otherwise evaluated again in the replay.
    """
    model, fit, predict = checkpoint_recording(family, dims)
    model.fit(**fit, transition_representation="structured")
    # replay_cache_bytes=0 keeps no rows, on the device either.
    reference, _ = _placed_prediction(model, predict, tmp_path, output_mode, (100, 0))
    # Five chunks of 20 rows: each is evaluated twice without a kept array.
    assert reference.attrs["likelihood_evaluations"] == 10
    assert reference.attrs["replay_cache_device_bytes"] == 0
    # (device, host) budgets in chunks of rows; 0.01 is a positive host
    # budget too small for any chunk. Compact output keeps two chunks of rows
    # per chunk, so a budget of two holds one.
    per_chunk = 2 if output_mode == "compact" else 1
    for budgets, evaluations, kept in [
        ((100, 0.01), 5, (5 * per_chunk, 0)),
        ((0, 100), 5, (0, 5 * per_chunk)),
        ((2, 2), 6 if per_chunk == 1 else 8, (2, 2)),
    ]:
        results, chunk = _placed_prediction(
            model, predict, tmp_path, output_mode, budgets
        )
        assert results.attrs["likelihood_evaluations"] == evaluations
        assert (
            results.attrs["replay_cache_device_bytes"],
            results.attrs["replay_cache_bytes"],
        ) == (kept[0] * chunk, kept[1] * chunk)
        assert set(results.data_vars) == set(reference.data_vars)
        for name in reference.data_vars:
            np.testing.assert_array_equal(results[name].values, reference[name].values)
        np.testing.assert_array_equal(
            results.attrs["marginal_log_likelihoods"],
            reference.attrs["marginal_log_likelihoods"],
        )


def test_checkpoint_options_do_not_silently_use_dense_prediction(
    checkpoint_recording, tmp_path
):
    """An option only checkpointed prediction honors selects it: compact
    output runs it in memory, and spatial output needs a result_path, which
    the refusal names with the option that selected it."""
    model, fit, predict = checkpoint_recording("sorted")
    model.fit(**fit)
    compact = model.predict(**predict, output_mode="compact")
    assert compact.attrs["inference_mode"] == "checkpointed"
    assert compact.attrs["output_mode"] == "compact"
    with pytest.raises(ValidationError, match="result_path") as error:
        model.predict(**predict, chunk_size=64)
    assert "chunk_size, which selects checkpointed prediction" in str(error.value)
    with pytest.raises(ValidationError, match="result_path"):
        model.predict(**predict, inference_mode="checkpointed", output_mode="spatial")
    with pytest.raises(ValidationError, match="inference_mode='checkpointed'"):
        model.predict(**predict, inference_mode="dense", chunk_size=64)


@pytest.mark.parametrize("family", ["sorted", "clusterless"])
@pytest.mark.parametrize("representation", ["dense", "structured"])
def test_result_path_alone_selects_checkpointed_spatial_prediction(
    checkpoint_recording, tmp_path, family, representation
):
    """A result_path is enough to write the spatial outputs to a store in
    chunks and read them back lazily: the same store as naming both modes,
    and the posterior of the prediction held in memory."""
    model, fit, predict = checkpoint_recording(family)
    model.fit(**fit, transition_representation=representation)
    in_memory = model.predict(**predict, return_outputs="filter")
    stored = model.predict(
        **predict,
        result_path=tmp_path / "store",
        chunk_size=13,
        return_outputs="filter",
    )
    explicit = model.predict(
        **predict,
        inference_mode="checkpointed",
        output_mode="spatial",
        result_path=tmp_path / "explicit",
        chunk_size=13,
        return_outputs="filter",
    )
    assert stored.attrs["inference_mode"] == "checkpointed"
    assert stored.attrs["output_mode"] == "spatial"
    assert stored.acausal_posterior.variable._in_memory is False
    assert set(stored.data_vars) == set(in_memory.data_vars)
    for name in in_memory.data_vars:
        np.testing.assert_array_equal(stored[name].values, explicit[name].values)
        np.testing.assert_allclose(
            stored[name].values, in_memory[name].values, **FLOAT32_ROUNDING
        )


@pytest.mark.parametrize(
    "options",
    [{"n_chunks": 2}, {"cache_likelihood": True}, {"inference_mode": "dense"}],
)
def test_result_path_rejects_the_options_of_in_memory_prediction(
    checkpoint_recording, tmp_path, options
):
    """An option that only the in-memory driver honors contradicts a store,
    and is refused before anything is written."""
    model, fit, predict = checkpoint_recording("sorted")
    model.fit(**fit)
    with pytest.raises(ValidationError, match="result_path"):
        model.predict(**predict, result_path=tmp_path / "store", **options)
    assert not (tmp_path / "store").exists()


@pytest.mark.parametrize("interval", [[1000.0, 1001.0], [0.0, 1e-6]])
def test_selected_intervals_that_select_no_bins_are_rejected(
    checkpoint_recording, interval
):
    model, fit, predict = checkpoint_recording("sorted")
    model.fit(**fit)
    with pytest.raises(ValidationError, match="select no"):
        model.predict(
            **predict,
            inference_mode="checkpointed",
            output_mode="compact",
            selected_intervals=[interval],
        )


@pytest.mark.parametrize("options", [{"cache_likelihood": True}, {"n_chunks": 2}])
def test_checkpointed_prediction_rejects_dense_chunk_controls(
    checkpoint_recording, options
):
    model, fit, predict = checkpoint_recording("sorted")
    model.fit(**fit)
    with pytest.raises(ValueError, match="chunk_size"):
        model.predict(
            **predict, inference_mode="checkpointed", output_mode="compact", **options
        )


@pytest.mark.parametrize("family", ["sorted", "clusterless"])
def test_structured_model_pickle_roundtrip(checkpoint_recording, tmp_path, family):
    model, fit, predict = checkpoint_recording(family)
    model.fit(**fit, transition_representation="structured")
    path = tmp_path / "model.pkl"
    model.save_model(path)
    restored = model.load_model(path)
    expected = model.predict(
        **predict, inference_mode="checkpointed", output_mode="compact", chunk_size=13
    )
    actual = restored.predict(
        **predict, inference_mode="checkpointed", output_mode="compact", chunk_size=13
    )
    np.testing.assert_array_equal(
        actual.acausal_state_probabilities, expected.acausal_state_probabilities
    )
    assert type(restored) is type(model)
    assert path.stat().st_size < model.n_state_bins_**2 * 8 + 100_000


def test_compact_mode_rejects_requested_spatial_arrays(checkpoint_recording, tmp_path):
    model, fit, predict = checkpoint_recording("sorted")
    model.fit(**fit)
    with pytest.raises(ValueError, match="Spatial outputs"):
        model.predict(
            **predict,
            inference_mode="checkpointed",
            output_mode="compact",
            return_outputs="log_likelihood",
        )


def test_compact_predictive_shorthand_returns_state_probabilities(checkpoint_recording):
    model, fit, predict = checkpoint_recording("sorted")
    model.fit(**fit, transition_representation="structured")
    expected = model.predict(**predict, return_outputs="predictive")
    actual = model.predict(
        **predict,
        inference_mode="checkpointed",
        output_mode="compact",
        chunk_size=13,
        return_outputs="predictive",
    )
    assert "predictive_posterior" not in actual
    np.testing.assert_allclose(
        actual.predictive_state_probabilities,
        expected.predictive_state_probabilities,
        **FLOAT32_ROUNDING,
    )


@pytest.mark.parametrize("output_mode", ["compact", "spatial"])
def test_small_checkpointed_results_export_to_netcdf(
    checkpoint_recording, tmp_path, output_mode
):
    model, fit, predict = checkpoint_recording("sorted")
    model.fit(**fit, transition_representation="structured")
    result = model.predict(
        **predict,
        inference_mode="checkpointed",
        output_mode=output_mode,
        result_path=tmp_path / "store" if output_mode == "spatial" else None,
        chunk_size=13,
    )
    path = tmp_path / "export.nc"
    model.save_results(result, path)
    restored = model.load_results(path)
    for name in result.data_vars:
        np.testing.assert_array_equal(restored[name].values, result[name].values)
    if output_mode == "spatial":
        assert restored.indexes["state_bins"].equals(result.indexes["state_bins"])
    else:
        assert "state_bins" not in restored.dims
    assert restored.attrs["conditioning"] == "whole_recording"


@pytest.mark.parametrize("family", ["sorted", "clusterless"])
def test_checkpointed_covariate_transitions_keep_global_rows(
    checkpoint_recording, tmp_path, family
):
    model, fit, predict = checkpoint_recording(family)
    model.discrete_transition_type = DiscreteNonStationaryDiagonal(
        np.array([0.75, 0.85, 0.9, 0.95]), formula="1 + speed"
    )
    fit["discrete_transition_covariate_data"] = {"speed": np.linspace(0, 3, 61)}
    predict["discrete_transition_covariate_data"] = {
        "speed": np.sin(np.arange(100) / 5)
    }
    model.fit(**fit)
    model.discrete_transition_coefficients_[1] = np.arange(12).reshape(4, 3) / 10
    reference = model.predict(**predict, return_outputs="all")
    model.fit(**fit, transition_representation="structured")
    model.discrete_transition_coefficients_[1] = np.arange(12).reshape(4, 3) / 10
    fitted_transitions = model.discrete_state_transitions_.copy()
    result = model.predict(
        **predict,
        inference_mode="checkpointed",
        output_mode="spatial",
        chunk_size=13,
        result_path=tmp_path / "covariate",
        return_outputs="all",
    )
    for name in reference.data_vars:
        np.testing.assert_allclose(result[name], reference[name], **FLOAT32_ROUNDING)
    np.testing.assert_array_equal(model.discrete_state_transitions_, fitted_transitions)


@pytest.mark.parametrize("family", ["sorted", "clusterless"])
@pytest.mark.parametrize("local_std", [0.0, 1.5])
def test_structured_local_kernel_and_holes_match_dense(
    checkpoint_recording, tmp_path, family, local_std
):
    model, fit, predict = checkpoint_recording(family)
    mask = np.ones((7, 7), dtype=bool)
    mask[2, 3] = mask[4, 4] = False
    model.environments[0].is_track_interior = mask
    model.local_position_std = local_std
    model.fit(**fit)
    reference = model.predict(**predict)
    model.fit(**fit, transition_representation="structured")
    result = model.predict(
        **predict,
        inference_mode="checkpointed",
        output_mode="spatial",
        chunk_size=13,
        result_path=tmp_path / "holes",
    )
    np.testing.assert_allclose(
        result.acausal_posterior, reference.acausal_posterior, **FLOAT32_ROUNDING
    )
    assert np.isnan(
        result.acausal_posterior[:, ~model.is_track_interior_state_bins_]
    ).all()


def test_structured_fit_avoids_all_pairs_graph_and_dense_gaussian(
    checkpoint_recording, monkeypatch
):
    import networkx as nx

    import non_local_detector.continuous_state_transitions as transitions

    model, fit, _ = checkpoint_recording("sorted")

    def forbidden(*args, **kwargs):
        msg = "quadratic setup used"
        raise AssertionError(msg)

    monkeypatch.setattr(nx, "shortest_path_length", forbidden)
    monkeypatch.setattr(transitions, "_euclidean_random_walk", forbidden)
    model.fit(**fit, transition_representation="structured")


def test_nonseparable_transition_is_explicit_and_auto_fallback_is_budgeted(
    checkpoint_recording,
):
    from non_local_detector.transition_operators import (
        DenseTransitionBudgetError,
        UnsupportedTransitionError,
    )

    model, fit, predict = checkpoint_recording("sorted")
    for row in model.continuous_transition_types:
        for transition in row:
            if isinstance(transition, RandomWalk):
                transition.movement_var = np.array([[6.0, 0.5], [0.5, 6.0]])
    with pytest.raises(UnsupportedTransitionError):
        model.fit(**fit, transition_representation="structured")
    with pytest.raises(DenseTransitionBudgetError):
        model.fit(**fit, transition_representation="auto", max_dense_transition_bytes=1)
    model.fit(**fit)
    reference = model.predict(**predict)
    model.fit(**fit, transition_representation="auto")
    result = model.predict(
        **predict, inference_mode="checkpointed", output_mode="compact", chunk_size=13
    )
    np.testing.assert_allclose(
        result.acausal_state_probabilities,
        reference.acausal_state_probabilities,
        **FLOAT32_ROUNDING,
    )


def test_native_store_read_budget_can_be_set_when_reopening(
    checkpoint_recording, tmp_path
):
    model, fit, predict = checkpoint_recording("sorted")
    model.fit(**fit, transition_representation="structured")
    store = tmp_path / "posterior"
    result = model.predict(
        **predict,
        inference_mode="checkpointed",
        output_mode="spatial",
        result_path=store,
        chunk_size=13,
    )
    limited = model.load_results(store, max_read_bytes=64)
    with pytest.raises(MemoryError, match="read"):
        _ = limited.acausal_posterior.values
    np.testing.assert_array_equal(
        limited.acausal_posterior[:1, :3], result.acausal_posterior[:1, :3]
    )
    np.testing.assert_array_equal(
        model.load_results(store, max_read_bytes=100_000).acausal_posterior,
        result.acausal_posterior,
    )


@pytest.mark.parametrize("family", ["sorted", "clusterless"])
@pytest.mark.parametrize(
    "arguments",
    [
        {"transition_representation": "Dense"},
        {"transition_representation": "structurd"},  # codespell:ignore structurd
        {"transition_representation": ["dense"]},
        {"max_dense_transition_bytes": True},
        {"max_dense_transition_bytes": np.True_},
        {"max_dense_transition_bytes": 0},
        {"max_dense_transition_bytes": -1},
    ],
)
def test_fit_rejects_invalid_transition_arguments_before_refit(
    checkpoint_recording, family, arguments, monkeypatch
):
    from non_local_detector.exceptions import ValidationError

    model, fit, _ = checkpoint_recording(family)

    def refit(*args, **kwargs):
        msg = "environments were refit before validation"
        raise AssertionError(msg)

    monkeypatch.setattr(model, "_fit_environments", refit)
    (name,) = arguments
    message = {
        "transition_representation": "must be dense, structured, or auto",
        "max_dense_transition_bytes": "must be a positive integer",
    }[name]
    with pytest.raises(ValidationError, match=f"{name} {message}"):
        model.fit(**fit, **arguments)


def test_fit_accepts_numpy_integer_transition_budget(checkpoint_recording):
    model, fit, _ = checkpoint_recording("sorted")
    model.fit(**fit, max_dense_transition_bytes=np.int64(2**20))
    assert model.state_space_.max_dense_transition_bytes == 2**20


@pytest.mark.parametrize("chunk_size", [None, 13])
def test_default_chunk_size_uses_the_likelihood_byte_budget(
    checkpoint_recording, tmp_path, monkeypatch, chunk_size
):
    import non_local_detector.checkpointed_inference as checkpointed

    model, fit, predict = checkpoint_recording("sorted")
    model.fit(**fit, transition_representation="structured")
    passed = []
    driver = checkpointed.checkpointed_forward_backward

    def record(*args, **kwargs):
        passed.append(kwargs["chunk_size"])
        return driver(*args, **kwargs)

    monkeypatch.setattr(checkpointed, "checkpointed_forward_backward", record)
    options = {} if chunk_size is None else {"chunk_size": chunk_size}
    result = model.predict(
        **predict,
        inference_mode="checkpointed",
        output_mode="compact",
        checkpoint_dir=tmp_path / "checkpoints",
        **options,
    )
    n_bins = np.count_nonzero(model.is_track_interior_state_bins_)
    expected = (
        checkpointed.default_chunk_size(n_bins, np.float32)
        if chunk_size is None
        else chunk_size
    )
    assert passed == [expected]
    assert np.isfinite(result["acausal_state_probabilities"]).all()


@pytest.mark.parametrize("output_mode", ["compact", "spatial"])
def test_checkpointed_prediction_replay_cache(
    checkpoint_recording, tmp_path, monkeypatch, output_mode
):
    """The replay reuses forward-pass rows: identical results, fewer evaluations."""
    from non_local_detector import checkpointed_inference

    driver = checkpointed_inference.checkpointed_forward_backward

    def run(name, **kwargs):
        calls = []

        def counting_driver(time_edges, initial, likelihood, **driver_kwargs):
            @row_slice_aware
            def counted(*args, **kw):
                calls.append(kw["row_slice"].start)
                return likelihood(*args, **kw)

            return driver(time_edges, initial, counted, **driver_kwargs)

        monkeypatch.setattr(
            checkpointed_inference, "checkpointed_forward_backward", counting_driver
        )
        model, fit, predict = checkpoint_recording("sorted")
        model.fit(**fit, transition_representation="structured")
        result = model.predict(
            **predict,
            inference_mode="checkpointed",
            output_mode=output_mode,
            chunk_size=13,
            result_path=tmp_path / name if output_mode == "spatial" else None,
            **kwargs,
        )
        return result, len(calls)

    uncached, uncached_calls = run("uncached", replay_cache_bytes=0)
    cached, cached_calls = run("cached")
    n_chunks = -(-100 // 13)
    assert uncached_calls == 2 * n_chunks
    assert cached_calls == n_chunks
    for name in uncached.data_vars:
        np.testing.assert_array_equal(cached[name].values, uncached[name].values)


def test_dense_prediction_rejects_a_replay_cache(checkpoint_recording):
    """A replay cache is refused by dense prediction, and selects
    checkpointed prediction, whose spatial output needs a result_path."""
    model, fit, predict = checkpoint_recording("sorted")
    model.fit(**fit)
    with pytest.raises(ValidationError, match="inference_mode='checkpointed'"):
        model.predict(**predict, inference_mode="dense", replay_cache_bytes=2**20)
    with pytest.raises(ValidationError, match="replay_cache_bytes, which selects"):
        model.predict(**predict, replay_cache_bytes=2**20)
