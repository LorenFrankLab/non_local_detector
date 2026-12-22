"""Checkpointed EM over structured transitions reproduces dense EM."""

import numpy as np
import pytest

from non_local_detector import (
    DiscreteNonStationaryDiagonal,
    Environment,
    NonLocalClusterlessDetector,
    NonLocalSortedSpikesDetector,
    SortedSpikesDecoder,
    time_edges_from_centers,
)
from non_local_detector.core import row_slice_aware
from non_local_detector.exceptions import ValidationError
from tests.conftest import (
    FLOAT32_RELATIVE,
    FLOAT32_ROUNDING,
    FLOAT64_RELATIVE,
    em_stops_at_max_iter,
    exact_on_cpu,
)

pytestmark = em_stops_at_max_iter

N_BINS = 300
# Decode bins are 20 ms wide.
RATE = 50.0


def _recording(family, dims=2):
    """Three place cells on a 2-D arena or a 1-D grid, 6 s, 20 ms decode bins.

    The 1-D grid has no track graph, so its transitions have a structured
    operator, as the 2-D grid's do.
    """
    rng = np.random.default_rng(4)
    position_time = np.linspace(0, 6, 301)
    if dims == 1:
        position = 5 + 4 * np.sin(position_time)
        squared_distance = (position[:, None] - np.array([2.0, 5.0, 8.0])) ** 2
        environment = Environment(place_bin_size=0.5, position_range=((0, 10),))
    else:
        position = np.column_stack(
            (5 + 4 * np.sin(position_time), 5 + 4 * np.cos(position_time / 2))
        )
        centers = np.array([[2.0, 5.0], [8.0, 5.0], [5.0, 8.0]])
        squared_distance = np.sum((position[:, None] - centers[None]) ** 2, axis=-1)
        environment = Environment(place_bin_size=2, position_range=((0, 10), (0, 10)))
    spike_times = []
    for distance in squared_distance.T:
        rate = 40 * np.exp(-distance / 4)
        spike_times.append(np.sort(position_time[rng.poisson(rate / 50) > 0]))
    kwargs = {
        "environments": environment,
        "infer_track_interior": False,
        "sampling_frequency": RATE,
    }
    if family == "sorted":
        model = NonLocalSortedSpikesDetector(**kwargs)
        data = {"spike_times": spike_times}
    else:
        model = NonLocalClusterlessDetector(**kwargs)
        data = {
            "spike_times": spike_times,
            "spike_waveform_features": [
                rng.normal(10 * cell, 3, (len(times), 2))
                for cell, times in enumerate(spike_times)
            ],
        }
    data.update(
        position_time=position_time,
        position=position,
        time_edges=np.linspace(0, 6, N_BINS + 1),
    )
    return model, data


def _fit(model, data, **kwargs):
    # Parity covers the encoding refit too: structured EM must drop its cached
    # likelihood after each refit as dense EM does.
    kwargs.setdefault("estimate_encoding_model", True)
    kwargs.setdefault("max_iter", 3)
    results = model.estimate_parameters(**data, tolerance=1e-12, **kwargs)
    # Structured EM, or auto with a checkpoint option, runs on the operator.
    checkpoint_options = {"chunk_size", "result_path", "replay_cache_bytes"}
    representation = kwargs.get("transition_representation", "auto")
    if representation == "structured" or (
        representation == "auto" and checkpoint_options & set(kwargs)
    ):
        assert model.state_space_.transition_operator is not None
    return results, {
        "discrete_state_transitions_": np.array(model.discrete_state_transitions_),
        "initial_conditions_": np.array(model.initial_conditions_),
        "n_iter_": model.n_iter_,
    }


# Derived from the row count: each row's float32 increment to the marginal
# log likelihood is accurate to about 1e-7 of its size, so the evidence
# bound grows with the rows instead of with its magnitude (1e3 to 1e6).
EVIDENCE_ATOL_PER_ROW = 1e-6


# float32 EM parity for posteriors and fitted parameters. The operator and
# driver tests check the per-step products and statistics more tightly.
def _assert_same_fit(structured, dense, bound=FLOAT32_ROUNDING):
    (results, fitted), (reference, reference_fitted) = structured, dense
    assert fitted["n_iter_"] == reference_fitted["n_iter_"]
    for name in ("discrete_state_transitions_", "initial_conditions_"):
        np.testing.assert_allclose(fitted[name], reference_fitted[name], **bound)
    # Marginal log likelihoods are checked separately: at magnitudes of 1e3 to
    # 1e6, rtol=1e-5 would allow 0.01 to 10 units and hide evidence that drifts
    # with recording length. Each row's float32 increment is accurate to about
    # 1e-7 of its size, so the bound grows with the rows (8x the measured 4e-5
    # here; a float32 running total drifted by 3.4e-4 on these fits).
    np.testing.assert_allclose(
        results.attrs["marginal_log_likelihoods"],
        reference.attrs["marginal_log_likelihoods"],
        rtol=0,
        atol=EVIDENCE_ATOL_PER_ROW * N_BINS,
    )
    assert set(results.data_vars) == set(reference.data_vars)
    for name in reference.data_vars:
        np.testing.assert_allclose(
            results[name].values, reference[name].values, **bound
        )


@pytest.fixture(scope="module")
def dense_fit():
    """Dense-EM reference fit of ``_recording(family)`` with ``_fit`` defaults.

    Returns a function of ``family`` that fits once per family and returns
    the cached ``(results, fitted)`` pair; callers must not mutate it.
    """
    cache = {}

    def get(family):
        if family not in cache:
            cache[family] = _fit(*_recording(family), transition_representation="dense")
        return cache[family]

    return get


@pytest.mark.parametrize("family", ["sorted", "clusterless"])
def test_checkpointed_em_matches_dense_em(family, monkeypatch, dense_fit):
    dense = dense_fit(family)

    from non_local_detector import checkpointed_inference

    calls = []
    driver = checkpointed_inference.checkpointed_forward_backward

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return driver(*args, **kwargs)

    monkeypatch.setattr(checkpointed_inference, "checkpointed_forward_backward", spy)
    model, data = _recording(family)
    structured = _fit(
        model, data, transition_representation="structured", chunk_size=37
    )
    _assert_same_fit(structured, dense)
    # Every E-step, including the final one, ran on the structured operator.
    assert len(calls) == model.n_iter_ + 1
    assert all("transition_operator" in kwargs for kwargs in calls)
    assert [kwargs["transition_statistics"] for kwargs in calls] == [
        "counts"
    ] * model.n_iter_ + [None]


def test_checkpointed_em_returns_the_requested_outputs():
    model, data = _recording("sorted")
    dense = _fit(model, data, return_outputs="all", store_log_likelihood=True)
    reference_log_likelihood = np.asarray(model.log_likelihood_)
    model, data = _recording("sorted")
    structured = _fit(
        model,
        data,
        return_outputs="all",
        store_log_likelihood=True,
        transition_representation="structured",
        # The last chunk holds only the final recording row.
        chunk_size=N_BINS - 1,
    )
    _assert_same_fit(structured, dense)
    np.testing.assert_allclose(
        model.log_likelihood_, reference_log_likelihood, **FLOAT32_ROUNDING
    )


@pytest.mark.parametrize(
    ("variant", "representation"),
    [
        ("plain", "structured"),
        ("missing_and_store", "structured"),
        # Dense transitions run in checkpoint chunks only with a store.
        ("missing_and_store", "dense"),
    ],
)
def test_checkpointed_em_with_covariate_transitions(variant, representation, tmp_path):
    covariates = {"speed": np.sin(np.arange(N_BINS) / 7)}
    extra = {}
    structured_extra = {}
    if variant == "missing_and_store":
        is_missing = np.zeros(N_BINS, dtype=bool)
        is_missing[40:70] = True
        extra["is_missing"] = is_missing
        structured_extra["result_path"] = tmp_path / "covariate"

    def run(**kwargs):
        model, data = _recording("sorted")
        model.discrete_transition_type = DiscreteNonStationaryDiagonal(
            np.array([0.75, 0.85, 0.9, 0.95]), formula="1 + speed"
        )
        return _fit(
            model,
            data,
            discrete_transition_covariate_data=covariates,
            **extra,
            **kwargs,
        )

    _assert_same_fit(
        run(
            transition_representation=representation, chunk_size=50, **structured_extra
        ),
        run(),
    )


@pytest.mark.parametrize("transition_representation", ["dense", "structured"])
def test_covariate_em_on_one_bin_converges(transition_representation):
    """One bin has no transitions, so no covariate prior: EM converges with no
    monotonicity violation."""
    model, data = _recording("sorted")
    model.discrete_transition_type = DiscreteNonStationaryDiagonal(
        np.array([0.75, 0.85, 0.9, 0.95]), formula="1 + speed"
    )
    data["time_edges"] = np.array([0.0, 0.02])
    results = model.estimate_parameters(
        **data,
        discrete_transition_covariate_data={"speed": np.array([0.5])},
        max_iter=5,
        estimate_encoding_model=False,
        transition_representation=transition_representation,
    )
    assert model.converged_
    assert model.em_monotonicity_violations_ == []
    assert np.all(np.isfinite(results.attrs["em_objectives"]))


@pytest.mark.parametrize("transition_representation", ["dense", "structured"])
def test_single_state_covariate_em(transition_representation):
    """A one-state decoder has no covariate coefficients to fit; EM runs and
    keeps its only transition at probability 1."""
    decoder = SortedSpikesDecoder(
        discrete_transition_type=DiscreteNonStationaryDiagonal(
            np.ones(1), formula="1 + speed"
        ),
        sampling_frequency=RATE,
    )
    time = np.linspace(0.0, 2.0, 101)
    results = decoder.estimate_parameters(
        position_time=time,
        position=10.0 + 10.0 * np.sin(2.0 * np.pi * time),
        spike_times=[np.arange(0.1, 1.9, 0.2)],
        time_edges=time_edges_from_centers(time),
        discrete_transition_covariate_data={"speed": np.linspace(0.0, 100.0, 101)},
        max_iter=2,
        estimate_encoding_model=False,
        transition_representation=transition_representation,
    )
    assert results.sizes["time"] == 101
    np.testing.assert_array_equal(decoder.discrete_state_transitions_, 1.0)
    assert np.all(np.isfinite(results.attrs["em_objectives"]))


@pytest.mark.parametrize(
    "flags",
    [
        {"estimate_discrete_transition": False},
        {"estimate_encoding_model": False},
    ],
)
# With max_iter=3 and a 1e-12 tolerance the MAP objective can dip between
# iterations, and EM reports it; the test compares structured and dense fits.
@pytest.mark.filterwarnings(
    "ignore:EM iteration \\d+.{2}penalized log-likelihood decreased:UserWarning",
    "ignore:Final E-step penalized log-likelihood:UserWarning",
)
def test_checkpointed_em_honors_estimation_flags(flags):
    model, data = _recording("sorted")
    dense = _fit(model, data, **flags)
    model, data = _recording("sorted")
    structured = _fit(
        model, data, transition_representation="structured", chunk_size=41, **flags
    )
    _assert_same_fit(structured, dense)


def test_checkpointed_em_with_missing_bins():
    is_missing = np.zeros(N_BINS, dtype=bool)
    is_missing[100:130] = True
    model, data = _recording("sorted")
    dense = _fit(model, data, is_missing=is_missing)
    model, data = _recording("sorted")
    structured = _fit(
        model,
        data,
        is_missing=is_missing,
        transition_representation="structured",
        chunk_size=29,
    )
    _assert_same_fit(structured, dense)


def test_structured_em_rejects_row_chunks():
    model, data = _recording("sorted")
    with pytest.raises(ValidationError, match="n_chunks"):
        model.estimate_parameters(
            **data, max_iter=1, n_chunks=4, transition_representation="structured"
        )


def test_auto_em_with_row_chunks_runs_dense_em():
    """n_chunks is a dense-EM option, so "auto" honors it with dense EM."""
    model, data = _recording("sorted")
    dense = _fit(model, data, n_chunks=4, transition_representation="dense")
    model, data = _recording("sorted")
    auto = _fit(model, data, n_chunks=4, transition_representation="auto")
    assert not _uses_operator(model)
    _assert_same_fit(auto, dense)
    model, data = _recording("sorted")
    with pytest.raises(ValidationError, match=r"n_chunks .* cannot be combined"):
        model.estimate_parameters(
            **data,
            max_iter=1,
            n_chunks=4,
            chunk_size=50,
            transition_representation="auto",
        )


@pytest.mark.parametrize(
    "options",
    [{"chunk_size": 29}, {"replay_cache_bytes": 0}],
    ids=["chunk_size", "replay_cache_bytes"],
)
def test_dense_em_with_a_checkpoint_option_runs_in_checkpoint_chunks(
    options, dense_fit
):
    """chunk_size or replay_cache_bytes, options of the checkpointed driver,
    run dense EM there, held in memory, and the fit matches dense EM in
    whole-recording rows."""
    model, data = _recording("sorted")
    fitted = _fit(model, data, transition_representation="dense", **options)
    assert not _uses_operator(model)
    results = fitted[0]
    assert results.attrs["em_transition_representation"] == "dense"
    for name, value in options.items():
        assert results.attrs[f"em_{name}"] == value
    assert "em_n_chunks" not in results.attrs
    _assert_same_fit(fitted, dense_fit("sorted"))


def _track_recording():
    """An L-shaped track graph and one sorted cell per arm."""
    import networkx as nx

    rng = np.random.default_rng(9)
    graph = nx.Graph()
    graph.add_node(0, pos=(0.0, 0.0))
    graph.add_node(1, pos=(20.0, 0.0))
    graph.add_node(2, pos=(20.0, 20.0))
    graph.add_edge(0, 1, distance=20.0, edge_id=0)
    graph.add_edge(1, 2, distance=20.0, edge_id=1)
    position_time = np.linspace(0, 6, 301)
    linear = 20 + 19 * np.sin(position_time)
    position = np.column_stack(
        (np.minimum(linear, 20.0), np.clip(linear - 20.0, 0.0, None))
    )
    spike_times = []
    for center in (8.0, 32.0):
        rate = 40 * np.exp(-((linear - center) ** 2) / 20)
        spike_times.append(np.sort(position_time[rng.poisson(rate / 50) > 0]))
    environment = Environment(
        place_bin_size=2.0,
        track_graph=graph,
        edge_order=[(0, 1), (1, 2)],
        edge_spacing=0.0,
    )
    model = NonLocalSortedSpikesDetector(
        environments=environment, sampling_frequency=RATE
    )
    return model, {
        "spike_times": spike_times,
        "position_time": position_time,
        "position": position,
        "time_edges": np.linspace(0, 6, N_BINS + 1),
    }


@pytest.mark.parametrize("case", ["no_local_state", "frozen_rows", "track_graph"])
def test_checkpointed_em_other_models(case):
    from non_local_detector import ContFragSortedSpikesClassifier

    def build():
        if case == "track_graph":
            return _track_recording()
        model, data = _recording("sorted")
        if case == "no_local_state":
            model = ContFragSortedSpikesClassifier(
                environments=model.environments,
                infer_track_interior=False,
                sampling_frequency=RATE,
            )
        else:
            model = NonLocalSortedSpikesDetector(
                environments=model.environments,
                infer_track_interior=False,
                frozen_discrete_transition_rows=[1],
                sampling_frequency=RATE,
            )
        return model, data

    representation = "auto" if case == "track_graph" else "structured"
    dense = _fit(*build())
    structured = _fit(*build(), transition_representation=representation, chunk_size=45)
    _assert_same_fit(structured, dense)


@pytest.mark.parametrize(
    "options",
    [
        {"n_chunks": 4, "chunk_size": 50, "transition_representation": "dense"},
        {"n_chunks": 4, "transition_representation": "structured"},
        {"chunk_size": 0, "transition_representation": "structured"},
        {"replay_cache_bytes": -1, "transition_representation": "structured"},
        # A store is written in checkpoint chunks, which n_chunks does not set.
        {"n_chunks": 4, "result_path": "store", "transition_representation": "dense"},
        {"n_chunks": 4, "result_path": "store"},
    ],
)
def test_rejected_chunk_options_leave_the_fitted_model_unchanged(options, tmp_path):
    """Invalid chunking is rejected before the internal fit replaces state."""
    if "result_path" in options:
        options = options | {"result_path": tmp_path / options["result_path"]}
    model, data = _recording("sorted")
    model.estimate_parameters(**data, max_iter=1, store_log_likelihood=True)
    transitions = np.array(model.discrete_state_transitions_)
    encoding = model.encoding_model_
    log_likelihood = model.log_likelihood_
    with pytest.raises(
        ValidationError, match=r"chunk_size|replay_cache_bytes|n_chunks"
    ):
        model.estimate_parameters(**data, max_iter=1, **options)
    np.testing.assert_array_equal(model.discrete_state_transitions_, transitions)
    assert model.encoding_model_ is encoding
    assert model.log_likelihood_ is log_likelihood
    assert not list(tmp_path.iterdir())


def _assert_store_keeps_em_traces(in_memory, stored, loaded, n_iter):
    """A result store reloads EM's traces and options as the fit returned
    them, and as the same fit held in memory computed them."""
    shapes = {
        "marginal_log_likelihoods": (n_iter + 1,),
        "em_objectives": (n_iter + 1,),
        "em_previous_objectives": (n_iter,),
    }
    for name, shape in shapes.items():
        assert isinstance(loaded.attrs[name], np.ndarray), name
        assert loaded.attrs[name].shape == shape, name
        # The store's JSON metadata round-trips floats exactly.
        np.testing.assert_array_equal(loaded.attrs[name], stored.attrs[name])
        # The final E-step writing a store is a different compiled program.
        np.testing.assert_allclose(
            loaded.attrs[name], in_memory.attrs[name], **FLOAT64_RELATIVE
        )
    for name in ("em_transition_representation", "em_chunk_size"):
        assert loaded.attrs[name] == stored.attrs[name] == in_memory.attrs[name]
    # The default replay cache follows the memory available to each fit.
    replay = "em_replay_cache_bytes"
    assert loaded.attrs[replay] == stored.attrs[replay]


def test_checkpointed_em_writes_the_final_posterior_to_disk(tmp_path):
    """With result_path the final E-step streams its outputs to a store, which
    reloads with EM's traces."""
    model, data = _recording("sorted")
    in_memory = _fit(
        model,
        data,
        return_outputs="filter",
        transition_representation="structured",
        chunk_size=64,
    )[0]
    model, data = _recording("sorted")
    stored = _fit(
        model,
        data,
        return_outputs="filter",
        transition_representation="structured",
        chunk_size=64,
        result_path=tmp_path / "em",
    )[0]
    assert (tmp_path / "em" / "manifest.json").exists()
    # Lazily backed by the store, not held in memory.
    assert stored["acausal_posterior"].variable._in_memory is False
    for name in in_memory.data_vars:
        np.testing.assert_allclose(
            stored[name].values, in_memory[name].values, **FLOAT32_RELATIVE
        )
    np.testing.assert_array_equal(
        stored.attrs["marginal_log_likelihoods"],
        in_memory.attrs["marginal_log_likelihoods"],
    )
    loaded = model.load_results(tmp_path / "em")
    np.testing.assert_allclose(
        loaded["acausal_posterior"].values,
        in_memory["acausal_posterior"].values,
        **FLOAT32_RELATIVE,
    )
    _assert_store_keeps_em_traces(in_memory, stored, loaded, model.n_iter_)


@em_stops_at_max_iter
def test_em_result_store_without_iterations_keeps_the_em_traces(tmp_path):
    """With max_iter=0 no M-step runs, and the store still reloads the final
    E-step's trace."""
    kwargs = {
        "max_iter": 0,
        "transition_representation": "structured",
        "chunk_size": 64,
    }
    model, data = _recording("sorted")
    in_memory = _fit(model, data, **kwargs)[0]
    model, data = _recording("sorted")
    stored = _fit(model, data, result_path=tmp_path / "em", **kwargs)[0]
    loaded = model.load_results(tmp_path / "em")
    _assert_store_keeps_em_traces(in_memory, stored, loaded, n_iter=0)


def test_existing_result_path_is_refused_before_anything_runs(tmp_path, monkeypatch):
    """Not after the fit and every E-step, when the final E-step opens its store."""
    model, data = _recording("sorted")
    path = tmp_path / "store"
    path.mkdir()
    monkeypatch.setattr(model, "fit", lambda *a, **k: pytest.fail("fit ran"))

    with pytest.raises(FileExistsError, match="store"):
        model.estimate_parameters(**data, max_iter=1, result_path=path)

    assert not list(path.iterdir())


@pytest.mark.parametrize("family", ["sorted", "clusterless"])
def test_dense_em_with_a_result_path_runs_in_checkpoint_chunks(
    family, tmp_path, dense_fit
):
    """Dense transitions with a result_path: every E-step runs in checkpoint
    chunks on the dense matrix, the final outputs go to the store, and the
    fit matches dense EM held in memory."""
    model, data = _recording(family)
    stored = _fit(
        model,
        data,
        transition_representation="dense",
        result_path=tmp_path / "em",
        chunk_size=29,
        replay_cache_bytes=0,
    )
    assert not _uses_operator(model)
    results = stored[0]
    assert results["acausal_posterior"].variable._in_memory is False
    assert results.attrs["em_transition_representation"] == "dense"
    assert results.attrs["em_chunk_size"] == 29
    assert results.attrs["em_replay_cache_bytes"] == 0
    assert "em_n_chunks" not in results.attrs
    _assert_same_fit(stored, dense_fit(family))
    loaded = model.load_results(tmp_path / "em")
    for name in results.data_vars:
        np.testing.assert_array_equal(loaded[name].values, results[name].values)


@pytest.mark.parametrize("transition_representation", ["dense", "structured"])
def test_result_path_rejects_a_stored_likelihood(transition_representation, tmp_path):
    model, data = _recording("sorted")
    with pytest.raises(ValidationError, match="store_log_likelihood"):
        model.estimate_parameters(
            **data,
            max_iter=1,
            transition_representation=transition_representation,
            result_path=tmp_path / "store",
            store_log_likelihood=True,
        )
    assert not (tmp_path / "store").exists()


@pytest.mark.parametrize("family", ["sorted", "clusterless"])
def test_checkpointed_em_replay_cache_does_not_change_results(monkeypatch, family):
    """The replay reuses forward-pass rows; results are bitwise equal."""
    from non_local_detector import checkpointed_inference

    driver = checkpointed_inference.checkpointed_forward_backward

    def run(**kwargs):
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
        model, data = _recording(family)
        results = _fit(
            model,
            data,
            transition_representation="structured",
            chunk_size=50,
            **kwargs,
        )
        return results, len(calls)

    (uncached, _), uncached_calls = run(replay_cache_bytes=0)
    (cached, _), cached_calls = run()
    # Six chunks per pass: three in-loop E-steps and the final one.
    assert uncached_calls == 4 * 12
    assert cached_calls == 4 * 6
    for name in cached.data_vars:
        np.testing.assert_array_equal(cached[name].values, uncached[name].values)
    np.testing.assert_array_equal(
        cached.attrs["marginal_log_likelihoods"],
        uncached.attrs["marginal_log_likelihoods"],
    )


def _record_passes(monkeypatch):
    """Collect each checkpointed pass's diagnostics."""
    from non_local_detector import checkpointed_inference

    passes = []
    driver = checkpointed_inference.checkpointed_forward_backward

    def recording_driver(*args, **kwargs):
        result = driver(*args, **kwargs)
        passes.append(result.diagnostics)
        return result

    monkeypatch.setattr(
        checkpointed_inference, "checkpointed_forward_backward", recording_driver
    )
    return passes


@pytest.mark.parametrize("failing_pass", ["second", "final"])
def test_failed_e_step_releases_the_kept_likelihood_rows(monkeypatch, failing_pass):
    """An E-step that raises, in the loop or the final one, leaves no kept rows
    behind its traceback."""
    from non_local_detector import checkpointed_inference

    driver = checkpointed_inference.checkpointed_forward_backward
    stores = []
    n_calls = []

    def failing_pass_driver(*args, **kwargs):
        n_calls.append(1)
        is_final = kwargs["transition_statistics"] is None
        if (failing_pass == "final" and is_final) or (
            failing_pass == "second" and len(n_calls) == 2
        ):
            stores.append((kwargs["kept_likelihoods"], len(kwargs["kept_likelihoods"])))
            msg = "E-step failed"
            raise RuntimeError(msg)
        return driver(*args, **kwargs)

    monkeypatch.setattr(
        checkpointed_inference, "checkpointed_forward_backward", failing_pass_driver
    )
    model, data = _recording("sorted")
    with pytest.raises(RuntimeError, match="E-step failed"):
        _fit(
            model,
            data,
            transition_representation="structured",
            chunk_size=50,
            estimate_encoding_model=False,
        )
    ((store, n_kept_at_failure),) = stores
    # The first E-step kept all six chunks; the traceback's frames keep this
    # dict, so it must be emptied, not just dropped.
    assert n_kept_at_failure == 6
    assert store == {}


@pytest.mark.parametrize("dims", [1, 2])
@pytest.mark.parametrize("estimate_encoding_model", [False, True])
def test_structured_em_evaluates_a_fixed_likelihood_once(
    monkeypatch, dims, estimate_encoding_model
):
    """A fixed encoding model's likelihood is evaluated in the first E-step only.

    After an encoding refit it is evaluated again. Every row fits the default
    budgets here, so the replay evaluates nothing.
    """
    passes = _record_passes(monkeypatch)
    model, data = _recording("sorted", dims)
    _fit(
        model,
        data,
        transition_representation="structured",
        chunk_size=50,
        estimate_encoding_model=estimate_encoding_model,
    )
    # Six chunks per pass: three in-loop E-steps and the final one.
    evaluations = [diagnostics["likelihood_evaluations"] for diagnostics in passes]
    assert evaluations == ([6] * 4 if estimate_encoding_model else [6, 0, 0, 0])


# (device, host) budgets for kept rows, in chunks of likelihood rows. None
# keeps the default host budget, which holds every row here. A zero host
# budget (replay_cache_bytes=0) keeps nothing, on the device either; 0.01 is a
# positive host budget too small for any chunk.
_PLACEMENTS = {
    "recompute": (100, 0),
    "device": (100, 0.01),
    "host": (0, None),
    "mixed": (3, 2),
}


def _placed_fit(dims, transitions, placement):
    """Fixed-encoding structured EM with ``_PLACEMENTS[placement]`` budgets.

    The final E-step returns every output, so it keeps likelihood rows
    rather than filtered rows.

    Returns
    -------
    results, fitted
        As ``_fit``; ``fitted`` adds the stored likelihood and coefficients.
    passes : list of dict
        Each pass's driver diagnostics.
    chunk_bytes : int
        Bytes of one chunk of rows.
    """
    from non_local_detector import checkpointed_inference

    model, data = _recording("sorted", dims)
    extra = {}
    if transitions == "responses":
        model.discrete_transition_type = DiscreteNonStationaryDiagonal(
            np.array([0.75, 0.85, 0.9, 0.95]), formula="1 + speed"
        )
        extra["discrete_transition_covariate_data"] = {
            "speed": np.sin(np.arange(N_BINS) / 7)
        }
    # Local, No-Spike and the two non-local states' position bins (20, or a
    # 7 x 7 grid in 2-D).
    n_state_bins = 2 + 2 * (20 if dims == 1 else 49)
    chunk_bytes = 50 * n_state_bins * 4
    device_chunks, host_chunks = _PLACEMENTS[placement]
    if host_chunks is not None:
        extra["replay_cache_bytes"] = int(host_chunks * chunk_bytes)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            checkpointed_inference,
            "default_device_cache_bytes",
            lambda nbytes: device_chunks * nbytes,
        )
        passes = _record_passes(patch)
        results, fitted = _fit(
            model,
            data,
            transition_representation="structured",
            chunk_size=50,
            estimate_encoding_model=False,
            return_outputs="all",
            store_log_likelihood=True,
            **extra,
        )
    assert model.state_space_.is_track_interior.sum() == n_state_bins
    fitted["log_likelihood_"] = np.asarray(model.log_likelihood_)
    fitted["discrete_transition_coefficients_"] = np.asarray(
        model.discrete_transition_coefficients_
    )
    return results, fitted, passes, chunk_bytes


@pytest.fixture(scope="module")
def recomputed_em():
    """``_placed_fit`` keeping no rows, by ``(dims, transitions)``."""
    cache = {}

    def get(dims, transitions):
        if (dims, transitions) not in cache:
            cache[dims, transitions] = _placed_fit(dims, transitions, "recompute")
        return cache[dims, transitions]

    return get


@pytest.mark.parametrize("dims", [1, 2])
@pytest.mark.parametrize("transitions", ["counts", "responses"])
@pytest.mark.parametrize("placement", ["recompute", "device", "host", "mixed"])
def test_structured_em_row_placement_does_not_change_results(
    recomputed_em, dims, transitions, placement
):
    """Rows kept on the device, in host memory or recomputed give identical fits."""
    reference, reference_fitted, _, _ = recomputed_em(dims, transitions)
    results, fitted, passes, chunk = _placed_fit(dims, transitions, placement)
    evaluations = [diagnostics["likelihood_evaluations"] for diagnostics in passes]
    device = [diagnostics["replay_cache_device_bytes"] for diagnostics in passes]
    host = [diagnostics["replay_cache_bytes"] for diagnostics in passes]
    # Six chunks per pass. The first pass keeps likelihood, filtered and
    # predicted rows (three chunks of bytes per chunk), the in-loop E-steps
    # after it filtered and predicted rows (two), and the final E-step, which
    # replays from the kept likelihood rows, nothing new.
    if placement == "recompute":
        assert evaluations == [12] * 4
        assert device == host == [0] * 4
    elif placement in ("device", "host"):
        assert evaluations == [6, 0, 0, 0]
        kept, other = (device, host) if placement == "device" else (host, device)
        assert kept == [18 * chunk, 12 * chunk, 12 * chunk, 0]
        assert other == [0] * 4
    else:
        # Chunk 0's likelihood and its filtered and predicted rows fill the
        # device; the likelihoods of chunks 1 and 2 fill the host, where
        # chunk 1's filtered and predicted rows do not fit. The replay
        # evaluates chunks 3 to 5 again. The patched device budget
        # is the same in every pass, while the kept host rows shrink the host
        # budget of later passes.
        assert evaluations == [9, 5, 3, 1]
        assert (device[0], host[0]) == (3 * chunk, 2 * chunk)
    for name in reference.data_vars:
        np.testing.assert_array_equal(results[name].values, reference[name].values)
    for name in ("marginal_log_likelihoods", "em_objectives", "em_previous_objectives"):
        np.testing.assert_array_equal(results.attrs[name], reference.attrs[name])
    assert fitted.keys() == reference_fitted.keys()
    for name, value in reference_fitted.items():
        np.testing.assert_array_equal(fitted[name], value)


def _uses_operator(model):
    return model.state_space_.transition_operator is not None


def test_auto_em_uses_dense_em_for_a_small_state_space(dense_fit):
    """Dense EM is faster where its transition matrix is small."""
    dense = dense_fit("sorted")
    model, data = _recording("sorted")
    auto = _fit(model, data, transition_representation="auto")
    assert not _uses_operator(model)
    assert model.state_space_.transition_representation == "dense"
    for name in dense[0].data_vars:
        np.testing.assert_allclose(
            auto[0][name].values,
            dense[0][name].values,
            **exact_on_cpu(FLOAT32_RELATIVE),
        )
    np.testing.assert_allclose(
        auto[1]["discrete_state_transitions_"],
        dense[1]["discrete_state_transitions_"],
        **exact_on_cpu(FLOAT32_RELATIVE),
    )


@pytest.mark.parametrize(
    "reason", ["large_transition", "dense_does_not_fit", "checkpoint_option"]
)
def test_auto_em_uses_structured_em_otherwise(reason, monkeypatch, tmp_path, dense_fit):
    import warnings

    from non_local_detector.models import _em

    kwargs = {}
    if reason == "large_transition":
        monkeypatch.setattr(_em, "_AUTO_DENSE_TRANSITION_BYTES", 1)
    elif reason == "dense_does_not_fit":
        monkeypatch.setattr(_em, "_device_memory_limit", lambda: 1)
    else:
        kwargs["result_path"] = tmp_path / "store"
    dense = dense_fit("sorted")
    model, data = _recording("sorted")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        auto = _fit(model, data, transition_representation="auto", **kwargs)
    fallback = [w for w in caught if "runs structured EM" in str(w.message)]
    # Only a memory fallback warns, and it points at the estimate_parameters call.
    assert [w.filename for w in fallback] == (
        [__file__] if reason == "dense_does_not_fit" else []
    )
    assert _uses_operator(model)
    _assert_same_fit(auto, dense)


def test_auto_em_keeps_structured_em_when_the_full_dense_matrix_is_over_budget():
    """Few interior bins on a large grid: the full dense transition is too big.

    Dense EM stores the transition over every state bin, so a small interior
    does not make it affordable; auto must keep the operator instead of
    exceeding max_dense_transition_bytes.
    """
    rng = np.random.default_rng(2)
    position_time = np.linspace(0, 6, 301)
    position = np.column_stack(
        (100 + 5 * np.sin(position_time), 100 + 5 * np.cos(position_time))
    )
    spike_times = [np.sort(position_time[rng.uniform(size=301) < 0.2])]
    model = NonLocalSortedSpikesDetector(
        environments=Environment(place_bin_size=2, position_range=((0, 200), (0, 200))),
        sampling_frequency=RATE,
    )
    results = model.estimate_parameters(
        position_time=position_time,
        position=position,
        spike_times=spike_times,
        time_edges=np.linspace(0, 6, N_BINS + 1),
        max_iter=1,
        transition_representation="auto",
    )
    n_bins = model.state_ind_.shape[0]
    assert n_bins**2 * 8 > model.state_space_.max_dense_transition_bytes
    assert model.is_track_interior_state_bins_.sum() ** 2 * 4 < 2**20
    assert _uses_operator(model)
    assert np.all(np.isfinite(results["acausal_state_probabilities"].values))


@pytest.mark.parametrize("available", [8 * 2**30, 64 * 2**30, None])
def test_default_replay_cache_is_capped_by_available_memory(available, monkeypatch):
    """The default budget is min(16 GiB, half the available host memory)."""
    from non_local_detector import checkpointed_inference

    monkeypatch.setattr(
        checkpointed_inference, "_available_host_bytes", lambda: available
    )
    budgets = []
    driver = checkpointed_inference.checkpointed_forward_backward

    def recording_driver(*args, **kwargs):
        budgets.append(kwargs["replay_cache_bytes"])
        return driver(*args, **kwargs)

    monkeypatch.setattr(
        checkpointed_inference, "checkpointed_forward_backward", recording_driver
    )
    model, data = _recording("sorted")
    model.estimate_parameters(
        **data, max_iter=1, transition_representation="structured"
    )
    expected = 4 * 2**30 if available == 8 * 2**30 else 16 * 2**30
    assert budgets
    assert set(budgets) == {expected}


# The test sets the device memory limit so auto picks structured EM; the
# warning that says so is checked in the next test.
@pytest.mark.filterwarnings(
    'ignore:EM with transition_representation="auto" runs structured EM because:UserWarning'
)
def test_auto_em_device_memory_boundary(monkeypatch):
    """Dense EM needs its arrays to fit in half the device memory."""
    from non_local_detector.models import _em

    model, data = _recording("sorted")
    n_time = N_BINS
    model.fit(
        data["position_time"],
        data["position"],
        data["spike_times"],
        transition_representation="auto",
    )
    n_bins = int(model.is_track_interior_state_bins_.sum())
    working = _em._DENSE_EM_WORKING_ARRAYS * n_time * n_bins * 4
    for limit, dense in ((2 * working, True), (2 * working - 2, False)):
        model.fit(
            data["position_time"],
            data["position"],
            data["spike_times"],
            transition_representation="auto",
        )
        monkeypatch.setattr(_em, "_device_memory_limit", lambda limit=limit: limit)
        model._choose_em_representation(n_time)
        assert _uses_operator(model) is not dense


@pytest.mark.parametrize("reason", ["memory", "fits", "large_transition"])
def test_auto_em_warns_when_memory_alone_rules_out_dense_em(reason, monkeypatch):
    """Falling back to structured EM for memory is slow, so auto says so.

    Structured EM can evaluate the likelihood again in every E-step, so a
    memory-driven fallback can cost several times the run time. It warns, naming the
    estimate, the limit and how to choose dense EM; a large transition (the
    intended speed choice) and a dense EM that fits stay silent.
    """
    import warnings

    from non_local_detector.models import _em

    model, data = _recording("sorted")
    n_time = N_BINS
    model.fit(
        data["position_time"],
        data["position"],
        data["spike_times"],
        transition_representation="auto",
    )
    n_bins = int(model.is_track_interior_state_bins_.sum())
    working = _em._DENSE_EM_WORKING_ARRAYS * n_time * n_bins * 4
    limit = 2 * working if reason == "fits" else 2 * working - 2
    monkeypatch.setattr(_em, "_device_memory_limit", lambda: limit)
    if reason == "large_transition":
        monkeypatch.setattr(_em, "_AUTO_DENSE_TRANSITION_BYTES", 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model._choose_em_representation(n_time)
    messages = [str(w.message) for w in caught if "structured EM" in str(w.message)]
    if reason == "memory":
        assert _uses_operator(model)
        assert len(messages) == 1
        assert f"{n_time} time bins x {n_bins} state bins" in messages[0]
        assert 'transition_representation="dense"' in messages[0]
    else:
        assert _uses_operator(model) is (reason == "large_transition")
        assert not messages


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {"transition_representation": "dense"},
            {"em_transition_representation": "dense", "em_n_chunks": 1},
        ),
        (
            {"transition_representation": "dense", "n_chunks": 3},
            {"em_transition_representation": "dense", "em_n_chunks": 3},
        ),
        (
            {"transition_representation": "auto"},
            {"em_transition_representation": "dense", "em_n_chunks": 1},
        ),
        (
            {"transition_representation": "structured"},
            {
                "em_transition_representation": "structured",
                "em_chunk_size": None,
                "em_replay_cache_bytes": None,
            },
        ),
        (
            {
                "transition_representation": "structured",
                "chunk_size": 40,
                "replay_cache_bytes": 0,
            },
            {
                "em_transition_representation": "structured",
                "em_chunk_size": 40,
                "em_replay_cache_bytes": 0,
            },
        ),
    ],
)
def test_results_record_the_em_path(kwargs, expected, tmp_path):
    """Users can tell from the results which EM path ran and with what chunks."""
    model, data = _recording("sorted")
    results = model.estimate_parameters(**data, max_iter=1, **kwargs)
    for name, value in expected.items():
        # None: a resolved default, recorded as a positive integer.
        if value is None:
            assert results.attrs[name] > 0
        else:
            assert results.attrs[name] == value
    other = {"em_n_chunks", "em_chunk_size", "em_replay_cache_bytes"} - set(expected)
    assert not other & set(results.attrs)
    if kwargs["transition_representation"] == "structured":
        model, data = _recording("sorted")
        stored = model.estimate_parameters(
            **data, max_iter=1, result_path=tmp_path / "store", **kwargs
        )
        # A default replay cache depends on the memory available at the call.
        for name, value in expected.items():
            if value is None:
                assert stored.attrs[name] > 0
            else:
                assert stored.attrs[name] == value


@pytest.mark.parametrize("n_chunks", [1, 3])
def test_dense_em_warns_before_exceeding_device_memory(n_chunks, monkeypatch):
    """A dense EM that cannot fit says so before it runs, and names the fix."""
    import warnings

    from non_local_detector.models import _em

    monkeypatch.setattr(_em, "_device_memory_limit", lambda: 1)
    model, data = _recording("sorted")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.estimate_parameters(
            **data, max_iter=1, n_chunks=n_chunks, transition_representation="dense"
        )
    messages = [str(w.message) for w in caught if "Dense EM needs" in str(w.message)]
    if n_chunks == 1:
        assert len(messages) == 1
        assert 'transition_representation="auto"' in messages[0]
    else:
        assert not messages


def test_dense_em_within_memory_does_not_warn(monkeypatch):
    import warnings

    from non_local_detector.models import _em

    monkeypatch.setattr(_em, "_device_memory_limit", lambda: 2**50)
    model, data = _recording("sorted")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.estimate_parameters(**data, max_iter=1, transition_representation="dense")
    assert not [w for w in caught if "Dense EM needs" in str(w.message)]


@pytest.mark.parametrize("family", ["sorted", "clusterless"])
@pytest.mark.parametrize("representation", ["dense", "structured"])
def test_estimate_parameters_rejects_every_bin_missing(family, representation):
    """With no observed bin there is nothing to fit, so EM refuses to start.

    Run anyway, EM drove every stay probability to 1 and then reported that
    it had not converged, which points at max_iter instead of the mask.
    The detector must be left unfitted.
    """
    from non_local_detector.exceptions import DataError

    model, data = _recording(family)
    n_time = len(data["time_edges"]) - 1
    with pytest.raises(DataError, match="every decode time bin is missing"):
        model.estimate_parameters(
            **data,
            is_missing=np.ones(n_time, dtype=bool),
            max_iter=2,
            transition_representation=representation,
        )
    assert not hasattr(model, "discrete_state_transitions_")
    # One observed bin is enough to run.
    is_missing = np.ones(n_time, dtype=bool)
    is_missing[0] = False
    model.estimate_parameters(
        **data,
        is_missing=is_missing,
        max_iter=1,
        transition_representation=representation,
    )


def _with_opaque_random_walks(model):
    """Swap RandomWalk blocks for a subclass the operator builder cannot read."""
    from dataclasses import dataclass, fields

    from non_local_detector.continuous_state_transitions import RandomWalk

    @dataclass
    class OpaqueRandomWalk(RandomWalk):
        pass

    model.continuous_transition_types = [
        [
            OpaqueRandomWalk(
                **{f.name: getattr(block, f.name) for f in fields(block) if f.init}
            )
            if type(block) is RandomWalk
            else block
            for block in row
        ]
        for row in model.continuous_transition_types
    ]
    return model


def test_auto_em_falls_back_to_dense_for_transitions_without_an_operator(tmp_path):
    """A transition "auto" cannot build in bounded form runs dense EM, as the
    dense constructor accepts it, in checkpoint chunks when a checkpoint
    option (a result_path, or chunk_size) asks for them; asking for
    structured EM still fails."""
    from non_local_detector.transition_operators import UnsupportedTransitionError

    model, data = _recording("sorted")
    results = _with_opaque_random_walks(model).estimate_parameters(
        **data, max_iter=1, transition_representation="auto"
    )
    assert results.attrs["em_transition_representation"] == "dense"
    assert not _uses_operator(model)
    model, data = _recording("sorted")
    stored = _with_opaque_random_walks(model).estimate_parameters(
        **data,
        max_iter=1,
        transition_representation="auto",
        result_path=tmp_path / "em",
    )
    assert stored.attrs["em_transition_representation"] == "dense"
    assert stored.attrs["em_chunk_size"] > 0
    assert not _uses_operator(model)
    for name in results.data_vars:
        np.testing.assert_allclose(
            stored[name].values, results[name].values, **FLOAT32_ROUNDING
        )
    model, data = _recording("sorted")
    chunked = _with_opaque_random_walks(model).estimate_parameters(
        **data, max_iter=1, transition_representation="auto", chunk_size=50
    )
    assert chunked.attrs["em_transition_representation"] == "dense"
    assert chunked.attrs["em_chunk_size"] == 50
    assert not _uses_operator(model)
    for name in results.data_vars:
        np.testing.assert_allclose(
            chunked[name].values, results[name].values, **FLOAT32_ROUNDING
        )
    model, data = _recording("sorted")
    with pytest.raises(UnsupportedTransitionError):
        _with_opaque_random_walks(model).estimate_parameters(
            **data, max_iter=1, transition_representation="structured"
        )
