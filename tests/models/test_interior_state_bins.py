"""Results list the state bins the model computes; ``to_full_grid`` pads them.

Checked for every driver that builds results (dense and checkpointed
``predict``, dense and structured ``estimate_parameters``) on a track graph
with gap bins, a 2-D grid with off-track bins (with and without
position-less states) and two environments of different sizes.
"""

import json
import shutil
import warnings

import numpy as np
import pytest
import xarray as xr

from non_local_detector import Environment
from non_local_detector._state_bins import _scatter_columns
from non_local_detector.analysis import get_position_posterior, to_full_grid
from non_local_detector.exceptions import ValidationError
from non_local_detector.models._results import state_bin_positions
from tests.models._layout_cases import CASES, STRUCTURED_REPRESENTATION, build_case

pytestmark = [
    # The two-environment case jumps between environments once.
    pytest.mark.filterwarnings("ignore:Tracking moves up to"),
]

DRIVERS = ("predict", "predict_store", "em_dense", "em_structured", "em_store")
STATE_BINS_VARIABLES = (
    "acausal_posterior",
    "causal_posterior",
    "predictive_posterior",
    "log_likelihood",
)


def _decode(case, driver, store):
    """The fitted model of ``case`` and its results from ``driver``."""
    model, fit, predict = build_case(case)
    if driver.startswith("predict"):
        model.fit(**fit)
        options = (
            {
                "inference_mode": "checkpointed",
                "output_mode": "spatial",
                "result_path": store,
                "chunk_size": 37,
            }
            if driver == "predict_store"
            else {}
        )
        return model, model.predict(**predict, return_outputs="all", **options)
    representation = (
        "dense" if driver == "em_dense" else STRUCTURED_REPRESENTATION[case]
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "EM did not converge")
        results = model.estimate_parameters(
            **fit,
            time_edges=predict["time_edges"],
            max_iter=1,
            return_outputs="all",
            transition_representation=representation,
            chunk_size=None if driver == "em_dense" else 45,
            result_path=store if driver == "em_store" else None,
        )
    return model, results


@pytest.fixture(
    scope="module",
    params=[(case, driver) for case in CASES for driver in DRIVERS],
    ids=lambda param: "-".join(param),
)
def decoded(request, tmp_path_factory):
    """``(model, results, store)`` of one case and driver."""
    store = tmp_path_factory.mktemp("store") / "result"
    model, results = _decode(*request.param, store)
    return model, results, store


def _full_grid_labels(model):
    """State index, position and environment of every state bin of ``model``."""
    environments = np.asarray(
        [obs.environment_name for obs in model.state_space_.observation_models]
    )
    return (
        model.state_ind_,
        np.concatenate(state_bin_positions(model)),
        environments[model.state_ind_],
    )


def _positions(results):
    return np.column_stack(
        [results[name].values for name in results.indexes["state_bins"].names[1:]]
    )


def _assert_identical(actual, expected):
    """Identical, levels included.

    Compared as levels: the MultiIndex's tuples hold NaN positions, which
    tuple equality does not match.
    """
    assert actual.indexes["state_bins"].names == expected.indexes["state_bins"].names
    xr.testing.assert_identical(
        actual.reset_index("state_bins"), expected.reset_index("state_bins")
    )


def _padded_values(values, interior):
    padded = np.full((*values.shape[:-1], interior.size), np.nan, dtype=values.dtype)
    padded[..., interior] = values
    return padded


def test_the_cases_have_bins_off_the_track():
    """And between them a state without a position and a second environment."""
    n_environments, has_place_bins = set(), set()
    for case in CASES:
        model, fit, _ = build_case(case)
        interior = model.fit(**fit).is_track_interior_state_bins_
        assert 0 < interior.sum() < interior.size, case
        n_environments.add(len(model.environments_))
        has_place_bins |= {
            model.state_space_.has_place_bins(state)
            for state in range(len(model.state_names))
        }
    assert n_environments == {1, 2}
    assert has_place_bins == {True, False}


def test_results_hold_only_the_bins_the_model_computes(decoded):
    model, results, _ = decoded
    interior = model.is_track_interior_state_bins_
    state_ind, position, environment = _full_grid_labels(model)

    assert results.sizes["state_bins"] == interior.sum()
    assert results.attrs["state_bins_layout"] == "track_interior"
    np.testing.assert_array_equal(results.state_ind, state_ind[interior])
    np.testing.assert_array_equal(_positions(results), position[interior])
    np.testing.assert_array_equal(results.environment, environment[interior])
    for name in STATE_BINS_VARIABLES:
        assert results[name].dims == ("time", "state_bins")
        assert results[name].dtype == np.float32
        assert not np.isnan(results[name].values).any(), name
    np.testing.assert_allclose(results.acausal_posterior.sum("state_bins"), 1.0, 1e-5)


def test_each_bin_names_its_row_in_its_environments_grid(decoded):
    model, results, _ = decoded
    place_bin = results.place_bin_ind.values
    positions = _positions(results)

    assert results.place_bin_ind.dims == ("state_bins",)
    assert place_bin.dtype.kind == "i"
    assert "place_bin_ind" not in results.indexes["state_bins"].names
    for state, observation in enumerate(model.state_space_.observation_models):
        of_state = results.state_ind.values == state
        if not model.state_space_.has_place_bins(state):
            np.testing.assert_array_equal(place_bin[of_state], [-1])
            continue
        environment = model._get_environment_by_name(observation.environment_name)
        np.testing.assert_array_equal(
            place_bin[of_state], np.flatnonzero(environment.is_track_interior_.ravel())
        )
        np.testing.assert_array_equal(
            environment.place_bin_centers_[place_bin[of_state]], positions[of_state]
        )


def test_to_full_grid_gives_every_place_bin_with_nan_off_the_track(decoded):
    model, results, _ = decoded
    interior = model.is_track_interior_state_bins_
    state_ind, position, environment = _full_grid_labels(model)

    padded = to_full_grid(results, model)

    assert padded.sizes == {**results.sizes, "state_bins": interior.size}
    assert padded.attrs.keys() == results.attrs.keys()
    assert padded.attrs["state_bins_layout"] == "full_grid"
    assert results.attrs["state_bins_layout"] == "track_interior"
    for name in results.attrs.keys() - {"state_bins_layout", "_native_metadata"}:
        np.testing.assert_array_equal(padded.attrs[name], results.attrs[name])
    assert set(padded.variables) == set(results.variables) - {"place_bin_ind"}
    assert padded.indexes["state_bins"].names == results.indexes["state_bins"].names
    np.testing.assert_array_equal(padded.state_ind, state_ind)
    assert padded.state_ind.dtype == results.state_ind.dtype
    np.testing.assert_array_equal(_positions(padded), position)
    np.testing.assert_array_equal(padded.environment, environment)
    np.testing.assert_array_equal(
        padded.state, np.asarray(model.state_space_.state_names)[state_ind]
    )
    for name, variable in results.data_vars.items():
        assert padded[name].dims == variable.dims
        assert padded[name].dtype == variable.dtype
        expected = (
            _padded_values(variable.values, interior)
            if "state_bins" in variable.dims
            else variable.values
        )
        np.testing.assert_array_equal(padded[name].values, expected)
    for name in (
        set(results.coords)
        - set(results.indexes["state_bins"].names)
        - {
            "state_bins",
            "state_ind",
            "environment",
            "place_bin_ind",
        }
    ):
        xr.testing.assert_identical(padded[name].variable, results[name].variable)


def test_to_full_grid_takes_the_environments_and_single_variables(decoded):
    model, results, _ = decoded
    padded = to_full_grid(results, model)

    _assert_identical(to_full_grid(results, model.environments_), padded)
    if len(model.environments_) == 1:
        _assert_identical(to_full_grid(results, model.environments_[0]), padded)
    _assert_identical(
        to_full_grid(results.acausal_posterior, model).compute(),
        padded.acausal_posterior.compute(),
    )


def test_to_full_grid_leaves_the_full_grid_unchanged(decoded):
    model, results, _ = decoded
    padded = to_full_grid(results, model)

    assert to_full_grid(padded, model) is padded
    posterior = padded.acausal_posterior
    assert to_full_grid(posterior, model) is posterior
    without_bins = results.drop_dims("state_bins")
    assert to_full_grid(without_bins, model) is without_bins


def test_to_full_grid_pads_a_selection_as_the_full_grid_is_selected(decoded):
    model, results, _ = decoded
    padded = to_full_grid(results, model).compute()
    last_state = results.state.values[-1]
    environment = results.environment.values[-1]
    reversed_bins = results.isel(state_bins=slice(None, None, -1))

    _assert_identical(
        to_full_grid(results.isel(time=slice(3, 9)), model).compute(),
        padded.isel(time=slice(3, 9)),
    )
    _assert_identical(
        to_full_grid(
            results.isel(state_bins=results.state == last_state), model
        ).compute(),
        padded.isel(state_bins=padded.state == last_state),
    )
    _assert_identical(
        to_full_grid(
            results.isel(state_bins=results.environment == environment), model
        ).compute(),
        padded.isel(state_bins=padded.environment == environment),
    )
    # The states come in their order in the results, each one's bins in the
    # grid's order whatever theirs was.
    states = dict.fromkeys(reversed_bins.state.values)
    in_reversed_state_order = np.concatenate(
        [np.flatnonzero(padded.state.values == state) for state in states]
    )
    _assert_identical(
        to_full_grid(reversed_bins, model).compute(),
        padded.isel(state_bins=in_reversed_state_order),
    )


def test_padding_a_stored_result_reads_nothing_until_asked(decoded):
    model, results, store = decoded
    if not store.exists():
        pytest.skip("results are in memory")
    interior = model.is_track_interior_state_bins_
    row_bytes = 4 * interior.size

    padded = to_full_grid(results, model, max_read_bytes=3 * row_bytes)
    posterior = padded.acausal_posterior
    reversed_bins = to_full_grid(
        results.acausal_posterior.isel(state_bins=slice(None, None, -1)), model
    )

    assert results.acausal_posterior.variable._in_memory is False
    assert posterior.variable._in_memory is False
    assert reversed_bins.variable._in_memory is False
    np.testing.assert_array_equal(
        posterior.isel(time=slice(4, 7)).values,
        _padded_values(results.acausal_posterior.values, interior)[4:7],
    )
    with pytest.raises(MemoryError, match="max_read_bytes"):
        _ = posterior.values
    # By default one read may be as large as the store's own limit.
    np.testing.assert_array_equal(
        to_full_grid(results, model).acausal_posterior.values,
        _padded_values(results.acausal_posterior.values, interior),
    )
    np.testing.assert_array_equal(
        reversed_bins.sel(state=results.state.values[-1]).values,
        to_full_grid(results, model)
        .acausal_posterior.sel(state=results.state.values[-1])
        .values,
    )


def test_the_layout_survives_saving_and_loading(decoded, tmp_path):
    model, results, store = decoded
    filename = tmp_path / "results.nc"
    model.save_results(results, filename)

    with model.load_results(filename) as loaded:
        loaded = loaded.compute()

    assert loaded.attrs["state_bins_layout"] == "track_interior"
    assert loaded.place_bin_ind.dtype == results.place_bin_ind.dtype
    assert loaded.indexes["state_bins"].names == results.indexes["state_bins"].names
    np.testing.assert_array_equal(loaded.place_bin_ind, results.place_bin_ind)
    xr.testing.assert_equal(
        to_full_grid(loaded, model).reset_index("state_bins"),
        to_full_grid(results, model).compute().reset_index("state_bins"),
    )
    if store.exists():
        reopened = model.load_results(store)
        assert reopened.attrs["state_bins_layout"] == "track_interior"
        assert reopened.acausal_posterior.variable._in_memory is False
        _assert_identical(reopened.compute(), results.compute())


def test_a_store_written_before_the_layout_was_named_loads_padded(decoded, tmp_path):
    """Its manifest has no ``state_bins_layout``; it loads as it did then."""
    model, results, store = decoded
    if not store.exists():
        pytest.skip("results are in memory")
    earlier = tmp_path / "earlier"
    shutil.copytree(store, earlier)
    manifest = json.loads((earlier / "manifest.json").read_text())
    del manifest["attrs"]["state_bins_layout"]
    (earlier / "manifest.json").write_text(json.dumps(manifest))

    loaded = model.load_results(earlier)

    assert "state_bins_layout" not in loaded.attrs
    assert "place_bin_ind" not in loaded.coords
    assert loaded.acausal_posterior.variable._in_memory is False
    assert to_full_grid(loaded, model) is loaded
    expected = to_full_grid(results, model).compute()
    del expected.attrs["state_bins_layout"]
    _assert_identical(loaded.compute(), expected)


@pytest.fixture(scope="module")
def predicted():
    """``{case: (model, results)}`` of a dense ``predict``."""
    decodes = {}
    for case in ("track_graph", "open_field"):
        model, fit, predict = build_case(case)
        decodes[case] = model.fit(**fit), model.predict(**predict)
    return decodes


@pytest.fixture(scope="module")
def open_field(predicted):
    return predicted["open_field"]


# xarray warns when a variable labelled with a MultiIndex is assigned to a
# Dataset that has the index, whichever bins the index lists.
@pytest.mark.filterwarnings("ignore:Deleting a single level of a MultiIndex")
def test_a_per_bin_array_of_the_detector_is_labelled_at_its_computed_bins(predicted):
    """As Spyglass stores a detector's initial conditions with its results."""
    for model, results in predicted.values():
        interior = model.is_track_interior_state_bins_
        with pytest.raises(ValueError, match="conflicting sizes"):
            xr.DataArray(
                model.initial_conditions_,
                dims=("state_bins",),
                coords={"state_bins": results.coords["state_bins"]},
            )

        stored = results.copy()
        stored["initial_conditions"] = xr.DataArray(
            model.initial_conditions_[interior],
            dims=("state_bins",),
            coords={"state_bins": stored.coords["state_bins"]},
            name="initial_conditions",
        )

        # Every bin's value is at the bin the padded layout labelled it with.
        padded = to_full_grid(stored, model)
        np.testing.assert_array_equal(
            padded.initial_conditions.values[interior],
            model.initial_conditions_[interior],
        )
        assert np.isnan(padded.initial_conditions.values[~interior]).all()


def test_the_most_likely_bin_maps_to_its_row_in_the_grid(predicted):
    """An index among the computed bins is not a row of the full grid."""
    model, results = predicted["track_graph"]
    full_grid = get_position_posterior(to_full_grid(results, model).acausal_posterior)
    expected = full_grid.argmax("position").values
    posterior = get_position_posterior(results.acausal_posterior)
    among_computed = posterior.argmax("position").values
    assert (among_computed != expected).any()
    np.testing.assert_array_equal(
        posterior.place_bin_ind.values[among_computed], expected
    )

    model, results = predicted["open_field"]
    position_dims = ("x_position", "y_position")
    full_grid = get_position_posterior(to_full_grid(results, model).acausal_posterior)
    expected = full_grid.stack(bin=position_dims).argmax("bin").values
    bins = get_position_posterior(results.acausal_posterior).stack(bin=position_dims)
    among_computed = bins.argmax("bin").values
    assert (among_computed != expected).any()
    np.testing.assert_array_equal(bins.place_bin_ind.values[among_computed], expected)
    np.testing.assert_array_equal(
        model.environments_[0].place_bin_centers_[expected],
        np.column_stack([bins[dim].values[among_computed] for dim in position_dims]),
    )

    for model, results in predicted.values():
        expected = (
            to_full_grid(results.acausal_posterior, model).argmax("state_bins").values
        )
        computed = np.flatnonzero(model.is_track_interior_state_bins_)
        among_computed = results.acausal_posterior.argmax("state_bins").values
        np.testing.assert_array_equal(computed[among_computed], expected)
        np.testing.assert_array_equal(
            results.state_ind.values[among_computed], model.state_ind_[expected]
        )


def test_bins_that_cannot_be_placed_are_refused(open_field):
    model, results = open_field
    posterior = results.acausal_posterior

    with pytest.raises(ValueError, match="no 'place_bin_ind' coordinate"):
        to_full_grid(results.drop_vars("place_bin_ind"), model)
    # Selecting one state by name drops the ``state`` level.
    with pytest.raises(ValueError, match="Pad before selecting a state"):
        to_full_grid(posterior.sel(state="Non-Local Continuous"), model)
    with pytest.raises(ValueError, match="more than once"):
        to_full_grid(xr.concat([posterior, posterior], "state_bins"), model)
    with pytest.raises(ValueError, match="floating-point"):
        to_full_grid(posterior > 0.5, model)


def test_environments_that_do_not_fit_the_results_are_refused(open_field):
    model, results = open_field
    smaller = Environment(place_bin_size=2, position_range=((0, 4), (0, 4)))
    smaller = smaller.fit_place_grid(np.array([[1.0, 1.0], [3.0, 3.0]]))
    track = Environment(place_bin_size=2, position_range=((0, 60),))
    track = track.fit_place_grid(np.linspace(0, 60, 31)[:, None])
    other = Environment(environment_name="other")
    # As many place bins as the results' environment, somewhere else.
    moved = Environment(place_bin_size=2, position_range=((50, 60), (50, 60)))
    moved = moved.fit_place_grid(np.array([[51.0, 51.0], [59.0, 59.0]]))
    assert moved.place_bin_centers_.shape == (
        model.environments_[0].place_bin_centers_.shape
    )

    with pytest.raises(ValueError, match="are not at the positions"):
        to_full_grid(results, moved)
    with pytest.raises(ValueError, match="do not fit the grid"):
        to_full_grid(results, smaller)
    with pytest.raises(ValueError, match="do not fit the grid"):
        to_full_grid(results, track)
    with pytest.raises(ValidationError, match="No environment named"):
        to_full_grid(results, [other])


@pytest.mark.parametrize("n_time", [0, 1, 7, 37])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_scattered_columns_leave_nan_elsewhere(n_time, dtype, monkeypatch):
    """For row counts below, at and across the block size, in the dtype given."""
    import non_local_detector._state_bins as state_bins

    rng = np.random.default_rng(3)
    interior = rng.random(23) < 0.6
    values = rng.random((n_time, interior.sum())).astype(dtype)
    # Seven rows per block, so 37 rows span six blocks and a partial one.
    monkeypatch.setattr(
        state_bins, "_SCATTER_BLOCK_BYTES", 7 * 23 * np.dtype(dtype).itemsize
    )

    scattered = _scatter_columns(values, np.flatnonzero(interior), interior.size)

    assert scattered.dtype == dtype
    np.testing.assert_array_equal(scattered, _padded_values(values, interior))


def test_scattering_one_row_or_a_stack_of_tables():
    rng = np.random.default_rng(3)
    interior = rng.random(23) < 0.6
    columns = np.flatnonzero(interior)
    row = rng.random(interior.sum()).astype(np.float32)
    stack = rng.random((5, 3, interior.sum()))

    np.testing.assert_array_equal(
        _scatter_columns(row, columns, interior.size), _padded_values(row, interior)
    )
    np.testing.assert_array_equal(
        _scatter_columns(stack, columns, interior.size),
        _padded_values(stack, interior),
    )
