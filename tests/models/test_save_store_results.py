"""``save_results`` of a result read lazily from its result store.

A variable larger than the store's ``max_read_bytes`` cannot be read whole,
so it is written to the netCDF file in blocks of rows within that budget
(the store's reader raises ``MemoryError`` for any larger read, so a save
that succeeds stayed within it). The file must hold what the store holds,
and what a save of the whole variables writes.
"""

import sys

import numpy as np
import pytest
import xarray as xr

from non_local_detector.exceptions import ValidationError


@pytest.fixture
def stored(checkpoint_recording, tmp_path):
    """A fitted detector and the store of its prediction, 100 bins in chunks of 13."""
    model, fit, predict = checkpoint_recording("sorted")
    model.fit(**fit)
    store = tmp_path / "store"
    model.predict(**predict, result_path=store, chunk_size=13, return_outputs="all")
    return model, store


@pytest.fixture
def needs_netcdf4():
    """Skip without netCDF4, which writes variables in blocks."""
    pytest.importorskip("netCDF4")


def _row_bytes(results: xr.Dataset, name: str) -> int:
    variable = results[name]
    return variable.nbytes // variable.sizes["time"]


def _file_layout(path) -> dict:
    """Attributes of a netCDF file and the layout of each of its variables."""
    netCDF4 = pytest.importorskip("netCDF4")
    with netCDF4.Dataset(path) as file:
        return {
            "format": file.data_model,
            "attributes": {name: repr(file.getncattr(name)) for name in file.ncattrs()},
            "dimensions": {name: len(size) for name, size in file.dimensions.items()},
            "variables": {
                name: (
                    variable.dtype,
                    variable.dimensions,
                    variable.chunking(),
                    variable.filters(),
                    {key: repr(variable.getncattr(key)) for key in variable.ncattrs()},
                )
                for name, variable in file.variables.items()
            },
        }


@pytest.mark.parametrize(
    ("deferred", "rows"),
    [("every variable", 1), ("every variable", 3), ("state_bins variables", 7)],
)
def test_a_result_beyond_the_read_budget_is_saved_in_blocks(
    stored, tmp_path, deferred, rows, needs_netcdf4
):
    """The budget holds a few rows of the posterior, whose 100 rows are
    written in blocks of them; the state probabilities, four values a row,
    are written in blocks under the smaller budget and whole under the
    larger. A budget of one row holds less than the state-bin index, which
    is in memory and written whole."""
    model, store = stored
    whole = model.load_results(store)
    budget = rows * _row_bytes(whole, "acausal_posterior")
    lazy = model.load_results(store, max_read_bytes=budget)
    beyond_budget = {
        name for name, variable in lazy.data_vars.items() if variable.nbytes > budget
    }
    assert "acausal_posterior" in beyond_budget
    assert (beyond_budget == set(lazy.data_vars)) == (deferred == "every variable")

    model.save_results(lazy, tmp_path / "blocks.nc")
    model.save_results(whole, tmp_path / "whole.nc")

    with model.load_results(tmp_path / "blocks.nc") as restored:
        assert set(restored.data_vars) == set(whole.data_vars)
        for name, variable in whole.data_vars.items():
            assert restored[name].dtype == variable.dtype, name
            assert restored[name].dims == variable.dims, name
            np.testing.assert_array_equal(
                restored[name].values, variable.values, err_msg=name
            )
        assert restored.indexes["state_bins"].equals(whole.indexes["state_bins"])
        assert set(restored.coords) == set(whole.coords)
        for name in ("time", "time_bin_start", "time_bin_end", "is_missing"):
            np.testing.assert_array_equal(restored[name], whole[name], err_msg=name)
    # The file is the one a save of the whole variables writes: to xarray,
    # and attribute by attribute to any other reader of netCDF.
    with (
        xr.open_dataset(tmp_path / "blocks.nc") as blocks,
        xr.open_dataset(tmp_path / "whole.nc") as reference,
    ):
        xr.testing.assert_identical(blocks, reference)
    assert _file_layout(tmp_path / "blocks.nc") == _file_layout(tmp_path / "whole.nc")
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "blocks.nc",
        "store",
        "whole.nc",
    ]


def test_a_save_in_blocks_keeps_each_variable_encoding(stored, tmp_path, needs_netcdf4):
    """A variable's ``encoding`` (compression, storage dtype, fill value)
    gives the file a save of the whole variable writes."""
    model, store = stored
    whole = model.load_results(store)
    lazy = model.load_results(
        store, max_read_bytes=3 * _row_bytes(whole, "acausal_posterior")
    )
    encoding = {"zlib": True, "complevel": 4, "dtype": "float32", "_FillValue": -1.0}
    for results in (whole, lazy):
        results["acausal_posterior"].encoding.update(encoding)

    model.save_results(lazy, tmp_path / "blocks.nc")
    model.save_results(whole, tmp_path / "whole.nc")

    layout = _file_layout(tmp_path / "blocks.nc")
    dtype, _, _, filters, attributes = layout["variables"]["acausal_posterior"]
    assert dtype == np.float32
    assert filters["zlib"]
    assert attributes["_FillValue"] == repr(np.float32(-1.0))
    assert layout == _file_layout(tmp_path / "whole.nc")
    with (
        xr.open_dataset(tmp_path / "blocks.nc") as blocks,
        xr.open_dataset(tmp_path / "whole.nc") as reference,
    ):
        xr.testing.assert_identical(blocks, reference)


def _assert_refused(model, lazy, tmp_path, match):
    """The save raises before writing, keeping an existing file."""
    filename = tmp_path / "results.nc"
    filename.write_bytes(b"previous results")

    with pytest.raises(ValidationError, match=match) as error:
        model.save_results(lazy, filename)

    assert "acausal_posterior" in str(error.value)
    assert filename.read_bytes() == b"previous results"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["results.nc", "store"]


def test_saving_beyond_the_read_budget_needs_netcdf4(stored, tmp_path, monkeypatch):
    """Without netCDF4 xarray writes netCDF3, each variable whole, so a
    variable that cannot be read whole is refused, naming what to install."""
    model, store = stored
    whole = model.load_results(store)
    lazy = model.load_results(store, max_read_bytes=whole.acausal_posterior.nbytes // 2)
    # None makes ``import netCDF4`` raise ImportError.
    monkeypatch.setitem(sys.modules, "netCDF4", None)

    _assert_refused(model, lazy, tmp_path, match="netCDF4")


def test_a_row_beyond_the_read_budget_is_refused(stored, tmp_path, needs_netcdf4):
    """Blocks are whole rows, so a budget below one row leaves nothing to
    write within it."""
    model, store = stored
    whole = model.load_results(store)
    lazy = model.load_results(
        store, max_read_bytes=_row_bytes(whole, "acausal_posterior") - 1
    )

    _assert_refused(model, lazy, tmp_path, match="less than one row")


def test_a_save_in_blocks_that_fails_keeps_the_previous_file(
    stored, tmp_path, needs_netcdf4
):
    """The blocks are written beside the destination, which is replaced only
    by a complete file: a store chunk that cannot be read fails the save and
    leaves the previous file."""
    model, store = stored
    whole = model.load_results(store)
    lazy = model.load_results(
        store, max_read_bytes=7 * _row_bytes(whole, "acausal_posterior")
    )
    filename = tmp_path / "results.nc"
    filename.write_bytes(b"previous results")
    # The last chunk of the posterior: earlier blocks are written first.
    (store / "acausal_posterior-91-100.npy").unlink()

    with pytest.raises(FileNotFoundError):
        model.save_results(lazy, filename)

    assert filename.read_bytes() == b"previous results"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["results.nc", "store"]
