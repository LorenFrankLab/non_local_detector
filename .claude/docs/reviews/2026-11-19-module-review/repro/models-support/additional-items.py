"""Spot checks of two of the behaviour reviewer's one-line items for models-support.

1. (reviewer: unverified) save_results of a max_iter=0 EM result writes a
   zero-length em_previous_objectives attribute; does it survive a
   save_results / load_results round trip, and does each installed netCDF
   backend write an empty array attribute?
2. n_chunks <= 0 passes _validate_estimation_arguments; with dense EM the
   call then fails after the internal fit with a NumPy message.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-support/additional-items.py

Observed (2026-11-19, main at 23369aa3): see the bottom of this file.
"""

import importlib.util
import tempfile
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

import non_local_detector
from non_local_detector import (
    Environment,
    NonLocalSortedSpikesDetector,
    time_edges_from_centers,
)
from non_local_detector.simulate.sorted_spikes_simulation import make_simulated_data

print("package:", non_local_detector.__file__)
warnings.simplefilter("ignore")

_, position, spike_times, time, _, fs, _, _ = make_simulated_data(
    sampling_frequency=500, n_neurons=8, seed=0
)
n = 3_000
time, position = time[:n], np.asarray(position)[:n, None]
spike_times = [st[st <= time[-1]] for st in spike_times]
edges = time_edges_from_centers(time)


def make():
    return NonLocalSortedSpikesDetector(
        environments=Environment(place_bin_size=5.0, position_range=((0.0, 175.0),)),
        infer_track_interior=False,
        sorted_spikes_algorithm_params={"position_std": 6.0, "disable_progress_bar": True},
    )


print("\n-- 1. max_iter=0 EM result through save_results / load_results --")
detector = make()
results = detector.estimate_parameters(
    time, position, spike_times, time_edges=edges, max_iter=0
)
for name in ("marginal_log_likelihoods", "em_objectives", "em_previous_objectives"):
    value = results.attrs[name]
    print(f"in memory {name}: dtype {value.dtype}, shape {value.shape}")

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "results.nc"
    try:
        detector.save_results(results, path)
        loaded = detector.load_results(path)
        for name in ("marginal_log_likelihoods", "em_objectives", "em_previous_objectives"):
            value = loaded.attrs.get(name, "<absent>")
            print(
                f"after save_results/load_results {name}:",
                type(value).__name__,
                getattr(value, "dtype", ""),
                getattr(value, "shape", ""),
            )
        loaded.close()
    except Exception as error:  # noqa: BLE001 -- the error type is the result
        print("save_results/load_results raises", type(error).__name__, str(error)[:200])

    print("installed backends:", {m: importlib.util.find_spec(m) is not None for m in ("netCDF4", "h5netcdf", "scipy")})
    tiny = xr.Dataset({"x": ("t", np.arange(3.0))}, attrs={"empty": np.asarray([], dtype=np.float64)})
    for engine in ("netcdf4", "h5netcdf", "scipy"):
        target = Path(folder) / f"tiny_{engine}.nc"
        try:
            tiny.to_netcdf(target, engine=engine)
            with xr.open_dataset(target, engine=engine) as back:
                value = back.attrs.get("empty", "<absent>")
                print(
                    f"plain xarray, engine={engine}: empty float64 attribute reads back as",
                    type(value).__name__,
                    repr(value)[:60],
                )
        except Exception as error:  # noqa: BLE001 -- the error type is the result
            print(f"plain xarray, engine={engine}: raises", type(error).__name__, str(error)[:120])

print("\n-- 2. n_chunks <= 0 with dense EM --")
for n_chunks in (0, -1):
    detector = make()
    try:
        detector.estimate_parameters(
            time,
            position,
            spike_times,
            time_edges=edges,
            max_iter=1,
            n_chunks=n_chunks,
            transition_representation="dense",
        )
        print(f"n_chunks={n_chunks}: returns normally")
    except Exception as error:  # noqa: BLE001 -- the error type is the result
        print(
            f"n_chunks={n_chunks}: raises {type(error).__name__}: {str(error).splitlines()[0][:120]}"
            f" | detector fitted afterwards: {hasattr(detector, 'state_space_')}"
        )

# Observed output (2026-11-19, main at 23369aa3, macOS arm64, float32):
#
# -- 1. max_iter=0 EM result through save_results / load_results --
# in memory marginal_log_likelihoods: dtype float64, shape (1,)
# in memory em_objectives: dtype float64, shape (1,)
# in memory em_previous_objectives: dtype float64, shape (0,)
# after save_results/load_results marginal_log_likelihoods: ndarray float64 (1,)
# after save_results/load_results em_objectives: ndarray float64 (1,)
# after save_results/load_results em_previous_objectives: ndarray float64 (0,)
# installed backends: {'netCDF4': True, 'h5netcdf': False, 'scipy': True}
# plain xarray, engine=netcdf4: empty float64 attribute reads back as ndarray array([], dtype=float64)
# plain xarray, engine=h5netcdf: raises ModuleNotFoundError No module named 'h5netcdf'   (not installed: untested)
# plain xarray, engine=scipy: empty float64 attribute reads back as ndarray array([], dtype='>f8')
#
# -- 2. n_chunks <= 0 with dense EM --
# n_chunks=0: raises ValueError: number sections must be larger than 0. | detector fitted afterwards: False
# n_chunks=-1: raises ValueError: number sections must be larger than 0. | detector fitted afterwards: False
