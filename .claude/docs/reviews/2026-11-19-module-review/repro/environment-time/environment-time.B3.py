"""environment-time.B3: float32 position gives a float32 grid that a saved model cannot rebuild.

Claim
-----
``get_grid`` hands position's dtype to ``np.histogramdd`` (environment.py:2186),
so float32 position without ``position_range`` gives float32 ``edges_`` and
float32-rounded bin centres. ``fit_place_grid_from_edges`` casts the edges to
float64 (1294) and recomputes the centres in float64, so the rebuilt grid
differs in dtype and in the centres' last bits. Predicted by the reviewer:
a saved model (.nld) refuses to decode after loading.

Reference: the grid fitted on the same samples cast to float64, and the
detector's own posterior before saving.

Run from the repository root:
    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/environment-time/environment-time.B3.py

Observed (main at 23369aa3, 2026-11-19; NumPy 2.4.1)
----------------------------------------------------
Environment level, 2-D float32 position:
    edges_ dtype float32, place_bin_centers_ dtype float32
    rebuilt from edges: float64; centres differ from the fitted ones at
    38 of 96 values (max |difference| 1.9e-6, half a float32 ulp at 32-64)
    environment_grid_fingerprint: differs
Environment level, same samples as float64: rebuilt grid identical (dtype and bits).
Detector level (SortedSpikesDecoder, float32 position):
    fit, predict: ok. save_model, load_model: ok.
    loaded.predict(...) raises ValidationError "Encoding model was fit on a
    different environment grid; ..." (hint blames a refit or another
    platform/version).
    With the position cast to float64 the same round trip decodes and the
    posterior matches the fitted detector's (max |difference| 0.0).
"""

import tempfile
import warnings
from pathlib import Path

import numpy as np

from non_local_detector import SortedSpikesDecoder
from non_local_detector.environment import Environment
from non_local_detector.likelihoods.common import environment_grid_fingerprint
from non_local_detector.time_edges import time_edges_from_centers

rng = np.random.default_rng(0)
n_time = 4000
time = np.arange(n_time) / 500.0
# A smooth 2-D path covering roughly [3, 57] x [11, 43] cm, not on round numbers.
position64 = np.stack(
    [
        30.123 + 27.0 * np.sin(2 * np.pi * time / 3.1),
        27.457 + 16.0 * np.cos(2 * np.pi * time / 1.7),
    ],
    axis=1,
)
position32 = position64.astype(np.float32)

print("== Environment level ==")
for name, position in (("float32", position32), ("float64", position32.astype(float))):
    fitted = Environment(place_bin_size=10.0).fit_place_grid(position)
    rebuilt = Environment(place_bin_size=10.0).fit_place_grid_from_edges(
        fitted.edges_, fitted.is_track_interior_
    )
    a, b = fitted.place_bin_centers_, rebuilt.place_bin_centers_
    print(f"position {name}:")
    print("  fitted  edges dtype", fitted.edges_[0].dtype, "centres dtype", a.dtype)
    print("  rebuilt edges dtype", rebuilt.edges_[0].dtype, "centres dtype", b.dtype)
    difference = np.abs(a.astype(float) - b.astype(float))
    print(
        f"  centres: {int((difference > 0).sum())} of {difference.size} values differ, "
        f"max |difference| {difference.max():.3g}"
    )
    print(
        "  environment_grid_fingerprint equal:",
        environment_grid_fingerprint(fitted) == environment_grid_fingerprint(rebuilt),
    )

print("\n== Detector level: fit, save_model, load_model, predict ==")
spike_times = []
for center in ((10.0, 20.0), (30.0, 30.0), (50.0, 25.0), (30.0, 15.0)):
    distance = np.linalg.norm(position64 - np.asarray(center), axis=1)
    rate = 30.0 * np.exp(-0.5 * (distance / 8.0) ** 2)
    spike_times.append(time[rng.random(n_time) < rate / 500.0])
time_edges = time_edges_from_centers(time)

for name, position in (("float32", position32), ("float64", position32.astype(float))):
    detector = SortedSpikesDecoder(environments=[Environment(place_bin_size=10.0)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        detector.fit(time, position, spike_times)
        before = detector.predict(
            spike_times=spike_times,
            time_edges=time_edges,
            position=position,
            position_time=time,
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.nld"
            detector.save_model(path)
            loaded = SortedSpikesDecoder.load_model(path)
        try:
            after = loaded.predict(
                spike_times=spike_times,
                time_edges=time_edges,
                position=position,
                position_time=time,
            )
        except Exception as error:  # noqa: BLE001
            print(
                f"position {name}: fitted grid dtype "
                f"{detector.environments_[0].edges_[0].dtype}; loaded.predict raised "
                f"{type(error).__name__}: {str(error).splitlines()[0]}"
            )
            continue
    x, y = before.acausal_posterior.to_numpy(), after.acausal_posterior.to_numpy()
    assert np.array_equal(np.isnan(x), np.isnan(y))
    difference = float(np.nanmax(np.abs(x - y)))
    print(
        f"position {name}: fitted grid dtype "
        f"{detector.environments_[0].edges_[0].dtype}; loaded model decodes, "
        f"max |posterior difference| {difference:.3g}"
    )
