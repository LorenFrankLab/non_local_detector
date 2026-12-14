"""MRF fits on uniform tracks: main vs branch differ only by rounding.

argv[1] = output .npz; run once with main's environment and once on the
branch, then ``python uniform_mrf_rounding.py --compare MAIN.npz BRANCH.npz``.
Straight 150 cm track-graph edge in 1.5, 2 and 2.5 cm bins and a 40 x 40 cm
open field in 2.5 cm bins, 15,000 samples at 100 Hz, three place cells, REML
and penalty 10.
"""

import sys
import warnings

import numpy as np

if sys.argv[1] == "--compare":
    main, branch = np.load(sys.argv[2]), np.load(sys.argv[3])
    for key in main.files:
        if key.endswith("_lambda"):
            print(f"{key}: main {main[key]:.6g} branch {branch[key]:.6g}")
            continue
        peak = np.abs(main[key]).max()
        print(f"{key}: max |d field| / peak = {np.abs(branch[key] - main[key]).max() / peak:.2e}")
    sys.exit()

from track_linearization import make_track_graph  # noqa: E402

from non_local_detector.environment import Environment  # noqa: E402
from non_local_detector.likelihoods.sorted_spikes_mrf import (  # noqa: E402
    fit_sorted_spikes_mrf_encoding_model,
)

warnings.simplefilter("ignore")
out = {}
time = np.arange(15_000) / 100.0
x = np.abs(np.mod(time * 17.3, 300.0) - 150.0)
position = np.column_stack([x, np.zeros_like(x)])
rng = np.random.default_rng(2)
rates = [12 * np.exp(-((x - c) ** 2) / (2 * 6.0**2)) + 0.3 for c in (30.0, 75.0, 120.0)]
spikes = [time[rng.random(time.size) < r / 100.0] for r in rates]
cases = []
for bin_size in (1.5, 2.0, 2.5):
    env = Environment(
        environment_name="",
        track_graph=make_track_graph([(0.0, 0.0), (150.0, 0.0)], [(0, 1)]),
        edge_order=[(0, 1)],
        edge_spacing=0.0,
        place_bin_size=bin_size,
    ).fit_place_grid()
    cases.append((f"track{bin_size}", env, position, spikes))
# A 40 x 40 cm open field in 2.5 cm bins (16 x 16).
xy = np.column_stack(
    [20 + 19.5 * np.sin(time * 0.37), 20 + 19.5 * np.sin(time * 0.523 + 1.0)]
)
grid = Environment(
    environment_name="", place_bin_size=2.5, position_range=((0.0, 40.0), (0.0, 40.0))
).fit_place_grid(xy, infer_track_interior=False)
grid_rates = [
    12 * np.exp(-(((xy - np.asarray(c)) / 6.0) ** 2).sum(1) / 2) + 0.3
    for c in ((10.0, 10.0), (28.0, 20.0), (20.0, 32.0))
]
grid_spikes = [time[rng.random(time.size) < r / 100.0] for r in grid_rates]
cases.append(("grid2.5", grid, xy, grid_spikes))
for name, env, pos, cell_spikes in cases:
    for penalty in (None, 10.0):
        enc = fit_sorted_spikes_mrf_encoding_model(
            time, pos, cell_spikes, env, penalty=penalty, disable_progress_bar=True
        )
        key = f"{name}_penalty{penalty}"
        out[key] = np.asarray(enc["place_fields"])
        out[key + "_lambda"] = enc["mrf_penalty"]
np.savez(sys.argv[1], **out)
print("saved", sys.argv[1])
