"""MRF / diffusion fits on flat-rate and T-maze cases, public API only.

Runs on main and on the branch. argv[1] = output .npz. Sizes: <= 20,000 time
rows, <= 350 bins.
"""

import sys
import warnings

import numpy as np
from track_linearization import make_track_graph

from non_local_detector.environment import Environment
from non_local_detector.likelihoods.sorted_spikes_diffusion import (
    fit_sorted_spikes_diffusion_encoding_model,
)
from non_local_detector.likelihoods.sorted_spikes_mrf import (
    fit_sorted_spikes_mrf_encoding_model,
)

warnings.simplefilter("ignore")
out: dict[str, object] = {}


def interior(env):
    return np.flatnonzero(env.is_track_interior_.ravel())


# Flat 50 Hz cell on 2.0 / 1.05 cm bins (as in the tests).
def two_width(n_wide, n_narrow):
    widths = np.r_[np.full(n_wide, 2.0), np.full(n_narrow, 1.05)]
    env = Environment(environment_name="tw").fit_place_grid_from_edges(
        [np.r_[0.0, np.cumsum(widths)]], is_track_interior=np.ones(widths.size, bool)
    )
    length = widths.sum()
    time = np.arange(20_000) * 0.01
    phase = np.mod(time * 19.37, 2.0 * length)
    position = np.where(phase > length, 2.0 * length - phase, phase)[:, None]
    return env, widths, time, position, [time[:-1:2] + 0.005]


for label, (n_wide, n_narrow), cases in (
    ("160", (60, 100), [(None, p) for p in (None, 1e2, 1e4, 1e6)]
     + [(r, p) for r in (20, 40) for p in (None, 1e4)]),
    ("350", (150, 200), [(None, None), (None, 1e4)]),
):
    env, widths, time, position, spikes = two_width(n_wide, n_narrow)
    narrow = widths < 1.5
    for rank, penalty in cases:
        enc = fit_sorted_spikes_mrf_encoding_model(
            time, position, spikes, env, rank=rank, penalty=penalty,
            disable_progress_bar=True,
        )
        rate = np.asarray(enc["place_fields"])[0, interior(env)]
        ratio = rate[narrow].mean() / rate[~narrow].mean()
        key = f"flat{label}_rank{enc['mrf_rank']}_pen{penalty}"
        out[key] = ratio
        print(f"{key}: lambda={enc['mrf_penalty']:.3g} narrow/wide={ratio:.4f}")

# T-mazes: equal bins, and one whose junction is joined by a 3 cm link.
tmazes = {
    "tmaze_equal": (
        [(0, 0), (0, 50), (-30, 50), (40, 50)],
        [(0, 1), (1, 2), (1, 3)],
        [0, 1, 2, 1, 0, 1, 3, 1, 0],
    ),
    "tmaze_short_link": (
        [(0, 0), (0, 50), (0, 53), (-31, 53), (37, 53)],
        [(0, 1), (1, 2), (2, 3), (2, 4)],
        [0, 1, 2, 3, 2, 1, 0, 1, 2, 4, 2, 1, 0],
    ),
}
for name, (nodes, edges, seq) in tmazes.items():
    env = Environment(
        environment_name="", track_graph=make_track_graph(nodes, edges),
        edge_order=edges, edge_spacing=0.0, place_bin_size=2.0,
    ).fit_place_grid()
    pts = np.asarray(nodes, float)
    segments = []
    for a, b in zip(seq[:-1], seq[1:]):
        n = max(int(np.linalg.norm(pts[b] - pts[a]) / 25.0 * 100), 2)  # 25 cm/s
        f = np.linspace(0, 1, n, endpoint=False)[:, None]
        segments.append(pts[a] + f * (pts[b] - pts[a]))
    lap = np.concatenate(segments)
    position = np.concatenate([lap] * (20_000 // len(lap)))[:20_000]
    time = np.arange(position.shape[0]) / 100.0
    rng = np.random.default_rng(1)
    centers = np.array([[0, 46], [0, 50], [-4, 50], [4, 52]])
    rates = [np.full(time.size, 5.0)] + [
        12 * np.exp(-np.sum((position - c) ** 2, 1) / (2 * 4.0**2)) + 0.2
        for c in centers
    ]
    spikes = [time[rng.random(time.size) < r / 100.0] for r in rates]
    order = interior(env)
    out[f"{name}_widths"] = np.diff(env.place_bin_edges_.ravel())[order]
    for penalty in (None, 1e5):
        enc = fit_sorted_spikes_mrf_encoding_model(
            time, position, spikes, env, penalty=penalty, disable_progress_bar=True
        )
        out[f"{name}_mrf_{penalty}"] = np.asarray(enc["place_fields"])[:, order]
        out[f"{name}_mrf_{penalty}_lambda"] = enc["mrf_penalty"]
    enc = fit_sorted_spikes_diffusion_encoding_model(
        time, position, spikes, env, disable_progress_bar=True
    )
    out[f"{name}_diff"] = np.asarray(enc["place_fields"])[:, order]
    print(name, "rows", time.size, "bins", order.size)
np.savez(sys.argv[1], **out)
print("saved", sys.argv[1])
