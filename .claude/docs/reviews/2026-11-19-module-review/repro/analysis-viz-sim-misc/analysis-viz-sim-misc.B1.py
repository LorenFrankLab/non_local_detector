"""analysis-viz-sim-misc.B1

Claim: `_render_single_env_frame` builds the posterior mesh from
`posterior.isel(time=0)` on the first frame a worker renders, whatever
`frame_idx` is. `create_parallel_video` gives every chunk a fresh figure, so
the first frame of every chunk after the first shows frame 0's posterior.

Check: on a fresh figure, render frame 50 and compare the mesh contents with
the posterior of frame 0 and of frame 50. Then render frame 51 on the same
figure (the `else` branch) as a control. Also list the frames that are the
first of a chunk for the movie's fixed `max_workers=4`.

Run from the repository root: uv run python <this file>

Observed 2026-11-19 (macOS arm64, main at 23369aa3):
    non_local_detector.__file__ = .../non_local_detector/src/non_local_detector/__init__.py
    first render at frame_idx=50: mesh == posterior[0]  True ; mesh == posterior[50] False
    max |mesh - posterior[50]| = 0.0537  (vmax 0.0739)
    title on that frame: 'time = 0.10'  (frame 50 at 500 Hz)
    next render at frame_idx=51: mesh == posterior[51] True
    chunks for n_frames=4000, max_workers=4: [(0, 1000), (1000, 2000), (2000, 3000), (3000, 4000)]
    frames drawn with frame 0's posterior: [1000, 2000, 3000]
    FAIL: a worker's first frame shows frame 0's posterior   (exit code 1)
"""

import math
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import non_local_detector
from non_local_detector.visualization.movie import (
    _render_single_env_frame,
    _setup_single_env_figure,
)

print("non_local_detector.__file__ =", non_local_detector.__file__)
repo_src = Path(__file__).resolve().parents[6] / "src"
assert Path(non_local_detector.__file__).resolve().is_relative_to(repo_src), repo_src


def make_frame_data(n_time: int = 100, sampling_frequency: float = 500.0) -> dict:
    """Same construction as tests/visualization/test_movie_parallel_chunk.py."""
    rng = np.random.default_rng(0)
    x_position = np.linspace(0.0, 40.0, 5)
    y_position = np.linspace(0.0, 40.0, 7)  # unequal sizes, so order matters
    probs = rng.random((n_time, x_position.size, y_position.size))
    probs /= probs.sum(axis=(1, 2), keepdims=True)
    posterior = xr.DataArray(
        probs,
        dims=["time", "x_position", "y_position"],
        coords={
            "time": np.arange(n_time) / sampling_frequency,
            "x_position": x_position,
            "y_position": y_position,
        },
    )
    window_ind = np.arange(-10, 11)
    return {
        "position": rng.random((n_time, 2)) * 40.0,
        "direction": rng.uniform(-np.pi, np.pi, size=n_time),
        "r": 5.0,
        "map_position": rng.random((n_time, 2)) * 40.0,
        "posterior": posterior,
        "vmax": float(probs.max()),
        "xy_limits": (0.0, 40.0, 0.0, 40.0),
        "window_ind": window_ind,
        "window_size": 20,
        "sampling_frequency": sampling_frequency,
        "rate": np.linspace(0.0, 600.0, 2 * n_time),
    }


def mesh_values(axes: dict) -> np.ndarray:
    return np.ma.filled(axes["mesh"].get_array(), np.nan).ravel()


def expected(data: dict, frame_idx: int) -> np.ndarray:
    # pcolormesh(x="x_position", y="y_position") holds C[y, x]; flattening that
    # row-major equals flattening the (x, y) array column-major.
    return data["posterior"].isel(time=frame_idx).values.ravel(order="F")


data = make_frame_data()
fig, axes = _setup_single_env_figure()
frame_idx = 50
_render_single_env_frame(fig, axes, frame_idx, data)
mesh = mesh_values(axes)
is_frame_0 = np.allclose(mesh, expected(data, 0))
is_frame_50 = np.allclose(mesh, expected(data, frame_idx))
print(
    f"first render at frame_idx={frame_idx}: mesh == posterior[0]  {is_frame_0} ;"
    f" mesh == posterior[{frame_idx}] {is_frame_50}"
)
print(
    f"max |mesh - posterior[{frame_idx}]| = "
    f"{np.abs(mesh - expected(data, frame_idx)).max():.4f}  (vmax {data['vmax']:.4f})"
)
print(f"title on that frame: {axes['title'].get_text()!r}  (frame 50 at 500 Hz)")

_render_single_env_frame(fig, axes, frame_idx + 1, data)
print(
    f"next render at frame_idx={frame_idx + 1}: mesh == posterior[{frame_idx + 1}] "
    f"{np.allclose(mesh_values(axes), expected(data, frame_idx + 1))}"
)
plt.close(fig)

# The chunking of create_parallel_video (_parallel_video_writer.py:388-391)
# with the max_workers=4 that make_single_environment_movie fixes.
n_frames, max_workers = 4000, 4
chunk_size = math.ceil(n_frames / max_workers)
chunks = [(s, min(n_frames, s + chunk_size)) for s in range(0, n_frames, chunk_size)]
print(f"chunks for n_frames={n_frames}, max_workers={max_workers}: {chunks}")
print("frames drawn with frame 0's posterior:", [s for s, _ in chunks[1:]])

if is_frame_0 and not is_frame_50:
    print("FAIL: a worker's first frame shows frame 0's posterior")
    sys.exit(1)
print("PASS")
