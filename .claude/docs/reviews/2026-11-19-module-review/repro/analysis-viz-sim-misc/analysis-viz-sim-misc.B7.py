"""analysis-viz-sim-misc.B7 (also settles analysis-viz-sim-misc.E5, the same defect)

Claim: `visualization/_parallel_video_writer.py:88` calls `mpl.use("Agg")` at
import time, and `visualization/movie.py` imports that module. Importing the
movie function therefore switches the process-wide matplotlib backend. E5 adds
that the switch closes every open figure.

Check: select the svg backend, open a figure, then import in three steps and
print the backend and the open figure numbers after each.

Run from the repository root: uv run python <this file>

Observed 2026-11-19 (macOS arm64, main at 23369aa3, matplotlib 3.10.8):
    start                                         backend=svg figures=[1]
    after import non_local_detector               backend=svg figures=[1]
    after import non_local_detector.visualization backend=svg figures=[1]
    after import ...visualization.movie           backend=agg figures=[1]
    FAIL: importing the movie module changed the backend   (exit code 1)

The backend switch is confirmed. The open figure is NOT closed: matplotlib
removed the close-on-switch in 3.10 (`pyplot.switch_backend` has no
`close("all")` any more), and pyproject.toml requires matplotlib >= 3.10, so
that part of E5 does not hold on any supported version.

Not run: the notebook case. With the inline backend the same switch is
expected to stop later figures from displaying until the backend is reset.
"""

import sys

import matplotlib as mpl

mpl.use("svg")
import matplotlib.pyplot as plt

plt.figure()


def state() -> str:
    return f"backend={mpl.get_backend().lower()} figures={plt.get_fignums()}"


print("matplotlib", mpl.__version__)
print(f"{'start':<46}{state()}")

import non_local_detector

print("non_local_detector.__file__ =", non_local_detector.__file__)
print(f"{'after import non_local_detector':<46}{state()}")

import non_local_detector.visualization

print(f"{'after import non_local_detector.visualization':<46}{state()}")

import non_local_detector.visualization.movie  # noqa: F401

print(f"{'after import ...visualization.movie':<46}{state()}")

print("open figure survived the import:", plt.get_fignums() == [1])
if mpl.get_backend().lower() != "svg":
    print("FAIL: importing the movie module changed the backend")
    sys.exit(1)
print("PASS")
