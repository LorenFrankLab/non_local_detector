"""Build detectors on main (argv[1] = build) and decode them here (check).

T-maze with a 3 cm junction link (unequal bins), <= 12,000 rows. argv[2] = dir.
"""

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
from track_linearization import make_track_graph

from non_local_detector import (
    Environment,
    NonLocalClusterlessDetector,
    NonLocalSortedSpikesDetector,
)

warnings.simplefilter("ignore")
MODE, OUT = sys.argv[1], Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
FS = 100.0
nodes = [(0, 0), (0, 50), (0, 53), (-31, 53), (37, 53)]
edges = [(0, 1), (1, 2), (2, 3), (2, 4)]
seq = [0, 1, 2, 3, 2, 1, 0, 1, 2, 4, 2, 1, 0]


def env():
    return Environment(
        environment_name="", track_graph=make_track_graph(nodes, edges),
        edge_order=edges, edge_spacing=0.0, place_bin_size=2.0,
    )


pts = np.asarray(nodes, float)
segments = []
for a, b in zip(seq[:-1], seq[1:]):
    n = max(int(np.linalg.norm(pts[b] - pts[a]) / 25.0 * FS), 2)
    f = np.linspace(0, 1, n, endpoint=False)[:, None]
    segments.append(pts[a] + f * (pts[b] - pts[a]))
lap = np.concatenate(segments)
position = np.concatenate([lap] * (12_000 // len(lap)))[:12_000]
time = np.arange(position.shape[0]) / FS
rng = np.random.default_rng(0)
centers = np.array([[0, 10], [0, 45], [0, 52], [-6, 53], [-25, 53], [8, 53], [30, 53]])
rates = 15 * np.exp(-((position[:, None] - centers[None]) ** 2).sum(-1) / 50.0) + 0.5
spikes = [time[rng.random(time.size) < r / FS] for r in rates.T]
amp = rng.normal(60, 30, (len(centers), 4))
groups = [[0, 1, 2, 3], [3, 4, 5, 6]]
cl_times, cl_feats = [], []
for g in groups:
    ts = np.concatenate([spikes[k] for k in g])
    fs = np.concatenate([amp[k] + rng.normal(0, 3, (spikes[k].size, 4)) for k in g])
    o = np.argsort(ts)
    cl_times.append(ts[o])
    cl_feats.append(fs[o])
n_train = 9_000
split = time[n_train]
decode_kwargs = dict(
    time_edges=np.r_[time[n_train:], time[-1] + 1 / FS],
    position_time=time[n_train:],
    position=position[n_train:],
)


def window(x, lo, hi):
    return [v[(v >= lo) & (v < hi)] for v in x]


def window_feats(t, f, lo, hi):
    return [ff[(tt >= lo) & (tt < hi)] for tt, ff in zip(t, f)]


def decode(name, det):
    hi = decode_kwargs["time_edges"][-1] + 1e-9
    if name == "clusterless_diffusion":
        return det.predict(
            window(cl_times, split, hi), window_feats(cl_times, cl_feats, split, hi),
            **decode_kwargs,
        )
    return det.predict(window(spikes, split, hi), **decode_kwargs)


names = ("sorted_spikes_diffusion", "sorted_spikes_mrf", "clusterless_diffusion")
if MODE == "build":
    for name in names:
        if name.startswith("clusterless"):
            det = NonLocalClusterlessDetector(
                environments=env(), clusterless_algorithm=name, sampling_frequency=FS
            ).fit(
                time[:n_train], position[:n_train], window(cl_times, 0, split),
                window_feats(cl_times, cl_feats, 0, split),
            )
        else:
            det = NonLocalSortedSpikesDetector(
                environments=env(), sorted_spikes_algorithm=name, sampling_frequency=FS
            ).fit(time[:n_train], position[:n_train], window(spikes, 0, split))
        np.save(OUT / f"{name}_posterior.npy", decode(name, det).acausal_posterior.values)
        (OUT / f"{name}.pkl").write_bytes(pickle.dumps(det))
        det.save_model(OUT / f"{name}.nld")
        print("built", name)
else:
    for name in names:
        cls = (
            NonLocalClusterlessDetector
            if name.startswith("clusterless")
            else NonLocalSortedSpikesDetector
        )
        reference = np.load(OUT / f"{name}_posterior.npy")
        for kind in ("pkl", "nld"):
            det = (
                pickle.loads((OUT / f"{name}.pkl").read_bytes())
                if kind == "pkl"
                else cls.load_model(OUT / f"{name}.nld")
            )
            try:
                got = decode(name, det).acausal_posterior.values
            except Exception as error:  # noqa: BLE001
                print(f"{name} {kind}: {type(error).__name__}: {str(error)[:110]}")
                continue
            print(
                f"{name} {kind}: bitwise equal {np.array_equal(got, reference, equal_nan=True)}; "
                f"max|diff| {np.nanmax(np.abs(got - reference)):.3e}"
            )
