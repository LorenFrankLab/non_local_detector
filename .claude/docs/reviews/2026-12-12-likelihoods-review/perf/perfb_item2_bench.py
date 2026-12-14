"""Item 2: batch the Local clusterless KDE position interpolation across electrodes.

Usage: python perfb_item2_bench.py CONFIG [chunk_rows ...]
CONFIG: grid_hour (1-D grid) or wtrack_hour (W-track graph, 2-D tracking).
Decoding position covers one hour at 500 Hz (as a chunked detector passes it
to every chunk); only the first rows are decoded, in chunks.
"""

import sys
import time

import numpy as np

sys.path.insert(0, "/private/tmp/claude-501/s/733994116693/scratchpad")
import perfb_common as pc  # noqa: E402
from track_linearization import make_track_graph, project_1d_to_2d  # noqa: E402

from non_local_detector.environment import Environment  # noqa: E402
from non_local_detector.likelihoods import clusterless_kde as new  # noqa: E402
from non_local_detector.likelihoods.common import (  # noqa: E402
    SpikeTimeOrder,
    get_position_at_time,
    select_spike_rows,
    select_spikes_in_rows,
    snap_off_track_positions,
)
from non_local_detector.time_edges import _DecodeTimeGrid  # noqa: E402

old = pc.load_original("perfb_clusterless_kde_orig", "perfb_clusterless_kde_orig.py")

config = sys.argv[1]
chunk_sizes = [int(c) for c in sys.argv[2:]] or [64, 500]
import os  # noqa: E402
n_electrodes = int(os.environ.get("PERFB_N", "16"))
FS = 500.0
HOUR = 3600.0
rng = np.random.default_rng(0)

W_NODES = [(0.0, 81.0), (0.0, 0.0), (31.0, 0.0), (31.0, 75.0), (61.0, 0.0), (61.0, 80.0)]
W_EDGES = [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5)]

if config.startswith("wtrack"):
    graph = make_track_graph(W_NODES, W_EDGES)
    env = Environment(track_graph=graph, edge_order=W_EDGES, edge_spacing=0.0,
                      place_bin_size=2.0).fit_place_grid()
    length = sum(graph.edges[e]["distance"] for e in W_EDGES)

    def tracking(n):
        linear = pc.random_walk(n, 1, length, rng, step=0.5)[:, 0]
        xy = project_1d_to_2d(linear, graph, W_EDGES, 0.0)
        return xy + rng.normal(0, 0.5, xy.shape)
else:
    env = Environment(place_bin_size=1.0, position_range=((0.0, 200.0),)).fit_place_grid(
        np.array([[0.0], [200.0]]), infer_track_interior=False)

    def tracking(n):
        return pc.random_walk(n, 1, 200.0, rng, step=0.5)

# Encoding: 60 s of tracking, n_enc spikes per electrode.
n_enc = 10_000
enc_time = np.arange(int(120 * FS)) / FS
enc_pos = tracking(enc_time.size)
enc_times = [np.sort(rng.uniform(0, enc_time[-1], n_enc)) for _ in range(n_electrodes)]
enc_marks = [rng.normal(100, 30, (n_enc, 4)).astype(np.float32) for _ in range(n_electrodes)]
model = new.fit_clusterless_kde_encoding_model(enc_time, enc_pos, enc_times, enc_marks,
                                               env, disable_progress_bar=True)
model = {**model, "mark_reference": [None] * n_electrodes}

# Decoding: an hour of tracking; spikes at 30 Hz per electrode in the first 20 s.
dec_time = HOUR + np.arange(int(HOUR * FS)) / FS
dec_pos = tracking(dec_time.size)
decoded_seconds = 8.0
edges = HOUR + np.arange(int(HOUR * FS) + 1) / FS
dec_times = [np.sort(rng.uniform(HOUR, HOUR + decoded_seconds,
                                 rng.poisson(30 * decoded_seconds)))
             for _ in range(n_electrodes)]
dec_marks = [rng.normal(100, 30, (t.size, 4)).astype(np.float32) for t in dec_times]
print(f"config {config}: {n_electrodes} electrodes, {dec_time.size} tracking samples, "
      f"{int(env.is_track_interior_.sum())} interior bins", flush=True)
decoded_rows = int(decoded_seconds * FS)


def predict(module, chunk_rows):
    order = SpikeTimeOrder()
    grid = _DecodeTimeGrid(edges)
    return np.concatenate([
        np.asarray(module.predict_clusterless_kde_log_likelihood(
            dec_time, dec_pos, dec_times, dec_marks, **model, is_local=True,
            time_edges=edges, row_slice=s, _spike_time_order=order, _time_grid=grid))
        for s in pc.row_chunks(decoded_rows, chunk_rows)
    ])


def interpolation_only(chunk_rows, batched):
    """Just the interpolation and snapping the Local path does per chunk."""
    order = SpikeTimeOrder()
    grid = _DecodeTimeGrid(edges)
    for s in pc.row_chunks(decoded_rows, chunk_rows):
        selected = [np.asarray(select_spike_rows(t, select_spikes_in_rows(
            t, s.start, s.stop, time_edges=grid.edges, _spike_time_order=order)))
            for t in dec_times]
        if batched:
            np.split(np.asarray(snap_off_track_positions(get_position_at_time(
                dec_time, dec_pos, np.concatenate(selected), env), env)),
                np.cumsum([x.size for x in selected])[:-1])
        else:
            [np.asarray(snap_off_track_positions(get_position_at_time(
                dec_time, dec_pos, x, env), env)) for x in selected]


for chunk_rows in chunk_sizes:
    n_chunks = -(-decoded_rows // chunk_rows)
    predict(old, chunk_rows), predict(new, chunk_rows)
    a, b = predict(old, chunk_rows), predict(new, chunk_rows)
    pc.compare(a, b, f"chunk {chunk_rows} Local current vs prototype")
    if chunk_rows == chunk_sizes[0]:
        whole = np.asarray(old.predict_clusterless_kde_log_likelihood(
            dec_time, dec_pos, dec_times, dec_marks, **model, is_local=True,
            time_edges=edges, row_slice=slice(0, decoded_rows)))
        whole_new = np.asarray(new.predict_clusterless_kde_log_likelihood(
            dec_time, dec_pos, dec_times, dec_marks, **model, is_local=True,
            time_edges=edges, row_slice=slice(0, decoded_rows)))
        pc.compare(whole, whole_new, "one request current vs prototype")
        pc.compare(whole, b, f"chunk {chunk_rows} prototype vs one request current")
    times = pc.interleave(
        {"current": lambda: predict(old, chunk_rows),
         "prototype": lambda: predict(new, chunk_rows)},
        5, label=f"Local predict chunk {chunk_rows} ({n_chunks} chunks)")
    itimes = pc.interleave(
        {"per electrode": lambda: interpolation_only(chunk_rows, False),
         "batched": lambda: interpolation_only(chunk_rows, True)},
        5, label=f"interpolation only chunk {chunk_rows}")
    med = {k: float(np.median(v)) for k, v in {**times, **itimes}.items()}
    print(f"chunk {chunk_rows}: Local speedup {med['current'] / med['prototype']:.2f}x; "
          f"per chunk current {1e3 * med['current'] / n_chunks:.1f} ms, prototype "
          f"{1e3 * med['prototype'] / n_chunks:.1f} ms; interpolation per chunk "
          f"{1e3 * med['per electrode'] / n_chunks:.1f} -> "
          f"{1e3 * med['batched'] / n_chunks:.1f} ms "
          f"({100 * med['per electrode'] / med['current']:.0f}% of current Local)",
          flush=True)
