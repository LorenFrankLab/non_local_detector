"""Item 3: keep the sorted-spikes KDE Local sample tiles across row chunks.

Usage: python perfb_item3_bench.py N_UNITS SPIKES_PER_UNIT N_DIMS [chunk_rows ...]
"""

import sys

import jax
import numpy as np

sys.path.insert(0, "/private/tmp/claude-501/s/733994116693/scratchpad")
import perfb_common as pc  # noqa: E402

from non_local_detector.likelihoods import sorted_spikes_kde as new  # noqa: E402
from non_local_detector.likelihoods.common import SpikeTimeOrder  # noqa: E402
from non_local_detector.time_edges import _DecodeTimeGrid  # noqa: E402

old = pc.load_original("perfb_sorted_spikes_kde_orig", "perfb_sorted_spikes_kde_orig.py")

n_units, n_spikes, n_dims = (int(a) for a in sys.argv[1:4])
chunk_sizes = [int(c) for c in sys.argv[4:]] or [64, 500, 2048]
FS = 500.0
rng = np.random.default_rng(0)
extent = 200.0 if n_dims == 1 else 100.0
enc_seconds = max(120.0, n_spikes / 10.0)
enc_time = np.arange(int(enc_seconds * FS)) / FS
enc_pos = pc.random_walk(enc_time.size, n_dims, extent, rng, step=0.5)
env = pc.make_environment(enc_pos, 1.0 if n_dims == 1 else 2.0, extent)
enc_times = [np.sort(rng.uniform(0, enc_time[-1], n_spikes)) for _ in range(n_units)]
model = new.fit_sorted_spikes_kde_encoding_model(enc_time, enc_pos, enc_times, env,
                                                 disable_progress_bar=True)
T0 = enc_seconds + 10.0
decoded_seconds = 8.0
dec_time = T0 + np.arange(int(decoded_seconds * FS) + 2) / FS
dec_pos = pc.random_walk(dec_time.size, n_dims, extent, rng, step=0.5)
edges = T0 + np.arange(int(decoded_seconds * FS) + 1) / FS
dec_times = [np.sort(rng.uniform(T0, T0 + decoded_seconds, rng.poisson(5 * decoded_seconds)))
             for _ in range(n_units)]
n_rows = edges.size - 1
print(f"{n_units} units x {n_spikes} spikes, {n_dims}-D, {n_rows} rows", flush=True)


def predict(module, chunk_rows, order=None):
    order = SpikeTimeOrder() if order is None else order
    grid = _DecodeTimeGrid(edges)
    out = [np.asarray(module.predict_sorted_spikes_kde_log_likelihood(
        dec_time, dec_pos, dec_times, **model, is_local=True, time_edges=edges,
        row_slice=s, _spike_time_order=order, _time_grid=grid))
        for s in pc.row_chunks(n_rows, chunk_rows)]
    return np.concatenate(out)


# Size of the kept tiles.
order = SpikeTimeOrder()
predict(new, 64, order)
(entry,) = [v for k, v in order._prepared.items() if k[0] == "sorted_kde_local_tiles"]
host = device = 0
for group in entry[1].values():
    host += sum(int(getattr(a, "nbytes", 0)) for a in jax.tree_util.tree_leaves(
        (tuple(group.host), group.keys)))
    device += sum(int(a.nbytes) for a in jax.tree_util.tree_leaves(
        (group.device, group.device_keys)))
samples = sum(np.asarray(m.samples_).nbytes for m in model["marginal_models"])
print(f"kept tiles: host {host / 2**20:.1f} MiB, device {device / 2**20:.1f} MiB "
      f"(model samples {samples / 2**20:.1f} MiB)", flush=True)

whole = np.asarray(old.predict_sorted_spikes_kde_log_likelihood(
    dec_time, dec_pos, dec_times, **model, is_local=True, time_edges=edges))
for chunk_rows in chunk_sizes:
    n_chunks = -(-n_rows // chunk_rows)
    predict(old, chunk_rows), predict(new, chunk_rows)
    a, b = predict(old, chunk_rows), predict(new, chunk_rows)
    pc.compare(a, b, f"chunk {chunk_rows} current vs prototype")
    pc.compare(whole, b, f"chunk {chunk_rows} prototype vs one request current")
    times = pc.interleave(
        {"current": lambda: predict(old, chunk_rows),
         "prototype": lambda: predict(new, chunk_rows)},
        5, label=f"Local chunk {chunk_rows} ({n_chunks} chunks)")
    med = {k: float(np.median(v)) for k, v in times.items()}
    print(f"chunk {chunk_rows}: speedup {med['current'] / med['prototype']:.2f}x; per "
          f"chunk {1e3 * med['current'] / n_chunks:.2f} -> "
          f"{1e3 * med['prototype'] / n_chunks:.2f} ms", flush=True)
