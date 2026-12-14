"""End-to-end ClusterlessDecoder (clusterless_gmm) predict: current vs factorized kernel.

Usage: python perfa_gmm_e2e.py dims n_electrodes enc_seconds dec_seconds bin_size [n_chunks ...]
"""

import importlib.util
import statistics
import sys
import time

import jax
import numpy as np

sys.path.insert(0, "/private/tmp/claude-501/s/733994116693/scratchpad")
import perfa_sim  # noqa: E402

from non_local_detector import ClusterlessDecoder, Environment  # noqa: E402
from non_local_detector.likelihoods import clusterless_gmm as new  # noqa: E402
from non_local_detector.time_edges import time_edges_from_centers  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "perfa_gmm_orig", "/private/tmp/claude-501/s/733994116693/scratchpad/perfa_gmm_orig.py"
)
orig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)
KERNELS = {"cur": orig._add_electrode_gmm_intensities, "new": new._add_electrode_gmm_intensities}

dims, n_el, enc_s, dec_s = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
bin_size = float(sys.argv[5])
chunk_list = [int(c) for c in sys.argv[6:]] or [1]

t, pos, st, wf = perfa_sim.clusterless(dims, n_el, 4, 4, enc_s + dec_s, seed=0)
n_enc = int(enc_s * perfa_sim.FS)
t_split = t[n_enc]
enc_st = [s[s < t_split] for s in st]
enc_wf = [w[s < t_split] for s, w in zip(st, wf)]
dec_st = [s[s >= t_split] for s in st]
dec_wf = [w[s >= t_split] for s, w in zip(st, wf)]
print(f"dims={dims} electrodes={n_el} enc spikes/electrode median={int(np.median([len(s) for s in enc_st]))}"
      f" dec spikes/electrode median={int(np.median([len(s) for s in dec_st]))}", flush=True)

decoder = ClusterlessDecoder(
    environments=Environment(place_bin_size=bin_size),
    sampling_frequency=perfa_sim.FS,
    clusterless_algorithm="clusterless_gmm",
    clusterless_algorithm_params={"gmm_max_iter": 50},
)
t0 = time.perf_counter()
decoder.fit(position_time=t[:n_enc], position=pos[:n_enc], spike_times=enc_st, spike_waveform_features=enc_wf)
print(f"fit {time.perf_counter() - t0:.1f} s; n_bins={next(iter(decoder.encoding_model_.values()))["interior_place_bin_centers"].shape[0]}", flush=True)

dec_t = t[n_enc:]
edges = time_edges_from_centers(dec_t)


def predict(n_chunks):
    r = decoder.predict(
        spike_times=dec_st, spike_waveform_features=dec_wf, time_edges=edges,
        position_time=dec_t, position=pos[n_enc:], n_chunks=n_chunks,
        return_outputs="log_likelihood",
    )
    return np.asarray(r.log_likelihood.values), np.asarray(r.acausal_posterior.values)


def likelihood_only(rows):
    """Direct registered-algorithm predict on a row slice (non-local likelihood)."""
    enc = decoder.encoding_model_[next(iter(decoder.encoding_model_))]
    return np.asarray(jax.block_until_ready(new.predict_clusterless_gmm_log_likelihood(
        dec_t, pos[n_enc:], dec_st, dec_wf, time_edges=edges, row_slice=rows,
        mark_reference=decoder.mark_reference_, **{**enc, "disable_progress_bar": True})))


for n_chunks in chunk_list:
    outs = {}
    for name, k in KERNELS.items():
        new._add_electrode_gmm_intensities = k
        outs[name] = predict(n_chunks)  # warm-up (compiles)
    times = {k: [] for k in KERNELS}
    for _ in range(5):
        for name, k in KERNELS.items():
            new._add_electrode_gmm_intensities = k
            t0 = time.perf_counter()
            predict(n_chunks)
            times[name].append(time.perf_counter() - t0)
    mc, mn = statistics.median(times["cur"]), statistics.median(times["new"])
    ll_c, ll_n = outs["cur"][0], outs["new"][0]
    fin = np.isfinite(ll_c)
    d = np.abs(ll_c - ll_n)[fin]
    rel = (np.abs(ll_c - ll_n)[fin] / np.maximum(np.abs(ll_c[fin]), 1e-6))
    dp = np.abs(outs["cur"][1] - outs["new"][1])
    rows = ll_c.shape[0] // n_chunks
    print(f"decoder.predict n_rows={ll_c.shape[0]} n_chunks={n_chunks} (~{rows} rows/chunk): "
          f"cur {mc:.3f} s [{min(times['cur']):.3f}-{max(times['cur']):.3f}] new {mn:.3f} s "
          f"[{min(times['new']):.3f}-{max(times['new']):.3f}] x{mc / mn:.2f} | "
          f"loglik max|d| {d.max():.3g} max rel {rel.max():.3g} | posterior max|d| {np.nanmax(dp):.3g}", flush=True)

# Likelihood-only (registered predict) timing and chunk-invariance check.
n_rows = len(dec_t)
full = {}
for name, k in KERNELS.items():
    new._add_electrode_gmm_intensities = k
    full[name] = likelihood_only(None)
lt = {k: [] for k in KERNELS}
for _ in range(5):
    for name, k in KERNELS.items():
        new._add_electrode_gmm_intensities = k
        t0 = time.perf_counter()
        likelihood_only(None)
        lt[name].append(time.perf_counter() - t0)
print(f"likelihood only (all rows): cur {statistics.median(lt['cur']):.3f} s new {statistics.median(lt['new']):.3f} s", flush=True)
for name, k in KERNELS.items():
    new._add_electrode_gmm_intensities = k
    for split in (500, 64, 1777):
        parts = [likelihood_only(slice(a, min(a + split, n_rows))) for a in range(0, min(n_rows, 6 * split), split)]
        got = np.concatenate(parts)
        ref = full[name][: got.shape[0]]
        same = np.array_equal(got, ref)
        print(f"  {name}: chunks of {split} rows vs one call: bit-identical={same} max|d|={np.max(np.abs(got - ref)):.3g}", flush=True)
