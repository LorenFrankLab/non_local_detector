"""Interleaved: clusterless diffusion fit with the current vs grid-capped source tile.

Usage: python perfa_diffusion_tile.py dims,bin_size,n_electrodes,enc_seconds ...
"""

import importlib.util
import statistics
import sys
import time

import jax
import numpy as np

sys.path.insert(0, "/private/tmp/claude-501/s/733994116693/scratchpad")
import perfa_sim  # noqa: E402

from non_local_detector import Environment  # noqa: E402
from non_local_detector.likelihoods import clusterless_diffusion as cd  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "perfa_diffusion_orig", "/private/tmp/claude-501/s/733994116693/scratchpad/perfa_diffusion_orig.py"
)
orig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)
NEW = cd._diffuse_fields
VARIANTS = {"cur": orig._diffuse_fields, "new": NEW}


def compare(a, b):
    worst = 0.0
    same = True
    for k in a:
        va, vb = a[k], b[k]
        if isinstance(va, (np.ndarray, jax.Array)) and np.asarray(va).dtype.kind == "f":
            va, vb = np.asarray(va), np.asarray(vb)
            same &= np.array_equal(va, vb, equal_nan=True)
            fin = np.isfinite(va)
            if fin.any():
                worst = max(worst, float(np.max(np.abs(va[fin] - vb[fin]))))
    return same, worst


for config in sys.argv[1:]:
    dims, bin_size, n_el, enc_s = config.split(",")
    dims, n_el, bin_size, enc_s = int(dims), int(n_el), float(bin_size), float(enc_s)
    t, pos, st, wf = perfa_sim.clusterless(dims, n_el, 4, 4, enc_s, seed=0)
    env = Environment(place_bin_size=bin_size)
    env.fit_place_grid(pos)
    n_bins = int(env.is_track_interior_.sum())

    def fit():
        return cd.fit_clusterless_diffusion_encoding_model(
            t, pos, st, wf, env, disable_progress_bar=True)

    out = {}
    for name, f in VARIANTS.items():
        cd._diffuse_fields = f
        out[name] = fit()  # warm-up: compiles + eigenbasis
    rank = int(out["new"]["resolved_rank"])
    budget_tile = cd._source_tile_size(536870912, n_bins, rank)
    # compile time of the tile kernel, per variant, for the shapes each uses
    eigvals, eigvecs, labels, n_comp = cd.get_device_point_source_basis(env, rank)
    comp = {}
    for name, tile in (("cur", budget_tile), ("new", min(n_bins, budget_tile))):
        lowered = orig._kernel_columns.lower(eigvals, eigvecs, labels, jax.numpy.zeros(tile, jax.numpy.int32),
                                             position_std=float(out["new"]["position_std"]), n_components=n_comp)
        t0 = time.perf_counter(); c = lowered.compile(); comp[name] = (time.perf_counter() - t0, c.memory_analysis().temp_size_in_bytes / 2**20, tile)
    times = {k: [] for k in VARIANTS}
    for _ in range(5):
        for name, f in VARIANTS.items():
            cd._diffuse_fields = f
            t0 = time.perf_counter(); fit(); times[name].append(time.perf_counter() - t0)
    # model-checking per-electrode ground intensity (also calls _diffuse_fields)
    gt = {k: [] for k in VARIANTS}
    for name, f in VARIANTS.items():
        cd._diffuse_fields = f
        cd.electrode_ground_intensity(out["new"], 0, pos[:10])
    for _ in range(5):
        for name, f in VARIANTS.items():
            cd._diffuse_fields = f
            t0 = time.perf_counter(); cd.electrode_ground_intensity(out["new"], 0, pos[:10]); gt[name].append(time.perf_counter() - t0)
    same, worst = compare(out["cur"], out["new"])
    mc, mn = statistics.median(times["cur"]), statistics.median(times["new"])
    gc, gn = statistics.median(gt["cur"]), statistics.median(gt["new"])
    print(f"{config:18s} n_bins={n_bins:5d} rank={rank:5d} enc spikes/el~{len(st[0])} | tile cur {comp['cur'][2]} new {comp['new'][2]}"
          f" | fit cur {mc:.3f} s [{min(times['cur']):.3f}-{max(times['cur']):.3f}] new {mn:.3f} s [{min(times['new']):.3f}-{max(times['new']):.3f}] x{mc/mn:.2f}"
          f" | ground_intensity(model check) cur {gc*1e3:.1f} ms new {gn*1e3:.1f} ms x{gc/gn:.2f}"
          f" | tile kernel temp MB cur {comp['cur'][1]:.1f} new {comp['new'][1]:.1f}, compile s cur {comp['cur'][0]:.2f} new {comp['new'][0]:.2f}"
          f" | outputs bit-identical={same} max|d|={worst:.3g}", flush=True)
