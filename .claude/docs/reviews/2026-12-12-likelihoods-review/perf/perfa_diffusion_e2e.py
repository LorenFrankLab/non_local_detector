"""ClusterlessDecoder(clusterless_diffusion) fit and predict: current vs capped fit tile.

Usage: python perfa_diffusion_e2e.py dims bin_size n_electrodes enc_seconds dec_seconds
"""

import importlib.util
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, "/private/tmp/claude-501/s/733994116693/scratchpad")
import perfa_sim  # noqa: E402

from non_local_detector import ClusterlessDecoder, Environment  # noqa: E402
from non_local_detector.likelihoods import clusterless_diffusion as cd  # noqa: E402
from non_local_detector.time_edges import time_edges_from_centers  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "perfa_diffusion_orig", "/private/tmp/claude-501/s/733994116693/scratchpad/perfa_diffusion_orig.py"
)
orig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)
VARIANTS = {"cur": orig._diffuse_fields, "new": cd._diffuse_fields}

dims, bin_size, n_el, enc_s, dec_s = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
t, pos, st, wf = perfa_sim.clusterless(dims, n_el, 4, 4, enc_s + dec_s, seed=0)
n_enc = int(enc_s * perfa_sim.FS)
cut = t[n_enc]
enc = ([s[s < cut] for s in st], [w[s < cut] for s, w in zip(st, wf)])
dec = ([s[s >= cut] for s in st], [w[s >= cut] for s, w in zip(st, wf)])
edges = time_edges_from_centers(t[n_enc:])


def run():
    d = ClusterlessDecoder(environments=Environment(place_bin_size=bin_size), sampling_frequency=perfa_sim.FS,
                           clusterless_algorithm="clusterless_diffusion")
    t0 = time.perf_counter()
    d.fit(position_time=t[:n_enc], position=pos[:n_enc], spike_times=enc[0], spike_waveform_features=enc[1])
    t1 = time.perf_counter()
    r = d.predict(spike_times=dec[0], spike_waveform_features=dec[1], time_edges=edges,
                  position_time=t[n_enc:], position=pos[n_enc:])
    post = np.asarray(r.acausal_posterior.values)
    return t1 - t0, time.perf_counter() - t1, post


res = {}
for name, f in VARIANTS.items():
    cd._diffuse_fields = f
    res[name] = run()[2]
times = {k: ([], []) for k in VARIANTS}
for _ in range(5):
    for name, f in VARIANTS.items():
        cd._diffuse_fields = f
        a, b, _ = run()
        times[name][0].append(a)
        times[name][1].append(b)
for name in VARIANTS:
    f, p = times[name]
    print(f"{name}: decoder.fit median {statistics.median(f):.3f} s [{min(f):.3f}-{max(f):.3f}], "
          f"decoder.predict median {statistics.median(p):.3f} s [{min(p):.3f}-{max(p):.3f}]")
print("posterior bit-identical:", np.array_equal(res["cur"], res["new"], equal_nan=True))
