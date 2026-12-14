"""SortedSpikesDecoder predict, current vs skip-empty-trailing-block emission, and the emission share.

Usage: python perfa_poisson_e2e.py algorithm bin_size n_cells enc_seconds dec_seconds n_chunks...
"""

import importlib.util
import statistics
import sys
import time

import jax
import numpy as np

sys.path.insert(0, "/private/tmp/claude-501/s/733994116693/scratchpad")
import perfa_sim  # noqa: E402

from non_local_detector import Environment, SortedSpikesDecoder  # noqa: E402
from non_local_detector.likelihoods import sorted_spikes_glm as glm  # noqa: E402
from non_local_detector.likelihoods import sorted_spikes_kde as kde  # noqa: E402
from non_local_detector.likelihoods.common import poisson as P  # noqa: E402
from non_local_detector.time_edges import time_edges_from_centers  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "perfa_poisson_orig", "/private/tmp/claude-501/s/733994116693/scratchpad/perfa_poisson_orig.py"
)
orig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)

algorithm, bin_size, n_cells = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
enc_s, dec_s = float(sys.argv[4]), float(sys.argv[5])
chunks = [int(c) for c in sys.argv[6:]]
mod = {"sorted_spikes_kde": kde, "sorted_spikes_glm": glm}[algorithm]
spent = [0.0]


def timed(f):
    def g(*a, **k):
        t0 = time.perf_counter()
        out = jax.block_until_ready(f(*a, **k))
        spent[0] += time.perf_counter() - t0
        return out
    return g


VARIANTS = {"cur": timed(orig.blocked_nonlocal_poisson_log_likelihood), "skip": timed(P.blocked_nonlocal_poisson_log_likelihood)}

t, pos, st = perfa_sim.sorted_spikes(1, n_cells, enc_s + dec_s, seed=0)
n_enc = int(enc_s * perfa_sim.FS)
cut = t[n_enc]
enc = [s[s < cut] for s in st]
dec = [s[s >= cut] for s in st]
edges = time_edges_from_centers(t[n_enc:])
decoder = SortedSpikesDecoder(environments=Environment(place_bin_size=bin_size), sampling_frequency=perfa_sim.FS,
                              sorted_spikes_algorithm=algorithm)
decoder.fit(position_time=t[:n_enc], position=pos[:n_enc], spike_times=enc)
n_bins = next(iter(decoder.encoding_model_.values()))
print(f"{algorithm}: cells={n_cells} rows={len(t) - n_enc} emission block rows={P._emission_block_rows(int(np.ceil(200 / bin_size)))}", flush=True)


def predict(n_chunks):
    r = decoder.predict(spike_times=dec, time_edges=edges, position_time=t[n_enc:], position=pos[n_enc:], n_chunks=n_chunks)
    return np.asarray(r.acausal_posterior.values)


for n_chunks in chunks:
    outs = {}
    for name, f in VARIANTS.items():
        mod.blocked_nonlocal_poisson_log_likelihood = f
        outs[name] = predict(n_chunks)
    times = {k: [] for k in VARIANTS}
    share = {k: [] for k in VARIANTS}
    for _ in range(5):
        for name, f in VARIANTS.items():
            mod.blocked_nonlocal_poisson_log_likelihood = f
            spent[0] = 0.0
            t0 = time.perf_counter(); predict(n_chunks); dt = time.perf_counter() - t0
            times[name].append(dt); share[name].append(spent[0])
    mc, ms = statistics.median(times["cur"]), statistics.median(times["skip"])
    print(f"n_chunks={n_chunks:4d} (~{(len(t) - n_enc) // n_chunks} rows): predict cur {mc:.3f} s [{min(times['cur']):.3f}-{max(times['cur']):.3f}]"
          f" skip {ms:.3f} s [{min(times['skip']):.3f}-{max(times['skip']):.3f}] x{mc / ms:.2f} | non-local emission time cur "
          f"{statistics.median(share['cur']):.3f} s ({statistics.median(share['cur']) / mc:.0%}) skip {statistics.median(share['skip']):.3f} s"
          f" | posterior bit-identical={np.array_equal(outs['cur'], outs['skip'])}", flush=True)
