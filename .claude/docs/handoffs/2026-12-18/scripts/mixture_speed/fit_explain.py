"""Fit the RS58 probe mixture once (fold 0), logging why each jit recompiles."""
import logging, os, sys, time
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
jax.config.update("jax_explain_cache_misses", True)
jax.config.update("jax_log_compiles", True)
fh = logging.FileHandler(sys.argv[1], mode="w"); fh.setLevel(logging.WARNING)
fh.setFormatter(logging.Formatter("%(relativeCreated)d %(name)s %(message)s"))
for name in ("jax",):
    lg = logging.getLogger(name); lg.addHandler(fh); lg.setLevel(logging.WARNING); lg.propagate = False
from benchmarks.record import cases, recordings
from benchmarks.record.run_case import build_model
case = cases.find(sys.argv[2] if len(sys.argv) > 2 else "spine/clusterless_probe_mixture")
rec = recordings.load(case.recording, case.recording_path)
edges = recordings.time_edges(rec.position_time)
kw = recordings.fit_inputs(rec, edges, recordings.heldout_rows(len(edges) - 1, 0))
model = build_model(case, rec)
t = time.perf_counter(); model.fit(**kw); print("fit s", time.perf_counter() - t, flush=True)
if os.environ.get("PREDICT"):
    t = time.perf_counter()
    model.predict(**recordings.decode_inputs(rec, edges, slice(0, len(edges) - 1)))
    print("predict s", time.perf_counter() - t, flush=True)
