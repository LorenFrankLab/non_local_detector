"""Fit the RS58 probe mixture once (fold 0), logging why each jit recompiles."""
import logging, os, sys, time
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
from benchmarks.record import cases, recordings
from benchmarks.record.run_case import build_model
case = cases.find(sys.argv[1])
rec = recordings.load(case.recording, case.recording_path)
edges = recordings.time_edges(rec.position_time)
kw = recordings.fit_inputs(rec, edges, recordings.heldout_rows(len(edges) - 1, 0))
model = build_model(case, rec)
t = time.perf_counter(); model.fit(**kw); print("fit s", time.perf_counter() - t, flush=True)
if os.environ.get("PREDICT"):
    t = time.perf_counter()
    model.predict(**recordings.decode_inputs(rec, edges, slice(0, len(edges) - 1)))
    print("predict s", time.perf_counter() - t, flush=True)
