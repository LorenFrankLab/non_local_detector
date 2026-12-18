"""Fit a case, predict three times; stage times of each predict (first, warm, warm)."""
import json, os, sys, time
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
from benchmarks.record import cases, recordings, stages
from benchmarks.record.run_case import build_model
case = cases.find(sys.argv[1])
rec = recordings.load(case.recording, case.recording_path)
edges = recordings.time_edges(rec.position_time)
kw = recordings.fit_inputs(rec, edges, recordings.heldout_rows(len(edges) - 1, 0))
model = build_model(case, rec)
t = time.perf_counter(); model.fit(**kw); jax.effects_barrier(); fit_s = time.perf_counter() - t
out = {"case": case.name, "fit_s": fit_s, "predicts": []}
for k in range(3):
    prof = stages.StageProfiler(jax, synchronize=True, host_peak=None)
    with stages.instrumented(prof, type(model)):
        t = time.perf_counter()
        model.predict(**recordings.decode_inputs(rec, edges, slice(0, len(edges) - 1)))
        total = time.perf_counter() - t
    summ = {k2: round(v["seconds"], 2) for k2, v in prof.summary().items() if k2.count("/") <= 3 and v["seconds"] > 0.2}
    out["predicts"].append({"total": round(total, 2), **summ})
    print(k, round(total, 2), summ, flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
