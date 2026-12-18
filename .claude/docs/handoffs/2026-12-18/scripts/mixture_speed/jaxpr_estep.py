"""Capture the first _electrode_e_step call of the RS58 fit; report its jaxpr and HLO size."""
import collections, os, sys, time
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import jax
from benchmarks.record import cases, recordings
from benchmarks.record.run_case import build_model
from non_local_detector.likelihoods import clusterless_probe_mixture as pm

from jax._src import source_info_util as siu
lines = collections.Counter()
def count(jaxpr, c, depth=0):
    for e in jaxpr.eqns:
        c[e.primitive.name] += 1
        fr = siu.user_frame(e.source_info.traceback) if e.source_info.traceback else None
        lines[(fr.function_name + ":" + str(fr.start_line)) if fr else "?"] += 1
        for p in e.params.values():
            subs = p if isinstance(p, (list, tuple)) else [p]
            for s in subs:
                if hasattr(s, "jaxpr") and hasattr(s.jaxpr, "eqns"):
                    count(s.jaxpr, c, depth + 1)
                elif hasattr(s, "eqns"):
                    count(s, c, depth + 1)
    return c

orig = pm._electrode_e_step
name = sys.argv[1] if len(sys.argv) > 1 else "_electrode_e_step"
orig = getattr(pm, name)
def wrapper(*args, **kw):
    with pm._float64_context():
        cj = jax.make_jaxpr(lambda *a: orig(*a, **kw))(*args)
        inner = cj.jaxpr.eqns[0].params["jaxpr"].jaxpr
        c = count(inner, collections.Counter())
        print("jaxpr eqns (recursive):", sum(c.values()))
        for k, v in c.most_common(25): print(f"   {v:6d} {k}")
        for k, v in lines.most_common(30): print(f"   line {v:5d} {k}")
        sys.exit(0)
        lowered = orig.lower(*args, **kw)
        txt = lowered.as_text(); print("stablehlo lines:", txt.count("\n"))
        t = time.perf_counter(); comp = lowered.compile(); print("compile s", time.perf_counter() - t)
        hlo = comp.as_text(); print("optimized hlo lines:", hlo.count("\n"), "fusions:", hlo.count(" fusion("), "while:", hlo.count(" while("))
    sys.exit(0)
setattr(pm, name, wrapper)
case = cases.find("spine/clusterless_probe_mixture")
rec = recordings.load(case.recording, case.recording_path)
edges = recordings.time_edges(rec.position_time)
kw = recordings.fit_inputs(rec, edges, recordings.heldout_rows(len(edges) - 1, 0))
build_model(case, rec).fit(**kw)
