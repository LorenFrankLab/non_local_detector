"""Per-step drift of state 1 vs state 0, decomposed by op, teacher-forced on the GPU rows."""
import numpy as np
import sys
ROWS = sys.argv[1] if len(sys.argv) > 1 else "base_cuda.npz"; TAG = sys.argv[2] if len(sys.argv) > 2 else ""
d = np.load(ROWS); T = d["T"].astype(np.float64)
filt, pred, sm = (d[k].astype(np.float64) for k in ("filt", "pred", "sm"))
f, p, s = filt[:-1], pred[1:], sm[1:]          # current, next predicted, next smoothed
def odds(x):  # state-1 mass over state-0 mass, float64
    return x[:, 1:].sum(1) / x[:, 0]
base = odds(s)
r64 = np.where(p > 0, s / np.where(p > 0, p, 1), 0)
stage = {"exact (float64 from float32 rows)": odds(f * (r64 @ T.T))}
for be in ("cpu", "cuda"):
    x = np.load(f"step_{be}{TAG}.npz"); x = {k: x[k].astype(np.float64) for k in x}
    stage[f"{be}: float32 ratio, rest float64"] = odds(f * (x["ratio"] @ T.T))
    stage[f"{be}: float32 ratio+backward, rest f64"] = odds(f * x["backward"])
    stage[f"{be}: float32 row (product)"] = odds(x["row"])
    stage[f"{be}: float32 smoothed (normalized)"] = odds(x["smoothed"])
eps = 2.0**-24
for k, v in stage.items():
    lq = np.log(v / base)
    print(f"{k:45s} mean log q = {lq.mean():+.3e} ({lq.mean()/eps:+.3f} x 2^-24), sum over 1023 steps {lq.sum():+.3e}")
