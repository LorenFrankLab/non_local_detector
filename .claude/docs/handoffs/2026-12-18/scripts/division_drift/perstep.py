import sys
import numpy as np
d = np.load(sys.argv[1]); T = d["T"].astype(np.float64)
filt, pred, sm = (d[k].astype(np.float64) for k in ("filt", "pred", "sm"))
n = filt.shape[0]
step_err = np.zeros(n); back_err = []
for t in range(n - 2, -1, -1):
    ratio = np.divide(sm[t + 1], pred[t + 1], out=np.zeros(T.shape[0]), where=pred[t + 1] != 0)
    b = T @ ratio
    row = filt[t] * b
    exact = row / row.sum()
    step_err[t] = sm[t, 0] - exact[0]
print("per-step state-0 error (backend minus exact step from backend's own next row):")
print("  mean", step_err[:-1].mean(), "max", step_err.max(), "min", step_err.min())
print("  sum over steps", step_err.sum(), " total drift", sm[0, 0] - filt[0, 0])
print("  ulp(0.499) =", np.spacing(np.float32(0.499)))
print("  first steps from end:", step_err[n-2:n-8:-1])
