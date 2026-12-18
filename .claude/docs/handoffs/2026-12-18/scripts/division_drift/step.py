"""Teacher-forced smoother step on the default backend, from the GPU run's rows.

For each t: following = gpu sm[t+1], predicted = gpu pred[t+1], current = gpu filt[t].
Saves ratio, backward, unnormalized row, total, smoothed for every t.
"""
import sys
import jax
import jax.numpy as jnp
import numpy as np
from non_local_detector import core

d = np.load(sys.argv[2] if len(sys.argv) > 2 and sys.argv[2].endswith(".npz") else "base_cuda.npz")
T = jnp.asarray(d["T"]); op = core._StationaryTransition(T)
filt, pred, sm = (jnp.asarray(d[k]) for k in ("filt", "pred", "sm"))

def step(following, following_predicted, current):
    ratio = core._divide_safe(following, following_predicted)
    backward = op.backward(ratio, None)
    row = current * backward
    smoothed, total = core._normalize(row, axis=-1)
    return ratio, backward, row, total, smoothed

f = jax.jit(jax.vmap(step)) if "vmap" in sys.argv else jax.jit(step)
n = filt.shape[0]
if "vmap" in sys.argv:
    out = f(sm[1:], pred[1:], filt[:-1])
else:
    outs = [f(sm[t + 1], pred[t + 1], filt[t]) for t in range(n - 1)]
    out = [jnp.stack(x) for x in zip(*outs)]
names = ("ratio", "backward", "row", "total", "smoothed")
np.savez(sys.argv[1], **{k: np.asarray(v) for k, v in zip(names, out)})
print(jax.default_backend(), "saved")
