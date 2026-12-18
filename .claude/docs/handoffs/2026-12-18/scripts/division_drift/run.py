"""In-memory filter + smoother on the default backend; saves rows.

Usage: python run.py OUT.npz [n_time] [n_small] [float64]
"""
import sys
import jax
import numpy as np
args = sys.argv[1:]
f64 = "float64" in args
if f64:
    jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from non_local_detector import core
from case import make

n_time = int(args[1]) if len(args) > 1 else 1024
n_small = int(args[2]) if len(args) > 2 else 256
T, prior, state = make(n_small=n_small, dtype=np.float64 if f64 else np.float32)
ll = jnp.zeros((n_time, T.shape[0]), T.dtype)
(_, nxt), (filt, pred) = core.filter(jnp.asarray(prior), jnp.asarray(T), ll)
sm = core.smoother(jnp.asarray(T), filt, predicted_probs=pred)
filt, pred, sm = map(np.asarray, (filt, pred, sm))
err_f = abs(filt[:, 0].astype(float) - 0.499).max()
err_s = abs(sm[:, 0].astype(float) - 0.499).max()
print(jax.default_backend(), T.shape[0], n_time, n_small, T.dtype, f"filtered err {err_f:.3g} smoothed err {err_s:.3g}")
np.savez(args[0], T=T, prior=prior, filt=filt, pred=pred, nxt=np.asarray(nxt), sm=sm)
