"""How often XLA's GPU float32 division differs from the correctly rounded quotient."""
import jax, jax.numpy as jnp, numpy as np
rng = np.random.default_rng(0)
n = 10_000_000
a = rng.uniform(0, 1, n).astype(np.float32); b = rng.uniform(0, 1, n).astype(np.float32)
div = jax.jit(lambda x, y: x / y)
q = np.asarray(div(a, b)); cr = (a.astype(np.float64) / b).astype(np.float32)
e = (q.astype(np.float64) - a.astype(np.float64) / b) / np.spacing(cr).astype(np.float64)
print(jax.default_backend(), "a/b: not correctly rounded %.4f%%, error ulps mean %+.4f, min %+.3f max %+.3f" % (100 * (q != cr).mean(), e.mean(), e.min(), e.max()))
xx = np.asarray(div(a, a))
print("  x/x != 1 for %.3f%% of x; values:" % (100 * (xx != 1).mean()), np.unique(xx[xx != 1])[:4], "e.g. x =", a[xx != 1][:3])
