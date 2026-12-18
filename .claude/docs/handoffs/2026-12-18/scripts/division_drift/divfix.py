"""Candidate corrected float32 divisions on the default backend."""
import jax, jax.numpy as jnp, numpy as np

def simple(a, b):
    q = a / b
    return q + (a - q * b) / b

def split(x):
    c = x * jnp.float32(4097.0)
    hi = c - (c - x)
    return hi, x - hi

def veltkamp(a, b):
    q = a / b
    qh, ql = split(q); bh, bl = split(b)
    p = q * b
    e = ((qh * bh - p) + qh * bl + ql * bh) + ql * bl
    return q + ((a - p) - e) / b

rng = np.random.default_rng(0)
n = 10_000_000
a = rng.uniform(0, 1, n).astype(np.float32); b = rng.uniform(0, 1, n).astype(np.float32)
cr = (a.astype(np.float64) / b).astype(np.float32)
for name, f in (("plain", lambda x, y: x / y), ("q+(a-qb)/b", simple), ("veltkamp", veltkamp)):
    g = jax.jit(f)
    q = np.asarray(g(a, b)); xx = np.asarray(g(a, a))
    print(jax.default_backend(), f"{name:12s} not CR {100*(q != cr).mean():.4f}%  x/x!=1 {100*(xx != 1).mean():.4f}%")
