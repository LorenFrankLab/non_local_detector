"""kde()'s contraction has DEFAULT precision (TF32-eligible on Ampere GPUs); log_kde's is HIGHEST.

Also emulates TF32 operand rounding (10-bit mantissa) to size the effect on
the sorted-spikes local rate.
"""

import jax
import jax.numpy as jnp
import numpy as np

from non_local_detector.likelihoods.common.kernel_density import kde, log_kde

x = jnp.linspace(0, 100, 64)[:, None]
s = jnp.asarray(np.random.default_rng(0).normal(50, 10, (300, 1)), jnp.float32)
w = jnp.ones(300)
std = jnp.array([5.0])
for name, f in (("kde", kde), ("log_kde", log_kde)):
    hlo = f.lower(x, s, std, w).as_text()
    lines = [ln.strip() for ln in hlo.splitlines() if "dot_general" in ln or "dot(" in ln]
    print(name, "->", [ln[ln.find("precision"):ln.find("precision") + 60] if "precision" in ln else "precision=DEFAULT (none)" for ln in lines])


def tf32(a):
    a = np.asarray(a, np.float32).view(np.uint32)
    # round to nearest even at bit 13 (keep 10 mantissa bits)
    rounding = ((a >> 13) & 1) + 0xFFF
    return ((a + rounding) & ~np.uint32(0x1FFF)).view(np.float32)


rng = np.random.default_rng(1)
worst = []
for trial in range(200):
    n = int(rng.integers(20, 2000))
    samples = rng.normal(50, 15, n)
    wts = rng.uniform(0, 1, n)  # EM posterior weights at spike times
    pts = rng.uniform(0, 100, 256)
    k = np.exp(-0.5 * ((pts[None] - samples[:, None]) / 6.0) ** 2) / (6.0 * np.sqrt(2 * np.pi))
    exact = wts @ k
    approx = tf32(wts).astype(np.float64) @ tf32(k).astype(np.float64)
    worst.append(np.max(np.abs(np.log(approx) - np.log(exact))))
print("TF32-emulated |log rate error|: median %.2e, max %.2e" % (np.median(worst), np.max(worst)))
