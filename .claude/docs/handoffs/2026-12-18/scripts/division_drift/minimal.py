"""Smallest reproduction: two isolated one-bin states, identity transition."""
import jax, jax.numpy as jnp, numpy as np
from non_local_detector import core
for n_time in (256, 1024, 4096):
    T = jnp.eye(2, dtype=jnp.float32); prior = jnp.asarray([0.499, 0.501], jnp.float32)
    (_, _), (filt, pred) = core.filter(prior, T, jnp.zeros((n_time, 2), jnp.float32))
    sm = np.asarray(core.smoother(T, filt, predicted_probs=pred), np.float64)
    print(jax.default_backend(), n_time, "filtered err %.3g" % abs(np.asarray(filt)[:, 0] - 0.499).max(), "smoothed err %.3g" % abs(sm[:, 0] - 0.499).max(),
          "| 0.499f/0.499f on this backend =", float(jax.jit(lambda x: x / x)(jnp.float32(0.499))))
