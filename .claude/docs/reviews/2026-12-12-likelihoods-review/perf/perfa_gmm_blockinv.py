"""Spike-block-size invariance of the GMM non-local kernel (current and prototype)."""

import sys

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/private/tmp/claude-501/s/733994116693/scratchpad")
from perfa_gmm_kernel import make_params, new, orig  # noqa: E402

rng = np.random.default_rng(1)
for cov in ("full", "tied", "diag", "spherical"):
    for n_pos, n_bins in ((1, 200), (2, 900)):
        params = make_params(rng, n_pos, 4, 64, cov)
        if n_pos == 1:
            bins = np.linspace(0, 200, n_bins)[:, None]
        else:
            g = np.linspace(0, 200, 30)
            bins = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
        bins = jnp.asarray(bins, jnp.float32)
        n = 1000
        comp = rng.integers(0, 64, n)
        marks = (np.asarray(params[0])[comp, n_pos:] + rng.normal(0, 20, (n, 4))).astype(np.float32)
        res = {}
        for name, mod in (("cur", orig), ("new", new)):
            outs = []
            for block in (1000, 250, 128, 37):
                n_padded = new.padded_spike_count(n, block, fine=True)
                feats = jnp.asarray(new.pad_rows(marks, n_padded))
                rows = jnp.asarray(new.own_rows(n, n_padded))
                bg = jnp.asarray(new.pad_rows(np.full(n, -np.inf, np.float32), n_padded))
                out = mod._add_electrode_gmm_intensities(
                    jnp.zeros((n, bins.shape[0])), feats, rows, bins, params,
                    jnp.float32(0.0), jnp.zeros(bins.shape[0]), bg,
                    covariance_type=cov, block_size=min(block, n_padded), indices_are_sorted=True)
                outs.append(np.asarray(out))
            res[name] = [bool(np.array_equal(outs[0], o)) for o in outs[1:]]
            res[name + "_maxd"] = max(float(np.max(np.abs(outs[0] - o))) for o in outs[1:])
        print(cov, n_pos, n_bins, "blocks 250/128/37 bit-identical to 1000:", res, flush=True)
