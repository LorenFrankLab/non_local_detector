"""Compile time and compiled temp memory: current vs skip emission kernel."""
import importlib.util, time
import jax, jax.numpy as jnp, numpy as np
from non_local_detector.likelihoods.common import poisson as P
spec = importlib.util.spec_from_file_location("perfa_poisson_orig", "/private/tmp/claude-501/s/733994116693/scratchpad/perfa_poisson_orig.py")
orig = importlib.util.module_from_spec(spec); spec.loader.exec_module(orig)
for n_bins in (50, 200):
    B = P._emission_block_rows(n_bins)
    for n_rows in (64, 500, 20000, 300000):
        args = (jax.ShapeDtypeStruct((n_rows, 150), jnp.int32), jax.ShapeDtypeStruct((150, n_bins), jnp.float32),
                jax.ShapeDtypeStruct((n_rows,), jnp.float32), jax.ShapeDtypeStruct((n_bins,), jnp.float32), jax.ShapeDtypeStruct((), jnp.int32))
        row = f"n_bins={n_bins} rows={n_rows}:"
        for name, mod in (("cur", orig), ("skip", P)):
            lo = mod._poisson_nonlocal_log_likelihood.lower(*args, block_rows=B)
            t0 = time.perf_counter(); c = lo.compile(); tc = time.perf_counter() - t0
            m = c.memory_analysis()
            row += f" | {name} compile {tc:.2f} s temp {m.temp_size_in_bytes/2**20:.1f} MiB out {m.output_size_in_bytes/2**20:.1f} MiB"
        print(row, flush=True)
