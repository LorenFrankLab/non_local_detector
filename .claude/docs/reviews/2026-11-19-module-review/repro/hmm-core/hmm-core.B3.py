# hmm-core.B3 -- the chunked drivers delete a caller's JAX arrays through buffer
# donation.
#
# Claim: _chunked_filter_smoother builds initial_distribution_jax with
# jnp.asarray(initial_distribution, dtype=dtype) (core.py:2917), which returns the
# caller's own object when it is already a JAX array of the working dtype, then
# donates it to the jitted filter on chunk 0 (core.py:3014-3020, donation at
# 1571-1573 and 3593-3596). Without cached likelihoods the array a callback
# returns is donated the same way (core.py:2985-2987, 3018).
#
# Run from the repository root: uv run python <this file>
#
# Observed (main at 23369aa3, JAX CPU, float32):
#   stationary driver, JAX float32 initial_distribution:
#       init.is_deleted() after the call -> True; init.sum() raises RuntimeError
#       "Array has been deleted with shape=float32[3]."
#   same call with np.asarray(init)             -> the NumPy array is intact
#   a JAX float16 initial distribution is rejected by the probability check
#       (ValidationError), so the "needs a cast, is copied" case could not be
#       shown this way; x64 is off, so float64 JAX arrays do not exist here
#   covariate driver, JAX float32 initial_distribution -> deleted
#   a second call with the same JAX initial_distribution -> RuntimeError
#       "Array has been deleted" raised from inside the driver
#   callback returning an array it keeps, cache_log_likelihoods=False
#       -> the kept array is deleted after the call
#   callback returning an array it keeps, cache_log_likelihoods=True (default)
#       -> intact (the driver gathers a copy per chunk, core.py:2969)
#   log_likelihoods= given as a JAX array        -> intact (same reason)
#   transition_matrix given as a JAX array       -> intact (never donated)
import jax.numpy as jnp
import numpy as np

from non_local_detector import core

n_time, n_bins = 6, 3
edges = np.arange(n_time + 1) * 0.002
state_ind = np.zeros(n_bins, dtype=int)
transition = np.full((n_bins, n_bins), 1 / n_bins, dtype=np.float32)
zeros = np.zeros((n_time, n_bins), dtype=np.float32)


def unused(*, time_edges, is_missing=None):  # noqa: ARG001
    raise AssertionError("not called when log_likelihoods is given")


def status(label, array):
    deleted = array.is_deleted() if hasattr(array, "is_deleted") else False
    print(f"{label}: deleted={deleted}")
    return deleted


# 1. Stationary driver, JAX initial distribution in the working dtype.
init = jnp.full(n_bins, 1 / n_bins, dtype=jnp.float32)
core.chunked_filter_smoother(edges, state_ind, init, transition, unused, (), log_likelihoods=zeros)
status("stationary driver, JAX float32 initial_distribution", init)
try:
    print("  init.sum():", float(init.sum()))
except RuntimeError as error:
    print("  init.sum() raised RuntimeError:", str(error)[:70])

# 2. NumPy initial distribution: nothing to delete.
init_np = np.full(n_bins, 1 / n_bins, dtype=np.float32)
core.chunked_filter_smoother(
    edges, state_ind, init_np, transition, unused, (), log_likelihoods=zeros
)
print("NumPy initial_distribution after the call:", init_np.tolist())

# 3. A JAX array that needs a cast is copied first, so it survives.
init16 = jnp.full(n_bins, 1 / n_bins, dtype=jnp.float16)
init16 = init16 / init16.sum()
try:
    core.chunked_filter_smoother(
        edges, state_ind, init16, transition, unused, (), log_likelihoods=zeros
    )
    status("stationary driver, JAX float16 initial_distribution (cast copies)", init16)
except Exception as error:  # noqa: BLE001
    print("float16 initial rejected:", type(error).__name__)

# 4. Covariate driver.
init = jnp.full(n_bins, 1 / n_bins, dtype=jnp.float32)
discrete = np.ones((n_time, 1, 1), dtype=np.float32)
core.chunked_filter_smoother_covariate_dependent(
    edges, state_ind, init, discrete, transition, unused, (), log_likelihoods=zeros
)
status("covariate driver, JAX float32 initial_distribution", init)

# 5. Reusing the same JAX initial distribution for a second decode.
init = jnp.full(n_bins, 1 / n_bins, dtype=jnp.float32)
core.chunked_filter_smoother(edges, state_ind, init, transition, unused, (), log_likelihoods=zeros)
try:
    core.chunked_filter_smoother(
        edges, state_ind, init, transition, unused, (), log_likelihoods=zeros
    )
    print("second call with the same JAX initial_distribution: OK")
except RuntimeError as error:
    print("second call with the same JAX initial_distribution raised:", str(error)[:60])

# 6. A callback that returns an array it keeps.
kept = jnp.zeros((n_time, n_bins), dtype=jnp.float32)


def keeping_callback(*, time_edges, is_missing=None):  # noqa: ARG001
    return kept


core.chunked_filter_smoother(
    edges, state_ind, init_np, transition, keeping_callback, (), cache_log_likelihoods=False
)
status("callback's kept array, cache_log_likelihoods=False", kept)

kept = jnp.zeros((n_time, n_bins), dtype=jnp.float32)
result = core.chunked_filter_smoother(
    edges, state_ind, init_np, transition, keeping_callback, ()
)
status("callback's kept array, cache_log_likelihoods=True (default)", kept)
print("  returned log_likelihoods is the callback's object:", result.log_likelihoods is kept)

# 7. Arrays that are not donated.
given = jnp.zeros((n_time, n_bins), dtype=jnp.float32)
transition_jax = jnp.asarray(transition)
core.chunked_filter_smoother(
    edges, state_ind, init_np, transition_jax, unused, (), log_likelihoods=given
)
status("log_likelihoods= given as a JAX array", given)
status("transition_matrix given as a JAX array", transition_jax)
