# hmm-core.B1 -- public filter raises when only the transition or the initial
# distribution is traced.
#
# Claim: core.filter / core.filter_covariate_dependent document that host
# diagnostics are skipped under jit, vmap or grad, but _report_degenerate_timesteps
# (core.py:546-553) returns early only when log_likelihoods is a tracer and then
# calls float(marginal_log_likelihood), which is a tracer when the transition or
# the initial distribution is the traced argument.
#
# Run from the repository root: uv run python <this file>
#
# Observed (main at 23369aa3, JAX 0.9.x CPU, float32):
#   grad wrt transition, core.filter           -> ConcretizationTypeError
#   grad wrt transition, core._filter_jit      -> d logZ / dT = [[1, 0.1353], [0, 0]]
#   float64 finite-difference reference        -> [[1, 0.1353], [0, 0]]
#   vmap over initial distributions, filter    -> ConcretizationTypeError
#   jit(filter) with every argument traced     -> works
#   jit over the transition only (closure ll)  -> ConcretizationTypeError
#   filter_covariate_dependent, grad wrt D     -> ConcretizationTypeError
#   viterbi, vmap over transition, concrete ll -> works (viterbi tests every
#       argument with _is_traced before any host decision)
#   smoother, vmap over transition             -> works (no host diagnostic)
# The raise is at core.py:552, float(marginal_log_likelihood), reached because
# core.py:547 tests only log_likelihoods for a tracer.
import jax
import jax.numpy as jnp
import numpy as np

import non_local_detector
from non_local_detector import core

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__

init = jnp.array([1.0, 0.0])
ll = jnp.array([[0.0, 0.0], [0.0, -2.0]])
eye = jnp.eye(2)


def attempt(label, thunk):
    try:
        out = thunk()
    except Exception as error:  # noqa: BLE001 -- report whatever is raised
        print(f"{label}: RAISED {type(error).__name__}: {str(error).splitlines()[0][:110]}")
        return None
    print(f"{label}: OK {np.asarray(out).tolist()}")
    return out


# 1. Gradient of the evidence with respect to the transition matrix.
attempt(
    "grad wrt transition, core.filter",
    lambda: jax.grad(lambda t: core.filter(init, t, ll)[0][0])(eye),
)
attempt(
    "grad wrt transition, core._filter_jit",
    lambda: jax.grad(lambda t: core._filter_jit(init, t, ll)[0][0])(eye),
)


# Independent float64 reference: central finite differences of the brute-force
# log evidence (sum over all paths).
def log_evidence(transition):
    p0 = np.array([1.0, 0.0])
    lik = np.exp(np.array([[0.0, 0.0], [0.0, -2.0]]))
    alpha = p0 * lik[0]
    alpha = (alpha @ transition) * lik[1]
    return np.log(alpha.sum())


reference = np.zeros((2, 2))
step = 1e-6
for i in range(2):
    for j in range(2):
        up, down = np.eye(2), np.eye(2)
        up[i, j] += step
        down[i, j] -= step
        reference[i, j] = (log_evidence(up) - log_evidence(down)) / (2 * step)
print("float64 finite-difference reference:", np.round(reference, 4).tolist())

# 2. vmap over initial distributions with a fixed likelihood.
inits = jnp.array([[1.0, 0.0], [0.5, 0.5]])
attempt(
    "vmap over initial, core.filter",
    lambda: jax.vmap(lambda p: core.filter(p, eye, ll)[0][0])(inits),
)

# 3. jit with every argument traced (the case the tests cover).
attempt(
    "jit(filter), all arguments traced",
    lambda: jax.jit(lambda p, t, values: core.filter(p, t, values)[0][0])(init, eye, ll),
)

# 4. jit over the transition only; the likelihood is a closed-over constant.
attempt(
    "jit over transition only (ll closed over)",
    lambda: jax.jit(lambda t: core.filter(init, t, ll)[0][0])(eye),
)

# 5. Covariate twin.
state_ind = jnp.array([0, 1])
discrete = jnp.tile(jnp.eye(2)[None], (2, 1, 1))
continuous = jnp.ones((2, 2))
attempt(
    "grad wrt discrete transitions, core.filter_covariate_dependent",
    lambda: jax.grad(
        lambda d: core.filter_covariate_dependent(init, d, continuous, state_ind, ll)[0][0]
    )(discrete),
)

# 6. Viterbi and smoother with a traced transition and concrete rows.
transitions = jnp.stack([eye, jnp.full((2, 2), 0.5)])
attempt(
    "vmap over transition, core.viterbi",
    lambda: jax.vmap(lambda t: core.viterbi(init, t, ll))(transitions),
)
filtered = jnp.array([[1.0, 0.0], [0.6, 0.4]])
attempt(
    "vmap over transition, core.smoother",
    lambda: jax.vmap(lambda t: core.smoother(t, filtered))(transitions)[:, 0],
)
