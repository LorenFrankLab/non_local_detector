# likelihoods-sorted.E3
#
# Claim (a hypothesis in the review): the MRF fit's cost on 2-D grids is the
# per-neuron Hessian, a three-operand einsum over all interior bins that is not
# blocked, rebuilt at every Newton step of every REML candidate, and every
# candidate restarts Newton from the constant-rate guess.
#
# This script measures no time. It reads two facts that reading the code leaves
# open: (1) the compiled Hessian's transient workspace at a small size, from
# XLA's memory analysis of the compiled function (nothing is executed); (2) how
# many REML candidates the bounded search evaluates and how many Newton steps
# each takes, by counting calls on a 60-bin problem.
#
# Run from the repository root:
#   uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-sorted/likelihoods-sorted.E3.py
#
# Observed output (2026-11-19, main at 23369aa3, macOS arm64 CPU): see the
# bottom of this file.

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np

import non_local_detector
from non_local_detector.likelihoods import sorted_spikes_mrf
from non_local_detector.likelihoods.diffusion import (
    build_laplacian,
    diffusion_eigenbasis,
)

print("package:", non_local_detector.__file__, "| jax", jax.__version__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__

# (1) Workspace of the compiled Hessian, shapes only.
for n_bins, rank, n_neurons in ((2000, 100, 50), (2000, 50, 100), (4000, 100, 50)):
    basis = jnp.zeros((n_bins, rank), jnp.float32)
    mu = jnp.zeros((n_bins, n_neurons), jnp.float32)
    penalty_diag = jnp.zeros((rank,), jnp.float32)
    compiled = (
        jax.jit(sorted_spikes_mrf._penalized_hessian)
        .lower(basis, mu, penalty_diag)
        .compile()
    )
    analysis = compiled.memory_analysis()
    intermediate = n_bins * rank * min(rank, n_neurons) * 4
    print(
        f"n_bins={n_bins}, rank={rank}, n_neurons={n_neurons}: "
        f"temp {analysis.temp_size_in_bytes / 2**20:.1f} MiB, "
        f"output {analysis.output_size_in_bytes / 2**20:.1f} MiB, "
        f"arguments {analysis.argument_size_in_bytes / 2**20:.1f} MiB; "
        f"n_bins*rank*min(rank, n_neurons)*4 B = {intermediate / 2**20:.1f} MiB"
    )
path = jnp.einsum_path(
    "br,bk,bs->krs",
    np.zeros((2000, 100), np.float32),
    np.zeros((2000, 50), np.float32),
    np.zeros((2000, 100), np.float32),
    optimize="optimal",
)
print("einsum path chosen by jnp.einsum's default optimizer:")
print(path[1])


# (2) Candidates and Newton steps per candidate, counted.
def path_graph(n_bins):
    graph = nx.Graph()
    graph.add_nodes_from(range(n_bins), volume=1.0)
    for node in range(n_bins - 1):
        graph.add_edge(node, node + 1, distance=1.0, conductance=1.0)
    return graph


rng = np.random.default_rng(1)
n_bins = 60
penalty_weights, basis = diffusion_eigenbasis(build_laplacian(path_graph(n_bins)), rank=25)
x = np.arange(n_bins)
centers = [8, 24, 40, 52]
occupancy = rng.uniform(8.0, 20.0, size=n_bins)
true_log_rate = np.stack(
    [2.5 * np.exp(-((x - c) ** 2) / (2 * 5.0**2)) - 0.5 for c in centers], axis=1
)
counts = rng.poisson(occupancy[:, None] * np.exp(true_log_rate)).astype(float)

original = sorted_spikes_mrf._reml_score_jax
candidates = []


def counting(log_penalty, *args, **kwargs):
    candidates.append(float(log_penalty))
    return original(log_penalty, *args, **kwargs)


sorted_spikes_mrf._reml_score_jax = counting
penalty, _ = sorted_spikes_mrf.select_penalty_by_reml(
    counts, occupancy, basis, penalty_weights
)
sorted_spikes_mrf._reml_score_jax = original

newton_steps = []
for log_penalty in candidates:
    _, _, _, diagnostics = sorted_spikes_mrf.mrf_penalized_poisson_fit(
        counts, occupancy, basis, penalty_weights, float(np.exp(log_penalty))
    )
    newton_steps.append(diagnostics["n_iter"])
print(
    f"select_penalty_by_reml (60 bins, rank 25, 4 neurons): {len(candidates)} "
    f"candidates, selected log(lambda) = {np.log(penalty):.3f}"
)
print("  candidate log(lambda):", np.round(candidates, 2).tolist())
print("  Newton steps per candidate (cold start):", newton_steps)
print(
    f"  Hessians built in the search: {sum(newton_steps)} in Newton steps + "
    f"{len(candidates)} for the log-determinants = {sum(newton_steps) + len(candidates)}; "
    f"candidates within 1 of the selected log(lambda): "
    f"{int(np.sum(np.abs(np.array(candidates) - np.log(penalty)) < 1.0))}"
)

# ---------------------------------------------------------------------------
# Observed output (2026-11-19, main at 23369aa3, JAX 0.9.0, macOS arm64 CPU,
# float32):
#
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py | jax 0.9.0
# n_bins=2000, rank=100, n_neurons=50: temp 40.1 MiB, output 1.9 MiB, arguments 1.1 MiB; n_bins*rank*min(rank, n_neurons)*4 B = 38.1 MiB
# n_bins=2000, rank=50, n_neurons=100: temp 20.0 MiB, output 1.0 MiB, arguments 1.1 MiB; n_bins*rank*min(rank, n_neurons)*4 B = 19.1 MiB
# n_bins=4000, rank=100, n_neurons=50: temp 78.2 MiB, output 1.9 MiB, arguments 2.3 MiB; n_bins*rank*min(rank, n_neurons)*4 B = 76.3 MiB
# einsum path chosen by jnp.einsum's default optimizer:
#   Complete contraction:  br,bk,bs->krs
#          Naive scaling:  4
#      Optimized scaling:  4
#       Naive FLOP count:  3.000e+9
#   Optimized FLOP count:  2.010e+9
#    Theoretical speedup:  1.493e+0
#   Largest intermediate:  1.000e+7 elements
# --------------------------------------------------------------------------------
# scaling        BLAS                current                             remaining
# --------------------------------------------------------------------------------
#    3              0             bk,br->bkr                           bs,bkr->krs
#    4           GEMM            bkr,bs->krs                              krs->krs
# select_penalty_by_reml (60 bins, rank 25, 4 neurons): 12 candidates, selected log(lambda) = 2.626
#   candidate log(lambda): [2.7, 9.3, -1.39, 1.19, 3.42, 2.5, 2.62, 2.63, 2.63, 2.62, 2.63, 2.63]
#   Newton steps per candidate (cold start): [5, 4, 6, 7, 5, 5, 5, 5, 5, 5, 5, 6]
#   Hessians built in the search: 63 in Newton steps + 12 for the log-determinants = 75; candidates within 1 of the selected log(lambda): 9
