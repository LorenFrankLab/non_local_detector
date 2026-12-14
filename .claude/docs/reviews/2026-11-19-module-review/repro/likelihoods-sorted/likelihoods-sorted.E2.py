# likelihoods-sorted.E2
#
# Claim: the default sorted_spikes_mrf path (penalty=None) picks lambda by
# minimising _reml_score_jax, and no test compares the score or its minimiser
# with an independent computation; the tests that exercise REML would pass with
# a wrong objective.
#
# Part 1 (is the objective right?): negative Laplace REML of Wood (2011),
#   sum_k [-l_k + (lambda/2) g_k' D g_k - (r/2) log(lambda) + (1/2) log|B' W_k B + lambda D|],
# in float64 NumPy (Newton to a 1e-12 step, slogdet), against
# mrf_reml_objective and select_penalty_by_reml on the 60-bin fixture of
# test_reml_recovers_smooth_field.
#
# Part 2 (would the tests notice a wrong one?): replace
# sorted_spikes_mrf._reml_score_jax IN MEMORY (nothing under src/ is edited) by a
# copy with one term changed, then call the bodies of the REML-exercising tests
# of tests/likelihoods/test_sorted_spikes_mrf.py directly.
#
# Run from the repository root, one variant per process:
#   uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-sorted/likelihoods-sorted.E2.py reference
#   uv run python .../likelihoods-sorted.E2.py unmutated
#   uv run python .../likelihoods-sorted.E2.py no_rank_term
#   uv run python .../likelihoods-sorted.E2.py full_logdet
#   uv run python .../likelihoods-sorted.E2.py no_logdet
#
# Observed output (2026-11-19, main at 23369aa3, macOS arm64 CPU): see the
# bottom of this file.

import sys
import warnings
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import networkx as nx
import numpy as np
import scipy.optimize

REPO = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(REPO))

import non_local_detector  # noqa: E402
from non_local_detector.likelihoods import sorted_spikes_mrf  # noqa: E402
from non_local_detector.likelihoods.diffusion import (  # noqa: E402
    build_laplacian,
    diffusion_eigenbasis,
)

print("package:", non_local_detector.__file__)
assert str(REPO / "src") in non_local_detector.__file__


def path_graph(n_bins):
    graph = nx.Graph()
    graph.add_nodes_from(range(n_bins), volume=1.0)
    for node in range(n_bins - 1):
        graph.add_edge(node, node + 1, distance=1.0, conductance=1.0)
    return graph


def smooth_field_fixture():
    """The fixture of test_reml_recovers_smooth_field."""
    rng = np.random.default_rng(1)
    n_bins = 60
    penalty_weights, basis = diffusion_eigenbasis(
        build_laplacian(path_graph(n_bins)), rank=25
    )
    x = np.arange(n_bins)
    true_log_rate = 2.5 * np.exp(-((x - 30.0) ** 2) / (2 * 6.0**2)) - 0.5
    occupancy = rng.uniform(8.0, 20.0, size=n_bins)
    counts = rng.poisson(occupancy * np.exp(true_log_rate)).astype(float)[:, None]
    return counts, occupancy, basis, penalty_weights, true_log_rate


def float64_fit(counts, occupancy, basis, penalty_diag):
    gamma = np.linalg.lstsq(
        basis, np.full(basis.shape[0], np.log(counts.sum() / occupancy.sum())), rcond=None
    )[0]

    def objective(g):
        eta = basis @ g
        return -(counts @ eta - (occupancy * np.exp(eta)).sum()) + 0.5 * penalty_diag @ g**2

    for _ in range(500):
        mu = occupancy * np.exp(basis @ gamma)
        grad = basis.T @ (counts - mu) - penalty_diag * gamma
        hessian = basis.T @ (basis * mu[:, None]) + np.diag(penalty_diag)
        step = np.linalg.solve(hessian, grad)
        scale = 1.0
        while objective(gamma + scale * step) > objective(gamma) and scale > 1e-8:
            scale *= 0.5
        gamma = gamma + scale * step
        if np.max(np.abs(scale * step)) < 1e-12:
            break
    return gamma


def float64_reml(log_penalty, counts, occupancy, basis, penalty_weights, variant="reml"):
    penalty = np.exp(log_penalty)
    rank_penalized = int(np.sum(penalty_weights > 1e-12 * penalty_weights.max()))
    total = 0.0
    for k in range(counts.shape[1]):
        gamma = float64_fit(counts[:, k], occupancy, basis, penalty * penalty_weights)
        eta = basis @ gamma
        mu = occupancy * np.exp(eta)
        loglik = counts[:, k] @ eta - mu.sum()
        penalty_term = 0.5 * penalty * penalty_weights @ gamma**2
        logdet = np.linalg.slogdet(
            basis.T @ (basis * mu[:, None]) + np.diag(penalty * penalty_weights)
        )[1]
        rank_term = 0.5 * rank_penalized * log_penalty
        if variant == "reml":
            total += -loglik + penalty_term - rank_term + 0.5 * logdet
        elif variant == "no_rank_term":
            total += -loglik + penalty_term + 0.5 * logdet
        elif variant == "full_logdet":
            total += -loglik + penalty_term - rank_term + logdet
        elif variant == "no_logdet":
            total += -loglik + penalty_term - rank_term
    return total


def reference():
    counts, occupancy, basis, penalty_weights, true_log_rate = smooth_field_fixture()
    grid = np.arange(-8.0, 20.1, 2.0)
    package = np.array(
        [
            sorted_spikes_mrf.mrf_reml_objective(
                g, counts, occupancy, basis, penalty_weights
            )
            for g in grid
        ]
    )
    exact = np.array(
        [float64_reml(g, counts, occupancy, basis, penalty_weights) for g in grid]
    )
    print("log(lambda) grid:", grid.tolist())
    print("float64 reference:", np.array2string(exact, precision=4))
    print("mrf_reml_objective:", np.array2string(package, precision=4))
    print(
        f"max abs difference {np.max(np.abs(package - exact)):.3e} "
        f"(objective values about {np.abs(exact).max():.0f}; "
        f"range over the grid {np.ptp(exact):.1f})"
    )
    result = scipy.optimize.minimize_scalar(
        float64_reml,
        bounds=(-8.0, 20.0),
        method="bounded",
        args=(counts, occupancy, basis, penalty_weights),
        options={"xatol": 1e-6},
    )
    penalty, objective = sorted_spikes_mrf.select_penalty_by_reml(
        counts, occupancy, basis, penalty_weights
    )
    print(
        f"minimiser: float64 log(lambda) = {result.x:.4f} (objective {result.fun:.4f}); "
        f"select_penalty_by_reml log(lambda) = {np.log(penalty):.4f} "
        f"(objective {objective:.4f})"
    )
    truth = np.exp(true_log_rate)
    for variant in ("reml", "no_rank_term", "full_logdet", "no_logdet"):
        wrong = scipy.optimize.minimize_scalar(
            float64_reml,
            bounds=(-8.0, 20.0),
            method="bounded",
            args=(counts, occupancy, basis, penalty_weights, variant),
            options={"xatol": 1e-6},
        )
        gamma = float64_fit(
            counts[:, 0], occupancy, basis, np.exp(wrong.x) * penalty_weights
        )
        rate = np.exp(basis @ gamma)
        print(
            f"  float64 variant {variant}: minimiser log(lambda) = {wrong.x:.3f}; "
            f"corr(fitted rate, true rate) = {np.corrcoef(rate, truth)[0, 1]:.4f} "
            f"(the test asserts > 0.95); "
            f"RMS relative rate error {np.sqrt(np.mean((rate / truth - 1) ** 2)):.3f}"
        )


def make_mutant(variant):
    module = sorted_spikes_mrf

    @partial(jax.jit, static_argnames=("max_iter",))
    def mutant(
        log_penalty,
        counts,
        occupancy,
        basis,
        penalty_weights,
        penalty_rank,
        max_iter,
        tol,
        rate_scale=1.0,
    ):
        penalty = jnp.exp(log_penalty)
        penalty_diag = penalty * penalty_weights
        coeffs, eta, mu, _, _, _ = module._newton_fit_jax(
            counts, occupancy, basis, penalty_diag, max_iter, tol, rate_scale=rate_scale
        )
        loglik = jnp.sum(counts * (eta - jnp.log(rate_scale)) - mu, axis=0)
        penalty_term = (
            0.5 * penalty * jnp.sum(penalty_weights[:, None] * coeffs**2, axis=0)
        )
        chol = jnp.linalg.cholesky(module._penalized_hessian(basis, mu, penalty_diag))
        logdet = 2.0 * jnp.sum(
            jnp.log(jnp.diagonal(chol, axis1=-2, axis2=-1)), axis=-1
        )
        rank_term = 0.5 * penalty_rank * log_penalty
        if variant == "no_rank_term":
            reml = -loglik + penalty_term + 0.5 * logdet
        elif variant == "full_logdet":
            reml = -loglik + penalty_term - rank_term + logdet
        elif variant == "no_logdet":
            reml = -loglik + penalty_term - rank_term
        else:
            raise ValueError(variant)
        return jnp.where(jnp.all(jnp.isfinite(logdet)), jnp.sum(reml), jnp.inf)

    return mutant


def run_tests(variant):
    import tests.likelihoods.test_sorted_spikes_mrf as tests_mrf
    from tests.likelihoods._sorted_spikes_helpers import make_2d_env

    if variant != "unmutated":
        sorted_spikes_mrf._reml_score_jax = make_mutant(variant)

    counts, occupancy, basis, penalty_weights, _ = smooth_field_fixture()
    penalty, _ = sorted_spikes_mrf.select_penalty_by_reml(
        counts, occupancy, basis, penalty_weights
    )
    print(
        f"variant {variant}: select_penalty_by_reml on the smooth-field fixture gives "
        f"log(lambda) = {np.log(penalty):.3f}"
    )

    flat = tests_mrf._flat_rate_on_two_widths()
    cases = {
        "test_reml_recovers_smooth_field": lambda: (
            tests_mrf.test_reml_recovers_smooth_field()
        ),
        "test_population_recovers_distinct_place_fields": lambda: (
            tests_mrf.test_population_recovers_distinct_place_fields()
        ),
        "test_reml_robust_to_ill_conditioned_hessian": lambda: (
            tests_mrf.test_reml_robust_to_ill_conditioned_hessian()
        ),
        "test_reml_helpers_handle_zero_neurons": lambda: (
            tests_mrf.test_reml_helpers_handle_zero_neurons()
        ),
        "test_uniform_rate_is_recovered_under_sparse_tracking": lambda: (
            tests_mrf.test_uniform_rate_is_recovered_under_sparse_tracking()
        ),
        "test_flat_rate_stays_flat_across_unequal_bins[None]": lambda: (
            tests_mrf.test_flat_rate_stays_flat_across_unequal_bins(flat, None)
        ),
        "test_truncated_basis_holds_a_flat_rate_on_unequal_bins[None-20]": lambda: (
            tests_mrf.test_truncated_basis_holds_a_flat_rate_on_unequal_bins(
                flat, 20, None
            )
        ),
        "test_fit_encoding_dict_keys_and_full_grid_shapes": lambda: (
            tests_mrf.test_fit_encoding_dict_keys_and_full_grid_shapes(make_2d_env())
        ),
        "test_fit_with_default_rank_is_valid": lambda: (
            tests_mrf.test_fit_with_default_rank_is_valid(make_2d_env())
        ),
    }
    for name, call in cases.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                call()
        except AssertionError as error:
            first_line = str(error).strip().splitlines()[0] if str(error) else ""
            print(f"  FAILED {name}: {first_line[:120]}")
        except Exception as error:  # noqa: BLE001 -- report, do not hide
            print(f"  ERROR  {name}: {type(error).__name__}: {str(error)[:120]}")
        else:
            print(f"  passed {name}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "reference"
    if mode == "reference":
        reference()
    else:
        run_tests(mode)

# ---------------------------------------------------------------------------
# Observed output (2026-11-19, main at 23369aa3, JAX 0.9.0, macOS arm64 CPU,
# float32):
#
# $ ... likelihoods-sorted.E2.py reference
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
# log(lambda) grid: [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
# float64 reference: [ 35.4156  11.4196 -12.551  -36.3357 -58.8335 -74.3549 -63.4044  47.6633
#  354.6196 579.3914 630.8199 638.4406 639.4852 639.6268 639.6459]
# mrf_reml_objective: [ 35.4156  11.4195 -12.551  -36.3357 -58.8335 -74.3549 -63.4044  47.6633
#  354.6195 579.3914 630.8199 638.4406 639.4852 639.6268 639.6459]
# max abs difference 1.032e-04 (objective values about 640; range over the grid 714.0)
# minimiser: float64 log(lambda) = 2.5484 (objective -75.4436); select_penalty_by_reml log(lambda) = 2.5488 (objective -75.4437)
#   float64 variant reml: minimiser log(lambda) = 2.548; corr(fitted rate, true rate) = 0.9954 (the test asserts > 0.95); RMS relative rate error 0.152
#   float64 variant no_rank_term: minimiser log(lambda) = -8.000; corr(fitted rate, true rate) = 0.9934 (the test asserts > 0.95); RMS relative rate error 0.221
#   float64 variant full_logdet: minimiser log(lambda) = 2.180; corr(fitted rate, true rate) = 0.9950 (the test asserts > 0.95); RMS relative rate error 0.164
#   float64 variant no_logdet: minimiser log(lambda) = 2.990; corr(fitted rate, true rate) = 0.9959 (the test asserts > 0.95); RMS relative rate error 0.136
#
# $ ... likelihoods-sorted.E2.py unmutated
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
# variant unmutated: select_penalty_by_reml on the smooth-field fixture gives log(lambda) = 2.549
#   passed test_reml_recovers_smooth_field
#   passed test_population_recovers_distinct_place_fields
#   passed test_reml_robust_to_ill_conditioned_hessian
#   passed test_reml_helpers_handle_zero_neurons
#   passed test_uniform_rate_is_recovered_under_sparse_tracking
#   passed test_flat_rate_stays_flat_across_unequal_bins[None]
#   passed test_truncated_basis_holds_a_flat_rate_on_unequal_bins[None-20]
#   passed test_fit_encoding_dict_keys_and_full_grid_shapes
#   passed test_fit_with_default_rank_is_valid
#
# $ ... likelihoods-sorted.E2.py no_rank_term
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
# variant no_rank_term: select_penalty_by_reml on the smooth-field fixture gives log(lambda) = -7.861
#   passed test_reml_recovers_smooth_field
#   passed test_population_recovers_distinct_place_fields
#   passed test_reml_robust_to_ill_conditioned_hessian
#   passed test_reml_helpers_handle_zero_neurons
#   passed test_uniform_rate_is_recovered_under_sparse_tracking
#   passed test_flat_rate_stays_flat_across_unequal_bins[None]
#   passed test_truncated_basis_holds_a_flat_rate_on_unequal_bins[None-20]
#   passed test_fit_encoding_dict_keys_and_full_grid_shapes
#   passed test_fit_with_default_rank_is_valid
#
# $ ... likelihoods-sorted.E2.py full_logdet
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
# variant full_logdet: select_penalty_by_reml on the smooth-field fixture gives log(lambda) = 2.179
#   passed test_reml_recovers_smooth_field
#   passed test_population_recovers_distinct_place_fields
#   passed test_reml_robust_to_ill_conditioned_hessian
#   passed test_reml_helpers_handle_zero_neurons
#   passed test_uniform_rate_is_recovered_under_sparse_tracking
#   passed test_flat_rate_stays_flat_across_unequal_bins[None]
#   passed test_truncated_basis_holds_a_flat_rate_on_unequal_bins[None-20]
#   passed test_fit_encoding_dict_keys_and_full_grid_shapes
#   passed test_fit_with_default_rank_is_valid
#
# $ ... likelihoods-sorted.E2.py no_logdet
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
# variant no_logdet: select_penalty_by_reml on the smooth-field fixture gives log(lambda) = 2.991
#   passed test_reml_recovers_smooth_field
#   passed test_population_recovers_distinct_place_fields
#   passed test_reml_robust_to_ill_conditioned_hessian
#   passed test_reml_helpers_handle_zero_neurons
#   passed test_uniform_rate_is_recovered_under_sparse_tracking
#   passed test_flat_rate_stays_flat_across_unequal_bins[None]
#   passed test_truncated_basis_holds_a_flat_rate_on_unequal_bins[None-20]
#   passed test_fit_encoding_dict_keys_and_full_grid_shapes
#   passed test_fit_with_default_rank_is_valid
