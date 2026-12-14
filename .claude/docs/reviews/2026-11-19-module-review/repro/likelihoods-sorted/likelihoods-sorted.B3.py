# likelihoods-sorted.B3 (and the same defect reported as likelihoods-sorted.E6)
#
# Claim: the MRF fit documents ``tol`` as the relative objective tolerance with
# default 1e-10, but the solver uses max(tol, 1e-6), so any tol at or below
# 1e-6 gives the same fit and mrf_converged is judged against 1e-6. E6 adds
# that the module docstring's "rate error versus a float64 reference is ~1e-7"
# is tighter than what the fit delivers.
#
# Reference: a float64 NumPy Newton solve of the same penalized Poisson problem,
# iterated until its coefficient step is below 1e-13.
#
# Run from the repository root:
#   uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-sorted/likelihoods-sorted.B3.py
#
# Observed output (2026-11-19, main at 23369aa3, macOS arm64 CPU): see the
# bottom of this file.

import warnings

import networkx as nx
import numpy as np

import non_local_detector
from non_local_detector.environment import Environment
from non_local_detector.likelihoods import _SORTED_SPIKES_ALGORITHMS, _resolve_fit_params
from non_local_detector.likelihoods.diffusion import (
    build_laplacian,
    diffusion_eigenbasis,
)
from non_local_detector.likelihoods.sorted_spikes_mrf import (
    fit_sorted_spikes_mrf_encoding_model,
    mrf_penalized_poisson_fit,
)

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__
warnings.simplefilter("ignore")


def path_graph(n_bins):
    """Unit-width 1-D chain, as tests/likelihoods/_sorted_spikes_helpers.path_graph."""
    graph = nx.Graph()
    graph.add_nodes_from(range(n_bins), volume=1.0)
    for node in range(n_bins - 1):
        graph.add_edge(node, node + 1, distance=1.0, conductance=1.0)
    return graph


def float64_fit(counts, occupancy, basis, penalty_weights, penalty):
    """Newton to a 1e-13 step in float64, one neuron."""
    penalty_diag = penalty * penalty_weights
    gamma = np.linalg.lstsq(
        basis, np.full(basis.shape[0], np.log(counts.sum() / occupancy.sum())), rcond=None
    )[0]
    for iteration in range(200):
        mu = occupancy * np.exp(basis @ gamma)
        grad = basis.T @ (counts - mu) - penalty_diag * gamma
        hessian = basis.T @ (basis * mu[:, None]) + np.diag(penalty_diag)
        step = np.linalg.solve(hessian, grad)
        gamma = gamma + step
        if np.max(np.abs(step)) < 1e-13:
            break
    return gamma, iteration + 1


def main():
    # The 40-bin fixture of test_population_fit_matches_per_neuron_reference.
    rng = np.random.default_rng(0)
    n_bins, rank, n_neurons = 40, 6, 5
    penalty_weights, basis = diffusion_eigenbasis(
        build_laplacian(path_graph(n_bins)), rank=rank
    )
    occupancy = rng.uniform(0.5, 3.0, size=n_bins)
    counts = rng.poisson(1.5, size=(n_bins, n_neurons)).astype(float)
    penalty = 2.0

    fits = {}
    for tol in (1e-12, 1e-10, 1e-6, 1e-3):
        coeffs, eta, _, diagnostics = mrf_penalized_poisson_fit(
            counts, occupancy, basis, penalty_weights, penalty, tol=tol
        )
        fits[tol] = (coeffs, eta, diagnostics)
        print(
            f"tol={tol:g}: n_iter={diagnostics['n_iter']}, "
            f"converged={diagnostics['converged']}, max_step={diagnostics['max_step']:.3e}"
        )
    for tol in (1e-12, 1e-10):
        print(
            f"coefficients at tol={tol:g} bitwise equal to tol=1e-6: "
            f"{np.array_equal(fits[tol][0], fits[1e-6][0])}"
        )
    print(
        "coefficients at tol=1e-3 bitwise equal to tol=1e-6: "
        f"{np.array_equal(fits[1e-3][0], fits[1e-6][0])} "
        f"(max abs difference {np.max(np.abs(fits[1e-3][0] - fits[1e-6][0])):.2e})"
    )

    reference = np.stack(
        [
            float64_fit(counts[:, k], occupancy, basis, penalty_weights, penalty)[0]
            for k in range(n_neurons)
        ],
        axis=1,
    )
    reference_eta = basis @ reference
    for tol in (1e-10, 1e-3):
        eta = np.asarray(fits[tol][1], dtype=np.float64)
        print(
            f"tol={tol:g}: rate error against the float64 optimum, "
            f"max |exp(eta) / exp(eta64) - 1| = "
            f"{np.max(np.abs(np.expm1(eta - reference_eta))):.2e}; "
            f"coefficient max abs error {np.max(np.abs(fits[tol][0] - reference)):.2e}"
        )

    # Through the encoding fit on a 1-D track with a place cell (200 bins, rank 50).
    rng = np.random.default_rng(1)
    dt = 0.002
    time = np.arange(20_000) * dt
    position = 50 + 50 * np.sin(2 * np.pi * time / 4.0)
    spikes = [
        time[rng.random(time.size) < 20.0 * np.exp(-((position - c) ** 2) / 50.0) * dt]
        for c in (30.0, 70.0)
    ]
    env = Environment(place_bin_size=0.5)
    env.fit_place_grid(position[:, None])
    interior = env.is_track_interior_.ravel()
    models = {
        tol: fit_sorted_spikes_mrf_encoding_model(
            time,
            position[:, None],
            spikes,
            env,
            penalty=1.0,
            rank=50,
            tol=tol,
            disable_progress_bar=True,
        )
        for tol in (1e-12, 1e-6)
    }
    a, b = (np.asarray(models[tol]["place_fields"]) for tol in (1e-12, 1e-6))
    print(
        "fit_sorted_spikes_mrf_encoding_model(penalty=1.0, rank=50): "
        f"tol=1e-12 -> mrf_n_iter={models[1e-12]['mrf_n_iter']}, "
        f"mrf_converged={models[1e-12]['mrf_converged']}; "
        f"tol=1e-6 -> mrf_n_iter={models[1e-6]['mrf_n_iter']}, "
        f"mrf_converged={models[1e-6]['mrf_converged']}; "
        f"place fields bitwise equal: {np.array_equal(a, b)}"
    )

    # Float64 optimum of the encoding fit's own problem, for the accuracy claim.
    from non_local_detector.likelihoods.diffusion import (
        cached_eigenbasis,
        environment_graph,
    )
    from non_local_detector.likelihoods.sorted_spikes_diffusion import (
        pixellate_interior_fields,
    )

    _, node_order, _ = environment_graph(env)
    eigenvalues, eigenvectors = cached_eigenbasis(env, 50)
    exposure, spike_counts, _ = pixellate_interior_fields(
        time, position[:, None], spikes, env, node_order, np.ones_like(time),
        disable_progress_bar=True,
    )
    fitted = np.asarray(models[1e-12]["place_fields"], dtype=np.float64)[:, node_order]
    for neuron, neuron_counts in enumerate(spike_counts):
        gamma, _ = float64_fit(neuron_counts, exposure, eigenvectors, eigenvalues, 1.0)
        reference_rate = np.exp(eigenvectors @ gamma)
        relative = np.abs(fitted[neuron] / reference_rate - 1)
        in_field = reference_rate > 0.1 * reference_rate.max()
        print(
            f"  neuron {neuron}: relative rate error against the float64 optimum, "
            f"max over bins {relative.max():.2e}, max where the rate is above 10% of "
            f"its peak {relative[in_field].max():.2e} (peak {reference_rate.max():.1f} Hz)"
        )

    resolved = _resolve_fit_params(
        _SORTED_SPIKES_ALGORITHMS,
        "sorted_spikes_mrf",
        {"tol": 1e-9},
        "sorted_spikes_algorithm_params",
    )
    print("a detector accepts sorted_spikes_algorithm_params =", resolved)


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# Observed output (2026-11-19, main at 23369aa3, JAX 0.9.0, macOS arm64 CPU,
# float32):
#
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
# tol=1e-12: n_iter=4, converged=True, max_step=5.636e-04
# tol=1e-10: n_iter=4, converged=True, max_step=5.636e-04
# tol=1e-06: n_iter=4, converged=True, max_step=5.636e-04
# tol=0.001: n_iter=3, converged=True, max_step=6.397e-02
# coefficients at tol=1e-12 bitwise equal to tol=1e-6: True
# coefficients at tol=1e-10 bitwise equal to tol=1e-6: True
# coefficients at tol=1e-3 bitwise equal to tol=1e-6: False (max abs difference 5.64e-04)
# tol=1e-10: rate error against the float64 optimum, max |exp(eta) / exp(eta64) - 1| = 2.53e-07; coefficient max abs error 3.69e-07
# tol=0.001: rate error against the float64 optimum, max |exp(eta) / exp(eta64) - 1| = 3.74e-04; coefficient max abs error 5.64e-04
# fit_sorted_spikes_mrf_encoding_model(penalty=1.0, rank=50): tol=1e-12 -> mrf_n_iter=8, mrf_converged=True; tol=1e-6 -> mrf_n_iter=8, mrf_converged=True; place fields bitwise equal: True
#   neuron 0: relative rate error against the float64 optimum, max over bins 4.82e-04, max where the rate is above 10% of its peak 1.50e-06 (peak 19.7 Hz)
#   neuron 1: relative rate error against the float64 optimum, max over bins 1.16e-03, max where the rate is above 10% of its peak 4.26e-06 (peak 18.4 Hz)
# a detector accepts sorted_spikes_algorithm_params = {'tol': 1e-09}
