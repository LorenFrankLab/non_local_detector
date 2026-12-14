## Summary

Sorted-spike KDE fits and clusterless Local decodes can spend more time compiling JAX kernels as the number of distinct spike counts grows. This change evaluates models in tiles of 256 samples. A second tiled pass evaluates flagged densities in log space. Local decoding also evaluates occupancy at all electrodes’ spike positions together.

In the CPU benchmark recorded in the changelog, increasing the recording from 8 to 40 units took sorted-fit density compilations from 17 to 69 on main. The tiled implementation compiled 3 at both sizes. For a clusterless Local predict, the corresponding counts were 18 and 75 on main and 4 at both sizes with this change.

## Tests

The targeted review run covers compile counts, padding, prepared density caching, tail densities, and golden regressions.

```sh
python -m pytest -q tests/likelihoods/test_kde_density_compiles.py tests/likelihoods/test_clusterless_kde_padding.py tests/likelihoods/test_kde_density_preparation.py tests/likelihoods/test_kde_tail_density_ratios.py tests/test_golden_regression.py
```

## Checklist

- [x] Added or updated regression tests
- [ ] All pre-commit hooks pass
- [x] Added an unreleased changelog entry
- [x] Documented the tiled evaluation and its memory and padding costs

## Numerical changes

Grouping sums by tile changes floating-point rounding. In the CPU simulations recorded in the changelog, the largest relative change in fitted fields or ground-process intensities was 3.9e-6. State probabilities changed by at most 6.6e-7 in absolute terms and every bin retained its most probable state.

