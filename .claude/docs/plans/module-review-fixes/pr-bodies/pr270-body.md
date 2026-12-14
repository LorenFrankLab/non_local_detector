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


## Real-data check (j1620210710 epoch 02_r1, A100 GPU)

These runs are for commit fe730e8e against main eb8583ec, on 709,321 decode bins. Sorted KDE used 182 units at block_size 300. Clusterless KDE used 22 tetrodes.

Each version ran in three separate processes, alternating main and branch. Each process fitted twice, then decoded twice. Nothing else was using the GPU.

The only later commit, b9844e6d, adds an int32 overflow check that real sizes never reach.

| First call (compiles included) | main | this PR |
|---|---|---|
| Sorted KDE fit | 59.9–61.3 s (76 compiles) | 10.7–12.8 s (33 compiles) |
| Clusterless KDE fit | 22.6–23.9 s (33 compiles) | 7.5–8.7 s (19 compiles) |
| Clusterless KDE decode | 149.5–150.6 s (160 compiles) | 114.5–118.0 s (130 compiles) |
| Sorted KDE decode | 66.2–67.1 s | 67.1–69.1 s (unchanged; the sorted Local kernel is not part of this PR) |

- The remaining clusterless decode compiles are mostly the per-electrode mark-intensity and Local-term kernels. They are not part of this PR.
- Repeat calls in the same process take as long as on main:
  - sorted fit 6.1–7.9 s, against 7.8–8.0 s on main;
  - sorted decode 26.1–26.2 s, against 24.6–26.0 s;
  - clusterless fit 3.4–4.3 s, against 4.2–4.8 s;
  - clusterless decode 23.6–25.1 s, against 23.8–25.0 s.
- Peak device memory is 5.34–5.35 GiB for both.
- Pairwise over all clusterless runs, the largest difference in acausal state probabilities is:
  - main against main: 1.3e-5;
  - branch against branch: 9.7e-6;
  - main against branch: 2.1e-5.

  Another session's runs, of the round-2 head, gave 6.6e-6, 2.1e-5 and 1.8e-5. No pair changes any bin's most likely state, so these differences are GPU run-to-run noise.
