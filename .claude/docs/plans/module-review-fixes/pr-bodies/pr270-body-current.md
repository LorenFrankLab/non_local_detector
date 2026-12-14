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

These runs are for commit edf0198c against main eb8583ec, on 709,321 decode bins. Sorted KDE used 182 units at block_size 300. Clusterless KDE used 22 tetrodes.

Each version ran in three separate processes, alternating main and branch. Each process fitted twice, then decoded twice. Nothing else was using the GPU.

| First call (compiles included) | main | this PR |
|---|---|---|
| Sorted KDE fit | 60.1–61.2 s (76 compiles) | 10.3–11.6 s (33 compiles) |
| Clusterless KDE fit | 23.2–25.0 s (33 compiles) | 8.5–8.7 s (19 compiles) |
| Clusterless KDE decode | 144.4–148.5 s (160 compiles) | 116.2–117.7 s (130 compiles) |
| Sorted KDE decode | 65.9–67.8 s | 66.3–68.8 s (unchanged; the sorted Local kernel is not part of this PR) |

- The remaining clusterless decode compiles are mostly the per-electrode mark-intensity and Local-term kernels. They are not part of this PR.
- Repeat calls in the same process take as long as on main:
  - sorted fit 6.1–7.2 s, against 6.7–8.0 s on main;
  - sorted decode 24.6–26.2 s, against 24.5–24.7 s;
  - clusterless decode 23.7–25.1 s, against 23.5–25.1 s.
- Peak device memory is 5.34 GiB for both.
- Acausal state probabilities differ from main's first run by at most 1.3e-5. Main's own reruns differ by up to 6.6e-6 here, and by up to 1.0e-5 in other runs this week, which is GPU run-to-run noise. The most likely position differs in 1–7 bins for both.

