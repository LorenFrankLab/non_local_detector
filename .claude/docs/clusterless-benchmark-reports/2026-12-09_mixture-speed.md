# Mixture-fit speed-up (2026-12-09)

Branch `perf/mixture-speed` (local, unpushed; base 6905f5a1; worktree
`.claude/worktrees/agent-a304f383a16f8a8e7`). Server files
`/cumulus/edeno/lowocc/benchmark/priors/mixture_speed/` (`out/`, `runner.log`,
`e2e_table.py`, `cmpfit.py`, `ratediff.py`; package snapshots `pkgs/base`, `pkgs/final`).

Setup: RS58, 60 µV, pca16, fold 0, breeze A100 ×1, 4 pinned host cores nice 19,
3 alternating runs per configuration.

| Model | Fit (s) base → final | Predict (s) base → final | Peak GPU (GB) | Held-out info (nats/s) base → final |
|---|---|---|---|---|
| KDE (untouched) | 4.6–5.8 → 4.9–5.0 | 72.9–75.9 → 73.9–75.4 | 3.04 | 555.38 → 555.38 |
| Mark GLM | 60.6–65.1 → 21.3–23.9 | 21.5–25.4 → 20.7–22.2 | 0.74 fit / 2.68 model | 613.95 → 613.95 (bit-identical arrays) |
| Probe mixture (l10, 100 EM it) | 966–995 → 633–647 | 23.6–25.5 → 24.3–27.5 | 4.29–4.37 → 4.31–4.43 | 727.6712 → 727.6731 |

Mark GLM fit+predict 42–46 s vs KDE 78–81 s. Probe mixture: local 259.3061 → 259.3053,
median MAP error running 5.9403 → 5.9407 cm, 95% coverage identical, train/val LL within
7.5e-7 / 4.2e-7 nats/spike. Repeat fits bit-identical (deterministic).

Commits:
1. 2118b05b mark GLM mixture fits on a thread pool (bit-identical).
2. c704b29a `MarkMixture.log_component_density` one matmul per component instead of
   einsum (bit-identical).
3. 52d001df probe device moments as broadcast-reduce sums (moments 17.9 → 4.1 s).
4. cf4e490e full-rank E-step path (one matmul centred on median mark for full-support
   orthonormal non-heavy-tailed components; Woodbury otherwise). E-step 342 → ~110 ms;
   compile 2.2 → 4.7 s.
5. 287323f0 probe cell counts by segmented `associative_scan` over cell-sorted entries
   (6.3 → ~1 s per 275 calls + ~7.5 s one-time compile); 18× faster than the package's
   Hillis-Steele `deterministic_row_sum` at these sizes.
6. 127bbbd5 mark GLM soft counts on the thread pool in 32,768-spike blocks (bit-identical).
7. 5415cdd9 CHANGELOG.

## Decision needed: probe-mixture rate maps move beyond rounding

- 4 EM iterations: log rate maps move ≤5.7e-4 (moments), 4.8e-4 (E-step), 7.2e-5
  (counts); one-float32-ulp perturbation of the old code's initial counts moves 3.9e-4.
- 100 iterations: median 1e-5 nats, 99th pct up to 5e-3, max 0.049 nats, in components of
  weight ~0.003 (maps 2, 4, 9). Same one-ulp perturbation of old code: max 4.5e-3.
- Cause: different float32 summation order each iteration, carried by EM along weakly
  identified components. New kernels equally accurate vs float64. Decoding scores unchanged.
- Options: accept, or revert commits 3 and 4 (about half the probe gain).

## Still not KDE speed

Remaining probe cost: init 55 sklearn VB-GMM fits (~68 s on 4 cores) + ~21 s initial GLM
fits; GLM Hessian sums in `sorted_spikes_glm` ~0.21 s per EM step (shared with sorted GLM
and golden data, untouched); 5 validation runs × 100 iterations. Existing options that
change stopping (need approval; numbers from #308/#309 CHANGELOG, not re-measured):
`em_validation_runs=1` (1,140 vs 3,134 s on RS58, unsafe on j16/SFA03),
`em_acceleration="squarem"` (100-iteration likelihood in ~60–64 map evaluations).

Profiling note: emprof timers absorb earlier unsynced async GPU work; the counts, not the
E-step, were the hidden cost.
