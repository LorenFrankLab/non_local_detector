# the-initialization-phase-of-the-rs58-fold-0-k-64-fit-is-88a4

Agent report recovered from the session transcript (agent `a88a46528c009b807`). 1 message(s), 2026-11-30 18:05 to 2026-11-30 18:05 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-11-30 18:05 UTC)**

## Result

The initialization phase of the RS58 fold-0 K=64 fit is now **4.1× faster: 125–129 s, down from 513–534 s**. The whole fit dropped from 1,346–1,359 s to 934–966 s. These are three fits per version on breeze, one at a time, alternating base and new, with load 2.5–5 before each run. The algorithm is unchanged; only rounding differs. Everything is in local commits on `perf/probe-mixture-init-speed`; nothing is pushed.

## Where the init time went (measured on real RS58 before changing anything)
- **Variational iterations: about 98% of each fit.**
  - Every fit converged, in 32 to 347 iterations. Shank 6 took 347 and bounded every run.
  - Within an iteration, sklearn's per-component loops took about 87%: `_estimate_gaussian_covariances_full` 42% and `_estimate_log_gaussian_prob` 45%. scipy `logsumexp` was about 5% and the lower bound about 3%.
- **k-means init: 0.3–1.2 s per fit.** Negligible.
- **Restarts and subsampling:** there are no restarts (`n_init=1`), and subsampling costs nothing.
- **Structure:** the 4 inner-validation runs and the full run each fitted their own 11 shanks in turn, so the slowest shank bounded the init 5 times over.

## What I changed (4 perf commits + changelog)
1. **85f792c1** adds a `fit_mark_mixture(..., outer_product_updates=False)` option backed by a new `_OuterProductBayesianGaussianMixture` class.
   - Every spike's distinct mark products are computed once per fit, so the E-step distances and M-step covariances each become one matrix product over all components. The expansions are exact, including sklearn's `nk = s + 10 eps`.
   - Initialization, Wishart prior, lower bound and stopping rule are still sklearn's.
   - Tests added in `tests/likelihoods/test_clusterless_mark_glm.py`.
2. **e45bdefd** batches the Wishart update, the precision Cholesky factors and the log normalizer in that class.
   - Without this, 55 fits in one thread pool queued on the GIL: over 170 s, against 23–27 s for the same fits split across 5 processes.
   - With it, the 55 fits take 57–59 s in one pool.
3. **d25d8e00** makes the probe-mixture init (single-tile and tiled paths) pass `outer_product_updates=True`.
4. **10b37d8d** splits `_EMRun` construction into collecting electrodes and `start()`.
   - A new `_start_runs` fits all 5 runs' initial mixtures, whitened marks and iteration-0 responsibilities on one pool.
   - The full run is now built before the inner validation instead of after it.
5. **fe500cdd** adds the CHANGELOG entry.

**Shared-code choice:** I confined the change to the probe mixture's call path. The mark GLM still uses the default `outer_product_updates=False`, so its results are unchanged. The catch is two variational-update paths in `clusterless_mark_glm.py`. A natural follow-up, if you accept rounding-level changes to the mark GLM, is to switch it over and delete the flag. On its 11 all-spike fits the new path was 4–6× faster.

## Equivalence evidence
**Initial mixtures:**
- 11 RS58 all-spike K=64 fits: identical iteration counts and component counts, and agreement within 7.5e-11 relative.
- 55 initial probe mixtures (a stand-in for fold 0's five runs): within 9e-12 relative of base for weights, means and covariances.
- Repeat pooled runs are bitwise identical.
- Pooling with sklearn's updates alone is bitwise identical to separate pools, which confirms the pooling commit changes nothing by itself.

**End to end, fold 0 (100 EM iterations, as before):**
- Held-out info: 217.0958 new against 217.0968 base. Base and new repeats are each bitwise identical to themselves.
- `compare_models` new vs base: weights 2.3e-4, means 2.3e-5, covariances 1.0e-5, log rate maps 3.1e-3 relative; train/validation LL traces within 7e-7 nats/spike.
- This is joint EM amplifying the ~1e-11 initial differences. The existing noise reference is far larger: v6_100_f0a vs f0b, which differ only in BLAS thread count, show weights 4.5e-3 and log rate maps 0.27, and those repeats' scores spread from 217.084 to 217.106.

**Fold 1:** 274.4720 against the 274.4719 baseline (v6_100_f1).

**j16 tetrodes, `probe:32:nogeom:full:none:100`, 5 folds, base vs new:**
- Joint EM still stops at iteration 0 on every fold.
- Scores differ by at most 1.5e-5 nats/s and match the earlier pr271 results.
- Mixtures agree within 1.4e-10, rate maps within 5e-7.
- These runs predate the last change (moving responsibilities into the pool). With no noise whitener on tetrodes, that change computes the same values the same way.

## Tests and lint
- `tests/likelihoods/test_clusterless_probe_mixture.py` and `tests/likelihoods/test_clusterless_mark_glm.py`: 101 passed.
- The other test files touching the probe mixture or mark GLM, plus golden regression (selected with `-k`): 80 passed.
- `ruff check`, `ruff format --check` and strict `mypy` are clean.
- Golden data and tolerances are untouched; no default parameter changed.
- The new tests compare the outer-product path with sklearn's at 1e-9 relative to each array's largest entry, against an observed 3.3e-12.

## Caveats and things left undone
- **Memory:**
  - The products take n·D(D+1)/2 floats per fit, 84 MB at 20,000 spikes × 32 features. With 55 concurrent fits that is about 9 GB resident during init (breeze has 4 TB).
  - All runs' iteration-0 responsibilities are now held at once, about 0.5 GB per run on RS58.
  - On a smaller machine the pool is capped at the CPU count, so this scales down.
- **GIL contention remains:** one pool still runs about 2.5× slower than 5 processes. The 55 fits take about 114 s inside the real fit against about 13 s for one isolated run. Processes would recover more, but bring spawn/JAX-import and pickling costs, so I didn't do it.
- **Timing setup:** all timings are on breeze. I didn't measure the Mac or a small-core machine; pooling helps less with fewer cores.
- **Commit 1 message:** its "same iteration counts" claim was confirmed afterwards on zephyr.
- **Harness note, unrelated to my change:** with `OPENBLAS_NUM_THREADS` unset (96 on breeze), harness processes using `threadpool_limits` in threads died silently after OpenBLAS's "precompiled NUM_THREADS exceeded" warning. This happened with the base code too. Keep THREADS=8 set.

Everything is in `/cumulus/edeno/probe_init/` on breeze:
- end-to-end logs, JSONs and models: `out/`
- j16 runs: `j16runs/`
- benchmark scripts: `pool_bench.py`, `mix_compare2.py`, `timing_table.py`
- run timestamps and loads: `progress.log`
