# pr-271-clusterless-probe-mixture-py-maths-and-numerics-r-63a3

Agent report recovered from the session transcript (agent `a63a33ae07f796c2f`). 1 message(s), 2026-11-27 20:10 to 2026-11-27 20:10 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-11-27 20:10 UTC)**

## PR #271 `clusterless_probe_mixture.py`: maths and numerics review (head 36f6ed02)

The core maths holds up. The Gaussian and `tail_df` densities are exact and normalized, the mark M-step is a correct generalized EM step, and EM was monotone in every configuration I ran. I found one important bug (candidate pruning without geometry) and one model-quality problem (peak routing on dense probes). The rest are nits.

All scripts are in `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/agentA/`. I ran `tests/likelihoods/test_clusterless_probe_mixture.py` once: 52 passed.

### Findings

**1. IMPORTANT (run): `max_candidate_components` without `contact_positions` gives badly wrong likelihoods, with no warning.**
- **Where:** `candidate_table`, lines 400-404.
- **What happens:** with no geometry, every spike gets the same global top-K' components ranked by mixture weight. Nothing about the spike's own mark is used.
- **Docs:** the fit docstring (2454-2456), the predict docstring (3158-3160) and the CHANGELOG say only "static per-peak-contact lookup table". The weight ranking appears only in `candidate_table`'s own docstring.
- **Measured:** 32-channel no-geometry fit, K=16, decode against all-K.

  | K' | Worst per-bin error | Mean error | Spikes whose dominant component was dropped |
  |---|---|---|---|
  | 8 | −182 nats | −6.7 nats | 165/433 |
  | 3 | −356 nats | | 305/433 |

- **With geometry** (K=14) the error is bounded in practice but neither stated nor documented: K'=7 gives 3e-5 (float32 noise), K'=3 up to 0.58 nats (1.5 with `tail_df=5`), K'=1 up to 88 nats. The dominant component was always a candidate.
- **K' ≥ K is exact:** max difference 3e-5 to 6e-5 (summation order), local and non-local paths.
- **Script:** `check_predict.py` (args `none nogeom`, `none geom`, `5 geom`).

**2. MEDIUM, model quality (run): the weighted-median baseline sends spikes to the wrong peak contact on dense probes.**
- **Where:** `_estimate_channel_baseline` (718-755), used at 843-847, 862, 898 and 946. This is the f2adb495 baseline-relative peak selection fix.
- **Cause:** when more than half the spikes carry signal on a channel, the "baseline" is the firing level.
- **Measured:** the repo's own simulator, `_make_dense_probe_recording(n_channels=16, n_units=4, seed=5)`.
  - The baseline on channels 4 and 5 comes out at 93 µV; true silent level is about 0.
  - Unit 3 peaks at channel 12 (81 µV), but |0 − 93| beats |81 − 7|, so 192 of its 205 spikes route to channels 4/5.
  - Its dominant component gets support [0..9], which excludes its footprint (channels 10-15).
  - Supports are fixed after initialization, so EM cannot recover. Ψ on channels 10-15 goes to 700-1190 against a true noise variance of 25.
  - Forcing the baseline to 0 restores coverage (4/4 units).
- **Decoding impact on this easy simulator:** none. Mean log-posterior at the true bin and the 200 ms MAP error were identical to 3 decimals.
- **Scripts:** `debug_psi_init.py`, `check_baseline_misroute.py`.

**3. NIT / design (run): the shared Ψ absorbs other units' signal on "silent" channels.**
- **Where:** 1685-1716, and init at 1014-1020.
- **What happens:** footprints extend past the 60 µm support radius, so off-support residual variance includes between-unit amplitude spread. Because Σ_k ⪰ Ψ on the support, the inflated Ψ also widens every component on its own channels.
- **Measured (true noise variance 25):**

  | Setup | Median Ψ | Max Ψ |
  |---|---|---|
  | 32 ch, geometry | 44-55 | 140-181 |
  | 16 ch, geometry, baseline forced to 0 | 33-39 | 129-184 |
  | No geometry | 20-21 | 23 |

- No decode impact on this simulator. Scripts: `check_psi.py`, `check_baseline_misroute.py`.

**4. NIT (run): `covariance_rank >= len(S_k)` does not behave like `None`, despite the docstring at 2396-2399.**
- **Where:** 496-506, 616, 1024, 1664.
- **Measured** (32-channel probe, |S_k| = 10):
  - `covariance_rank=16` takes the Tipping-Bishop path, which floors eigenvalues at 1 (Σ ⪰ Ψ): minimum Σ_cc/Ψ_c = 1.000.
  - `covariance_rank=None` allows Σ ⪰ `mark_reg_covar`·I: minimum ratio 0.008.
- Script: `check_rank_ge_support.py`.

**5. NIT, docs/naming (run): `tail_df` is not a Student-t.**
- **Where:** 147-155, 177-192, the fit docstring, and the test docstring "GSM-t x 1D-t".
- **What it is:** a 5-point quantile-midpoint quadrature of Gamma(ν/2, ν/2). The smallest scale (0.111 at ν=5) caps variance inflation at about 9×, so the tails are Gaussian beyond about 3σ.
- **1-D, ν=5, log-density vs a true t:** −6.50 vs −6.34 at 5σ, −13.9 vs −11.2 at 12σ, −28.1 vs −14.2 at 20σ.
- **Quadrature moments:** E[s] = 0.952 instead of 1, and E[1/s] = 1.569 instead of 5/3. Using per-stratum conditional means would preserve E[s] = 1.
- **Lower bound:** the "df > 3 for asymptotic tail dominance" rationale at 152-155 is moot, since any df gives Gaussian tails.
- The density itself is self-consistent and normalized (see below). Script: `check_tail.py`.

**6. NIT (read only): early stopping is silently skipped in two cases.**
- With `em_validation_blocks == 1`, or when `_contiguous_exposure_blocks` returns no folds, the full run does all `n_em_iterations` (default 100).
- The `em_tol` stop at 2654 applies only when `em_validation_blocks == 0`. Lines 2572 and 2654. Performance only.

**7. NIT (run): `_e_step_electrode` (1448) says "exact … (float64)", but it runs in float32 JAX.**
- The training trace differs from a float64 recomputation by at most 1.6e-5 nats per spike. Harmless.

### Checked and correct (confirmed by running)

- **Gaussian density vs `scipy.stats.multivariate_normal`** of the full C-dim block covariance in raw mark coordinates. This covers local support with padding, Ψ ≠ I, background mean, a ZCA whitener with log-det, and condition numbers up to 1e6.
  - Host float64: at most 3.4e-9.
  - JAX all-K and candidate kernels, float32: at most 5e-5 absolute (relative 2-8e-7) on local supports, and 2.4e-3 absolute (relative ≤ 1.3e-6) on full support where |log p| reaches 11,000.
  - JAX with x64 enabled matches host to 1e-12.
  - Normalization follows from the exact-MVN match. Script: `check_density.py` (optional arg `x64`).
- **`compute_zca_whitener`:** W is symmetric, W Σ W = I, and the returned log-det equals log|det W| to 1e-13, up to condition 1e8. Script: `check_zca_logdet.py`.
- **`tail_df` density:**
  - Matches my explicit reference (local d-dim scale mixture × independent 1-D scale mixtures off support) to 1.7e-13 on host and 9e-6 in JAX float32, all-K and candidate.
  - The local-support dimension used is |S_k|, the number of valid channels, not C, both in the density and in E[s|d²].
  - The 2-D joint-local integral is 1.0000000000000062 (dblquad). The joint is a proper density, because it is a product of normalized factors on disjoint coordinates.
  - It reduces to the Gaussian as df→∞ at O(d²/√df): scales at df=1e6 are within 3e-3 of 1.
  - df is fixed, never estimated.
  - E[s|d²] is the exact discrete posterior mean. In 16-D it matches the t-EM weight (ν+d)/(ν+d²) within 0.003 for d² ≤ 120, then floors at s_min.
- **Ψ update:** equals a standard factor-analysis EM step (Ghahramani-Hinton) from (U at the Tipping-Bishop optimum for the old Ψ, old Ψ) to 2e-13. Tipping-Bishop is that update's fixed point (8.5e-14). Log-likelihood increases through each sub-step: −14.1478 → −14.0827 → −14.0780. Script: `check_fa_update.py`.
- **EM monotonicity:** I recomputed the exact objective in float64 after every M-step. The configurations were geometry or not, rank 4/2/None, whitened or not, `tail_df` None/4/5/6, and 4 or 16 channels, over 25 iterations each.
  - Iteration-to-iteration decreases: at most 3.4e-9 nats per spike, which is float32 GLM noise.
  - The mark-M-step stage never decreased.
  - Script: `check_em_monotone.py <tail|none> <geom|nogeom> <rank|None> <whiten|nowhiten> <seed> [n_ch]`.
- **Prediction path:**
  - Non-local and local log-likelihood against a float64 reference that sums −Δt(Σλ + background) + Σ logaddexp(log Σ_k λ_k p_k, log βq) + N log Δt: at most 8.4e-5 (relative 2.3e-7).
  - Two electrodes with different C (32 and 4), C_loc (10 and 4) and K (10 and 6), which exercises padding and masking: 5-6e-5, with and without `tail_df`.
  - Scripts: `check_predict.py`, `check_predict_multi.py`.
- **f2adb495 conversion fix:** the MarkMixture → ProbeMarkMixture conversion, including the channel reorder under permuted supports, reproduces the MarkMixture density to 1.2e-12 when unwhitened. Whitened differs by 0.07 nats, which is the intended binding floor at 1. Script: `check_conversion.py`.
- **Edge cases:** zero-spike electrode, single spike (all 8 combinations of geometry, tail and rank), two spikes, all-identical marks, a dead (constant) channel, a lone far-tile spike, a near-singular noise covariance, and a 1e5 DC offset. All gave finite parameters and finite local and non-local likelihoods. The DC-offset trace is identical to the no-offset one. Non-finite decode marks are rejected upstream with a `ValidationError`, so the kernels' inf handling is unreachable. Script: `check_edges.py`.

### Checked by reading only (not run)

- **Split-position responsibilities** are combined consistently in the mark M-step (`left_share·resp_l + right_share·resp_r`) and in the GLM soft counts. The EM objective is defined on the same position cells as the GLM.
- **Inner validation has no leakage.** Each spike is assigned to one sample by its larger share, so training and validation spike sets are disjoint and complete. Initialization uses training spikes only, and validation exposure is zeroed in the training runs. It returns the best validation iteration count, then refits on the full data for that many iterations, not the last iterate.
- **Padded components** get −inf density and zero rate.

### Not checked

- GPU/x86 float32 behaviour; I ran on CPU (macOS) only.
- Real data.
- Whether issues 2 and 3 hurt decoding on harder data with overlapping place fields. The test simulator is too easy to show it.
- The GLM Newton internals in `sorted_spikes_glm.py`, which belong to the other reviewer.
