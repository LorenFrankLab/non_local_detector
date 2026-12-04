# whitened-marks-vs-raw-marks-for-the-clusterless-mark-glm-1183

Agent report recovered from the session transcript (agent `a11831f07332568ca`). 1 message(s), 2026-11-28 16:35 to 2026-11-28 16:35 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-11-28 16:35 UTC)**

## Whitened marks vs raw marks for the clusterless mark GLM on RS58

**Answer.** This is not a code bug. It is a units-dependent hyperparameter that was not rescaled. `mark_reg_covar` has a default of 1.0 in squared mark units: `fit_mark_mixture` adds `reg_covar` to the diagonal of every component covariance. On raw marks that is 1 µV², a negligible amount. On ZCA-whitened marks, 1.0 is about the noise variance itself, so every component gets broader in every direction. That broadening makes the mark density worse, makes the Dirichlet-process prior prune more components (units get merged), and costs identity information during immobility.

When I refit the whitened model with `mark_reg_covar=0.01`, whitening beats raw on all 5 folds: full-detector info is +5.8 ± 0.5 nats/s (folds +4.5 to +7.1) and Local-state info is +5.4. The gap between them (40.1 vs raw 39.7) no longer shrinks, so the original "Local up, full down" pattern goes away.

The package documents `mark_reg_covar` as being in squared mark units. The `mark_reference` docstring only claims invariance for per-feature affine changes with the bandwidths transformed along with them. So the code does what it says; the harness whitened the marks and kept the raw-unit default.

### Evidence (5 blocked folds, nats/s, mean ± SE across folds, scored against the frozen flat)

**1. The original full-detector drop was noise on top of a consistent split.** Whitened minus raw full info was −1.0 ± 1.1 (folds −4.5, +1.9, −1.6, −1.5, +0.6), which is not significant. Under it there were two consistent effects:
- **Running (speed > 4 cm/s):** +3.3 ± 0.9.
- **Immobility:** −4.3 ± 0.4, negative in all 5 folds.

**2. Why the gap between full and Local info shrank.** I split held-out bins by the raw detector's most likely state:
- **Bins called Non-Local Continuous:** whitening raised the Local-state likelihood (+3.5 running, +1.4 still) but not the Non-Local Continuous predictive evidence (+0.3 running, −1.2 still).
  - The marginal likelihood doesn't use Local in those bins, so that Local gain was never going to appear in full-detector info.
  - This is the signature of blurrier unit identity: Local is contradicted less during non-local events, and non-local content is decoded worse at rest.
- **Bins called Local:**
  - The Local gain carried straight into full info.
  - During immobility the Local-state likelihood fell by −3.3, and that drove the whole immobility loss.

**3. Splitting the Local info into terms** (I recomputed it per spike, and it matches the harness to 0.01):
- Multiunit and expected-count terms: unchanged.
- Identity term: +5.5 running, −1.3 immobility.
- The immobility loss sits mostly on electrodes 5 (−0.8) and 10 (−0.5). On fold 0 those have 9.0 → 5.1 and 7.5 → 4.5 effective components, i.e. merged units.

**4. The regularization floor binds hard in whitened units.**
- I expressed the raw-fit components in whitened coordinates. About 25 of ~31 eigenvalues per component are below 1.5, with a weighted-mean minimum of 0.3–0.7.
- The whitened fit's weighted minimum eigenvalue is 1.5–1.8, with about one eigenvalue below 1.5.
- Raw `reg_covar = 1 µV²` is about 0.03 in whitened units (median diagonal of the inverse noise covariance).
- Consequences:
  - The held-out mark log density, compared in the same units, is 1.6 nats/spike worse (fold range 1.1 to 1.8).
  - Mean effective components drop from 7.1 to 5.6.
  - Mean maximum responsibility drops from 0.90 to 0.86.
  - Fit time halves (270 s vs 580 s).

**5. What `reg_covar=0.01` restores.**

| | Whitened, reg 1.0 | Whitened, reg 0.01 |
|---|---|---|
| Mark density vs raw (nats/spike) | −1.6 | −0.07 |
| Effective components (raw 7.1) | 5.6 | 7.1 |
| Full info, immobility, vs raw | −4.3 | +1.4 ± 0.3 |
| Full info, running, vs raw | +3.3 | +4.4 ± 0.5 |
| Non-Local Fragmented probability (raw 0.024) | 0.018 | 0.021 |

The fall in Non-Local Fragmented probability with reg 1.0 is a side effect of the blurred identity, not a separate mechanism.

### Ruled out
- **Background β·q(m) term:** it beats the mixture term on ≤0.2% of held-out spikes in either coordinate system. Its effect on whitened-minus-raw Local info is −0.08 (immobility) and +0.18 (running). The Student-t reference does fit whitened marks better relative to the mixture (median gap between mixture and reference log density drops from 19 to 8 nats/spike), but this has no material effect.
- **Shift in the No-Spike / Local / Non-Local balance:** state probabilities moved by ≤0.01, apart from Non-Local Fragmented (0.024 → 0.018).
- **k-means initialisation not being affine-equivariant:** not tested on its own. Since reg 0.01 brings the mark density back to within 0.07 nats/spike, it can only be a small remainder.

### Recommendation
- **When whitening, rescale `mark_reg_covar` to whitened units:** about 0.01–0.03, which is 1 µV² divided by a typical noise variance. Whitening is then a clear improvement (+5.8 full, +5.4 Local).
- **Pick the exact value by sweep.** 0.01 was the only value I tried, not a tuned one. A sweep over 0.003, 0.03 and 0.1 would be the next step.
- **Optional change to the package, for you to decide:** the fixed default of 1.0 means "1 in your units". You could make it relative to the data scale (for example a fraction of each electrode's training-mark variance), or warn when it is comparable to the smallest per-feature training variance. Any mixture fit on standardised or whitened features will run into the same problem.

### Files (all on breeze, under `/cumulus/edeno/lowocc/pr271/whiten_investigation/`; nothing else was modified)
- `wi_harness.py` is a copy of `detsel_rs58.py` with three added diagnostic modes; the job wrappers are `wi_job.sh`, `wi_job_reg.sh` and `ff_job_wi.sh`.
- Per-fold outputs: `state_decomp_f{0..4}_{raw,whitened,whitened_reg0p01}.npz`, plus matching `local_split_*` and `mark_diag_*` files.
- Analysis scripts: `analyze_sd.py`, `analyze_sd2.py`, `analyze_sd3.py`, `analyze_ls.py`, `analyze_md.py`, `compare3.py`. `compare3.py` gives the three-way summary.
- New fitted models with results: `rs58_f{0..4}_markglm_32_3_5_whitened_reg0p01_model.pkl` and `.json`. They were scored the same way as the `ff/` runs; evaluate them with `WHITEN_MARKS=1`.
- Check: the per-bin evidence sums equal the harness's marginal likelihood (model exactly, flat within 0.13 nats per fold).
- No jobs are still running.
