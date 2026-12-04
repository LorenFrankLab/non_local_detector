# rate-stability

Agent report recovered from the session transcript (agent `a269860242252aba9`). Working folder: `/cumulus/edeno/lowocc/benchmark/priors/rate_stability/`. 1 message(s), 2026-12-03 16:44 to 2026-12-03 16:44 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-03 16:44 UTC)**

## Prior: per-component rate stability (rate_stability agent)

**Verdict: not promising as a decoding improvement.** Rates really are non-stationary, mostly unit by unit. But neither a constant nor an online-tracked per-component gain improves held-out decoding beyond permuted-gain controls, and even the oracle (gains taken from the held-out counts themselves) adds only about +3 nats/s, roughly 2% of info.

Report: `/cumulus/edeno/lowocc/benchmark/priors/rate_stability/REPORT.md`. Figures are in `figs/` there.

### What I built
I used the `thr100_amp_probe` fits (folds 0/2/4) on all three datasets. The mark GLM and `probe_l10` fits went through the same count analysis as a replication check.

1. **Gain trajectories** (`scripts/gain_traj.py`).
   - Every spike in the session gets the fit's own position-aware responsibility r_ik.
   - Per component and 10 s window: observed soft count O = Σr, and expected count E = Σλ_k(x_t)dt along the real trajectory, split into running and still.
   - Under the model, the variance of O is at most Poisson (Campbell).
   - `out_cov/` also masks position bins with less than 1 s of training occupancy.
2. **Summaries** (`gain_analysis.py`, `gain_variogram.py`, `trading.py`).
   - "State-adjusted": each component gets its own running and still gain, fitted on training blocks.
   - Slow excess: dispersion of contiguous 60 s windows against randomly regrouped 10 s windows.
   - Variograms split into population, shank and component modes.
   - Held-out gains, a causal Gamma-Poisson filter, and a test for spikes trading between neighbouring components.
3. **CPU re-decodes** (`redecode_gain.py`, `redecode_online.py`, using the checks agent's `decodelib`).
   - Each rate map is scaled by its gain, and the frozen-mark flat is rebuilt from the scaled model.
   - Variants: oracle; online60 (gain from the first 60 s); adj120 (gain from the adjacent 120 s of training data); perm120 (control); and chunked 60 s decoding with a causal τ = 180 s filter, plus a permuted-filter control.

### Test 1: are rates stable? (probe fits, masked, state-adjusted)
**Slow non-stationarity is real in every dataset.**

| Measure | RS58 | SFA03 | j16 | Null |
|---|---|---|---|---|
| Contiguous ÷ shuffled dispersion (60 s) | 1.28–1.49 | 1.48–1.74 | 1.91–2.31 | — |
| Components above shuffle 99th percentile | 24–45% | 55–72% | 53–65% | 1% |
| Held-out block median abs(log O/E) | 0.10–0.20 | 0.21–0.27 | 0.11–0.25 | — |
| Held-out components with abs(z) > 3 | 22–55% | 56–65% | 38–69% | 0.3% |

- **Replication:** the mark GLM and `probe_l10` give slow ratios of 1.29–2.42.
- **Time course:** component-specific excess semivariance grows with lag.
  - RS58 and j16: about 0.01 at ≤1.5 min, rising to 0.05–0.10 at 10–25 min.
  - SFA03: 0.03–0.05, rising to about 0.3 at 40–55 min, still rising at the session's end.
  - Examples show units dropping to 2–4% of their rate for about 10 min, and slow ±50% ramps.
- **Mostly component-specific, not shared:**
  - Population mode is ≤0.003, except j16, which declines across the session (r with time −0.52 to −0.87; about −0.3 log in the first 5 min).
  - Shank mode is ≤0.006, except SFA03 (rising to 0.09–0.18; e.g. shank 13 rises from −2.2 log to 0 over the first 30 min).
- **Unit-level change, not drift reassignment:**
  - Residual gains of nearest-neighbour components are *positively* correlated: probe f2 median r +0.22 RS58, +0.42 SFA03, +0.61 j16, against about +0.05 to +0.10 for random pairs. Spikes moving between components would give negative correlations, and those are no more common than in random pairs.
  - Gain trends do not track amplitude trends (r −0.09 to +0.17), and components near threshold are no more non-stationary.
  - The drift agent finds negligible probe motion, and its j16 amplitude gains are not population-wide. So the j16 decline is in rate, not amplitude.
- **Larger systematic terms that are not instability:**
  - **Running vs still:** every component fires 11–39% more while running than its position-only map predicts (median log ratio 0.10–0.33). RS58 population O/E is 1.05–1.09 while running against 0.72–0.91 while still.
  - **Rate-map extrapolation:** RS58's −0.87 log "collapse" in the last minute disappears with the <1 s occupancy mask. This is the rate_range topic.
  - **RS58 session start:** the first minute is −0.69 log and survives the mask; the animal runs only 14% of that minute.

### Test 2: does it matter for decoding?
**Count level.** The oracle constant gain is worth 6–54 nats/s of held-out Poisson deviance. A causal filter recovers 50–100% of that. Adjacent training data does not predict it (−18.5 to +8.7), because the maps were fitted to that data.

**Fold scores.** Across 18 fits, held-out gain mismatch does not track info, Local, coverage or the catastrophic fold in any consistent direction. With only three folds per group, the correlations flip sign.

**Re-decodes**, paired with the unmodified model. Five fits (RS58 folds 2 and 4; SFA03 folds 0, 2, 4, first 300 s):

| Variant | Δ info vs own flat (nats/s) | Δ coverage 95 | Δ MAP error (cm) |
|---|---|---|---|
| Oracle | +2.9 [−4.0, +9.9], 3 of 5 positive | +0.013 | −0.3 |
| Causal filter (τ = 180 s) | +0.7 [−2.1, +3.8] | +0.002 | −0.1 |
| Permuted filter (control) | +1.1 | +0.001 | −0.2 |
| adj120 | −2.7 | −0.003 | −0.2 |
| perm120 (control) | −1.5 | −0.003 | +0.2 |

- **Oracle benefit is limited to two fits:** SFA03 fold 2 (+7.5 info, +0.041 coverage, −1.8 cm) and RS58 fold 4 (+9.9).
- **Non-local evidence is barely touched:** P(non-local) at ripples moves by ≤0.025 from baselines of 0.74–0.91. The oracle does lower still-period P(non-local) by 0.006–0.076.
- **RS58 fold 0 (session start)** is excluded from the summary:
  - The oracle gives +20 info, but the permuted filter also gives +13.
  - online60 gives +40 info while its marginal LL falls by 36 nats/s and P(non-local) while running rises from 0.48 to 0.58. So "info vs own flat" is unreliable there.
- **j16:** I stopped its decodes because they took more than 16 min per variant with host load around 70. The drift agent's j16 gain-corrected re-decodes also show no benefit (−4 to −8 info; controls as good or better).
- **Why it barely matters:** a constant per-component gain multiplies λ_k(x) at every position, so for a well-separated spike it cancels in the position posterior. The frozen flat absorbs the same gain.

### Full version (sketch)
- **Model:** λ_k(x,t) = exp(γ_k(t) + β_k·s(t))·λ_k(x).
  - s(t) is running/still or a log-speed spline.
  - γ is a population + shank + component random walk on a 60 s grid; σ is set by marginal likelihood.
- **Where in the EM** (`clusterless_probe_mixture.py`):
  - The rate-map M-step (`_fit_rate_maps` / `fit_prepared_rate_maps`) needs a per-component exposure X·exp(γ_k), where X is the cells × windows occupancy matrix.
  - The γ update is a tridiagonal Newton step per component.
- **Predict:** add log g_k(t) to the spike terms, with one summed intensity per gain window.
- **Online:** carry gains forward with the tested discounted Gamma-Poisson filter (τ about 3 min, 20 pseudo-spikes), updated from running bins at the tracked position.

### Next decisive test
The only lever here with a plausible decoding payoff is the **state covariate** (per-component running/still gain, then speed).
- **Test:** one EM refit on GPU for RS58 + SFA03, folds 0/2/4, about 1 GPU-hour. Score against a flat that carries the same covariate, and check P(non-local) at ripples and while still.
- **Time-varying γ:** worth it only for model checking, or for sessions longer than an hour.

### Housekeeping
- **Locations:** scripts in `scripts/`, arrays and analyses in `out/` and `out_cov/`, re-decode outputs in `redecode/{probe_cov,online}/` (with `summary.txt`), logs in `logs/`. tmux session `prior_rate_stability` (now idle); cores 44–47; CPU only; nice 19 / idle IO.
- **Stopped jobs:**
  - j16 re-decodes, which matter: there is no first-hand j16 decode result beyond the unmodified fold-2 decode.
  - The rest of the gain queue, because host load was about 70; not needed for the conclusions. It skipped unmasked probe arrays for j16 folds 2/4 and SFA03 folds 2/4.
- **Data note:** the masked analysis uses all positions with at least 1 s of training occupancy, which drops 12–14% of probe bins and 40% of j16 fold-2 held-out bins.
