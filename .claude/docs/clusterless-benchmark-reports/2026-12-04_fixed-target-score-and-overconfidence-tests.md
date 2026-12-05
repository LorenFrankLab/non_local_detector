# Fixed-target score, sweep-tolerant score, clip overlap, and in-sample vs held-out over-confidence

Subagent report, saved 2026-12-04. Text is the agent's own; reading only, nothing was run.

---

## checks2: fixed-target score, sweep-tolerant log score, and the two over-confidence hypotheses

All runs were on zephyr, CPU only: 4 cores (taskset 40–43; a few light single-thread analyses shared core 43), nice 19, idle IO, no GPUs. The work is in `/cumulus/edeno/lowocc/benchmark/checks2/`, in tmux session `checks2`. The harness blocked writing a report file, so this message is the report.

**A queue is still running in tmux `checks2`, window `ft`.** It is working through j16 fold 0 (alt_BA), the remaining incremental runs, j16 folds 2/4, SFA03 with the line shanks included, and KDE decoders. The thr50 agent (aeab6db10c4104a37) reads my judge files and asked for the j16 judges, so I left it running. Stop it with `tmux kill-session -t checks2` when no longer needed.

### Task 1: fixed-target held-out-shank score

**What I built**
- **Split.** Shanks alternate by stream index: A = even, B = odd ("alt_AB"), plus the swap ("alt_BA"). SFA03 uses streams 0–11 (sg14/15 excluded) and the first 300 s of each fold. RS58 and j16 use full folds.
- **Restricting a fit to a subset of shanks needs no refit.** The model's per-electrode entries and mark references are sliced, and the non-local expected count is rebuilt from the kept electrodes' own intensity maps. LL(all) = LL(A) + LL(B) holds to 1e-7–3e-7 relative for probe, flow, markglm and kde.
- **Target and judges.** The target is group B's ≥100 µV spikes. The judge is the thr100 pca16 probe_l10 fit restricted to B; markglm_l10 is a second judge.
- **Score.** Per bin, log Σ_{s,x} p_A(s,x) L_B(s,x), minus the same under a reference decoder. I report it causal and acausal, running and still, with 10 s block-bootstrap CIs, paired for differences.
- **Identity and count parts.** I split the judge exactly into a count part (Poisson pmf of B's count) and an identity part (B's marks given the count). The identity part is unaffected by a gain shared across shanks.
- **Reference.** The reference is A's own frozen-mark flat decoder (thr100 probe_l10), so a flat decoder scores exactly 0. That flat decoder puts P(Local) ≈ 0.76 on running bins, so **the reference already knows the animal's position**.
  - Consequence: the score measures what A's posterior adds about B beyond "Local at the animal". That includes theta-sweep content, non-local content, and (in the count part) shared gain.
  - The oracle "Local at the animal" scores about 0 (identity running −5 to +3 on the probes).
- **Degenerate cases.** A decoder that also uses B's spikes scores 164.5 against 55.2 for the A-only decoder (RS58 AB): about 3× inflation, which is why it is not allowed. The zero-likelihood prior differs from the flat decoder by only −4.4 nats/s.

**Results** (judge probe_l10, acausal, nats/s summed over both directions; the primary score is the fit's own info)

| Cell | thr100 → thr60 | Fixed-target ratio | Identity, running Δ | Primary ratio |
|---|---|---|---|---|
| RS58 f0 | 102.2 → 133.9, +31.7 [18.1, 47.3] | 1.31× | +4.0 [−5.0, 11.2] | 2.91× |
| RS58 f2 | 91.6 → 111.3, +19.7 [13.7, 27.3] | 1.21× | +5.5 [1.4, 9.9] | 2.90× |
| RS58 f4 | 85.8 → 101.2, +15.4 [10.2, 20.3] | 1.18× | +1.7 [−3.0, 6.5] | 2.78× |
| SFA03 f0 | 25.0 → 34.4, +9.4 [6.7, 12.1] | 1.38× | +0.4 [−3.2, 4.0] | 3.07× |
| SFA03 f2 | 26.1 → 33.5, +7.4 [3.7, 11.1] | 1.28× | +5.5 [−0.3, 9.8] | 3.03× |
| SFA03 f4 | 22.9 → 28.9, +6.0 [3.0, 8.8] | 1.26× | +3.3 [−1.0, 8.4] | 3.25× |
| j16 f0 (AB only) | 1.3 → 5.9 | — | +1.7 [−0.5, 3.8] | 2.54× |

- **60 µV beats 100 µV on a fixed target, but by 18–38%, not 2–3×.** Most of the gain is in the count part and in still periods. On RS58 f0 the count part rises 43.5 → 66.3 and still periods gain +36.6. While running, predicting *which* large units fire on B improves by only 0–5.5 nats/s, and the CI includes 0 in 4 of 6 cells.
- **The markglm judge gives the same direction with somewhat different sizes.** SFA03 f0 is +13.8 rather than +9.4 under markglm, with identity running +3.3 [0.6, 5.9]. RS58 f0 is +30.3.
- **Thinning control: it is mostly more spikes, and the large spikes are better per spike.**
  - thr60 thinned at random to thr100's count (3 seeds, intensities scaled by p_e so the model is exact for thinned data) scores *below* thr100: −5.6 / −3.0 / −1.8 on RS58 f0/f2/f4, −3.0 / −5.5 / −4.1 on SFA03. Identity running is −10 to −13 on RS58.
  - Full thr60 beats thinned thr60 by +12 to +37.
  - On j16 the thinned set beats thr100 (+2.3; identity +3.3).
- **flow_l10 does not reliably beat probe_l10.** Probe folds 0/2/4:
  - RS58 thr100: +1.7 [−0.2, 3.9] / +0.5 / +0.6.
  - RS58 thr60: +3.7 [1.2, 6.4] / +1.6 / +1.1.
  - SFA03 thr100: −1.1 / −0.1 / −0.6.
  - SFA03 thr60: −1.1 / +1.4 / +0.3.
  - Compare the primary-score leads: +36 / +34 / +32 on RS58 thr60, and +20 / +14 / +11 on SFA03 thr60.
- **The mark-model ranking changes on the fixed target** (fold 0):
  - markglm_l10 vs probe_l10: −0.6 / −5.3 on RS58 (thr100 / thr60), −0.6 / −8.9 on SFA03. Same order as the primary score but much smaller; the primary gap is −111 on RS58 thr60.
  - **pca16 vs amp is reversed relative to the primary score.** RS58 thr60: pca16 − amp = −1.4, identity running −7.7 [−11.6, −3.1], against primary +77. SFA03 thr60: pca16 − amp = +16.0 [10.5, 21.6], against primary −42.
  - SFA03 thr60 amp is *worse* than thr100 amp: −2.4 overall, identity running −18.
  - On j16 (one direction), markglm_l10 thr100 beats probe_l10 thr100 by +2.4.
  - KDE fixed-target decodes are still queued.

### Task 2: sweep-tolerant log score

The score is log of the posterior mass within a Gaussian of SD s around the animal, computed per running bin from the saved fold-0 `_post.npz`, for all 64 cells (3 datasets × 2 thresholds × 2 feature sets × 6 models, minus flow_l10 where it was not fitted).
- **float16 caveat.** I checked one cell against a float32 CPU re-decode (RS58 thr60 pca16 probe_l10). σ = 4 differs by 0.009 and σ = 8 by less than 0.001. σ = 2 is biased low by about 0.05 in sharp posteriors. The σ = 0 point log score is unusable from these files (−16.5 against a true −5.50).

**Findings**
- **RS58, thr60 − thr100 (σ = 4, nats per running bin):** about 0 for every mixture, ranging +0.02 to +0.18 with CIs including 0. KDE is −0.6. The marginal-position score is −0.43 to −0.59 because P(non-local) while running rises from 0.49 to 0.78. Info is +290 to +505 for the same comparisons.
- **SFA03:** pca16 is about 0; amp is −0.4 to −1.0. Info is +160 to +343.
- **j16:** +0.3 to +0.8, with MAP error 4–7 cm lower. Here it agrees with info.
- **Rank correlation with info across cells:** Spearman (σ = 4) is +0.67 on RS58, −0.50 on SFA03 and +0.85 on j16.
- **Where it disagrees with the primary score:**
  - SFA03 pca16 at both thresholds: KDE ranks first, ahead of the probe mixture by +0.14 and +0.24; info ranks KDE last.
  - SFA03 thr60 amp: flow vs probe_l10 is −0.71 against info +20.7. This is the known flow failure.
  - flow_l10 vs probe_l10 is a tie (−0.03 to +0.03).
  - RS58 thr60 pca16 vs amp is −0.04 against info +77.
- Tables are in `out/kernel_tables.md`, per-row arrays in `out/kernel/`.

### Task 3a: overlapping clips

The test is a fine same-shank lag profile of the incremental-info over-count: ratio − matched control, running spikes, block CIs, `out/lag/*.md`.
- **pca16, existing outputs.** The over-count falls smoothly: −1.62 at lags 1–2 samples, −0.9 at 3–6, −0.45 at 10–13, −0.18 at 18–21, −0.14 at 22–25, 0.00 at 26–27, +0.04 at 28–29. There is no step at 28: it fades out at the clip length. SFA03 reaches 0 by 22–25.
- **Amplitude-mark fit, RS58 thr60** (new engine run). A single detection sample has essentially no shared noise beyond 4 samples (mean ρ² ≤ 0.06), so the hypothesis predicts little over-counting beyond the waveform's main deflection.
  - Observed: −1.74 at 1–2 (double detections), −0.53 / −0.57 at 3–6, −0.25 at 10–13, −0.16 at 14–17, about 0 from 18.
  - So amp has about 60% of pca16's excess at 3–17 samples, and a shorter range.
- **Amplitude-mark fit, SFA03 thr60:** −1.95 / −1.13 / −0.98 / −0.48 / −0.41 / −0.23, the same as SFA03's pca16 profile. On SFA03, clip overlap contributes nothing measurable.
- **Peeled pca16 marks (RS58, fixed model).** The excess is 20–30% smaller: −0.71 at 3–4 against −0.86, −0.34 at 10–13 against −0.45. The mirrored-lag control is worse (−0.87 at 3–4, −0.64 at 10–13), so the reduction is real.
- **Mark-noise sharing measured from the noise banks** (two clips at lag L in one noise window, mean canonical ρ²).
  - Rows: amp, the pilot's 28-sample pca16, a 14-sample window, and a Hann-tapered 28-sample clip.
  - Lag 1: 0.67 / 0.85 / 0.73 / 0.72.
  - Lag 7: 0.02 / 0.47 / 0.20 / 0.23.
  - Lag 14: 0.02 / 0.34 / 0.12 / 0.17.
  - Lag 27: 0.00 / 0.12 / 0.01 / 0.09.
  - pca16 shares 30–45% of its noise variance with a neighbour 7–14 samples away; amp shares almost none.
- **Real consecutive same-shank pairs.** Mark correlation is strongly positive only at 1–2 samples (0.57–0.86, double detections) and slightly negative at 3–27 samples. Neighbouring marks do not look alike.
- **Mean waveform extent** (|mean| relative to peak): 15–18% at +7 samples, 11–15% at +14, 4–9% at +20, 2% at +27 on RS58 and j16; SFA03 is wider.
- **Verdict: partly supported.**
  - At 1–2 samples the excess is double detection.
  - At 3–20 samples it is mostly waveform overlap at the detection sample, plus correlated evidence that does not depend on clip length (amp keeps it).
  - Shared clip voltage adds about 40% on RS58 and about 0 on SFA03.
  - A 14-sample or tapered clip would shorten the shared-noise range but not remove the core.
- Figure: `figs/lag_profile.png`.

### Task 3b: out-of-sample vs structural over-confidence

Each span is decoded with the fit for which it is held out and with the other fit (in-sample), for spans f0 and f2 and fits f0 and f2. Gap = E[Σ p log p] − E[log p(x_true | non-local)], running bins, acausal; `out/insample_tables.md`.
- **Validation:** my decoder reproduces the NB agent's RS58 thr100 probe f0 numbers exactly (lp −4.774, gap 1.564).

| Cell | Gap held-out | In-sample (structural) | Out-of-sample (share) |
|---|---|---|---|
| RS58 thr100 probe_l10 | 1.29 | 0.18 | 1.11 (86%) |
| RS58 thr100 flow_l10 | 1.35 | 0.17 | 1.19 (88%) |
| RS58 thr60 probe_l10 | 3.17 | 1.84 | 1.33 (42%) |
| RS58 thr60 flow_l10 | 3.21 | 1.89 | 1.32 (41%) |
| SFA03 thr100 probe_l10 | 0.55 | 0.01 | 0.54 (98%) |
| SFA03 thr100 flow_l10 | 0.60 | 0.05 | 0.54 (91%) |
| SFA03 thr60 probe_l10 | 2.21 | 1.45 | 0.76 (34%) |
| SFA03 thr60 flow_l10 | 2.32 | 1.50 | 0.82 (35%) |

- **The out-of-sample part is about the same at both thresholds.** The extra over-confidence at 60 µV is structural: about +1.5–1.7 nats on training data.
- **Out-of-sample error is a loss of accuracy, not sharpening.** At thr60 the held-out posterior is barely sharper (Δ sharpness +0.03 to +0.25), but log p(x_true) is 0.6–1.5 lower.
- **The out-of-sample part concentrates in low-occupancy bins.**
  - Lowest training-occupancy quintile: +4.5 to +5.9 nats on RS58 f2 (occupancy < 0.2 s), +1.4 to +2.2 on SFA03.
  - Top quintile: +0.1 to +0.5.
  - There is no clean trend with time from the training blocks once occupancy is considered. For SFA03 f0 this could not be tested, because every row of the span is more than 120 s from training.
- **The structural part grows with occupancy.** At thr60 it is about +1.3 in the least-occupied quintile and +2.6 to +2.9 in the most-occupied.

### What this implies for model work
1. **Rate-map predictive uncertainty is the lever for the out-of-sample half.** It is about 90% of the gap at 100 µV and sits in low-occupancy bins. The rate cap and ℓ=10 only partly address it.
2. **Spike dependence is the lever for the structural half at 60 µV**, about 1.5–1.8 nats in well-sampled bins. Candidates: same-shank waveform overlap, double detections, and the lag kernel. Clip changes would address only part of it on RS58 and none on SFA03.
3. **The primary score overstates gains from lower thresholds and from flow.** On a fixed target with a gain-robust identity component, 60 µV adds little about which large units fire while running. Treat the 2–3× and the flow lead with caution.
4. **pca16 vs amp needs a re-look**, because the fixed-target ranking reverses the primary ranking on both probe datasets.

### Should the fixed-target score become a standard column?
Yes. Add two columns: identity running and full overall, judge probe_l10, both directions. The judge files are computed once per dataset and fold:
- about 4–7 min per judge for RS58 and SFA03 (300 s) on 4 cores, and about 40 min for j16;
- each model then needs one A-restricted decode (about 2 min probe, 5–7 min flow, 10–13 min on j16).

Caveats:
- The full-likelihood version still rewards shared-gain tracking through the count part.
- Report it next to a second judge.
- Power on j16 is low: half the tetrodes predict the other half barely better than the animal's position.

### Files (on zephyr)
Everything is under `/cumulus/edeno/lowocc/benchmark/checks2/`:
- Scripts in `scripts/`: `ftlib.py`, `ft_judge.py`, `ft_decode.py`, `ft_table.py`, `kernel_score_v2.py`, `kernel_table.py`, `kernel_verify.py`, `insample.py`, `insample_table.py`, `lagprofile.py`, `incr_variant.py`, `clipcorr.py`, `figs_lag.py`, `runner.sh`, `queue_ft.txt`.
- Tables: `out/ft_tables.md`, `out/kernel_tables.md`, `out/insample_tables.md`, `out/lag/*.md`.
- Data: `out/ft/<dataset>/f<fold>/<split>/` (judge files, `meta.npz`, `dec_*.npz`), `out/clip/*.json`, `out/incr/`.
- Figure: `figs/lag_profile.png`.
- Logs: `logs/q_ft.log`.

### Limitations
- SFA03 used the first 300 s of each fold, and its primary-score comparisons are against full-fold values that include sg14/15.
- j16 has one direction only; its alt_BA and folds 2/4 are still queued.
- KDE fixed-target decodes and the SFA03 "with line shanks" split are queued, not done.
