# Count misfit shared by every clusterless model: cause and decoding impact

Folder: `/cumulus/edeno/lowocc/benchmark/priors/count_misfit/` (scripts in `scripts/`, outputs in `out/`, all tables in
`out/tables.md`, logs in `logs/`). Fits analysed: pca16 `probe_l10` (the GOF table shows the same ground misfit for all four
mark models), 3 sessions × 60/100 µV × folds 0/2/4 = 18 fits. CPU only, on zephyr. The jobs ran in tmux session `count_misfit`, which has
finished; nothing of mine is still running.

## Answer

The misfit is a held-out effect only. Training-span counts are reproduced to within 0.1% per shank (component soft counts
median 0.1%), while held-out expected/observed ranges from 0.77 to 1.15 depending on the fold. j16 under-predicts only on
fold 0 (0.77–0.84) and over-predicts on folds 2 and 4 (1.07–1.11), the same sign as the probes. Two things move it. On every
recording the position-only maps over-predict held-out still time (1.11–1.40, against 1.06–1.15 in-sample) and time at
positions the training span covered thinly (up to 1.44); the worst case is the animal sitting where the training span only
saw it run. On j16, firing in the first ~5 min is 1.27–1.40× the rest of the session at unchanged spike amplitudes, which
flips fold 0's sign. It hardly matters for decoding. An oracle that rescales every shank to the exact held-out count changes
the decoder's own held-out log likelihood by −9 to +21 nats/s (≤ 5% of the information score; 8% on j16 100 µV),
95% coverage by ≤ 0.036, running error by ≤ 0.3 cm and P(non-local) while running by ≤ 0.05. It moves the own-flat
information score by −45 to +29 nats/s only because the frozen-mark flat mis-predicts the held-out count too.

## Validation (done first)

- **Mean rescaled interval reproduced.** The GOF quantity equals the summed held-out Local-state expected count (saved
  `_spikes.npz`) divided by the number of held-out spikes. Fold 0, 60 µV, pca16 probe_l10, every shank of all three
  datasets: |difference| ≤ 0.0016. Examples: RS58 sg0 1.0195 vs 1.0195, j16 sg3 0.8309 vs 0.8315, SFA03 sg12 1.6072 vs
  1.6074.
- **My intensity matches the package.** It is recomputed from the rate coefficients for every bin of the session. Against
  the package's held-out expected counts it agrees to a max per-row relative error of 2.4e-7 on RS58, 6e-6 on j16 and
  4.4e-4 on SFA03, and to ≤ 6.4e-6 in per-shank totals. A faster rewrite of that step gave bit-identical span totals and
  component sums to 3e-13 relative.
- **Decode helper reproduces the pilot scores exactly.** Information (nats/s): RS58 60 µV f0 727.67 vs 727.67, j16 60 µV
  f0 311.09, SFA03 60 µV f0 412.11, RS58 100 µV f0 250.00, j16 100 µV f0 122.35. The script asserts |Δ| < 0.05.
- **The scaled-rate models are exact.** Local-state rate ratio new/old = factor to ≤ 1.7e-6 relative.

## 1. Training span vs held-out span (measured)

The intensity is the GOF's: the Local-state ground intensity at the tracked position in every 2 ms bin, Σ_k λ_k(x_t) + β.
E/O = expected count / observed spikes. Soft counts are each spike's responsibility g_k(m) λ_k(x) / total intensity, with
background included.

| dataset | thr | fold | train E/O per shank, median (range) | component \|E/S−1\| train, median / max | held E/O pooled (= GOF interval) | held/train observed rate | model-predicted held rate / train rate | held E/O running / still (training in-sample) | held E/O, bins < 5 s / ≥ 5 s training occupancy |
|---|---|---|---|---|---|---|---|---|---|
| RS58 | 60 | 0 | 1.0006 (1.000–1.001) | 0.0013 / 0.023 | 1.131 | 1.006 | 1.138 | 0.937 / 1.360 (0.944 / 1.114) | 1.174 / 1.073 |
| RS58 | 60 | 2 | 1.0006 (1.000–1.001) | 0.0012 / 0.034 | 1.021 | 1.013 | 1.034 | 0.959 / 1.149 (0.935 / 1.112) | 1.065 / 0.942 |
| RS58 | 60 | 4 | 1.0006 (1.000–1.001) | 0.0012 / 0.025 | 1.128 | 0.998 | 1.126 | 1.064 / 1.242 (0.937 / 1.114) | 1.181 / 1.034 |
| RS58 | 100 | 0 | 1.0006 (1.000–1.001) | 0.0014 / 0.057 | 1.150 | 1.011 | 1.162 | 0.940 / 1.396 (0.930 / 1.148) | 1.198 / 1.084 |
| RS58 | 100 | 2 | 1.0004 (1.000–1.001) | 0.0012 / 0.061 | 1.015 | 0.996 | 1.010 | 0.945 / 1.168 (0.921 / 1.142) | 1.044 / 0.960 |
| RS58 | 100 | 4 | 1.0005 (1.000–1.001) | 0.0012 / 0.040 | 1.061 | 1.028 | 1.091 | 0.996 / 1.183 (0.921 / 1.147) | 1.096 / 1.001 |
| j16 | 60 | 0 | 1.0001 (0.999–1.001) | 0.0011 / 0.064 | 0.836 | 1.274 | 1.065 | 0.783 / 0.959 (0.957 / 1.094) | 0.805 / 0.885 |
| j16 | 60 | 2 | 1.0004 (0.999–1.001) | 0.0012 / 0.070 | 1.086 | 1.074 | 1.165 | 1.041 / 1.210 (0.953 / 1.099) | 1.094 / 1.066 |
| j16 | 60 | 4 | 1.0000 (0.999–1.001) | 0.0012 / 0.058 | 1.068 | 0.899 | 0.960 | 1.026 / 1.147 (0.960 / 1.091) | 1.103 / 1.031 |
| j16 | 100 | 0 | 1.0000 (0.977–1.001) | 0.0026 / 0.075 | 0.769 | 1.398 | 1.075 | 0.715 / 0.906 (0.956 / 1.102) | 0.732 / 0.833 |
| j16 | 100 | 2 | 1.0004 (0.980–1.001) | 0.0016 / 0.150 | 1.113 | 1.091 | 1.215 | 1.055 / 1.287 (0.951 / 1.110) | 1.104 / 1.136 |
| j16 | 100 | 4 | 0.9999 (0.975–1.001) | 0.0075 / 0.161 | 1.108 | 0.847 | 0.938 | 1.080 / 1.162 (0.957 / 1.106) | 1.146 / 1.064 |
| SFA03 | 60 | 0 | 1.0006 (1.000–1.001) | 0.0014 / 0.035 | 1.061 | 1.020 | 1.082 | 0.878 / 1.320 (0.885 / 1.063) | 0.971 / 1.107 |
| SFA03 | 60 | 2 | 1.0004 (1.000–1.001) | 0.0012 / 0.041 | 1.094 | 0.986 | 1.078 | 0.987 / 1.143 (0.890 / 1.080) | 1.354 / 0.994 |
| SFA03 | 60 | 4 | 1.0004 (1.000–1.001) | 0.0009 / 0.041 | 1.020 | 0.987 | 1.007 | 0.842 / 1.109 (0.894 / 1.076) | 0.971 / 1.029 |
| SFA03 | 100 | 0 | 1.0006 (1.000–1.002) | 0.0014 / 0.025 | 0.971 | 1.049 | 1.019 | 0.822 / 1.183 (0.889 / 1.059) | 0.911 / 1.001 |
| SFA03 | 100 | 2 | 1.0004 (1.000–1.001) | 0.0011 / 0.034 | 1.111 | 0.997 | 1.107 | 1.019 / 1.152 (0.892 / 1.078) | 1.436 / 0.988 |
| SFA03 | 100 | 4 | 1.0003 (1.000–1.001) | 0.0009 / 0.035 | 1.054 | 0.961 | 1.013 | 0.880 / 1.139 (0.895 / 1.074) | 1.005 / 1.064 |

The identity behind the table: held E/O = (model-predicted held rate / training rate) ÷ (held/train observed rate), because
training E/O = 1.000.

**How closely training counts are reproduced, and why not exactly.**
- **Shanks:** within +0.00 to +0.10% of the training count (the j16 100 µV minimum of 0.975 is one near-empty shank).
- **Components** (≥ 50 soft training spikes): median |E/S − 1| 0.1–0.3% (0.75% on j16 100 µV f4). The 90th percentile is
  0.4–3% and the maximum 2–16%, both in small components. About 0–4% of components are off by more than 5%.
- **Background:** the spikes it absorbs are ≤ 0.04% of the count.
- **Not position-cell binning.** The rate GLM is fitted on cells 1/16 of the knot spacing at the cell-mean position
  (`prepare_rate_map_basis`, `_GLM_FIT_CELL_FRACTION = 1/16`). Evaluating at interpolated positions matches the soft counts
  to 0.1%.
- **The stored 3 cm bin-centre maps do not reproduce training counts.** Those are the maps the non-local states use.
  Occupancy × bin-centre map is off by median −0.1% / −0.4% on RS58, +6.1% on j16 and +3.6% on SFA03 per shank, and by
  2.2–3.2% median per component (`out/*_trainrepro.json`, 60 µV f0/f2).
- **Not the prior or the cap.** The intercept (constant mode) is unpenalized: the ridge and the l10 smoothness prior act on
  non-intercept coefficients. These pr275 fits store no rate cap. The rate floor is negligible.
- The remaining +0.04–0.1% per shank (expected > soft) is not attributed. Candidates are an incomplete final M-step at 100
  EM iterations and responsibilities computed at the final parameters. It is 100× smaller than the held-out effect.

## 2. What changes between spans (measured)

- **No net rate drift on the probes; a large one on j16.**
  - Held/train observed rate is 0.96–1.05 on RS58 and SFA03 for all folds and both thresholds.
  - On j16 it is 1.27 / 1.40 on fold 0 (60 / 100 µV), 1.07 / 1.09 on fold 2 and 0.90 / 0.85 on fold 4.
  - The per-shank rate ratio correlates with per-shank log E/O at r = 0.86–0.99 on fold 0 of every dataset, but only
    0.09–0.65 on RS58 folds 2/4 (table 3 of `out/tables.md`).
  - The rate ratio accounts for j16 fold 0: 1/R = 0.785 / 0.715 against an actual 0.836 / 0.769. It does not account for
    any probe fold or j16 folds 2/4, where 1/R = 0.93–1.18 against an actual 1.02–1.15 (table 10).
- **Per-60 s blocks over the whole session** (table 7):
  - j16's rate declines across the session. Fold-0 blocks are 1.15–1.42× the session mean; most later blocks are
    0.83–1.11×.
  - Per shank, fold-0 median |peak amplitude| / rest = 1.009 (0.96–1.10), uncorrelated with the per-shank rate ratio
    (r = −0.10 at 60 µV, 0.08 at 100 µV). The near-threshold share is unchanged (0.28 vs 0.30).
  - The 100 µV ratio (1.41) equals the 60 µV ratio (1.375), so the j16 rise is more firing, not a detection or threshold
    change.
  - RS58 and SFA03 show no slow trend: blocks fluctuate ±10–25% around the session mean. Model E/O follows these
    fluctuations inversely, in-sample too (SFA03 in-sample block E/O 0.83–1.12). Amplitudes are flat (RS58 77–81 µV, SFA03
    73–76 µV).
- **Behaviour.** Position-only maps fitted on all training time are behaviour-biased in-sample: running E/O 0.89–0.96,
  still E/O 1.06–1.15, which cancel on the training span. On held-out spans the still over-prediction grows, to
  1.11–1.40, in every fit except j16 fold 0 (drift). Running stays near its in-sample value (0.82–1.08).
  - Re-weighting the training in-sample E/O of each behaviour × "training running share of the bin" class onto the held-out
    rows predicts only 0.98–1.06 (actual 0.97–1.15). The running-share mix alone does not explain the misfit.
- **Coverage** (3 cm bins; training occupancy < 5 s vs ≥ 5 s; table 11).
  - On RS58, 47–50% of held-out time is in poorly covered bins: E/O 1.04–1.20 there vs 0.94–1.08 elsewhere. Those bins
    carry 76–196% of the net over-prediction in every RS58 fit (> 100% means the well-covered bins under-predict).
  - SFA03 fold 2: 1.35–1.44 vs 0.99, carrying 105–108% of the excess.
  - SFA03 folds 0 and 4: the excess sits in still time in *well*-covered bins (E/O 1.10–1.33).
  - Poorly covered still time is the worst cell: E/O 1.0–2.4 per occupancy class on RS58 (1.3–2.4 where it holds
    ≥ 3 s), 1.6–2.0 on SFA03 f2 and 1.3–1.6 on j16 f2/f4. In-sample the same classes have E/O 0.98–1.18.
- **The RS58 fold-0 interval of 1.13 is mostly its first minute** (`out/rs58_..._block_0.json`).
  - The first 60.6 s has running share 0.14 and E/O 1.67; the other three fold-0 blocks are 0.98–1.01.
  - The animal sits for 35 s in two bins, (58, 51) and (55, 51) cm, that the training span visited for 1.6–1.9 s, all of it
    running, at 4,000–4,400 Hz.
  - The model predicts 4,000–4,600 Hz there; observed while sitting is 1,950–2,370 Hz (E/O 1.95–2.04).
- **Positions the training span never visited** (occupancy 0) hold 1–30 s per fold. E/O there is 1.1–1.8 on RS58 and
  0.66–0.98 on j16 and SFA03.

## 3. Which intensity the test integrates, and splits by state (measured)

- **The integrated intensity.** The GOF integrates the Local-state intensity at the tracked position in every observed
  held-out bin, as if Local held throughout (β included in the KS variant, not in the reported interval). The match in the
  validation section confirms it.
- **The decoder's own expected count** (fold 0, full posterior; P(Local)·Λ(x_tracked) + Σ_x P(non-local, x)·Λ_bin(x) + β)
  gives E/O:

  | cell | decoder's own E/O | Local-at-tracked E/O | running | still |
  |---|---|---|---|---|
  | RS58 60 µV | 1.039 | 1.131 | 0.945 | 1.151 |
  | RS58 100 µV | 1.061 | 1.150 | 0.950 | 1.192 |
  | j16 60 µV | 0.872 | 0.836 | 0.821 | 0.993 |
  | j16 100 µV | 0.819 | 0.769 | 0.762 | 0.961 |
  | SFA03 60 µV | 1.100 | 1.061 | 0.961 | 1.296 |
  | SFA03 100 µV | 0.986 | 0.971 | 0.866 | 1.156 |

  The posterior-weighted count halves the RS58 misfit and shrinks j16's by 4–5 points, but not SFA03's.
- **By P(non-local)** (acausal), held-out E/O pooled over shanks, all 18 fits (table 5):
  - P(NL) < 0.1 and still: **1.31–1.90**.
  - P(NL) ≥ 0.9 and still: 0.34–1.43, mostly < 1.
  - P(NL) < 0.1 and running: 0.77–1.16.
  - P(NL) ≥ 0.9 and running: 0.60–1.11.
  - When the decoder says the tracked position explains the spikes and the animal is still, the Local intensity
    over-predicts by 30–90%. Still periods the decoder calls non-local (burst-rich) are mostly under-predicted.
- **Rows with P(No-Spike) > 0.5** (3–41 s per fold) contain 0–17 spikes, yet hold 1–9% of the held-out expected count.
  - They are not recording dropouts: there are no all-shank silences > 100 ms outside the masked j16 gap.
  - They are many short all-shank silences. Silences > 10 ms: RS58 646 (Poisson probability per gap 8e-13 at 2,780 Hz),
    j16 12,513, SFA03 7,725 (`out/silences_thr60.json`).
  - They occur in every fold, training included.

## 4. Oracle bound (measured)

**Method.** Each shank's whole rate on the held-out span is multiplied by c_e = N_e / E_e, so the held-out Local count
matches exactly. Every map is scaled; marks and map shapes are unchanged. The model is then re-decoded with
`decodelib`-identical scoring.
- **Flat definitions:**
  - "global" uses flat = `frozen_flat(scaled model)`, the harness's definition, which equals the old flat × c_e.
  - "ownflat" scales the flat by its own matching factor.
  - "base_vs_ownflat" is the original model against that count-matched flat.
- **Δmodel** = change in the model's own held-out marginal log likelihood per observed second. It is free of the flat.
- **Per block:** factors per ~60 s block, and the HMM restarts at each block. "block_base" is the matching restart control:
  RS58 727.64 vs 727.67.

| cell (fold 0) | variant | info (nats/s) | Δinfo | Δmodel LL/s | Δflat LL/s | Local (running) | ΔLocal | cov95 run | err cm run | P(NL) run | factors median (range) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| RS58 60 µV | base | 727.7 | – | – | – | 259.3 (740) | – | 0.594 | 5.94 | 0.785 | |
| | global | 756.8 | +29.2 | −0.2 | −29.3 | 308.8 (861) | +49.5 | 0.598 | 5.71 | 0.809 | 0.90 (0.79–0.98) |
| | base_vs_ownflat | 725.8 | −1.9 | 0 | +1.9 | – | – | 0.594 | 5.94 | 0.785 | flat 1.02 (0.95–1.05) |
| | global_ownflat | 725.6 | −2.1 | −0.2 | +1.9 | 285.6 (677) | +26.3 | 0.598 | 5.71 | 0.809 | |
| | block (vs block_base 727.6) | 737.6 | +9.9 | −9.3 | −19.2 | 371.3 (778) | +112.0 | 0.602 | 5.92 | 0.780 | 1.01 (0.49–1.10); block 0: 0.79 (0.49–0.79) |
| | block_ownflat | 698.9 | −28.7 | −9.3 | +19.4 | 338.2 (683) | +78.9 | 0.602 | 5.92 | 0.780 | |
| RS58 100 µV | base | 250.0 | – | – | – | 126.4 (339) | – | 0.758 | 6.65 | 0.489 | |
| | global | 266.7 | +16.7 | +2.3 | −14.4 | 147.2 (381) | +20.8 | 0.765 | 6.36 | 0.519 | 0.88 (0.74–1.16) |
| | base_vs_ownflat | 247.9 | −2.1 | 0 | +2.1 | 124.8 (336) | −1.6 | 0.758 | 6.65 | 0.489 | |
| | global_ownflat | 250.2 | +0.2 | +2.3 | +2.1 | 137.2 (316) | +10.8 | 0.765 | 6.36 | 0.519 | |
| j16 60 µV | base | 311.1 | – | – | – | 249.1 (341) | – | 0.788 | 7.95 | 0.584 | |
| | global | 285.7 | −25.4 | +12.3 | +37.7 | 238.0 (303) | −11.0 | 0.812 | 8.14 | 0.536 | 1.24 (1.06–1.62) |
| | base_vs_ownflat | 266.3 | −44.8 | 0 | +44.8 | 217.2 (248) | −31.9 | 0.788 | 7.95 | 0.584 | flat 1.38 (1.06–1.73) |
| | global_ownflat | 278.5 | −32.6 | +12.3 | +44.8 | 235.0 (283) | −14.1 | 0.812 | 8.14 | 0.536 | |
| j16 100 µV | base | 122.3 | – | – | – | 98.7 (147) | – | 0.815 | 14.05 | 0.477 | |
| | global | 107.5 | −14.9 | +9.4 | +24.2 | 92.1 (127) | −6.6 | 0.851 | 13.87 | 0.433 | 1.31 (1.09–3.19) |
| | base_vs_ownflat | 94.3 | −28.0 | 0 | +28.0 | 78.1 (97) | −20.6 | 0.815 | 14.05 | 0.477 | flat 1.41 (0.96–3.23) |
| | global_ownflat | 103.7 | −18.6 | +9.4 | +28.0 | 90.4 (120) | −8.3 | 0.851 | 13.87 | 0.433 | |
| SFA03 60 µV | base | 412.1 | – | – | – | 206.0 (396) | – | 0.716 | 7.25 | 0.660 | |
| | global | 417.1 | +5.0 | +20.5 | +15.5 | 210.8 (396) | +4.8 | 0.720 | 7.01 | 0.668 | 0.99 (0.54–1.14) |
| | base_vs_ownflat | 386.4 | −25.7 | 0 | +25.7 | 181.5 (340) | −24.5 | 0.716 | 7.25 | 0.660 | |
| | global_ownflat | 406.9 | −5.2 | +20.5 | +25.7 | 205.4 (350) | −0.7 | 0.720 | 7.01 | 0.668 | |

**Reading:**
- **The model's own held-out likelihood barely moves:** −0.2 / +2.3 nats/s on RS58, +12.3 / +9.4 on j16, +20.5 on
  SFA03. That is −0% to +5% of the information score, and +7.7% on j16 100 µV, whose information is only 122 nats/s. The per-block oracle on RS58 lowers it, by 9.3 nats/s.
- **Calibration barely moves:** cov95 +0.004 to +0.036, running MAP error −0.29 to +0.19 cm, P(NL) while running −0.05 to
  +0.03.
- **The Local score moves a lot** (+5 to +112 nats/s; j16 −11 / −7), because it is exactly the Local-at-tracked-position count
  term the oracle fixes. Local is a diagnostic, not the deciding score.
- **The own-flat information moves by the flat's count error,** not the model's.
  - The frozen-mark flat also mis-predicts held-out counts: its matching factors are 1.06–1.73 (60 µV) and 0.96–3.23 (100 µV) on j16 fold 0, 0.56–1.18 on SFA03 and 0.93–1.34 on RS58
    100 µV.
  - Against a count-matched flat the pilot's information falls by 1.9 / 2.1 (RS58), 44.8 / 28.0 (j16 60 / 100 µV,
    −14% / −23%) and 25.7 (SFA03 60 µV, −6%) nats/s.
  - With the harness flat, the oracle's Δinfo of −25 to +29 nats/s is almost entirely Δflat.
- **Plainly:** the count misfit is real but not worth fixing for decoding. A cheat that removes it from every shank buys at
  most 5–8% of the decoder's likelihood and at most +0.04 in 95% coverage.

## 5. One explanation or two for the sign (inference from the measurements above)

Two causes, one of them shared by every recording:
1. **Shared over-prediction, all datasets and folds except j16 fold 0.**
   - Position-only maps are fitted on all training time and averaged over running and immobility. In-sample they
     over-predict still time and under-predict running time, and these cancel.
   - On a held-out span they over-predict where the span differs from training: positions training covered thinly
     (often only by running passes), and still periods quieter than training's still periods at the same places.
   - The model-predicted held rate exceeds the training rate by 1–22% in 16 of 18 fits, while the observed rate does not
     follow (RS58, SFA03). This is why the probes sit at 1.02–1.15.
   - j16 shows the same thing on folds 2/4 (1.07–1.11; poorly covered still time 1.29–1.55).
2. **Session-start rate elevation on j16.** Firing in the first ~293 s (fold 0) is 1.27–1.40× the rest. The rise is broad:
   held E/O 0.59–0.98 in every coverage × behaviour class, all below 1, and it is not an amplitude or threshold change. It is
   larger than cause 1 on that fold, so the sign flips.
   - SFA03 fold 0 shows a mild version (rate 1.02–1.05×), which is why its interval sits near 1.0 at the median.
   - RS58's first minute is the opposite: quiet sitting at a running-only location, cause 1.
   - The GOF pass checked only fold 0, so it saw j16's drift fold and read it as a tetrode-vs-probe sign difference.

That the cause-1 over-prediction comes from shrinkage of thinly covered bins toward each component's mean rate (sparse,
place-field-like components shrunk toward their mean over-predict out of field) is a hypothesis. It is not tested here.

## Unknowns

- **Bin attribution:** which share of the poorly-covered-bin excess is the prior (shrinkage, l10 smoothing across walls)
  and which is behaviour (training saw the bin only while running). The two are confounded in these splits.
- **j16 rate elevation:** whether it is novelty, time since placement or state. It is not explained by amplitude, but I
  did not check the cache's noise level per block.
- **Missing oracle cells:**
  - Per-block oracle for j16 and SFA03 60 µV, cut for budget after their global variants. RS58's per-block result went the
    same way as its global one: the model's own LL moved by −9.3 nats/s.
  - SFA03 100 µV oracle (cut).
  - Folds 2/4 oracles (not run).
- **The +0.04–0.1% training excess:** not attributed (EM convergence is suspected).
- **Bin-centre maps vs non-local states:** the non-local states' bin-centre maps over-predict training counts by +3.6%
  (SFA03) and +6.1% (j16) per shank. Not followed up; it bears on the non-local states' count term, not the GOF.

## Cheapest next tests

1. Refit-free: held-out E/O by coverage for the **probe without the prior** (`thr60_pca16_probe_f0`, same `_spikes.npz`).
   Run `span_counts.py` on it (about 3 min per fit). If poorly covered bins still over-predict as much, the l10 smoothing is
   not the cause and ridge shrinkage or behaviour is.
2. Split poorly covered bins by whether training saw them while still. One more class in `span_counts.py`'s
   `by_train_occupancy`, no refit.
3. If an information-score fix is wanted, the count-matched flat comparison is the cheap one: one flat predict per fit.

## Files

All under `/cumulus/edeno/lowocc/benchmark/priors/count_misfit/`:
- **Tables:** `out/tables.md`, regenerated by `scripts/summarize.py`. Its sections:
  - 0: compact per-fit table;
  - 1–4: spans, components, rates, behaviour;
  - 5: decoder-state splits;
  - 6: oracle;
  - 7: per-60 s session time courses with every fold's model;
  - 8–9: coverage and behaviour classes;
  - 10–11: accounts.
- **Per-fit outputs:**
  - `out/<session>__<cell>_counts.json/.npz` (`scripts/span_counts.py`);
  - `_splits.json` (`held_splits.py`);
  - `_oracle.json` (`oracle_decode.py` for RS58 60 µV, `oracle_decode2.py` otherwise: the same scoring, with model and flat
    predictions shared);
  - `_trainrepro.json` (`train_repro.py`);
  - `_block_<t>.json` (`block_detail.py`).
- **Session-level:** `out/silent_*.json` and `out/silences_thr60.json` (all-shank silences).
- **Logs and runners:** `logs/`, including `cut_blocks.log` (the budget cuts and one killed slow span run that was rerun).
  Runner scripts are `scripts/run_*.sh`.
- **CPU:** about 5.5 CPU-hours used (over the 4 h budget), at nice 19 / ionice idle. Oracles on 3 cores, span counts on
  1–2. j16 decodes were the slowest at about 10–12 min per model+flat pair.
