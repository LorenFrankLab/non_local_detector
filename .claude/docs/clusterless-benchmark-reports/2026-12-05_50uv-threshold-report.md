# 50 µV threshold: extraction, standard fits and the nested fixed-target test

Subagent report, saved 2026-12-04. Text is the agent's own; reading only, nothing was run.

---

## 50 µV threshold: is it worth adopting? (RS58 + j16 decoded; SFA03 extracted for data quality only)

**Verdict: no, not as a default.** Going from 60 to 50 µV raises the primary score a lot: +355 to +457 nats/s on RS58 and +102 to +125 on j16. But on the nested fixed-target test, adding the 50–60 µV spikes to the ≥60 µV ones does not predict B's ≥100 µV spikes any better:
- **RS58**, folds 0/2/4 pooled: −2.2 [−4.5, 0.3] nats/s with the probe_l10 judge, −0.4 [−2.4, 1.8] with the markglm_l10 judge.
- **j16, fold 0 only:** +0.8 [−0.8, 2.4] and +0.8 [−0.8, 2.2].
- **For comparison, 60 vs 100 µV on the same test:** RS58 +22.3 [16.8, 28.5], j16 +10.1 [8.0, 12.4].
- **Identity-while-running** (the part tied to position, not to shared gain) **falls** when the band is added: RS58 −15.4 [−17.8, −12.9] / −13.4; j16 −2.7 [−5.2, −0.4] / −5.0.

So the primary-score gain is mostly more correlated per-spike evidence, not better prediction of position-tied activity. A sub-threshold or continuous model is not supported for decoding. The one weakly positive cell is j16 without its two noisiest tetrodes, +2.6 [1.2, 4.2] on fold 0; re-check it when j16 folds 2/4 land.

**j16 status:** every j16 fixed-target number, and the j16 probe_l10 fit itself, rests on fold 0 only. Fold-2 decodes are still running. Fold 4 is waiting for the checks2 judges (expected tonight).

Everything is in `/cumulus/edeno/lowocc/benchmark/thr50/` on zephyr (tmux `thr50`, window `ft2` is the decode runner, cores 72–75, nice 19 / idle IO). Tables: `DATA_QUALITY.md`, `THRESHOLDS.md`, `FIXED_TARGET.md`. To refresh the fixed-target table: `/cumulus/edeno/clusterless_high_d/.venv/bin/python scripts/ft_table50.py > FIXED_TARGET.md`. The harness blocked REPORT.md, so this message is the report.

### 1. Extraction, nesting, data quality
- **Read-only.** Detection used my own `scripts/extract50.py`, which imports the shared `extract/detection.py` and `spyglass_io.py` unchanged. The shared extract code was not modified.
- **Nesting is exact on all 40 shanks** (RS58 11, j16 15, SFA03 14). The ≥60 µV subset of the 50 µV detections matches the existing 60 µV detections bit for bit: samples, peak channel and amplitude, every (sample, channel) peak row, marks, a 2% clip sample, and the 60 µV-mask noise.
- **New files only:**
  - `data/<s>/cache_thr50.npz`: cache_thr60 rows unchanged plus the band rows, with `is_thr60_i`, `is_thr100_i`, `thr60_row_i`.
  - `clips/*thr50*`, `features/thr50_pca_f*` and `features/thr50_pcab_f*`.
  - No noise50.npz, because evaluate2 would pick it up as the default for amplitude fits.
- **Coincident filter, run on the whole 50 µV set.** It removes RS58 190k (8.1%) and SFA03 565k (12.6%) of the band spikes. It would also remove 5.4% of RS58's existing 60 µV spikes; I kept those so the sets stay nested.
- **Noise.** Whitening uses the existing 60 µV-mask noise at every threshold. Excluding samples near 50 µV detections would change it as follows:
  - spike-free fraction: RS58 0.46 → 0.30 (sg6 0.29 → 0.09), j16 0.86 → 0.82, SFA03 0.69 → 0.56;
  - channel noise SD: 2–8% lower;
  - space-time covariance: changes by 5–19%.
- **Features.** The primary set refits the PCA per fold on 50 µV training spikes, since that is what a user would do. `thr50_pcab` instead applies the 60 µV basis. It reproduces thr60_pca exactly on the ≥60 rows, and the two bases are close (mean cos² 0.91–0.99).

| | RS58 | j16 | SFA03 |
|---|---|---|---|
| spikes at 50 / 60 / 100 µV | 5.53M / 3.37M / 1.01M (50/60 = 1.64×) | 1.72M / 1.11M / 0.37M (1.56×) | 8.86M / 4.94M / 1.04M (1.79×) |
| band rate per shank | 94–354 Hz (median 136) | 7–84 (21) | 11–167 (75) |
| expected Gaussian-noise crossings at 50 µV as a share of the band, all shanks (60 / 50 µV noise mask) | 25% / 17% | 13% / 6% | 30% / 17% |
| noisy shanks | sg6 218–318 of 354 Hz (one channel with 21.6 µV SD); sg3 47–70 of 178 | sg22 14–34 of 45; sg0 6–12 of 84 | sg15 158 of 167 |
| same-shank neighbour within 1 ms: band (≥60 µV set) | 0.59 (0.45) | 0.15 (0.08) | 0.44 (0.34) |
| lag 1–2 samples (looks like double detection) | 8.1% of band vs 3.4% at ≥60 | 0 | 10.7% vs 7.1% |
| contacts above 3 noise SD: band / 60–100 / ≥100 | 2.5 / 3.0 / 3.7 | 2.6 / 3.3 / 3.7 | 2.9 / 3.6 / 4.5 |
| half-amplitude span along the shank: band / 60–100 / ≥100 | 78 / 52 / 26 µm | – | 104 / 52 / 26 µm |
| line noise in the band | none | none | 300 Hz-locked on 12 of 14 shanks; strong on sg0/1/14 (depth 0.45–0.53) |

**Reference excursions (RS58).** E[r] is the mean reference signal at spike time. Gaussian expectation for "r > 3 SD" is 0.13%.

| reference | shanks | E[r], band | E[r], 60–80 µV | E[r], >300 µV | band spikes with r > 3 SD | 60–80 µV spikes with r > 3 SD |
|---|---|---|---|---|---|---|
| e65 | sg0–3 | 7.4–10.1 µV | 4.9–9.0 | ~0 | 2.3–3.2% | 1.7–3.7% |
| e160 | sg4–6 | 6.1–8.4 µV | 4.6–8.6 | ~0 | 3.4–5.9% | 3.5–4.5% |
| e321 | sg8–11 | 3.8–4.6 µV | 3.2–4.0 | ~0 | 0.2% | 0.2% |

The shanks with high Gaussian-crossing estimates (sg3, sg6) are on the reference-affected probes. sg8–11 have both low reference involvement and low Gaussian estimates (0.2–3 Hz of 109–153 Hz).

**Model-free place modulation** (Skaggs information against a time-shift null): the RS58 band is at null on 5 of 11 shanks and at most +0.005 bits/spike elsewhere; j16 band +0.003 to +0.18. SFA03 was not fitted because of the 300 Hz locking, coincident artifacts and sg15 being Gaussian-level; you agreed.

### 2. Standard fits (primary score), pca16, folds 0/2/4

| cell | info | Local | identity per spike | cov95 | MAP error (cm) | far > 50 cm |
|---|---|---|---|---|---|---|
| RS58 probe_l10, 100 µV | 271 | 189 | 0.166 | 0.765 | 7.0 | 0.093 |
| RS58 probe_l10, 60 µV | 775 | 388 | 0.099 | 0.587 | 6.3 | 0.095 |
| RS58 probe_l10, 50 µV | 1200 | 460 | 0.077 | 0.504 | 6.7 | 0.119 |
| RS58 flow_l10, 60 µV | 809 | 399 | 0.106 | 0.582 | 6.3 | 0.089 |
| RS58 flow_l10, 50 µV | 1266 | 447 | 0.085 | 0.503 | 6.6 | 0.114 |
| RS58 markglm_l10, 50 µV (1/3 folds catastrophic) | 1016 | −48 | 0.060 | 0.554 | 7.1 | 0.126 |
| RS58 band only, probe_l10 | 312 | 136 | 0.047 | 0.714 | 13.9 | 0.197 |
| j16 markglm, 60 µV | 243 | 173 | 0.140 | 0.828 | 9.0 | 0.224 |
| j16 markglm, 50 µV | 345 | 224 | 0.119 | 0.767 | 8.6 | 0.216 |
| j16 probe_l10, 50 µV (fold 0 only) | 436 | 323 | 0.151 | 0.732 | 7.9 | 0.212 |

- **Fold-paired 50 − 60 µV information:** RS58 probe_l10 +424.6 ± 7.4, flow_l10 +456.5 ± 9.7, markglm_l10 +355.4 ± 8.3 (all 3/3 folds); j16 markglm +101.8 ± 4.6 (3/3); j16 probe_l10 +124.7 (fold 0).
- **RS58 gets worse on physical metrics** in 3/3 folds: MAP error +0.4 to +0.6 cm, far > 50 cm +0.024 to +0.030, coverage −0.08.
- **j16:** coverage −0.06; error and far roughly unchanged.
- **Per-spike identity keeps falling.** RS58 −22% (probe_l10) and −20% (flow_l10), on top of −41% from 100 → 60. j16 −15 to −16%, where 100 → 60 had been flat; so tetrode spikes now dilute too.
- **Numbers that depend on RS58 folds 2/4.** These folds have unvisited-bin rates of 45–2,741 kHz at 50 µV, and the fits have no rate cap. Affected: every RS58 Local and Local-still value (markglm_l10 fold 4 has Local −967, still −1723), and the info means, by up to about 265 (probe) and 395 (flow) nats/s. Fold 0 is clean (≤ 9 kHz) and still gives +416 (probe) and +340 (markglm) information.
- **K caveat.** All 50 µV fits use K = 64 with 1.64× the spikes; K = 128 gained +41 at 60 µV and +9.9 at 100 µV on RS58. So 50 µV is under-provisioned and every 50 − 60 difference is confounded with too few components. thr60 K = 128 fixed-target decodes are queued but not finished.

### 3. Nested fixed-target test (the decisive one)
- **Design.** Judges are checks2's thr100 pca16 probe_l10 and markglm_l10 fits restricted to group B, scoring B's ≥100 µV spikes. Split: A = even streams, B = odd, and the swap; both directions are summed per row. Decoders are the fits restricted to A, using a copy of checks2's ft_decode (it reproduces their RS58 output bit for bit).
- **What the score means.** The flat reference decoder already puts about 0.76 probability on Local while running, so "Local at the animal" scores about 0. The score is what a decoder adds beyond the tracked position, and its count part can also carry shared gain.
- **"Reduced A".** Drops the noisiest band shank as a whole electrode: RS58 sg6 (alt_AB) and sg3 (alt_BA); j16 sg0 and sg22.

Pooled over folds: RS58 0/2/4, j16 fold 0 only. nats/s with 10 s block-bootstrap CIs; probe_l10 judge, full A; the markglm_l10 judge in brackets.

| comparison | RS58 full score | RS58 identity, running | j16 full score | j16 identity, running |
|---|---|---|---|---|
| ≥50 − ≥60 µV, probe_l10 | −2.2 [−4.5, 0.3] (−0.4) | −15.4 (−13.4) | +0.8 [−0.8, 2.4] (+0.8) | −2.7 (−5.0) |
| same, reduced A | −1.1 [−3.3, 1.4] (0.0) | −12.2 (−11.4) | +2.6 [1.2, 4.2] (+2.7) | −1.4 (−3.8) |
| ≥50 − ≥60, flow_l10 (RS58 folds 0/2 only) | −0.4 [−2.3, 1.6] (+1.6) | −10.8 (−9.3) | | |
| ≥50 − ≥60, mark GLM (RS58 markglm_l10, j16 markglm) | −5.7 [−8.3, −2.9] (−3.2) | −17.8 (−15.7) | 0.0 [−1.5, 1.5] (+0.9) | −3.3 (−4.8) |
| ≥60 − (≥50 thinned to the ≥60 count) | +8.0 [6.5, 9.4] (+7.3) | +11.5 | +1.8 [0.5, 3.1] (+2.0) | +1.8 |
| ≥50 − (≥50 thinned to the ≥60 count): more spikes of the same mix | +5.8 [4.1, 7.8] | −3.9 | +2.6 [1.5, 3.6] | −0.9 |
| band alone − (≥60 thinned to the band count) | −37.4 [−41.3, −33.4] (−35.0) | −61.3 | | |
| reference: ≥60 − ≥100 µV | +22.3 [16.8, 28.5] | +3.8 | +10.1 [8.0, 12.4] | +0.5 |

- **Per RS58 fold** (≥50 − ≥60, probe_l10): fold 0 +2.4 [−2.8, 8.1], fold 2 −4.8, fold 4 −4.2. Running is worse on every fold. So the null result does not depend on the folds with unvisited-bin blow-ups.
- **Thinning, as you asked.** ≥50 µV thinned to the ≥60 count scores below ≥60 µV on both datasets: RS58 −8.0 (per fold −7.2 / −8.8 / −8.0) and j16 −1.8 (fold 0). For 60 vs 100 µV it was below on RS58 (−5.6 / −3.0 / −1.8) but above on j16 (+2.3). So at 50 µV even the tetrode band carries less per spike than ≥60 µV spikes.
- **Answer to the question.** Adding the 50–60 µV band does not improve prediction of the same large spikes beyond what more spikes of any kind would do. It gains less than adding more spikes of the same mix, it lowers identity-while-running, and the band alone is far worse than the same number of ≥60 µV spikes.

### 4. Per-spike evidence by class
Mean per-spike Local term (identity term in brackets). Band values without the noisy shanks: RS58 0.179, j16 markglm 0.191, j16 probe_l10 0.212.

| fit | band 50–60 µV | 60–100 µV | ≥100 µV |
|---|---|---|---|
| RS58 probe_l10, 60 µV | – | 0.208 (0.074) | 0.304 (0.156) |
| RS58 probe_l10, 50 µV | 0.159 (0.045) | 0.211 (0.076) | 0.293 (0.148) |
| RS58 band only | 0.145 (0.047) | – | – |
| RS58 flow_l10, 50 µV | 0.167 (0.053) | 0.219 | 0.302 |
| j16 markglm, 50 µV | 0.162 (0.064) | 0.263 (0.132) | 0.308 (0.177) |
| j16 probe_l10, 50 µV (fold 0) | 0.175 (0.078) | 0.292 (0.163) | 0.361 (0.238) |

- A band spike carries about 60–75% of a 60–100 µV spike's Local evidence and about 50–60% of its identity evidence.
- The large spikes' own evidence barely changes when the band is added, so the total grows by sum, not by better spikes.
- Per-spike terms plus expected counts reproduce the package's Local exactly.
- **Incremental information** (sequential filter, 120 s of fold 0, thr60 vs thr50 probe_l10 on RS58 and j16) is queued at the end of the runner and **not finished**. When it lands: `scripts/incr_classes.py <dataset> incr/*.npz`.

### 5. Cost on the full panel
- **Extraction** (CPU, 8 cores): about 10 min (j16), 25 min (RS58), 40 min (SFA03) per session, with the parity checks built in.
- **Disk:** 1.8–21 GB per session, plus 0.3–9 GB of deletable work files.
- **GPU:** 50 µV fits cost 1.1–1.6× the 60 µV ones per fold; these 16 fits took about 8.6 GPU-h. A full 50 µV panel would be about 1.4× the 60 µV budget, and it should run at K = 128, which roughly doubles the mixture cost again.

### Still running, and bookkeeping
- **Runner `thr50:ft2`** still has: the j16 fold-2 decodes, the j16 fold-4 decodes (waiting for judges), RS58 flow_l10 fold 4, the thr60 K = 128 decodes, and the 4 incremental-information runs.
- **I can't send an addendum after this handback.** SendMessage me to resume, or regenerate FIXED_TARGET.md with the command above.
- **Done-list fixed.** At 00:55 I had appended 13 j16 fold-2/4 reduced-A line numbers to `logs/ft_done.txt` to skip them, though they had not run. I removed exactly those (144 149 150 151 152 205 206 207 208 213 214 215 216; list in `logs/undo_skip.txt`). The done-list again holds only lines that ran, and the runner will pick those lines up.

Scripts are in `/cumulus/edeno/lowocc/benchmark/thr50/scripts/`: extract50, assemble50, build_pca50, build_band, stats50, skaggs50, ref_band, dq_table, thr_table, class_evidence, ft_decode50, make_ft_queue, ft_runner2, ft_table50, incr_classes.
