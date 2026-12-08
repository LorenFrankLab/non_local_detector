# probe-motion-interim

Agent report copied from `/cumulus/edeno/lowocc/benchmark/priors/motion/AGENT_REPORT.md` (2026-12-08, before the cluster reboot; Step 2 pending). Text is the agent's own.

---

# Probe motion: is it a real problem in our data, and does correcting it help? (interim, before the reboot)

Folder `/cumulus/edeno/lowocc/benchmark/priors/motion/`. Step 1 is complete. Step 2 is prepared, and 1 of its 20 GPU
fits is done; the rest run unattended after the reboot (`STATUS.md`). The machine-written results file is
`out/RESULTS_DRAFT.md`, regenerated at the end of every runner pass.

## Answer in brief
- **On the benchmark's scored sessions (RS58, SFA03 CA1), probe motion is not our problem.**
  - Motion is 1-2 um (p95-p5), on a 26 um contact pitch.
  - That is at or near the floor: time-shuffled controls give about 1 um.
  - No shank moves 5 um. This agrees with the earlier drift agent (0.3-0.5 um SD).
- **Real motion exists in some other sessions, but it is small.**
  - RS45: shanks 5-7 move together by 4-15 um within each epoch, including a transient of -8 to -11 um at 4.5-5.8 min.
  - IM-1994 (Neuropixels 2.0, 15 um pitch): a shared slow drift of +1 to +5 um over 15 min.
  - SC104: +2.5 to +3.4 um over 58 min on shanks 15-16.
  - IM-1871: 8-12 um on 7 of 19 shanks. These shanks have only 7-12 contacts, so their floors are high.
  - In each case, large-amplitude unit clusters move in the same direction as the trace.
- **Motion does not explain the cross-epoch loss.** The depth offset between RS45 epochs 6 and 8 is 0.21 um
  (median over shanks; max 0.52 um). It does not track the per-shank identity loss (Spearman -0.22 and -0.09).
- **Within a session, held-out folds are offset by 0.15 um** (median; max 0.81 um). This barely relates to how
  badly the fitted mark mixture fits held-out marks: Spearman +0.17, p = 0.07, n = 120.
- **By the pre-stated rule, one session has a motion problem: IM-1871.** It has no benchmark fits. Step 2 is
  therefore not triggered on RS58 or SFA03. It is run on RS45 as a sensitivity check.

## What was built
- **Localization** (`scripts/motionlib.py`):
  - Monopolar triangulation (Boussard et al. 2021): a_c = alpha / sqrt((x - x_c)^2 + (z - z_c)^2 + y^2).
  - alpha is profiled out in closed form; (z, log y[, x]) are fitted by a coarse grid, then Levenberg-Marquardt.
  - Inputs are the 8 contacts nearest the peak (16 on two-column Neuropixels). x is fitted only on multi-column shanks.
  - Amplitude = the negative detection-sample voltage, not peak-to-peak. On 28-sample clips, peak-to-peak picks up
    about 45 uV of noise on quiet contacts.
- **Motion estimation:** DREDge-AP (Windolf et al.; the spikeinterface 0.106 port, uv venv `.venv` in the folder).
  - Input: the amplitude-weighted (time x depth) raster of the localized spikes. A stub recording supplies only the
    geometry; no raw data are read.
  - Settings: 20 s bins, rigid, and non-rigid with 200 um windows every 100 um.
  - Depth bins are 0.25 um. DREDge's pairwise shifts are whole bins, so 1 um bins returned exactly 0 for sub-um
    motion. Found in simulation, fixed before any real data were run.
- **Controls per shank:**
  - even- vs odd-indexed spike traces (agreement r, and noise SD);
  - 3 time-shuffled controls (spike times permuted);
  - a trace from spikes >= 100 uV only;
  - unit-level tracking: k-means on the amplitude vectors of >= 100 uV spikes; each cluster's median depth,
    first vs last quarter;
  - cross-shank correlation of the traces.
- **Correction for Step 2** (`scripts/correctlib.py`, `correct_rs45.py`): kriging resampling of each spike's amplitude
  vector at contacts shifted by its displacement, with spikeinterface's kernel (sigma 20 um, p 1).
  - Displacement: non-rigid, at the spike's time and depth, from DREDge on one timeline holding both RS45 epochs.
  - Spikes are never dropped or merged. Location is used only for correction, never as a mark.

## Checks
- **Simulated localization** (RS58 sg0 geometry, its measured channel noise covariance):
  - per-spike depth SD by peak amplitude: 5.0 um at 60-100 uV, 3.2 um at 100-150, 2.0 um at 150-250, 1.2 um above 250;
  - bias |<= 0.12| um.
- **Simulated drift** (40 units, 1,200 s):
  - DREDge recovers a 1.6 um drift with r 0.990 (RMSE 0.06 um); 5.5 um with r 0.999; 9.8 um with r 1.000;
  - without drift the trace spans 0.24 um.
- **Kriging check** (noise-free monopoles, 26 um pitch):
  - identity at zero shift (max error 6e-7);
  - it removes only 43% of the amplitude error caused by a 1 um shift (1.4% -> 0.8%), 47% at 3 um and 60% at 10 um;
  - at a 2 um shift it lowers the noise variance by 2.5%.
  - So on 26 um probes, correcting motion of 1-2 um adds interpolation error about as large as the error it removes.
- **Sensitivity (analytic):** for a source 20 um from the shank, a 1 um shift changes the next contact's amplitude by
  about 2.4%. Hence the 5 um "matters" threshold, about one noise SD for a 100 uV unit.
- **Correction verified:** re-localizing the corrected RS45 marks gives flat traces:
  - epoch 6: sg6 15.5 -> 2.9 um, sg7 7.3 -> 1.3, sg5 4.2 -> 2.5;
  - epoch 8: sg6 14.7 -> 3.7, sg7 9.8 -> 1.0.
- **Scoring reproduction:** `step2_compare.py` reproduces the cross-epoch report's numbers for the original arm
  (identity while running: 273.5 within epoch 8, 224.4 for 6 -> 8, 233.6 within 6, 216.0 for 8 -> 6).

## Step 1 results (per shank: `out/motion_table.md`; figure `figs/motion_traces.png`)
Pre-stated rule (`PRESTATED_RULE.md`, written while the queue ran, after seeing ~12 rows):
- D (detectable) = even/odd r >= 0.5 and p95-p5 range >= 2x the shuffled range;
- M (matters) = D and range >= 5 um;
- a session has a problem if M >= 1/4 of its shanks.

| session | min | shanks | D | M | median range (um) | max range (um) | median shuffled (um) | trace noise SD (um) | problem |
|---|---|---|---|---|---|---|---|---|---|
| RS58 06_r3 | 20 | 11 | 1 | 0 | 1.34 | 2.13 | 0.97 | 0.24 | no |
| SFA03 CA1 | 57 | 14 | 2 | 0 | 1.63 | 2.22 | 0.99 | 0.26 | no |
| SFA03 PFC | 57 | 7 | 1 | 0 | 1.61 | 2.10 | 0.95 | 0.26 | no |
| SC104 CA1 | 58 | 16 | 4 | 0 | 1.90 | 7.65 | 1.10 | 0.29 | no |
| James PFC | 20 | 8 | 0 | 0 | 1.45 | 3.22 | 1.00 | 0.28 | no |
| Jacob | 20 | 8 | 3 | 1 | 4.16 | 10.29 | 2.58 | 0.71 | no |
| RS45 06_r3 (60 uV) | 20 | 11 | 5 | 2 | 1.75 | 11.03 | 0.87 | 0.25 | no |
| RS45 ep6 / ep8 (100 uV) | 20 / 19 | 11 | 4 / 3 | 2 / 2 | 1.96 / 2.10 | 15.5 / 14.7 | 1.26 / 1.08 | 0.31 / 0.33 | no |
| IM-1994 (NP2, 15 um) | 15 | 8 | 5 | 1 | 2.65 | 5.09 | 0.74 | 0.26 | no |
| IM-1871 (7-12 contacts) | 20 | 19 | 12 | 7 | 8.17 | 18.60 | 3.20 | 0.89 | yes |

- Linear drift over the session (slope x duration) is |<= 1.1| um on every RS58 and SFA03 shank.
  - It reaches +8.6 um on RS45 sg6.
  - It is +2 to +5 um on IM-1994 and -6 to -7 um on IM-1871 sg10/11/14.
- **Shared motion** (median cross-shank r of the traces):
  - IM-1994 0.49;
  - RS45 0.29-0.34 (sg5-8 at 0.7-0.9);
  - SFA03 CA1 shanks 0-2 at 0.6-0.76, the same U-shaped trace as the earlier agent found; the session median is 0.07;
  - RS58 0.04.
- **Unit-level check:** where motion is detectable, clusters mostly move with the trace.
  - Fraction of clusters with the same sign: 0.8-0.9 on RS45 sg5-7, 0.6-1.0 on IM-1994, 1.0 on SC104 sg16,
    0.78-1.0 on most IM-1871 M shanks.
  - Magnitudes differ by up to 2x either way. Cluster vs trace: RS45 sg5 +5.6 vs +2.9 um; sg6 +2.5 vs +5.9 um.
    Expected, because the rigid trace averages over the whole shank.
  - On RS58 sg4, SFA03 sg1/2 and SC104 sg18, cluster signs are mixed (0.38-0.44). Those "detectable" traces are
    1-2 um and not unit-level motion.
- **Jacob sg0** (10.3 um, M) rests on 26k spikes, a 4.6 um shuffled floor and 1 cluster of the opposite sign.
  I would not trust it.
- **RS45 sg6's -8 to -11 um transient** at 4.5-5.8 min has normal spike counts. It coincides with dense
  artifact-detector intervals (4.1-5.9 min), probably mechanical events. This is inferred, not shown.

## Motion vs decoding loss
- **Cross-epoch (RS45, `out/motion/rs45_cross.json`):**
  - Between-epoch depth offsets are no larger than within-epoch ones: 0.35 vs 0.37 um (histogram registration,
    median). The joint-timeline DREDge offset is 0.21 um (median), 0.52 um (max).
  - Correlation with each shank's identity loss: Spearman -0.22 (6 -> 8) and -0.09 (8 -> 6).
  - Within-epoch motion on sg5-7 is real, but it is present in both epochs. Training on one epoch covers it.
- **Within session (`out/within_corr.md`):** held-out fold offsets vs held-out minus training mark log density under
  the fold's pca16 probe_l10 K=64 fit.
  - Spearman: RS58 +0.29 (p 0.10, 33 shank-folds), SFA03 CA1 +0.10 (42), SFA03 PFC +0.22 (21), James +0.04 (24);
    pooled +0.17 (p 0.07, 120).
  - Offsets are 0.13-0.18 um (median), 0.8 um (max).

## Step 2 (RS45 sensitivity check): status
- **Rule** (appended to `PRESTATED_RULE.md` before any fit): corrected beats original AND sham on block-paired
  identity while running within epoch 6 (lower 95% bound > 0); corrected beats original in both cross-epoch
  directions; P(non-local) while running moves by no more than 0.05.
- **Done:** corrected epoch 6 fold 0 (654 s on one A100).
- **Preliminary, not decisive** (one fold, no sham, no CI). Corrected vs original:
  - information vs own flat 291.9 vs 304.0 nats/s;
  - Local while running 330.8 vs 293.7;
  - Local 139.2 vs 91.3;
  - coverage 0.63 vs 0.57.
  - Fold 0 contains the large transient. The sham arm exists to test whether kriging smoothing alone does this.
- **Remaining:** 19 fits (about 3.5 GPU-h), scoring and the verdict run unattended (`scripts/run_all.sh`).
- **Not run:** IM-1871 (the only "problem" session) has no benchmark fits, and its shanks have 7-12 contacts.
  Step 2 on RS58 / SFA03 CA1 is not triggered by the rule, so the FT scores were not run.

## Caveats
- **Localization filter:** spikes with a relative fit residual >= 0.5 or a fit at the edge were left out of the motion
  rasters (motion only; marks keep every spike). 6-96% of spikes are kept per shank (RS45 sg10 only 6-12%; IM-1994's
  two-column shanks 12-35%). That filter may be too strict for 16-contact fits on small Neuropixels sites.
- **Rigid-trace magnitudes:** these average over the shank; non-rigid maxima are larger (in `out/motion_table.md`).
  On shanks with few spikes, non-rigid windows at the shank ends are noisy (e.g. SFA03 PFC sg17: 24 um).
- **The 5 um threshold** comes from an analytic monopole argument. It was not calibrated against decoding.
- **Tetrodes** (j16, CH105) are not covered: depth is not identifiable on 4 contacts. The earlier drift agent found
  j16 amplitude drift up to 7.6%.
- **Incident (resolved):** a feeder race started a second fit on GPU 1 at 05:43. I killed it after 4 min and removed
  that queue design. The runner uses one-line run_queue queues sequentially.

## Next
- After the reboot, launch the runner (`STATUS.md`); read `out/RESULTS_DRAFT.md`.
- If the RS45 corrected arm beats the sham within epoch 6, the natural next test is IM-1994. Its motion is 1/3 of its
  15 um pitch, and kriging works better at finer pitch. It would first need benchmark fits. Otherwise, motion is
  parked, not rejected.
