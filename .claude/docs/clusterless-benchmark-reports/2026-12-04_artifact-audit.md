# artifact-audit

Agent report recovered from the session transcript (agent `ad389a62a503a6298`). Working folder: `/cumulus/edeno/lowocc/benchmark/priors/artifact_audit/`. 1 message(s), 2026-12-04 05:17 to 2026-12-04 05:17 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-04 05:17 UTC)**

## Artifact audit (SFA03 head-motion artifacts): report. REPORT.md not written: the harness blocks .md files and zephyr/breeze have been unreachable since about 19:55 PST (2 h, UCSF network down from this machine). Everything is below.

Dir: `/cumulus/edeno/lowocc/benchmark/priors/artifact_audit/` (`scripts/`, `labels/`, `out/`, `logs/`). tmux `prior_artifact_audit`, cores 88-91, nice 19 / ionice idle, CPU only.

**Two queues were still running when the connection dropped:**
- **all-14-shank refit** (`scripts/run_allshank.sh`, writes `logs/ALLSHANK_DONE`).
- **Task-3 decodes** (`scripts/run_task3_dec.sh`, writes `logs/T3_DONE`).

Read their results with:
- `python scripts/analyze_decodes.py sfa03_0904_08_r4_ca1 out/refit_dec`
- `python scripts/t3_table.py`
- `python scripts/figs.py` (figures go to `figs/`)

### Verdict
- **The artifacts are real and every model reacts to them.** All models go strongly non-local at artifact moments, including KDE.
- **The mixtures turn artifacts into place-tuned evidence; KDE does not.** KDE gives flagged spikes negative Local evidence.
- **On the probe and mark-GLM fits checked, flagged spikes carry about 7 to 9 nats/s beyond what random spikes carry (5-7% of the 300 s score).** That is the same size as the gaps between the top SFA03 models, so the fine-grained SFA03 ranking is not trustworthy without an artifact flag. KDE stays last either way.
- **The cheap 3-shank refit only partly works.** The sharp artifact components go away, but the score falls by only about 4-5 nats/s against the random controls. Non-local calls at artifact moments do not improve; with window removal they get worse. Local-running evidence also falls, so that success criterion fails.
- **Why Local running falls:** head-motion events are place-locked. They happen at particular places, mostly while running, so they carry real but non-neural position information.

**Recommendation for the full stage:**
- Flag artifacts at extraction, using the common-mode score with the state-dependent noise covariance.
- Remove flagged spikes (or ±10 ms windows) at both fit and decode.
- Better, add a position-free artifact term to EM, as the locality agent sketched.
- Report SFA03 scores with and without the flag.

### Task 1: state-dependent common-mode score (`scripts/cm_state.py`, `analyze_cm.py`; `out/cm_summary_*.json`)
- **Setup.** I computed the missing per-0.1 s noise statistics for SFA03 shanks 2, 3, 5, 8, 9, 11, 14, 15, using the noise_state agent's `noise_bins.py` read-only; output is in `out/bins_*`. With all 14 shanks I computed the far-field common-mode score three ways:
  - static: the session noise covariance (reproduces the locality agent's score exactly, max difference 0);
  - state: the covariance pooled over all bins of the spike's state (running, still_quiet, ripple, mua_burst, other);
  - local: the covariance of the 0.5 s window around the spike.
- **thr100, flag = top 0.5% of the pooled score:**

| covariance | flagged spikes near a jerk (base 3.7%) | flag rate in ripple bins (0.5% = no enrichment) | top 0.1% near a jerk | AUC, near-jerk vs other |
|---|---|---|---|---|
| static | 48.1% | 0.39% | 79.0% | 0.581 |
| state | 52.2% | 0.15% | 80.8% | 0.585 |
| local | 40.9% | 0.22% | 72.8% | 0.579 |

- **State-dependent noise keeps or slightly improves the jerk separation and removes the residual ripple flagging.** The state flag set overlaps the static one with Jaccard 0.85. The local window whitens part of the artifact itself (Jaccard 0.42 with static, weaker jerk enrichment), so do not use it.
- **thr60:** 22.4% of state-flagged spikes are near a jerk (base 3.5%); ripple flag rate 0.23% (static 0.45%).
- **Coverage of the known artifact components.** The state flag catches 62% of the 12 artifact components' held-out spikes (static 57%) against 0.17% of other spikes.
- **Flag used downstream:** state covariance, z above 4.51 (1,447 held-out thr100 spikes).
- **Head-motion events are place-locked** (`scripts/jerk_place.py`):
  - jerk events: Skaggs 0.75 bits/event against 0.16 [0.09, 0.24] for time-shifted shuffles; 65% occur while running against 31% of time spent running;
  - flagged near-jerk spikes: 1.81 bits/event against 0.67 [0.37, 1.15]; 82% while running.

### Task 2: refit of shanks 0, 2, 3 on CPU (`scripts/refit_shanks.py`, `decode_arms.py`, `comp_audit.py`)
- **Setup.** Same snapshot (main, cbbca2c7) and probe parameters as the pilot, EM fixed at the pilot's chosen 11 iterations with inner validation off. Spliced into the fold-0 pilot model and decoded over the full held-out fold (687 s).
- **The CPU refit reproduces the GPU pilot.** Baseline refit info is 124.4495 against 124.4494, coefficients agree within about 1e-3, and the same 8 artifact components come back with the same indices.

| arm (training spikes removed on shanks 0, 2, 3) | removed | info | Local running | cov95 | artifact rows P(NL) / remote | ripple P(NL) / remote | strict artifact comps (held-out spikes; peak rate) |
|---|---|---|---|---|---|---|---|
| none (baseline refit) | 0 | 124.45 | 142.98 | 0.871 | 0.965 / 0.478 | 0.874 / 0.692 | 8 (1598; up to 717 Hz) |
| flagged | 1,803 train | 122.55 | 139.97 | 0.872 | 0.966 / 0.482 | 0.877 / 0.667 | 3 (539; ≤ 74 Hz) |
| random, matched count (2 seeds) | same | 127.04 / 127.07 | 147.66 / 144.26 | 0.874 / 0.871 | 0.965 / 0.478, 0.967 / 0.390 | 0.870 / 0.694, 0.879 / 0.691 | 8 / 5 (≤ 725 / 505 Hz) |
| ±10 ms windows around flagged spikes | 11,274 | 117.67 | 133.26 | 0.879 | 0.962 / 0.637 | 0.875 / 0.697 | 2 (1225; ≤ 39 Hz) |
| random windows, matched count per shank | same | 123.18 | 141.78 | 0.874 | 0.972 / 0.354 | 0.877 / 0.688 | 9 (≤ 1211 Hz) |

- Strict artifact component: at least 20 held-out spikes, at least 75% of them near a jerk and at least 40% flagged.
- **Against the random controls**, flag removal costs −4.5 info and −6.0 Local running; window removal costs −5.5 info and −8.5 Local running.
- **Refit-to-refit noise is about ±2-3 nats/s.** Removing random spikes raised the score by 2.6.
- **What disappears is the sharp high-rate artifact components.** Their count does not change much.
- **Artifact moments do not improve, and window removal makes them worse (remote 0.48 → 0.64).** Artifact spikes on the other 11 shanks, and unexplained artifact spikes at decode, still push the decoder non-local.
- Ripple P(NL) is unchanged.

### Task 3: other SFA03 fits
**(a) Per-spike Local evidence and component audit, all 22 fold-0 fits** (`audit_fits.py`, `out/audit_sfa03_0904_08_r4_ca1_f0_cm.json`):
- **Mixtures give flagged spikes more Local evidence than matched spikes:** +0.81 to 0.93 nats/spike against +0.34 to 0.42 for amplitude-matched spikes (thr100). Flagged spikes still carry only about 1.7-2.0 nats/s of Local, about 2%.
- **KDE gives them negative evidence:** −0.87 (amp) and −1.75 (pca16) nats/spike.
- **Strict artifact components, thr100:**
  - probe 11 (3.3% of per-component info), probe_l10 8 (1.8%), pca16 probe 9 (2.8%);
  - flow 7 (2.1%);
  - markglm and markglm_l10 5 each (0.6%), pca16 markglm 4 (2.3%).
- **thr60:** probe 5 (1.3%), markglm 3 (0.1%), flow 3 (0.5%).
- Loose rule (at least 50% near a jerk): 11-25 components per mixture.

**(b) Saved pilot posteriors at artifact moments** (`postsum_audit.py`, `out/postsum_sfa03_0904_08_r4_ca1_cm.json`):
- **Every model goes non-local at rows with a flagged near-jerk spike** (477 rows):
  - thr100: P(NL) 0.92-0.98 against 0.29-0.38 at other spike rows; remote NL 32-53% against 7-10%;
  - KDE has the lowest remote share (32-34%); mixtures 41-53%;
  - thr60: P(NL) 0.92-0.99, remote 33-72%; markglm is worst (0.70-0.72).
- At still ripples every model is similar: P(NL) 0.81-0.97.

**(c) Re-decodes of the first 300 s, flagged spikes dropped against as many random spikes** (`out/task3_dec/`). Completed before the outage:

| fit | info (all spikes) | drop flagged | drop random | excess | Local running, drop flagged / drop random |
|---|---|---|---|---|---|
| thr100 amp probe | 133.55 | −13.93 | −4.56 | **−9.4** | −8.6 / −3.9 |
| thr100 amp probe_l10 | 133.70 | −11.43 | −4.32 | **−7.1** | — |
| thr100 amp markglm | 136.83 | −14.15 | −4.84 | **−9.3** | — |
| thr100 amp markglm_l10 | 130.47 | −11.10 | −4.24 | **−6.9** | — |

- The probe numbers match the locality agent's (133.55 baseline; it got −13.1 with the static flag).
- **Ranking on this 300 s span:**
  - all spikes: markglm 136.8 > probe_l10 133.7 > probe 133.6 > markglm_l10 130.5;
  - with the flagged excess removed: probe_l10 126.6 ≈ markglm 127.5 > probe 124.2 > markglm_l10 123.6.
  - The order shuffles within about 3 nats/s, so the ranking is not robust.
- **Still pending:** flow, pca16 probe, pca16 markglm and the thr60 fits.
- **KDE was not re-decoded.** Its flat is a refit with position_std = 1e4, which is too slow on CPU in the time available; `scripts/decode_kde.py` is ready. Given (a) and (b), KDE does not gain from artifacts but is corrupted at artifact moments, so it would not overtake.

### Task 4: RS58 and j16 (no accelerometer)
**RS58 (common-mode flag and cross-shank coincidence, at least 1/3 of the other shanks with a 100 µV detection within ±0.5 ms):**
- Common-mode-flagged rows are not more non-local: P(NL) 0.42-0.49 against 0.41-0.45 at other spike rows; remote 6-7% against 6-8%.
- Coincident rows are more non-local overall (P(NL) 0.52-0.83) but not more remote while running (2-5% against 3-9%). They look like population or ripple events.
- Flagged spikes carry no excess Local evidence: 0.24-0.27 against 0.27 matched (common-mode); 0.31 against 0.28 (coincident).
- Components dominated by flagged spikes: 0-4 per fit, with zero or negative info.
- This matches the locality agent's RS58 drop test: −1.68 for flagged against −1.84 for random.

**j16 (tetrodes, no far contacts, so coincidence only):** only 10-32 flagged held-out spikes and 7 rows. Nothing detectable.

**Confidence:** low to moderate. Without a motion label, an artifact that is neither common-mode nor cross-shank could go unseen. Even so, no fit on either session shows the SFA03 signature (flagged spikes with excess place evidence or excess remote non-local calls).

### Recommendation and next tests
1. **Add an artifact-flag pass at extraction:** the common-mode far-field z score with the state-dependent noise covariance, cross-shank coincidence, and the accelerometer where one exists. Save the flags in the cache.
2. **In the benchmark, report SFA03 with flagged spikes removed at both fit and decode,** plus ±10 ms windows, always against matched random controls.
3. **Longer term, add a position-free artifact component to EM** (locality agent's design: common-mode plus gradient covariance, p_A on z, a jerk-modulated rate). Training-only removal is not enough: unexplained artifact spikes still drive remote non-local calls at decode.
4. **Decisive test, already queued:** the all-shank refit, scored as
   - "flag" against "rand0";
   - "win" against "rwinm";
   - with the matched spikes also dropped at decode (`all_flag__dropflag`, `all_win__dropkey_win`);
   - against pilot decode-only drops (`pilot__dropflag`, `pilot__dropkey_win`, `pilot__droprand0`).

   Each 14-shank refit is about 15-25 min on 4 CPU cores.

Scripts: `cm_state.py`, `analyze_cm.py`, `coinc.py`, `audit_fits.py`, `postsum_audit.py`, `jerk_place.py`, `make_drops.py`, `make_rwinm.py`, `refit_shanks.py`, `decode_arms.py` / `decode_arms2.py`, `decode_arms_lib.py`, `decode_kde.py`, `comp_audit.py`, `analyze_decodes.py`, `t3_table.py`, `figs.py` (all in `/cumulus/edeno/lowocc/benchmark/priors/artifact_audit/scripts/`). Figures were not generated yet because of the outage.

---

## Appendix

Final tables, produced after the report by `scripts/analyze_decodes.py` and `scripts/t3_table.py` (2026-12-04)

```text
tag__arm                           drop    info  Local   Lrun  cov95   err         art       art12       spike      ripple  still   P(NL)/remote
all_flag__dropflag                 1447  116.04  76.00 137.38  0.877  8.31 0.939/0.212 0.935/0.299 0.374/0.074 0.885/0.668  0.168
all_flag__none                        0  122.98  77.14 140.69  0.875  8.36 0.968/0.480 0.961/0.507 0.375/0.075 0.885/0.668  0.168
all_rand0__none                       0  125.64  79.73 146.06  0.875  8.73 0.966/0.451 0.954/0.473 0.350/0.078 0.873/0.693  0.157
all_rwinm__none                       0  122.26  75.22 140.58  0.879  8.42 0.972/0.338 0.965/0.396 0.377/0.074 0.885/0.707  0.166
all_win__dropkey_win               5994  105.17  71.34 128.57  0.890  8.12 0.042/0.002 0.147/0.046 0.369/0.068 0.877/0.713  0.168
all_win__none                         0  115.11  71.18 130.32  0.884  8.06 0.961/0.623 0.955/0.615 0.378/0.071 0.878/0.713  0.171
pilot__dropflag                    1447  115.50  74.95 137.85  0.872  8.31 0.934/0.218 0.932/0.299 0.370/0.071 0.874/0.692  0.167
pilot__dropkey_win                 5994  106.29  72.37 130.44  0.877  8.45 0.029/0.002 0.138/0.055 0.361/0.071 0.872/0.692  0.163
pilot__droprand0                   1447  121.99  76.24 141.01  0.872  8.39 0.964/0.461 0.955/0.475 0.368/0.072 0.871/0.693  0.167
pilot__none                           0  124.45  76.85 142.98  0.871  8.34 0.965/0.478 0.957/0.484 0.371/0.073 0.874/0.692  0.168
s023_base__none                       0  124.45  76.85 142.98  0.871  8.34 0.965/0.478 0.957/0.484 0.371/0.073 0.874/0.692  0.168
s023_flag__none                       0  122.55  76.00 139.97  0.872  8.40 0.966/0.482 0.960/0.497 0.372/0.073 0.877/0.667  0.171
s023_rand0__none                      0  127.04  80.06 147.66  0.874  8.59 0.965/0.478 0.954/0.488 0.349/0.074 0.870/0.694  0.161
s023_rand1__none                      0  127.07  78.75 144.26  0.871  8.52 0.967/0.390 0.959/0.436 0.369/0.075 0.879/0.691  0.165
s023_rwin0__none                      0  125.82  78.98 144.53  0.877  8.36 0.963/0.430 0.955/0.467 0.357/0.072 0.873/0.687  0.162
s023_rwinm__none                      0  123.18  76.45 141.78  0.874  8.31 0.972/0.354 0.963/0.401 0.371/0.071 0.877/0.688  0.165
s023_win__none                        0  117.67  72.63 133.26  0.879  8.35 0.962/0.637 0.958/0.628 0.374/0.072 0.875/0.697  0.171
rows: art 477, art12 766, spike 141894, ripple 950, still 191727
cell                        info   dflag   drand  excess excess%    Lrun  dLflag  dLrand  cov95   dcov   drop
thr100_amp_markglm        136.83  -14.15   -4.84   -9.31    -6.8  171.19   -8.04   -4.01  0.880 +0.000    919
thr100_amp_markglm_l10    130.47  -11.10   -4.24   -6.87    -5.3  177.42   -8.35   -4.12  0.892 +0.002    919
thr100_amp_probe          133.55  -13.94   -4.56   -9.38    -7.0  158.46   -8.63   -3.86  0.853 +0.001    919
thr100_amp_probe_l10      133.70  -11.43   -4.32   -7.11    -5.3  183.44   -8.93   -4.12  0.867 -0.000    919
thr100_pca16_flow         142.32  -13.04   -4.73   -8.31    -5.8  176.38   -8.06   -4.16  0.853 +0.002    919
thr100_pca16_markglm      142.48  -13.63   -4.79   -8.84    -6.2  175.89   -8.27   -4.04  0.865 +0.002    919
thr100_pca16_probe        142.87  -13.67   -4.80   -8.87    -6.2  178.30   -8.47   -4.27  0.858 +0.001    919
thr60_amp_markglm         364.81  -20.44   -4.66  -15.78    -4.3  327.82   -9.38   -3.54  0.699 +0.001   2139
thr60_amp_probe           453.64  -24.44   -4.90  -19.54    -4.3  397.24  -10.99   -4.07  0.534 +0.000   2139
thr60_amp_probe_l10       467.24  -23.07   -4.68  -18.39    -3.9  439.03  -12.15   -4.18  0.569 -0.000   2139
thr60_pca16_flow          436.82  -20.26   -5.04  -15.22    -3.5  435.59   -8.97   -4.24  0.667 +0.001   2139
thr100 rank all spikes:    pca16_probe > pca16_markglm > pca16_flow > amp_markglm > amp_probe_l10 > amp_probe > amp_markglm_l10
thr100 rank flagged gone:  pca16_flow > pca16_probe > pca16_markglm > amp_markglm > amp_probe_l10 > amp_probe > amp_markglm_l10
thr60 rank all spikes:    amp_probe_l10 > amp_probe > pca16_flow > amp_markglm
thr60 rank flagged gone:  amp_probe_l10 > amp_probe > pca16_flow > amp_markglm
```
