# local_features: interim AGENT_REPORT (written locally on 2026-12-09 ~02:20 PST while the VPN to breeze was down)

Copy this file to `/cumulus/edeno/lowocc/benchmark/priors/local_features/AGENT_REPORT.md` when breeze is reachable.
Status: fold 0 complete for pca16 (K=64, K=128), amp and loc k=2 (dense), on both sessions. Still running on breeze
when the connection dropped (23:30 PST): loc k=3 decodes, then loc k=1 fits and decodes, then loc k=2 with local
supports. The runner (`run_all.sh`, tmux `local_features`) keeps going without me. The tables update themselves:
`out/tables_<ds>_f0.md` and `out/RESULTS_DRAFT.md` at the end.

## Verdict so far (rule in RULE.md, written before scoring)

**NO, for loc k=2 and for amplitudes.** Contact-local features should not replace pca16 as the default to gain
robustness. A simple approximate projection of pca16 is about as robust as exact marginalisation of local features.
- (b) robustness fails on both sessions. With one dead or 4x-noisy contact per decoder shank, pca16 loses 287 to 347
  nats/s of identity while running if nothing is done. Projecting out the pca16 directions where that contact's own
  noise exceeds 1% of the feature noise (tau = 0.01) brings the loss to −0.2 (identity running) and −2.4 to −2.6
  (rate-adjusted full) nats/s on RS58. Exact marginalisation of loc k=2 loses about 0. The paired differences
  include 0 for identity running.
- (a) clean cost depends on the session. On RS58, per-contact features beat pca16 (loc k=2: identity running +8.4,
  rate-adjusted full +3.2). On SFA03 they lose a lot (−35.5 and −19.4). Amplitudes show the same pattern.
- (c) content fails on both sessions. loc k=2 loses 50 / 73 supported non-local events. Churn (pca16 K=128 vs K=64)
  loses 29 / 41.
- k=1 and k=3 and the local-support variant were not all scored when the connection dropped (see Pending).

## 1. How bad is pca16 for dropping a contact (measured, no decoder)

`scripts/pca16_span.py`, out `out/pca16_span_{rs58,sfa03}_f0.json`. The pca16 map was recomputed from the clips. It
reproduces the stored features to <= 3e-6 and the stored noise to 1e-12 relative.

- **Every contact moves all 16 pca16 dimensions.** The rank is 16 for all 335 RS58 and 441 SFA03 contacts. So
  exactly integrating out any single contact leaves 0 mark dimensions. That shank then keeps only its spike count.
- **The peak contact dominates pca16; a typical contact barely touches it.** Median [min, max] over shanks:

| session | contact | own-noise share of pca16 noise | whitened dirs where own noise > 1% | > 10% | own signal share |
|---|---|---|---|---|---|
| RS58 | peak (most detections) | 0.59 [0.17, 1.17] | 10 [4, 13] | 8 [3, 12] | 0.48 [0.11, 0.93] |
| RS58 | typical (median count) | 0.003 [0.001, 0.056] | 1 [0, 7] | 0 [0, 2] | 0.000 [0, 0.013] |
| SFA03 | peak | 0.40 [0.12, 1.41] | 9 [3, 12] | 7 [2, 12] | 0.32 [0.03, 0.95] |
| SFA03 | typical | 0.016 [0.001, 0.10] | 3 [0, 6] | 1 [0, 4] | 0.002 [0, 0.03] |

  (A share can exceed 1 because cross-contact noise covariances are negative in places.)
- **What is left after dropping one contact from every decoder shank.** These are common-events scores, paired with
  the clean pca16 decode, fold 0, both directions, 95% CI. Numbers are identity while running / rate-adjusted full:
  - RS58, exact (0 dims left): −124.5 [−148.9, −101.8] / −77.3 [−91.3, −63.8]. This is the same for the peak and
    the typical contact, since both leave 0 dims.
  - RS58, tau = 0.01 projection, peak contact (4–12 dims left): −0.19 [−2.75, +2.40] / −2.39 [−4.87, −0.10].
  - RS58, tau = 0.01 projection, typical contact (12–16 dims left): −1.67 [−3.62, −0.09] / −0.48 [−1.28, +0.14].
  - SFA03: the same pattern. The exact drop is about −102 / −57; this is the paired difference against loc k=2,
    whose own drop loss is about 0. The tau = 0.01 projection costs within 0.5 / 0.6 of loc k=2's exact drop, with
    CIs that include 0.
- **Reading.** pca16 cannot drop a contact exactly. Dropping the few directions that contact dominates costs almost
  nothing, because neighbouring contacts carry the same units.

## 2. Contact-local features and what locality costs (fold 0, 60 uV, probe_l10 K=64)

**Features** (`scripts/make_local_features.py`): k temporal PCs per contact, with one 28-sample basis per shank.
- The basis is the noise-whitened temporal PCA pooled over contacts: the generalized eigenvectors of the pooled
  training-clip covariance against the pooled measured temporal noise. Only noise directions above
  max(1e-3 x max, C uV^2) are kept, which is the extraction's rule; about 15 of 28 are kept.
- Each basis vector has unit norm, so features are in uV. The noise covariance is propagated exactly from cov_st.
- A simulation check passed: on 200k pure-noise clips, the empirical feature covariance matched the propagated one
  to <= 0.6%, and perturbing one contact changed only its k columns.
- Median noise SD per feature is 7–15 uV, and the median training SD is 9–20 uV.

**Scores:** common events, arm − pca16 K=64, both directions, nats/s, 95% CI. The pca16 clean decode reproduces
the stored checks2 per-row rate-adjusted score to <= 1.5e-4 per row and 1.4e-5 nats/s in total.

| session | arm | identity running | rate-adjusted full | raw full | count |
|---|---|---|---|---|---|
| RS58 | pca16 K=128 (capacity reference) | +2.75 [−0.76, +6.26] | +3.34 [+1.29, +5.41] | +3.46 | +0.01 |
| RS58 | amp (k=1 at detection sample; stored fit) | +7.70 [+2.68, +12.02] | +4.39 [+1.27, +7.45] | +1.40 | −3.77 |
| RS58 | loc k=2 (62-64 D) | +8.35 [+4.40, +12.19] | +3.19 [+0.50, +5.80] | +1.85 | −2.15 |
| SFA03 | pca16 K=128 | +3.41 [+1.45, +5.27] | +3.20 [+2.16, +4.23] | +3.02 | +0.34 |
| SFA03 | amp | −22.77 [−29.10, −16.35] | −13.90 [−19.68, −8.19] | −15.98 | −0.57 |
| SFA03 | loc k=2 | −35.46 [−46.72, −25.31] | −19.41 [−27.24, −12.33] | −21.01 | +1.13 |

**Content** (supported non-local events of the pca16 K=64 decode that are lost):

| session | churn (K=128) | amp | loc k=2 |
|---|---|---|---|
| RS58 (610 supported) | 29 | 86 | 50 |
| SFA03 (557 supported) | 41 | 77 | 73 |

**Fit summaries** (reported, not deciding):
- RS58 loc k=2: own-flat information 790.9 (pca16 727.7), cov95 running 0.586 (0.594), MAP error 5.8 cm (5.9).
- RS58 loc k=3: own-flat 851.8, cov95 0.566, MAP error 5.9 cm.
- SFA03 loc k=2: own-flat 459.5 (pca16 412.1), but cov95 0.600 (0.716) and MAP error 8.4 cm (7.2). The largest
  rates are 8.2 kHz on sg4 and 5.6 kHz on sg15, against 0.7 kHz for pca16; amplitudes give 3.4 kHz on sg4.
- SFA03 loc k=3: own-flat 491.1, cov95 0.585, MAP error 8.1 cm.
- So own-flat information rises with k while the common-events scores fall on SFA03.

**Inferred, not tested:** per-contact features let SFA03's busiest shanks build very-high-rate components, and the
posterior becomes overconfident (lower coverage). pca16's cross-contact whitened PCA avoids this. Capacity may play a
part: 64-D marks at K=64.

## 3. Robustness to one corrupted contact (fold 0, oracle flag, peak contact of every decoder shank)

`scripts/robdecode_lf.py`.
- The corruption is applied to the clip and propagated through each feature map. The same draws are used for every
  arm. Noise x4 adds N(0, 15 Sigma_cc); dead sets the clip to 0.1 x N(0, Sigma_cc).
- Exact marginalisation of a local arm drops its columns. It is identical to "drop the contact on clean data"; this
  was checked on amplitudes over the full spans and matched to every printed digit.
- Loss is the corrupted decode minus the arm's own clean decode. The table gives identity running / rate-adjusted
  full in nats/s.

| session | arm, repair | noise x4 | dead |
|---|---|---|---|
| RS58 | pca16, none | −346.9 [−383.3, −310.4] / −238.4 [−259.1, −218.6] | −287.1 [−322.8, −255.9] / −182.8 [−206.3, −162.0] |
| RS58 | pca16, exact (0 dims) | −124.5 / −77.3 | −124.5 / −77.3 |
| RS58 | pca16, tau = 0.01 | −0.15 [−2.91, +2.54] / −2.62 [−5.17, −0.22] | −0.23 [−2.84, +2.39] / −2.42 [−4.92, −0.13] |
| RS58 | loc k=2, exact | loss − pca16 tau loss = +0.71 [−2.13, +3.31] / +2.54 [+0.19, +5.05] | +0.79 [−1.83, +3.23] / +2.35 [+0.04, +4.76] |
| RS58 | amp, exact | −2.88 [−4.30, −1.57] / −2.02 [−3.11, −1.05]; vs pca16 tau: −2.74 [−5.70, +0.55] / +0.60 | same |
| SFA03 | loc k=2, exact vs pca16 tau = 0.01 | +0.48 [−2.14, +3.49] / +0.62 [−0.56, +1.95] | +0.47 [−2.27, +3.56] / +0.61 [−0.58, +1.98] |
| SFA03 | loc k=2 vs pca16 unrepaired | +162.4 / +106.7 | +199.7 / +163.7 |

- Unrepaired loc k=2 is as fragile as pca16. For example, the RS58 alt_AB direction alone loses 108 nats/s of
  overall identity under noise x4, against 98 for pca16. A fault in a local feature does not stay local unless it
  is integrated out.
- The flag was an oracle. The probabilistic-circuits work found that the flag rule, not marginalisation, is the
  weak point.

## What was built

All of it is in `/cumulus/edeno/lowocc/benchmark/priors/local_features/`:
- `scripts/pca16_span.py`: question 1.
- `scripts/make_local_features.py` and `scripts/check_features.py`: the features and their simulation check.
- `scripts/evaluate_lf.py`: `pilot/evaluate2.py` plus `--local-supports`.
- `scripts/robdecode_lf.py`: a generalization of `circuits/robdecode2.py` to linear clip features, with pca16
  projections, an exact zero-dimensional marginal, the mark reference refitted on projected marks, and resume.
- `scripts/compare_lf.py`: tables.
- `scripts/make_results.py`: writes `out/RESULTS_DRAFT.md`.
- `scripts/gpu_run.sh`: one-GPU lock wrapper.
- `scripts/gpu_track.sh` and `scripts/cpu_track_v3.sh`: the two tracks.
- `run_all.sh`, `RULE.md`, `STATUS.md`.

**Checks:**
- The rebuilt mixtures match the stored ones to <= 4e-3 nats per spike.
- Projected marginals match scipy to <= 4e-11.
- The zero-dimensional emulation has component and reference densities equal to 0 difference.
- Recomputed features match the fit's marks: pca16 to <= 2e-5, local to <= 2.4e-4 uV, amp to float16 rounding.

## Resources

- GPU: fits ran one at a time on one breeze GPU. Fit times were RS58 loc k=2 1,966 s, SFA03 loc k=2 2,725 s, RS58 loc
  k=3 2,472 s and SFA03 loc k=3 3,594 s, about 3.6 GPU-h with predict and flat.
- Still queued: loc k=1 on both sessions (k=1 RS58 was fitting at the disconnect) and loc k=2 with local supports
  on both, about 5 GPU-h estimated. Per EM iteration, k=3 costs about 4.5x a pca16 fit, and local supports about
  2x dense.
- CPU: 4 cores (36–39), nice 19 / ionice idle. Decodes took 1.5–13 minutes per condition depending on contention
  with fit initialisation.
- **Caveat:** the SFA03 k=3 fit peaked at 107.7 GB RSS, above the ~100 GB guideline.

## Pending (runner continues) and next

- Pending: loc k=3 decodes (RS58 alt_AB clean only seen: overall identity +0.8 nats/s vs pca16 in that direction,
  not a deciding number), loc k=1, and loc k=2 with local supports. RESULTS_DRAFT.md applies the rule to all arms
  when the CPU track finishes.
- Folds 2/4 are not fitted, because fold 0 fails the rule.
- Worth doing if the user wants local features anyway:
  - Find out why per-contact marks lose on SFA03. Use per-shank decodes and inspect the 8 kHz components on sg4
    and sg15.
  - Test K=128 for loc k=2 on SFA03 (capacity).
- For robustness with pca16: build a position-free flag rule plus the tau projection. The projection is cheap and
  needs no refit.
