# local_features: what it costs to use contact-local waveform features instead of pca16

Folder: `/cumulus/edeno/lowocc/benchmark/priors/local_features/` (breeze). Rule: `RULE.md`, written 2026-12-08
19:54 PST before any local-feature fit was scored, and not edited since. Tables: `out/RESULTS_DRAFT.md` (scripted),
`out/tables_<ds>_f0.md`. Status and resume command: `STATUS.md`. All numbers are fold 0, 60 uV, probe_l10 K=64,
common-events scores (probe_l10 judge, both split directions summed, nats/s, 10 s block bootstrap 95% CI) unless
stated.

## Verdict

**NO: contact-local features should not replace pca16 as the default, at any k (1, 2 or 3).** Every dense arm fails
the pre-stated rule on (b) robustness and (c) content on both sessions, and on (a) clean cost on SFA03.

The local-supports arm (k=2, `locbls`) is secondary under the rule and still fitting; it cannot change the dense verdict.

- **Robustness is not a reason to switch.** pca16 cannot drop a contact exactly (every contact spans all 16
  dimensions). But a cheap approximate projection is enough: remove the pca16 directions in which the bad
  contact's own noise exceeds 1% of the feature noise (tau = 0.01; 4–12 of 16 dimensions kept for a peak contact;
  no refit). With a dead or 4x-noisy contact on every decoder shank, that repair loses only −0.2 nats/s of identity
  while running and −2.4 to −2.6 of rate-adjusted full on RS58, against −287 to −347 identity running unrepaired.
  Exact marginalisation of local features loses about the same: the paired loss differences
  (local − pca16 tau = 0.01) have CIs that include 0 for identity running for every arm on both sessions.
- **What locality costs depends on the session, and the deciding scores disagree with own-flat information.**
  On RS58, per-contact marks beat pca16 (k=1 and k=2: identity running about +8, rate-adjusted full +3 to +4.5).
  On SFA03 they lose a lot (identity running −24 to −40, rate-adjusted full −13 to −23), and the loss grows with k.
  Own-flat information rises with k on both sessions (it does not decide).
- **They also move non-local content more than a refit does**: 46–86 supported non-local events lost on RS58
  against 29 for churn (pca16 K=128 vs K=64), 64–85 on SFA03 against 41.

## 1. How bad pca16 is for dropping a contact

`scripts/pca16_span.py`; `out/pca16_span_{rs58,sfa03}_f0.json`. The pca16 map was recomputed from the clips
(reproduces the stored features to <= 3e-6 and their noise covariance to 1e-12 relative).

- **Rank:** the 28 rows of every contact span all 16 pca16 dimensions (all 335 RS58 and 441 SFA03 contacts). Exact
  marginalisation of any contact therefore leaves 0 mark dimensions: the shank keeps only its count.
- **Shares** (median [min, max] over shanks; whitened pca16 space, feature noise = 1 in every direction):

| session | contact | own-noise share | dirs with own noise > 1% | > 10% | own-signal share |
|---|---|---|---|---|---|
| RS58 | peak (most detections) | 0.59 [0.17, 1.17] | 10 [4, 13] | 8 [3, 12] | 0.48 [0.11, 0.93] |
| RS58 | typical (median count) | 0.003 [0.001, 0.056] | 1 [0, 7] | 0 [0, 2] | 0.000 [0, 0.013] |
| SFA03 | peak | 0.40 [0.12, 1.41] | 9 [3, 12] | 7 [2, 12] | 0.32 [0.03, 0.95] |
| SFA03 | typical | 0.016 [0.001, 0.10] | 3 [0, 6] | 1 [0, 4] | 0.002 [0, 0.03] |

  (A share can exceed 1: cross-contact noise covariances are partly negative, so one contact's own contribution can
  exceed the total.)
- **Information left after dropping one contact from every decoder shank** (paired vs the clean pca16 decode;
  identity running / rate-adjusted full):
  - exact (0 dims), RS58: −124.5 [−148.9, −101.8] / −77.3 [−91.3, −63.8] (peak or typical: both leave 0 dims);
    SFA03 about −102 / −57 (paired against loc k=2, whose own drop loss is about 0).
  - tau = 0.01 projection, RS58 peak contact: −0.19 [−2.75, +2.40] / −2.39 [−4.87, −0.10]; typical contact:
    −1.67 [−3.62, −0.09] / −0.48 [−1.28, +0.14]. SFA03: within 0.5 / 0.6 of loc k=2's exact drop (CIs include 0).
- Reading (inferred): neighbouring contacts carry the same units, so removing the few directions a contact dominates
  costs almost nothing, even though exact removal costs everything.

## 2. Contact-local features: what locality costs

**Features** (`scripts/make_local_features.py`): k temporal PCs per contact, one 28-sample basis per shank =
noise-whitened temporal PCA pooled over the shank's contacts (generalized eigenvectors of the pooled training-clip
covariance against the pooled measured temporal noise, noise directions kept above max(1e-3 x max, C uV^2): about 15
of 28), unit-norm vectors, so features are in uV; fitted on training spikes only; noise covariance propagated exactly
from the measured cov_st. Feature columns c*k .. c*k+k−1 belong to contact c, so dropping a contact is exact.
Median noise SD per feature 7–15 uV, median training SD 9–20 uV. Simulation check (`scripts/check_features.py`):
on 200k clips of pure measured noise the empirical feature covariance matches the propagated one to <= 0.6%, and
perturbing one contact changes only its k columns. Fits: dense full covariance (contact_positions None), K=64,
`pr275_emcost` snapshot, 100 EM iterations.

**Arm − pca16 K=64** (identity running / rate-adjusted full; raw full and count for context):

| session | arm | identity running | rate-adjusted full | raw full | count | (a) |
|---|---|---|---|---|---|---|
| RS58 | pca16 K=128 (capacity reference) | +2.75 [−0.76, +6.26] | +3.34 [+1.29, +5.41] | +3.46 | +0.01 | |
| RS58 | amp (stored, detection sample) | +7.70 [+2.68, +12.02] | +4.39 [+1.27, +7.45] | +1.40 | −3.77 | yes |
| RS58 | loc k=1 (31 D) | +7.76 [+3.64, +11.86] | +4.52 [+1.78, +7.46] | +1.81 | −3.48 | yes |
| RS58 | loc k=2 (62 D) | +8.35 [+4.40, +12.19] | +3.19 [+0.50, +5.80] | +1.85 | −2.15 | yes |
| RS58 | loc k=3 (93 D) | +4.23 [−0.44, +8.35] | +1.53 [−0.75, +3.69] | +1.35 | −1.13 | yes |
| SFA03 | pca16 K=128 | +3.41 [+1.45, +5.27] | +3.20 [+2.16, +4.23] | +3.02 | +0.34 | |
| SFA03 | amp | −22.77 [−29.10, −16.35] | −13.90 [−19.68, −8.19] | −15.98 | −0.57 | no |
| SFA03 | loc k=1 | −23.88 [−32.75, −15.60] | −12.57 [−18.27, −7.53] | −13.86 | +1.14 | no |
| SFA03 | loc k=2 | −35.46 [−46.72, −25.31] | −19.41 [−27.24, −12.33] | −21.01 | +1.13 | no |
| SFA03 | loc k=3 | −39.92 [−50.69, −30.85] | −23.02 [−30.79, −15.69] | −23.78 | +2.04 | no |

*Local supports (k=2, `locbls`): fit still running at the time of writing (RS58 started 00:05 PST Dec 9, CPU-bound, about 8 h projected; SFA03 after it). This section is updated when it finishes.*

**Fits** (reported, never decide):

| session | arm | fit s | own-flat info | Local running | cov95 running | MAP err running (cm) |
|---|---|---|---|---|---|---|
| RS58 | pca16 (stored, pr275) | 2873 | 727.7 | 739.9 | 0.594 | 5.94 |
| RS58 | amp (stored) | 3006 | 650.9 | 688.2 | 0.633 | 5.88 |
| RS58 | loc k=1 | 1289 | 675.4 | 712.4 | 0.623 | 5.90 |
| RS58 | loc k=2 | 1966 | 790.9 | 827.6 | 0.586 | 5.81 |
| RS58 | loc k=3 | 2472 | 851.8 | 872.9 | 0.566 | 5.90 |
| SFA03 | pca16 (stored) | 4790 | 412.1 | 395.9 | 0.716 | 7.25 |
| SFA03 | amp (stored) | 4872 | 454.5 | 414.0 | 0.619 | 8.02 |
| SFA03 | loc k=1 | 1726 | 401.0 | 379.6 | 0.642 | 8.37 |
| SFA03 | loc k=2 | 2725 | 459.5 | 408.9 | 0.600 | 8.36 |
| SFA03 | loc k=3 | 3594 | 491.1 | 425.1 | 0.585 | 8.09 |

(Fit times of the stored fits are on the older pr275 snapshot, about 2.8x slower; not comparable with the loc fits.)

**Measured:** on SFA03 every per-contact arm has lower running coverage than pca16 (0.585–0.642 vs 0.716) and a
worse running MAP error (8.1–8.4 vs 7.25 cm), and loc k=2 has components at 8.2 kHz on sg4 and 5.6 kHz on sg15
(pca16: 0.7 kHz). **Inferred, not tested:** per-contact marks let SFA03's busiest shanks build very-high-rate,
overconfident components that pca16's cross-contact whitened PCA avoids; capacity (64–96-D marks at K=64) may add
to it. On RS58 the gain of k=1/k=2 over pca16 is larger than pca16's own K=128 gain.

**Content** (supported non-local events of the pca16 K=64 clean decode lost by the arm; churn = pca16 K=128):

| session | supported events | churn | amp | k=1 | k=2 | k=3 |
|---|---|---|---|---|---|---|
| RS58 | 610 | 29 | 86 | 80 | 50 | 46 |
| SFA03 | 557 | 41 | 77 | 85 | 73 | 64 |

Non-local MAPs land in the same bin as pca16's in 34–36% (RS58) and 20% (SFA03) of jointly non-local bins, against
49% / 43% for churn.

## 3. Robustness to one corrupted contact

`scripts/robdecode_lf.py` (a generalization of `circuits/scripts/robdecode2.py`). The peak contact of every decoder
shank is corrupted over the decode span **in the clip**, and the corruption is propagated through each feature map,
with the same draws for every arm: noise x4 = + N(0, 15 Sigma_cc) (that contact's measured 28 x 28 noise block);
dead = 0.1 x N(0, Sigma_cc). The contact is known (oracle flag). Repairs: local arms = exact marginalisation (drop the
contact's columns; this equals "drop the contact on clean data" exactly, verified on amplitudes over the full spans);
pca16 = tau projection (each component marginalised exactly onto the kept subspace; the No-Spike reference refitted
there by the package rule, an approximation) or exact 0-dim marginal. Loss = corrupted − own clean.

RS58, pca16 (identity running / rate-adjusted full):

| repair | noise x4 | dead |
|---|---|---|
| none | −346.9 [−383.3, −310.4] / −238.4 [−259.1, −218.6] | −287.1 [−322.8, −255.9] / −182.8 [−206.3, −162.0] |
| exact (0 dims) | −124.5 / −77.3 | −124.5 / −77.3 |
| tau = 0.01 | −0.15 [−2.91, +2.54] / −2.62 [−5.17, −0.22] | −0.23 [−2.84, +2.39] / −2.42 [−4.92, −0.13] |

Loss difference, local arm (exact) − pca16 (tau = 0.01); positive = the local arm loses less; rule (b) needs both
CIs above 0 for both corruptions:

| session | arm | noise x4 | dead | (b) |
|---|---|---|---|---|
| RS58 | amp | −2.74 [−5.70, +0.55] / +0.60 [−1.62, +2.98] | −2.66 [−5.54, +0.51] / +0.40 [−1.72, +2.68] | no |
| RS58 | k=1 | −0.91 [−3.65, +2.16] / +1.33 [−0.82, +3.77] | −0.83 [−3.48, +2.16] / +1.14 [−0.96, +3.48] | no |
| RS58 | k=2 | +0.71 [−2.13, +3.31] / +2.54 [+0.19, +5.05] | +0.79 [−1.83, +3.23] / +2.35 [+0.04, +4.76] | no |
| RS58 | k=3 | −0.24 [−2.89, +2.44] / +2.13 [−0.24, +4.80] | −0.16 [−2.61, +2.42] / +1.94 [−0.36, +4.56] | no |
| SFA03 | amp | −1.07 [−3.63, +2.06] / −0.37 [−1.62, +1.08] | −1.08 [−3.70, +2.11] / −0.38 [−1.68, +1.13] | no |
| SFA03 | k=1 | −1.88 [−4.99, +1.16] / −0.81 [−2.42, +0.70] | −1.89 [−5.06, +1.28] / −0.82 [−2.43, +0.72] | no |
| SFA03 | k=2 | +0.48 [−2.14, +3.49] / +0.62 [−0.56, +1.95] | +0.47 [−2.27, +3.56] / +0.61 [−0.58, +1.98] | no |
| SFA03 | k=3 | +0.13 [−2.61, +3.22] / +0.62 [−0.75, +1.98] | +0.12 [−2.69, +3.35] / +0.61 [−0.76, +2.02] | no |

Unrepaired, a local arm is as fragile as pca16 (RS58 alt_AB, overall identity under noise x4: loc k=2 −108 nats/s,
pca16 −98): a fault only stays local once it is integrated out. The flag here is an oracle; the circuits study found
the position-free flag rule, not marginalisation, to be the weak point.

## Rule applied (RULE.md)

| arm | (a) RS58 | (a) SFA03 | (b) RS58 | (b) SFA03 | (c) RS58 | (c) SFA03 | verdict |
|---|---|---|---|---|---|---|---|
| amp | yes | no | no | no | no | no | NO |
| loc k=1 | yes | no | no | no | no | no | NO |
| loc k=2 | yes | no | no | no | no | no | NO |
| loc k=3 | yes | no | no | no | no | no | NO |

Folds 2/4 were not fitted: the rule fits them only if fold 0 passes.

## Checks and reproduction

- The pca16 K=64 clean decode reproduces the stored checks2 per-row rate-adjusted scores to <= 1.5e-4 per row and
  <= 1.4e-5 nats/s in total, on both sessions and directions.
- Rebuilt mixtures vs stored: <= 4e-3 nats per spike. Projected marginals vs scipy: <= 4e-11. The 0-dim emulation
  gives every component and the reference the same density (difference 0).
- Features recomputed from clips match each fit's marks: pca16 <= 2e-5, local <= 2.4e-4 uV, amp within float16
  rounding of the clips.

## Resources

GPU: one breeze GPU at a time via the lock protocol; dense fits 1,289–3,594 s each (6 fits, about 4.5 GPU-h with
predict and flat), plus the local-supports fits (running). Per EM iteration k=3 costs about 4.5x pca16; local supports (k=2) took 2x a dense k=3 fit for the same 3 EM
iterations in the smoke test, and the full fit runs CPU-bound (GPU idle). CPU: cores 36–39, nice 19 / ionice idle; decodes took 1–13 min per condition depending on contention with
fit initialization (which runs on the CPU). Host RAM: the SFA03 k=3 fit peaked at 107.7 GB, above the ~100 GB
guideline; RS58 local supports at 35 GB after 3 h.

## What would be worth doing next (not done)

- For robustness with pca16: a position-free flag rule plus the tau projection (cheap, no refit). The projection
  should be tested with flagged (not oracle) contacts.
- The SFA03 loss of every per-contact arm, and RS58's gain, are unexplained; per-shank decodes and a look at the
  multi-kHz components on SFA03 sg4 / sg15 would say whether it is capacity, artifacts or overconfidence.
