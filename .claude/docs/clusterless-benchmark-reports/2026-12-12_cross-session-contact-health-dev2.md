# Cross-session contact health, development round 2: presence and change tests, a new frozen stage-1 rule

**Date:** 2026-12-12. **Compute:** CPU only on breeze; no GPU was used in this round. Track H stays at 1.50 GPU-h,
all from stage 0.

**Follows:** `2026-12-12_cross-session-contact-health-stage0.md`. On 2026-12-12 the user decided, as recorded in
STUDY.md:
- the α-quantile separation gate failed;
- joint refits are the method for any later stage 2;
- stage 1 is not run as frozen. Development resumes, CPU only, on RS58, SFA03, Lily and CH105, and ends with a
  new frozen stage-1 rule.

**Server folder:** `/cumulus/edeno/lowocc/benchmark/learned/contact_health/`.
- **New rule:** `RULE_stage1_v2.md`, sha256 9b53119d…, frozen 2026-12-12 19:24:15 PST. The hash and time are in
  `RULE_stage1_v2.md.sha256`, and the scripts' hashes in `SCRIPTS_v2.sha256`.
- **Old rule:** Amendment 1 is appended to `RULE.md`, which points to the new rule. The original hash 01f48921…
  still verifies on the text up to the amendments line.

## Verdict

**The new rule is a development candidate, not a pass.** It reaches every stage-1 threshold on the development
sessions it was chosen on (figures are strict stream-fold hits):

| case | development result | stage-1 bar |
|---|---|---|
| dead k=1, onset (s) | 75/75 | ≥ 90% |
| dead k=1, onset (m) | 70/75 = 93% | ≥ 90% |
| dead k=2, onset (s) | 72/75 = 96% | ≥ 80% |
| dead k=2, onset (m) | 62/75 = 83% | ≥ 80% |
| noisy 4×, both onsets | 75/75 | ≥ 90% |
| clean flags, probe26 | 0.33% | ≤ 1% per class |
| clean flags, probe40 | 0.35% | ≤ 1% per class |
| clean flags, tetrodes | 0% | ≤ 1% per class |
| good-contact flags under corruption | ≤ 1.0% | ≤ 2% |

Margins are thin in three places:
- **Dead k=2 at (m)** is 83% on the development probes. On Lily, which was not used to choose the point, it is
  77% (80.5% with Lily included).
- **Lily misses dead k=1** on one isolated contact in every fold: 88% strict at both onsets, against 90%.
- **The clean rate depends on the pool.** Chosen without SFA03, the rule false-flags 2.1% of SFA03's clean
  contact-folds, and 7.5% on its 40 µm shanks. SFA03 has many persistent low-signal and copying contacts.

**Tetrodes** (CH105, development only, not used for the choice): dead k=1 111/111 at both onsets, dead k=2 91/96
(s) and 89/96 (m), noisy 4× 111/111, clean 0/429.

Stage 1 is not started. Its cost is in section 5.

## 1. What was missing and what was added

The v1 rule (bracketed gain b < 0.05, noise ratio outside [1/2, 2]) missed three things. Each fix uses a new
statistic, computed by `scripts/chlib2.py` and `scripts/stats2.py` into `out/stats2/`.

1. **Shank-end contacts, and sparse contacts in 300 s decode spans.**
   - **Why v1 missed them:** b needs both side neighbours large. Shank ends never have that, and sparse decode
     spans had 0–6 such spikes.
   - **Fix:** presence statistics that need only one large neighbour. Over spikes with some side neighbour
     ≤ −4 σ_ref:
     - g_u = median of a_c / a_j*, where j* is the most negative side neighbour on that spike;
     - e_u = median(a_c²) / (0.4549 σ_c²) − 1.
   - **Result:** dead contacts sit at |g_u| ≤ 0.03, with 126 to 400+ such spikes even in 300 s decode spans.
   - **Watch:** e_u is less clean than g_u. A dead contact's e_u ran −0.27 to +0.31, not ≈ 0, so the rule leans on
     g and uses e only as a loose second condition (e < 1).
2. **Onset (m): training spans that are half healthy, half dead.**
   - **Fix:** the selected spikes, in time order, are split into up to 8 blocks of 100. A change is ≥ 2
     consecutive dead-like blocks (|g| < 0.10, e < 1) plus ≥ 2 blocks where the contact worked (|g| ≥ 0.2).
   - **Example:** on RS58 s6 c3 at (m), the blocks read g 1.18, 1.22, 1.23, 0.33, −0.04, −0.03, −0.02, 0.04.
3. **A presence-only test false-flags real but odd contacts.**
   - **What happened:** in v3 (`calib3.py`), the strictest point flagged 28/267 clean SFA03 probe40 contact-folds.
   - **What those contacts are:** persistent low-signal contacts such as SFA03 s12 c3/c5/c29 and s13
     c10/c12/c18/c26/c28.
     - With one neighbour large they read almost nothing (g_u 0.00–0.08, e_u 0.3–0.9).
     - With both neighbours large they read about as much as the weaker one (b 0.3–1.1).
     - Several copy far contacts (ρ_far 0.4–0.9).
   - **Fixes:**
     - In v4, constant absence is vetoed when b ≥ 0.2, and the change test needs the contact to have worked in
       part of the span.
     - In v5, the veto borrows the other span's b only when that span shows no change. A half-dead training span
       keeps a healthy pooled b and must not clear a wholly dead decode span.

## 2. Choice of the point (`calib5.py`, `choose5.py`)

**Grid:** 72 points over TG ∈ {0.05, 0.1}, TE ∈ {0.5, 1, ∞}, BS ∈ {50, 100, 200}, BA ∈ {0.2, 0.5} and
GA ∈ {0.1, 0.2}.

**Choice:**
- A point is admissible if clean flags are ≤ 1% per class, pooled over the pool.
- The objective is mean strict hit over dead k=1 and k=2 at (s) and (m), on the pool's development sessions.
- The frozen point is the choice on the whole stage-0 pool, which contains no stage-1 animal:
  **TG 0.10, TE 1.0, BS 100, BA 0.2, GA 0.2**.

**Stability under leave-one-animal-out:**
- Leaving out CH105 or Lily gives the same point.
- Leaving out RS58 gives (0.1, 0.5, 100, 0.2, 0.1). RS58 at that point: dead 33/33, 33/33, 31/33, 29/33; clean
  3/1005.
- Leaving out SFA03 gives (0.1, 1.0, 100, 0.5, 0.2). SFA03 at that point: clean 28/1323. This is the honest
  out-of-pool clean rate for a session like SFA03, and it exceeds 1%.

**Consistency check:** `rule2.py`, a standalone copy with fixed constants, reproduces `calib5.py` on all 1,368
development span verdicts with 0 mismatches.

## 3. Development numbers at the frozen point

Folds 0/2/4, stream-folds, strict (flagged in every span the corruption reaches).

| case | RS58 | SFA03 | dev probes | Lily (eval only) | CH105 (eval only) |
|---|---|---|---|---|---|
| dead k=1 (s) | 33/33 | 42/42 | 75/75 | 42/48 | 111/111 |
| dead k=1 (m) | 33/33 | 37/42 | 70/75 | 42/48 | 111/111 |
| dead k=2 (s) | 32/33 | 40/42 | 72/75 | 40/48 | 91/96 |
| dead k=2 (m) | 29/33 | 33/42 | 62/75 | 37/48 | 89/96 |
| noisy 4× (s / m) | 33/33, 33/33 | 42/42, 42/42 | 75/75, 75/75 | 48/48, 48/48 | 111/111, 111/111 |
| clean contact-folds flagged | 3/1005 | 10/1323 | 13/2328 | 0/1524 | 0/429 |

**Which clean contacts are flagged:**
- RS58 s3 c16: an every-fourth-contact anomaly with ρ_far 0.86, flagged in all folds.
- SFA03 s12 c4: near-dead, b ≈ 0.02.
- SFA03 s11 c20: ρ_far 0.92.
- SFA03 s0 c23, s2 c19, s3 c3 and s3 c19: runs of dropout blocks in a decode span.

Several look like real failures, but they count as false. At most 2 are flagged per probe stream-fold.

**Good-contact flags under corruption:** 0.6–1.0% pooled on the development probes, and 0.8% on Lily under noisy
4×.

**Misses:**
- Lily s2 c11 (probe40), in every fold: the decode span at (s), the training span at (m).
- Under dead k=2, the nested second contact, mostly at (m).
- Under (m), wholly dead decode spans whose training span still has a healthy pooled b. The contact-fold is then
  usually flagged through the training span, which is enough for the remedy but not for strict M2.

**Smoke cell (RS58 fold 0, dead k=1 at m, group A):**
- The new rule flags exactly the six dead contacts (s6 c3 is no longer missed), so arm F equals arm O on this cell.
- On clean data it flags RS58 s3 c16, which is not in group A, so CF = C still holds there.

## 4. Deviations and caveats

1. **The rule and its thresholds were developed on the same data that score it.** Lily and CH105 corruption runs
   are an extra development check, not a held-out test.
2. **e_u was weaker than expected.** A dead contact's e_u deviates from 0 by up to 0.3, beyond its sampling
   error, for reasons I did not trace. The rule depends mainly on g_u.
3. **Dead k=2 at both onsets.** The pass thresholds (M1–M3) are unchanged, and the plan's dead k=2 criterion is
   now stated as applying at both onsets (the stricter reading).
4. **The stage-0 report's gate-3 line** still says "PASS"; the user's ruling (FAIL) is recorded here and in
   `RULE.md` Amendment 1.

## 5. What stage 1 would cost

- **CPU** (the rule needs no GPU):
  - The statistics cost about 1 ms per spike (`stats.py`) plus about 0.3 ms per spike (`stats2.py`) on 32-contact
    streams. For example, RS58 took 3,252 s and 1,037 s.
  - Stage-1 sessions hold about 8.2M probe and cortex spikes, which comes to about 10,700 CPU-s. Berke and
    tetrodes add about 3,000 CPU-s; CH105 needed 1,230 CPU-s for all cases.
  - In all, about 4 CPU-h, or 30–45 min wall on 8 lanes. Folds 0/2/4 and all verdict and reported kinds are
    included.
- **GPU, only if approved:** the self-referenced premise check (gmm64 on corrupted training). It would take
  1.3–2.4 GPU-h for 6 cases, or 0.9–1.6 GPU-h for dead k=1 and noisy 4× only. Without it, the premise check is
  reported as not run.

## 6. Files (server)

- **Code:** `scripts/chlib2.py`, `stats2.py`, `rule2.py`, `calib3.py`, `calib4.py`, `calib5.py`, `choose5.py`,
  `check_rule2.py`, `evalx.py`, `evalpt4.py`, `evalpt5.py`, `tab3.py`, `peek_dev2.py`.
- **Runners:** `run_stats2.sh`, `run_stats_x.sh`.
- **Outputs:**
  - statistics: `out/stats2/`, and for the pool-session corruption runs `out/stats_x/` and `out/stats2_x/`;
  - calibration: `out/calib/dev_v3.json`, `dev_v4.json`, `dev_v5.json`, `devx_v5.json`.
- **Rules:** `RULE_stage1_v2.md` with its `.sha256` and `SCRIPTS_v2.sha256`; Amendment 1 in `RULE.md`.
