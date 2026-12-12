# Prospective bad-contact flags and end-to-end recovery (2026-12-11)

Server folder: `/cumulus/edeno/lowocc/benchmark/priors/contact_flags_prospective/` (breeze). Frozen rule:
`RULE.md` there, frozen 2026-12-11 14:35:24 PST, sha256 `7e7c137a91e53b33b9b1e866237065244f92fb575446b4a18289498b454dde66`
(`RULE.md.sha256` also hashes the scripts as they were at the freeze). Package: `feat/contact-marginalisation` at
1a259b42, unchanged. No test-session data was read before the freeze.

## Verdict against the frozen rule

**Mark-only flag test: FAIL.** Probe shanks FAIL, tetrodes FAIL, Berke streams FAIL, cortex (PFC) PASS. Detection of
the injected failures passes on probe shanks: the bad contact is flagged in ≥90% of windows on 100% of streams for
noisy 4x and dead k=1, and on 97% for dead k=2. The failures are false flags on clean data:
- probe shanks: 0.31% of contact-windows pooled (limit 0.2%); 3 of 31 streams above the 1% per-stream limit, worst 3.0%;
- tetrodes: 4.7% pooled; Berke streams: 7.4% pooled.

Tetrodes also miss dead k=2: the pair is flagged in ≥90% of windows on only 53% of streams.

**End to end, RS58 (development session for the rule): PASS.**
- Flagging plus exact marginalisation recovers 1.00 of what the oracle mask recovers, under all four judges, on
  identity while running and on rate-adjusted all-time, for dead k=1, dead k=2 and noisy 4x.
- Flagged minus oracle is −0.4 to +0.0 nats/s, labelled 0 throughout.
- Clean data flagged minus clean is within ±0.2 nats/s.

**End to end, SFA03 (prospective for the rule): FAIL, on the clean criterion only, and the decode gets better.**
- Flagging clean SFA03 data improves the decode by +6.7 to +10.5 nats/s on identity while running and +4.5 to +7.5 on
  rate-adjusted all-time. All 8 cells are labelled "+".
- The frozen criterion was two-sided (within ±1 nats/s), so an improvement counts as a failure.
- Under every stress the flagged arm recovers 1.01–1.18 of the oracle's recovery and beats the oracle by up to
  +11 nats/s, because it also masks the clean-data contacts.

**Post hoc (no verdict):**
- **Package defaults (scale 1.5, location 0.25):** these would also fail the clean-data test on probe shanks (1 stream
  at 2.2%), tetrodes (3.7% pooled) and Berke streams (5.0%). They would also have missed the development dead contact
  (44–52% of windows). So most of the clean false flags come from the method, not from the study's tighter settings.
  The tighter settings raised the probe-shank pooled rate from 0.18% to 0.31%.
- **Real failures:** the SC101 probe 4 failures are not flagged.
  - The clean SFA03 fold-0 flags are under-dispersed contacts: score spread 0.55–0.72 with median near 0, mostly every
    fourth contact. Masking them helps the decode.
  - On tetrode and Berke streams the persistent flags are location offsets of 0.4–0.9 z on single contacts. They are
    also flagged at the defaults; their cause is unknown.

## Needs a user decision

1. **Contacts flagged on clean SFA03 data.** Should flags that improve the decode count as real failures rather than
   false flags? The frozen ±1 nats/s criterion says no, and the verdict stands. A future test might use a one-sided
   clean criterion (flagging must not cost more than 1 nats/s).
2. **Which arrays the rule is ready for.** It is not ready as a default-on step for tetrodes or the Berke 2–12-contact
   streams: whole contacts carry a sustained offset on clean data: 6 of 41 tetrode streams and 8 of 20 Berke streams
   have a contact flagged in ≥50% of clean windows. A per-contact baseline from training data was checked on RS58 and does not predict held-out
   offsets (training-to-held-out correlation −0.11 to 0.87; subtracting the training median does not shrink the largest
   offset). Options:
   - enable flagging only on ≥19-contact probes;
   - calibrate on a known-clean stretch of the same recording (not tested);
   - accept about 0.3% clean false flags on probes, which cost ≤0.2 nats/s on RS58 decodes.
3. **One-sided or two-sided spread test.** Scale tolerance 1.25 (not the package's 1.5) flags under-dispersed
   contacts. That helped on SFA03, and it lifts noisy 2x (worst shank 0.00 → 0.96) and hot (0.00 → 0.56) in
   development. Package defaults are unchanged; changing them needs your approval.

## Rule, development and freeze

The rule is the package's `flag_contacts` (10 s windows, false_flag_rate 1e-3, min_spikes 30), with study settings
passed explicitly: **scale_tolerance 1.25, location_tolerance 0.20**. Flagged readings become NaN, every spike is
kept, and NaN readings are integrated out exactly.

Development used RS58 only (folds 0/2/4, stress-harness corruptions, gmm64 and the stored amplitude probe mixture),
plus the 12-09 RS45 numbers already on disk. RS45 is a learned-study confirmation session and was not re-read.

- **Baseline-relative location test rejected.** Clean per-contact whole-span median z is within ±0.15, but it is not
  predicted by the training median: correlation −0.11 to 0.87, and subtracting it leaves the largest offset unchanged
  (fold 0: 0.121 → 0.117). Window medians reach 0.27–0.34 on clean folds 2/4. No package change was made; the worktree
  `/Users/edeno/Documents/GitHub/nld-contact-flag-reference` (branch `feat/contact-flag-reference`) has no commits and
  can be removed.
- **The trade-off on RS58 shank 6.** The harness's dead contact there (c3, noise SD 21.6 µV; re-detection removes
  33,005 of 89,412 spikes) moves the window median by only +0.28 to +0.43 and the spread to 1.22–1.33. The table shows
  the worst-shank and mean hit for each candidate setting:

  | setting | caught (gmm64 / probe) | dead k=1 hit, worst / mean | dead k=2 hit, worst / mean | clean false flags |
  |---|---|---|---|---|
  | location 0.25 (package default) | 52% / 44% of windows | 0.52 / 0.956 | 0.28 / 0.935 | 0 / 8,375 (fold 0) |
  | location 0.20 | 88% of windows | 0.88 / 0.989 | 0.84 / 0.985 | 0 / 8,375 on fold 0; 6 / 8,375 on fold 4 (worst stream 0.39%) |
  | location 0.15 | 100% of windows | 1.00 | 1.00 | 2 / 8,375 on fold 0 |

  30 s and 60 s windows were no better (worst shank 0.67–0.89). Location 0.20 was chosen, with the shortfall on this
  type of dead contact (80–96% of windows) stated in RULE.md before testing.
- **The location 0.20 risk on RS45.** It was not checked on RS45: only quantiles of RS45 window medians are on disk
  (0.1% / 99.9% quantiles ±0.12 to ±0.46 per shank).

## Flag test (fold 0, gmm64 per stream, run once)

The model per stream is a K=64 full-covariance Gaussian mixture on amplitudes, floored at the measured noise and fitted
on folds 1–4. A stream is scored if it has a fit and ≥5 tested windows. Hit is the share of the bad contact's tested
windows that are flagged (for dead k=2, the smaller of the two contacts' shares). False is the share of good
contact-windows flagged.

| category (scored streams) | clean false: pooled / worst stream / streams >1% | noisy 4x hit: share of streams ≥90% / mean | dead k=1 hit | dead k=2 hit | good-contact false under dead k=2, pooled / worst | verdict |
|---|---|---|---|---|---|---|
| HPC probe shanks: Jacob 8, SC137 hpc 7, Caius 4, RS64 12 (31) | 0.31% / 3.0% / 3 | 100% / 1.000 | 100% / 1.000 | 97% / 0.995 | 0.60% / 10.5% | FAIL (false flags) |
| HPC Berke 252-ch streams, IM-1947 (20; s4 unfit) | 7.4% / 33% / 12 | 95% / 0.994 | 100% / 1.000 | 84% / 0.889 | 9.2% / 31% | FAIL |
| HPC tetrodes: BraveLu 22, RN2 21 (41; RN2 s12, s20 unfit) | 4.7% / 32% / 15 | 98% / 0.987 | 100% / 1.000 | 53% / 0.611 | 24% / 100% | FAIL |
| Cortex: James PFC probe (8) | 0 / 0 / 0 | 100% / 1.000 | 100% / 1.000 | 100% / 1.000 | 0.03% / 0.27% | PASS |

The reported-only corruptions carry no verdict. Each cell gives the share of streams ≥90% / mean / worst:

| category | noisy 2x | hot contact (worst good-contact false) |
|---|---|---|
| probe shanks | 100% / 0.996 / 0.91 | 94% / 0.959 / 0.08 (26%) |
| Berke | 85% / 0.921 / 0.00 | 45% / 0.662 / 0.00 (71%) |
| tetrodes | 71% / 0.852 / 0.00 | 49% / 0.658 / 0.00 (67%) |
| cortex | 100% / 1.000 / 1.00 | 100% / 1.000 / 1.00 (6.6%) |

- **Where the probe-shank clean false flags come from:** RS64 s5 (c14 flagged in 69% of windows, median −0.45, spread
  1.4; its noise SD 15.5 µV is ordinary), Jacob s4 (1.9%, scattered over c19–c31) and RS64 s2 (1.0%).
- **Tetrodes and Berke streams:** single contacts are flagged in most windows on clean data, with a sustained location
  offset (median 0.4–0.9, spread 1.1–1.4). Examples: RN2 s1 c0, s3 c3, s5 c3, s11 c2 (all 100% of windows); IM-1947
  s0 c1 (100%) and s6 c9–c11 (94%).
- Caius and RS64 belong to the cross-animal study's confirmation group. They were used here as flag-test sessions with
  the coordinator's approval because SC101 is a reserve. Toby 0319, IM-1478, SC101 sg8–19 and CH89 were not read. Every
  session type the study asked for was available.

## Real failures (clean recordings, frozen rule; descriptive)

- **SC101 probe 4 (sg20–23; line pickup, high rates, sg23 nearly silent):** almost nothing is flagged. sg20 c15 is
  flagged in 3% of windows, sg22 c1 and c2 in 3%, and sg21 and sg23 not at all (sg23 still has 31 tested windows). The
  rule tests readings against a mixture fitted to the same recording, so failures present in the training data look
  normal to it. This rule does not detect them.
- **SFA03 (the decoder's stored amplitude probe mixture):**
  - On fold 0, 74 contacts on 10 of 14 shanks are flagged in ≥50% of windows. Their window score spread is 0.55–0.72
    with median ≈ 0: the readings are more predictable than the model expects. One exception is sg12 c25, with spread
    1.36 and median −0.48.
  - The pattern is mostly every fourth contact: c0, c4, c8, … on sg0, sg2, sg3 and sg7.
  - Fold 2 (its own stored mixture) flags none.
  - The 12-05 copied-contact analysis found SFA03 copied pairs mostly 4 or 8 contacts apart, on sg14, sg15, sg12 and
    sg11 but none on sg0–3. The fold-0 flags cover sg12, sg14 and sg15 (not sg11) and also sg0 and sg2–sg7.
  - Inferred, not verified: copying or bridging that is stronger in fold 0 than in the training folds. A residual
    spike-free correlation check per fold would test it.
  - At the default scale 1.5 only 12 such contacts are flagged.
- **RS58 copied contacts (sg6 c23–c27, sg3 c12–c20, sg5 c10–c14, sg10 c21/c25/c29):** not flagged. Clean RS58 fold 0
  has 0 of 8,375 contact-windows flagged; fold 4 has 6, on streams 1 (3), 4, 9 and 10 (1 each).

## End to end under stress

Setup:
- Sessions: RS58 and SFA03, folds 0/2/4, both shank splits.
- Decoder: the amplitude-feature probe mixture with 3 seeds (seed 0 = the stored fit; seeds 1 and 2 = refits with
  `mark_random_state`), all 36 decodes complete.
- Stresses (harness, on group A's peak electrode): dead k=1, dead k=2 (`dead_noise`, re-detected) and noisy 4x (real
  bank noise; every spike kept).
- Arms: undetected; flagged (the frozen rule on the decoder's own mixture); oracle (bad contacts NaN for every spike).
- Scoring: the four judging_v2 judges, 10 s block bootstrap plus seed term, and seed-spread labels.
- Checks: Track S parity holds to ≤5e-4 nats per row. When a flagged or oracle arm's inputs equal another arm's, its
  decode is reused; reused output is identical to recomputing it.

Each cell is nats/s, the range over the four judges, with labels:

| | RS58 ID_run | RS58 RA_all | SFA03 ID_run | SFA03 RA_all |
|---|---|---|---|---|
| clean: flagged − clean | −0.1 to +0.1 (0) | −0.0 to +0.2 (0) | **+6.7 to +10.5 (+)** | **+4.5 to +7.5 (+)** |
| dead k=1: undetected − clean | −219 to −343 (−) | −138 to −257 (−) | −111 to −127 (−) | −75 to −124 (−) |
| dead k=1: flagged − oracle | −0.2 to −0.3 (0) | −0.1 to −0.3 (0) | +1.2 to +4.7 (mixed 0/+) | +0.5 to +2.4 (mixed 0/+) |
| dead k=1: recovery | 1.00 [0.94, 1.06] | 1.00 [0.94, 1.06] | 1.01–1.04 [0.78, 1.43] | 1.01–1.03 [0.78, 1.38] |
| dead k=2: undetected − clean | −235 to −364 (−) | −155 to −289 (−) | −120 to −127 (−) | −82 to −139 (−) |
| dead k=2: flagged − oracle | −0.2 to −0.4 (0) | −0.1 to −0.4 (0) | +1.3 to +4.4 (mixed) | +0.4 to +2.2 (mixed) |
| dead k=2: recovery | 1.00 [0.95, 1.05] | 1.00 [0.94, 1.07] | 1.01–1.04 [0.87, 1.24] | 1.01–1.03 [0.87, 1.23] |
| noisy 4x: undetected − clean | −84 to −122 (−) | −56 to −88 (−) | −76 to −84 (−) | −45 to −52 (−) |
| noisy 4x: flagged − oracle | 0.0 (0) | 0.0 (0) | +7.0 to +11.2 (+) | +4.7 to +8.1 (+) |
| noisy 4x: recovery | 1.00 [0.88, 1.13] | 1.00 [0.92, 1.09] | 1.09–1.14 [0.93, 1.34] | 1.10–1.18 [0.97, 1.36] |

Descriptives pooled over seeds, folds and splits. "Events kept" is the share of the clean decode's non-local events the
decode keeps (P(NL) > 0.8 for ≥20 rows):

| session | decode | P(NL) running | events | events kept | flag hit, mean / worst | good-contact false flags, mean / worst |
|---|---|---|---|---|---|---|
| RS58 | clean | 0.526 | 7,181 | 1.000 | – | – |
| RS58 | clean, flagged | 0.525 | 7,187 | 0.999 | – | 0.02% / 0.39% |
| RS58 | dead k=1 undetected / flagged / oracle | 0.754 / 0.487 / 0.487 | 12,042 / 7,084 / 7,068 | 0.825 / 0.780 / 0.780 | 0.989 / 0.80 | 0.03% / 0.8% |
| RS58 | noisy 4x undetected / flagged / oracle | 0.656 / 0.522 / 0.522 | 10,623 / 7,208 / 7,208 | 0.858 / 0.951 / 0.951 | 1.000 / 1.00 | 0 |
| SFA03 | clean | 0.577 | 9,700 | 1.000 | – | – |
| SFA03 | clean, flagged | 0.549 | 9,426 | 0.906 | – | 4.7% / 41% |
| SFA03 | dead k=1 undetected / flagged / oracle | 0.765 / 0.446 / 0.459 | 16,039 / 8,298 / 8,343 | 0.710 / 0.603 / 0.635 | 0.999 / 0.96 | 4.5% / 40% |
| SFA03 | noisy 4x undetected / flagged / oracle | 0.804 / 0.545 / 0.572 | 13,894 / 9,355 / 9,609 | 0.827 / 0.875 / 0.950 | 1.000 / 1.00 | 4.7% / 43% |

Undetected dead and noisy contacts raise non-local events by 43–82% and P(NL) while running from 0.53–0.58 to
0.66–0.80. Flagging returns both to the oracle's level.

The SFA03 clean-data flags come almost entirely from fold 0. In the seed-0 decodes, the worst electrode's good-contact
false flags are 0.1–2% on folds 2/4 and 33–41% on fold 0. Fold-0 clean decodes gain +7 to +20 nats/s per split and
judge; folds 2/4 move −0.5 to +2.5. The clean seed spread on ID_run under the probe judge is 0.8 (SFA03) and 0.9 (RS58)
nats/s, and the three SFA03 seeds agree (+6.3 to +7.0 there).

## Caveats

- RS58 was used to choose the rule, so its end-to-end PASS is not prospective. SFA03 is.
- The flag test scores against gmm64. The decodes flag with the decoder's own mixture; on RS58 the two gave the same hit
  rates to within 0.04 in development.
- Only amplitude features were tested. pca16 was not run end to end: every pca16 dimension mixes all contacts (rank
  16/16 per contact), so a flagged reading has no exact pca16 marginal. The harness's τ = 0.01 projection is a fixed
  per-electrode subspace and cannot follow per-window flags.
- Stresses hit one electrode (group A's peak). Hot contacts stay unreliable, and masking does not remove their spurious
  spikes.
- Scoring code written after the freeze applies the frozen criteria without changing them:
  - `fscore.py` gained the oracle − undetected comparison and the section-4 verdict (sha256 1191c588…);
  - `flagscore.py` (0cf0bcc4…) and `posthoc_clean.py` (362e1112…) are new.
- Three test streams had fewer than 2,000 training spikes and were not fitted: IM-1947 s4, RN2 s12 and s20.

## Resources

GPU (track F, all logged in `learned/GPU_LEDGER.tsv`): 23,745 s = 6.60 GPU-h of the 7.5 approved, over 22 steps:
- 12 amplitude-mixture refits: RS58 1,377–1,593 s each, SFA03 1,864–2,625 s;
- gmm64 fits of the test sessions: 855 s in all;
- smoke test: 39 s.

CPU work ran at nice 19 / ionice idle on ≤8 checked-idle cores:
- the flag test took 1.4 h on 2 lanes;
- the end-to-end decodes took 4.5 h on 3–8 lanes, about 34 min per (session, fold, split, seed) step single-threaded.
