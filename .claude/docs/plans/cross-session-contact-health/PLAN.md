# Cross-session reference of healthy contacts, for finding failures already present in training

**Status:** Not started. Written 2026-12-12 at the user's request (documents only). Launching any stage needs the user's go-ahead, because the end-to-end stage spends GPU-h.

**Goal:** a per-contact health check that judges each contact of a new recording against what healthy contacts look like in *other animals' recordings*, not against a model fitted to the same recording. Then find out two things:

- whether it finds contact failures that are present in the training data, at an acceptable false-flag rate on clean recordings;
- whether flagging and excluding those contacts recovers decoding the way an oracle mask does.

**Shape:** one study, three gated stages, in a single file. Nothing ships in the package until the study passes.

## How to work with this plan

- The goal, the fixed decisions and the pass rules are binding. The suggested approach is a starting point: deviate when the data say so, and record what you changed and why in the decision log.
- Thresholds are **hard** (gating; never loosened after the freeze) or **target** (reported).
- Line numbers drift. Every `file:line` below was read on 2026-12-12; re-locate by symbol name if a line has moved.
- Stop and ask at each stage boundary, when a stop rule fires, when a budget would be exceeded, and before any package default or tolerance change.
- Code in this plan is an **interface sketch**, not a verified reference implementation.

## Why

What the evidence says (`.claude/docs/clusterless-benchmark-reports/2026-12-11_prospective-contact-flags.md` unless noted):

1. **An unrecognised dead contact is the most damaging single stress.** It breaks or collapses the probe mixture on all six stress sessions. The same contact, known and marginalised, costs 3–55 nats/s (`2026-12-11_stress-tests-baselines.md`). Detection is the robustness target.
2. **The existing check reads a recording against itself.** `flag_contacts` scores each contact's reading against the decoder's own mixture given the other contacts. So a failure that is already in the training data looks normal: SC101 probe 4 is almost unflagged. The check works for failures that start after training. On harness test-time failures it catches dead and noisy contacts on probes, and flagging plus exact marginalisation recovers 1.00 of the oracle mask on RS58.
3. **It false-flags clean data on tetrodes and Berke streams.** Pooled clean false flags were 4.7% (tetrodes) and 7.4% (Berke) of contact-windows, against a 0.2% limit, and 0.31% on probe shanks. On tetrode and Berke streams the persistent flags are sustained location offsets of 0.4–0.9 z on single contacts, of unknown cause. A per-contact baseline from the same recording's training data does not predict them (correlation −0.11 to 0.87).
4. **Some "clean" flags are probably real.** The clean SFA03 fold-0 flags are under-dispersed contacts, mostly every fourth contact. Masking them *improves* the decode by +6.7 to +10.5 nats/s. Copying or bridging stronger in fold 0 than in the training folds is inferred, not verified.
5. **Copied contacts exist.** Residual spike-free correlation above 0.5 beyond 100 µm finds 6 pairs on RS58 and 94 on SFA03, mostly 4 or 8 contacts apart, copying both ways with amplitude ratio about 1 (`2026-12-05_common-mode-term-and-copied-contacts.md`). The rule is implemented as `find_copied_contacts` on the unmerged branch `feat/copied-contact-warning`.
6. **Healthy contacts follow physics that transfers in physical units.** Footprints fall to about half at 52 µm and to 0.06–0.11 at 50 µm. They follow a generalized decay that explains 88–98% of component means, and rank 1 (footprint × waveform) carries 0.91 of a unit's energy on probes and 0.98 on tetrodes. Channel noise is 10–12 µV, correlated 0.53–0.69 (findings doc; `2026-12-03_footprint.md`).

**Primary hypothesis (H1).** Per-contact health statistics, measured on a recording's own spikes and noise but judged against a healthy reference learned leave-animal-out from other recordings, will:

- flag failures present in the training data that the self-referenced test misses, on probe shanks and tetrodes;
- keep clean false flags at or below 1% of contacts;
- recover at least 80% of the oracle mask's decoding recovery when the flagged contacts are excluded.

**What to expect, stated before any data.** A contact that is dead or noisy for the *whole* recording may cost the decoder little:

- The fit learns that the contact carries only noise.
- The measured noise covariance, taken from the same recording, already down-weights a noisy contact.

The decoding value is expected where the failure starts partway through the recording, so that the fit sees a mix of healthy and failed data. Both onsets are tested. A "no decoding value from the start" result is informative and is not a failure of the detector.

## Fixed decisions and constraints (with reasons)

**The check.**
- **The reference is learned only from other animals** (leave-animal-out; Lily 03_r2/07_r4 and Toby 0316/0319 are one animal each). The recording under test contributes only the measurements being tested. *Reason:* this removes the self-reference that hides failures already in training (point 2).
- **The check is position-free and decode-free.** It uses spikes, clips and the noise bank only. *Reason:* a flag must not depend on the decoder it protects. The current `flag_contacts` has the same property (it uses mixture weights, not position).
- **Physical units.** Amplitudes and noise are in µV, distances in µm, time in µs. Each statistic is normalized by the recording's own measured noise for that contact, never by an arbitrary scale.
- **The verdict is per contact per span.** Compute it on the encoding (training) span and on the decode span separately, from windows long enough to hold the statistics: choose the window length (≥ 30 s suggested) before the freeze. A contact flagged in either span is excluded from the features for the whole fit and decode. *Reason:*
  - It is the remedy that stays exact for whole-recording failures: drop the contact's amplitude column, or recompute the fold's PCA and noise covariance without it for pca16.
  - Per-window NaN marginalisation stays with the existing `flag_contacts` for failures that start after training.
  - Every spike is kept; only a contact's reading is removed.
- **Never merge or drop spikes.** The harness's re-detection under `dead_noise` removes spikes that no longer cross threshold. That simulates detection, and is the accepted Track S rule. **No hybrid with spike sorting**: sorted units may appear in descriptive checks, never in the reference. **Covariates are deferred.**
- **The self-referenced comparison** is the package `flag_contacts` at the prospective study's frozen settings (window 10 s, false_flag_rate 1e-3, scale_tolerance 1.25, location_tolerance 0.20, min_spikes 30). Score it against a gmm64 fitted on the corrupted training data. *Reason:* the hypothesis is that the new check sees what this one cannot, so both must face the same corruptions.

**Sessions** (cache folders under `/cumulus/edeno/lowocc/benchmark/data/`; contact counts and pitch in `learned/encoder/out/inventory.json`):

| role | sessions | use |
|---|---|---|
| development | RS58 `rs58_06_r3`, SFA03 `sfa03_0904_08_r4_ca1` (26 µm single-column probe shanks) | stages 0 and 2 |
| reference pool at development time | the other development session, CH105 `ch105_0702_01_r1` (37 tetrodes), Lily `lily_1219_03_r2_hpc` + `lily_1219_07_r4_hpc` (40 µm probe, one animal) | measurements only |
| working confirmation (mark-level test, stage 1) | probe shanks: Jacob `jacob_0618_02_r1` (8), SC137 `sc137_0218_02_r1_hpc` sg8–14 (7), Caius `caius_0623_02_r1_ca1` sg0–3 (4), RS64 `rs64_0703_01_r1_ca1` (12); Berke 252-ch streams: IM-1947 `im1947_0404_00_r1`; tetrodes: BraveLu `bravelu_0505_01_r1_hf` (22), RN2 `rn2_1108_01_r1` (21) | never read during stage 0 |
| cortex (own verdict, never pooled with hippocampus) | James `james_0914_02_r1_pfc` (test); SFA03 PFC and Lily ctx (cortex reference pool) | stage 1 |
| real failures (descriptive only, after the freeze) | SC101 probe 4, `sc101_0707_08_r4_ca1` sg20–23; the copied pairs on RS58 and SFA03 | no verdict |
| **off-limits** | `sc104_0628_02_r1_ca1`, `im1871_0804_00_r1`, `rs45_06_r3`, `im1994_1103_00_r1`, `j16_0710_02_r1`, `toby_0319_07_r4_*`; reserve Toby 0319, IM-1478, SC101 sg8–19, CH89 `ch89_0722_01_r1` | refuse in code |

- **The confirmation set is not pristine, and the report must say so.** All seven working-confirmation sessions were the test sessions of the prospective flag study. Their fold-0 clean flags under the old rule were read (for example RS64 s5 c14, RN2 s1 c0). This plan was written knowing that tetrode and Berke streams show sustained single-contact offsets. The final-check reserve is the only clean confirmation, and it needs the user's approval.
- **The Berke category has no leave-animal-out pool.** IM-1871 is off-limits and IM-1478 is reserve, so IM-1947 is the only usable Berke session. Its verdict is a *transfer* test of a reference learned on other layouts, which is possible only because the statistics are stated in µm and µV. Report it that way.
- **SC101 probe 4 is a weak real-failure label.** Per the cross-animal decisions (memory note `cross-animal-study-decisions`; verify in the session's `spec.yaml` / `resolved.json`), the 11 noisy probe-4 contacts not flagged in the database were excluded at extraction. What remains in the cache is line pickup and a near-silent sg23. Describe what the check says about it; don't count it.
- Toby 0316 is excluded from every pool by default, to keep the reserve Toby 0319 leave-animal-out (open decision 1).
- Build a hard refusal into the study code for the off-limits list. `stresslib.check_session` refuses only the six learned-study confirmation sessions.

**Corruptions present in training** (study code wrapping the Track S operators; harness unchanged):
- Operators: `dead_noise` k = 1 (peak contact) and k = 2 (nested set), from `stresslib.dead_set` and `dead_clips`, with re-detection. `noisy:4` and `noisy:2` from `priors/contact_flags_prospective/scripts/plib.py` `noisy_stream`. `hot` (reported only). Also `bridged`, reported only: two contacts more than 100 µm apart both read the mean of their two signals, with the noise bank corrupted the same way.
- Onsets:
  - **(s) start:** the whole recording.
  - **(m) midpoint:** from the session's temporal midpoint to the end. With blocked folds, the fold-0 decode span is then clean while its training is half corrupted, the fold-2 span changes mid-fold, and the fold-4 span is corrupted with half-corrupted training. Report per fold.
- The noise bank must be corrupted consistently with the onset, because whitening uses it. A noisy contact's measured noise grows; a dead contact's bank is real noise, unchanged. If bank windows carry no times, corrupt a share of them equal to the corrupted share of recording time.
- `stresslib.Span` covers only the decode span (the held fold, or its first 300 s). The wrapper must apply the same operators, with the same seeds, to every fold's spikes. Validate it: on the decode span it must reproduce `stresslib.stressed_spikes` exactly.

**Scores** (the adopted protocol; `priors/judging_v2/RULE.md`, `2026-12-10_judging-v2.md`):
- Four judges: probe_l10, kde6, curated GLM, curated KDE (curated only on RS58 and SFA03). Folds 0/2/4, ≥ 3 seeds, both shank splits, 10 s block plus seed intervals, sign-agreement labels.
- ID_run and RA_all are the deciding scores. Report P(NL), events kept and supported content (near/remote × running/still) against seed-refit churn.
- The decoder sees group A and the judges model group B, fitted on clean data. Corruptions hit group A's peak electrode, as in the prospective study.

**Compute:** as `learned/STUDY.md` "Compute" (lock dirs, `eval/MAX_GPUS` = 10, `eval/PAUSE`, idle-context claim rule, zephyr only after a timed smoke step, `nice -n 19 ionice -c3` with taskset, self-driving tmux runners with `.done` markers, no `pkill -f`). Ledger rows in `learned/GPU_LEDGER.tsv` with track **H**. Write only under `/cumulus/edeno/lowocc/benchmark/learned/contact_health/`. Record each approved stage budget as a dated, append-only amendment to `learned/STUDY.md`.

**Package:**
- Study code only until a pass, against a frozen snapshot that contains `flag_contacts`: the local branch `feat/contact-marginalisation` at 1a259b42, which is based on an older main (#304) and is not in origin/main.
- After a pass, a package PR on a feature branch adds the check as an opt-in function in `non_local_detector.model_checking`. It ships with a reference stated as physical parameters plus their learned healthy ranges, documented without animal, session or server names.
- Making the check run by default, or changing `flag_contacts` defaults, needs the user's approval.
- Merging or rebasing `feat/copied-contact-warning` is a separate decision.

## Context to read (line numbers drift)

- `feat/contact-marginalisation` 1a259b42, `src/non_local_detector/model_checking/contact_flags.py`: module docstring (lines 1–45: the predictive score z = Φ⁻¹(F_c(m_c | m_−c)), robust spread and median per window, greedy re-testing), `predictive_scores` (line 119), `flag_contacts` (line 232), `mask_flagged_contacts` (line 362). `src/non_local_detector/likelihoods/mark_marginals.py`: exact Gaussian marginals over NaN readings at *predict* time only. The fit does not accept NaN, which is why this plan excludes contacts before fitting.
- `feat/copied-contact-warning` ceb6f43e, `src/non_local_detector/likelihoods/probe_geometry.py`: `COPIED_CONTACT_MIN_DISTANCE_UM` (line 66), `COPIED_CONTACT_MIN_CORRELATION` (line 67), `find_copied_contacts` (line 250).
- origin/main 67d0cf44, `src/non_local_detector/likelihoods/clusterless_probe_mixture.py`: `fit_clusterless_probe_mixture_encoding_model` (line 3733). Inner validation picks one EM iteration count pooled over electrodes (lines 4127–4200). That bears on whether one electrode can be refitted alone (see stage 0).
- Server:
  - `/cumulus/edeno/lowocc/benchmark/priors/contact_flags_prospective/`: `RULE.md` (frozen rule, corruption set, pass thresholds; reuse its structure) and `AGENT_REPORT.md`. In `scripts/`: `plib.py` (`noisy_stream` line 52, `corrupted` line 66, `hot_marks` line 90, `gmm64_model` line 136), `fit_gmm.py`, `flagtest.py`, `fdec.py`, `fscore.py`, `flagscore.py`.
  - `/cumulus/edeno/lowocc/benchmark/learned/stress/lib/stresslib.py`: `dead_set` (line 306), `dead_clips` (line 317), `redetect` (line 245), `pca_transform` (line 143), `Span` (line 528), `stressed_spikes` (line 550). Also `sfit.py`, `sdec.py`, `sscore.py`, `INTERFACE.md`.
  - `/cumulus/edeno/lowocc/benchmark/priors/footprint/src/fplib.py`: generalized-decay footprint fits in µm.
  - `/cumulus/edeno/lowocc/benchmark/priors/farfield_structure/scripts/copy_pairs.py` (results in `farfield_structure/common_mode/out/`): the residual spike-free correlation analysis behind the copied-contact rule.

## Suggested approach

### Health statistics per contact c (interface sketch)

Use spikes from the span under test whose footprint-predicted amplitude at c is at least a few noise SDs.

```text
p_c(i)  = neighbour prediction of contact c's peak-time reading for spike i, from contacts within R µm
          (probes: a cross-session interpolation kernel in Δy, Δx µm; tetrodes: from the other 3 contacts)
g_c     = robust slope of observed a_c(i) on p_c(i)                    # gain: ≈1 healthy, ≈0 dead
r_c     = robust var(a_c − g_c p_c) / σ_c²  − 1                        # residual excess in noise units: noisy, hot
h_c     = observed / expected share of spikes peaking on c             # hot contact, single-contact dominance
n_c     = σ_c / median over the shank of σ                             # noise SD ratio, from the bank
ρ_far,c = max residual spike-free correlation with contacts > 100 µm   # copied / bridged (as find_copied_contacts)
```

- Learn the healthy distribution of these statistics robustly across the pool's contacts, assuming most contacts are healthy. Learn it per array class (probe shank by pitch, tetrode), with an explicit dependence on pitch where the pool spans pitches.
- Flag a contact whose statistics fall outside the healthy region at a per-contact false-flag rate α. Calibrate α on the pool by leave-animal-out CV, never on the recording under test.
- Start with the simplest geometry-conditioned predictor: a linear interpolation kernel learned across sessions as a function of µm offset. Move to a learned masked-contact predictor (a network trained across sessions to predict one contact's waveform from its neighbours and their µm offsets) only if stage 0 shows the linear kernel's healthy residual is too wide to separate a dead contact. Record that decision.

### Remedy

Exclude flagged contacts from the features before fitting.
- **Amplitudes:** drop the column. This is exact.
- **pca16:** refit the fold's PCA and the measured noise covariance on the kept contacts, using `extract/features.py`'s transform code.
- The oracle arm excludes exactly the corrupted contacts.

### Refit only what changes

Per-electrode refits may be exact. The probe mixture fits each electrode separately except for the pooled EM iteration count. If that holds, refit only the changed electrodes, with the stored fit's iteration count fixed and inner validation off, and reuse the stored fits for the rest. Stage 0 checks this. If it fails, every arm needs a whole refit (about 12× the cost); stop and ask.

## Stages, budgets and gates

Measured costs (2026-12-11):
- Amplitude probe-mixture refits take 1,377–1,593 s (RS58) and 1,864–2,625 s (SFA03) per whole fit. A single-electrode refit is expected to cost roughly a tenth of that plus fixed overhead.
- gmm64 fits for 8 sessions took 855 s in all.
- The CPU flag test took 1.4 h on 2 lanes.
- Re-measure all of these in stage 0.

| stage | content | GPU-h (proposed) |
|---|---|---|
| 0 | build the health statistics and the pool reference (CPU); development mark-level test on RS58/SFA03 with corruptions (s) and (m), and the self-referenced comparison (gmm64 on corrupted training); single-electrode refit parity; one end-to-end smoke cell; freeze RULE.md | ≤ 3 |
| 1 | mark-level test on the held-out-animal sessions (CPU), the self-referenced comparison (gmm64), real-failure descriptions | ≤ 2 |
| 2 | end-to-end on RS58/SFA03: amplitude mixture, folds 0/2/4 × seeds 0/1/2 × both splits; dead k=1 and noisy 4× at onset (m), plus onset (s) as a fold-0 screen; arms U, F, O, CF; pca16 reported for dead k=1 (m) at fold 0 × 3 seeds | ≤ 15 |

The stored clean amplitude mixtures (seeds 0/1/2, folds 0/2/4, both dev sessions) come from the prospective study and are reused after the parity gate.

**Stage 0 gates (hard; frozen in RULE.md before any confirmation-session data is read).**
1. **Wrapper parity.** On the decode span the wrapper's corrupted spikes equal `stresslib.stressed_spikes` (clips bit-identical, the same removed rows).
2. **Single-electrode parity.** Refitting one electrode alone with the stored iteration count reproduces the stored electrode's decode within the harness gate: states within 1e-4, judge ids within 1e-3 nats per row. If this fails, report it and re-plan stage 2 before asking.
3. **Separation on development data.** At the α calibrated on the pool to ≤ 1% clean contact flags, the dev rule must flag dead k=1 from the start on ≥ 70% of RS58 + SFA03 streams. If no setting achieves this, **stop**: a cross-session healthy reference cannot separate a dead contact here, and stages 1–2 are not proposed.

**Stage 1 pass rule, mark level (hard).** Per category (probe shanks; tetrodes; Berke streams; cortex), on the held-out-animal sessions, each with its reference learned without its own animal:
- **M1, clean.**
  - Flagged contacts ≤ 1.0% of scored contacts, pooled over the category, in each span.
  - On a probe shank, no more than 2 contacts flagged.
  - On a tetrode, or a Berke stream with ≤ 12 contacts, no more than 1 contact flagged.
- **M2, detection.** Under each of dead k=1 and noisy 4×, at both onsets (s) and (m), the bad contact is flagged in the span(s) where it is corrupted on ≥ 90% of scored streams. Under dead k=2, both contacts are flagged on ≥ 80% of streams.
- **M3, collateral.** Under those corruptions, good-contact flags are ≤ 2% pooled.
- **Overall PASS** = probe category AND tetrode category. Berke and cortex get their own verdicts, under the same thresholds.
- **Reported, the premise check:** the self-referenced `flag_contacts` on the same corruptions. The hypothesis expects it to miss onset (s), with hit well under 50%. If it catches ≥ 90% at onset (s), the premise is false; report that plainly.
- Reported only: noisy 2×, hot, bridged; the real copied pairs on RS58/SFA03; SC101 probe 4.

**Stage 2 gate and pass rule, end to end (hard).**
- Stage 2 runs only if M2 passes on probe shanks in stage 1. *Reason:* without detection there is nothing to recover, and the GPU would be spent on a known miss.
- **Onset (s) screen first** (fold 0, seed 0, both sessions and splits). If O − U is labelled "0" under all four judges on ID_run and RA_all for both corruptions, drop onset (s) from the rest of stage 2. It stays in the report as "no decoding value from the start".
- Arms:
  - C: clean.
  - CF: clean with the contacts the rule flags on clean data excluded.
  - U: corrupted, undetected.
  - F: corrupted, flagged contacts excluded.
  - O: corrupted, the truly corrupted contacts excluded.
  - Where two arms' inputs are identical, reuse the decode, as the prospective study did.
- Per development session, for each kept (corruption, onset), all of:
  - **E1.** Where O − U is "+" for a judge and score, recovery (F − U)/(O − U) ≥ 0.8.
  - **E2.** Where O − U is not "+", F − O is not "−".
  - **E3.** CF − C ≥ −1.0 nats/s under all four judges on ID_run and RA_all (one-sided; open decision 2).
- **Targets:** recovery ≥ 0.95. The pca16 cell agrees in sign with the amplitude cell.

**Stage 3 (not budgeted; needs approval):** end to end on one held-out-animal probe session and one tetrode session whose judges already exist (RS64, BraveLu). Estimate its cost from stage 2's measured single-electrode refit time.

## Validation inside the study

| check | asserts |
|---|---|
| statistics on simulated shanks | a planted-monopole shank (the drift study's simulator) with known dead / noisy / bridged contacts: g_c ≈ 0 for dead; noisy 4× with the bank corrupted consistently gives n_c ≈ 4 (and r_c ≈ 0, since r_c is in that contact's measured noise units), while noisy spikes over a clean bank give r_c ≈ 15; ρ_far ≈ 1 for bridged; healthy contacts' statistics do not depend on the contact pitch once stated in µm |
| units | every statistic is dimensionless after normalizing by measured noise; a 20% global gain change applied to all contacts of a clean shank flags nothing |
| leakage | an assertion that no contact of the animal under test (or of an off-limits session) is in its reference, logged per run |
| wrapper | the onset (m) corruption leaves spikes before the onset bit-identical; re-detection only removes spikes, never adds them |
| remedy | for amplitudes, the kept contacts' noise covariance equals the corresponding block of the full measured covariance exactly; for pca16, the PCA and noise covariance refitted on the kept contacts reproduce `extract/features.py` run on the same clip subset |
| decodes | finite, posteriors normalized; spike counts per electrode logged in every arm (excluded contacts never change the spike count) |

## Deliberately not in this plan

- **Hot contacts as a verdict.** They add spurious detections that masking does not remove; reported only, as in the prospective study.
- **Changing `flag_contacts` (windowed, self-referenced) or its defaults.** It stays the tool for failures that start after training. Combining the two checks is a follow-up once both have passed on their own.
- **A learned masked-contact network as the first predictor.** It comes in only on the stage-0 trigger above.
- **Mid-recording drift.** Covered by the drift-covariance study, not here.
- **Cortex in hippocampal pass counts**, never.

## Open decisions for the user

1. **Toby 0316 in the reference pool?** Default: no, so that Toby 0319 stays a leave-animal-out final check.
2. **One-sided clean criterion.** E3 is pre-stated as one-sided: flagging clean data may not cost more than 1 nats/s, and improvements are allowed. This follows the prospective study's suggestion. Without it, a check that finds SFA03's suspected bridged contacts fails for improving the decode. The mark-level M1 cap on flagged contacts stops a one-sided rule from passing by flagging freely. Confirm or reverse this before the freeze.
3. **Budget.** Stage 2 at ≤ 15 GPU-h, set from estimated single-electrode refit times. If single-electrode parity fails, stage 2 becomes whole refits. Options then: fold 0 only (about 5× the estimate), or stop.

## Decision log

- 2026-12-12: the plan was written. Leave-animal-out reference. Whole-span per-contact verdict with exclusion as the remedy. Two onsets, with the expectation stated that onset (s) may carry no decoding value. Self-referenced `flag_contacts` at the prospective study's settings is the comparison. One-sided clean criterion pending user confirmation. Toby 0316 excluded by default. The confirmation set is labelled not pristine. Track letter H.
