# SFA03 PFC artifact audit on folds 2 and 4

Subagent report, saved 2026-12-04. Text is the agent's own; reading only, nothing was run.

---

## SFA03 PFC artifact audit, folds 2 and 4 (thr60_pca16_probe_l10): batch 1

**`AGENT_REPORT.md` is not updated yet.** zephyr and breeze have been unreachable from here since about 20:30 PST (more than 70 min at the time of writing). This message is the report; it needs copying into `/cumulus/edeno/lowocc/benchmark/priors/artifact_audit/pfc/AGENT_REPORT.md` once the hosts are back.

**Jobs stuck behind the outage.** They are in tmux `prior_artifact_audit` on zephyr (should keep running) and write to `logs/` there:
- the last fold-2 decodes: jerk windows, the two electrode subsets, and the decode summary;
- the fold-0 electrode-subset decodes (`run_f0_keep.sh`);
- the James noise bins, which were launched early.

Everything below completed before the connection dropped.

**Method, same as fold 0.** Decodes cover the first 300 s of each held-out fold on CPU. Artifact arms are compared with controls matched in spike count inside that span: uniform random windows, and the same events circularly shifted within the span. Flag = state-covariance common-mode z > 4.51.

### 1. Score summary per fold

Pilot numbers are for the full fold; the second column of each pair is the 300 s decode span.

| fold | info (full fold / 300 s) | Local (full / 300 s) | Local running (300 s) | share of info from non-local states (full / 300 s) |
|---|---|---|---|---|
| f0 | 219.9 / 202.4 | 76.4 / 49.1 | +57.9 | 65% / 76% |
| f2 | 176.7 / 146.3 | 48.2 / 11.4 | +108.3 | 73% / 92% |
| f4 | 354.1 / 420.7 | 42.1 / 39.1 | **−62.0** | 88% / 91% |

How much each kind of removal costs beyond its controls (nats/s, share of the 300 s score):

| fold | flagged spikes | ±10 ms around flagged spikes | ±10 ms around jerk samples |
|---|---|---|---|
| f0 | −3.6 (1.8%) | −15.0 to −20.2 (7-10%) | −20.6 to −28.7 (10-14%) |
| f2 | −7.7 (5.3%): −8.24 against −0.55 random | −13.6 to −16.0 (9-11%): −21.96 against −8.38 / −5.97 | not finished |
| f4 | −32.4 (7.7%): −44.6 against −12.2 random | −39.6 to −104.7 (9-25%): −130.9 against −91.3 / −26.2 | −18.0 to −26.5 (4-6%): −29.9 against −11.9 / −3.4 |

- In fold 4, dropping the flagged windows raises Local (39 → 52) and coverage (0.49 → 0.57); Local running improves from −62 to −38.
- Jerks are much rarer in folds 2 and 4: 385 and 457 jerk samples against 1767 in fold 0. Near-jerk time is 9 s per fold. The jerk-locked tests are therefore weak there.

### 2. Do the top components keep their rate maps?
Script `comp_flagfree.py`, logs `logs/comp_flagfree_f{0,2,4}.log`: r between each top-15 component's empirical held-out map with and without spikes in flagged ±10 ms windows.

| fold | r range | detail |
|---|---|---|
| f0 | 0.918-0.999 | the low end is (6,16), the jerk-associated component |
| f2 | 0.958-0.999 | — |
| f4 | 0.854-1.000 | 13 of 15 at ≥ 0.96; (6,45) 0.85, (3,62) 0.94 |

- The jerk-free maps (spikes more than 100 ms from any jerk) give r ≈ 1.00 in folds 2 and 4. That is uninformative: 95% of spikes are jerk-free there.
- **Local evidence in jerk-free time** (more than 100 ms from any jerk):

| fold | jerk-free Local | overall Local |
|---|---|---|
| f0 | 80.8 | 76.4 |
| f2 | 44.1 | 48.2 |
| f4 | 49.9 | 42.1 |

  In fold 4, the near-jerk moments have Local −437 nats/s: they are badly explained, not informative.
- **Jerk-locked components** (at least 75% of spikes near a jerk):
  - f0: 8 components, +1.2% of component information;
  - f2: 17 components, −8.8 nats/s (they cost Local information);
  - f4: 7 components, −0.6%.

### 3. Common-mode flags on sg16-19 over the session
Script `flag_timecourse.py`, output `out/flag_timecourse_*.json`.

| shank | flags/s by fold (f0 / f1 / f2 / f3 / f4) | share near a jerk, f3-f4 |
|---|---|---|
| sg16 | 0.01 / 0.88 / 1.37 / 3.07 / 2.41 | 0.69 / 0.41 |
| sg17 | 0.00 / 0.76 / 1.31 / 3.73 / 2.51 | 0.76 / 0.48 (3.5-5.4% of its spikes flagged) |
| sg18 | 0.01 / 0.49 / 0.87 / 0.70 / 1.74 | about 0.05 |
| sg19 | 0.01 / 0.67 / 1.09 / 0.93 / 2.37 | about 0.05 |
| sg21-23 | 1.9-2.4 in f0, falling to 0.45-0.87 | — |

- On sg16-17 the flags are mostly head-motion locked; on sg18-19 they are common-mode but not jerk-locked.
- The fold-4 decode span is worse than the fold-4 average: sg16 and sg17 run at 4.1 and 4.3 flags/s there.
- **Per-electrode split in fold 4** (identity / multi-unit, nats/s): e0 2.5 / 0.9, e1 −4.1 / +4.5, e2 −1.9 / +3.1, e3 2.0 / 2.5.
  - sg16-19 supply 11.0 of the 14.1 multi-unit term.
  - Their identity term is negative: their marks in fold 4 fit the trained components worse than unlabelled multi-unit activity at the position does.

### 4. Fold 4: what drives the 354?
Decoding with a subset of electrodes (the model and its frozen flat restricted to those shanks), fold 4, 300 s:

| shanks | info | Local | Local running | cov95 | MAP error |
|---|---|---|---|---|---|
| all 7 | 420.7 | 39.1 | −62.0 | 0.489 | 26.8 |
| sg21-23 only | **115.2** | 42.3 | **+35.5** | **0.766** | 29.8 |
| sg16-19 only | **344.0** | −3.2 | −97.6 | 0.425 | 44.5 |

- **About 80% of the fold-4 score comes from sg16-19,** and those shanks carry no Local evidence. They raise the score only through non-local explanations, while degrading tracking (coverage 0.43, Local running −98).
- On sg21-23 alone, dropping flagged windows costs nothing beyond random windows (98.4 against 98.2).
- **The pilot agent's suspicion is right in direction but incomplete.** sg16-19 dominate fold 4, and their common-mode events rise from about zero in fold 0 to 2-4/s in folds 3-4. But dropping flagged spikes or windows on every shank leaves 290 nats/s, still far above the 115 from sg21-23. Most of sg16-19's excess "information" is in their ordinary spikes: the recording on those shanks changes after fold 0 (common-mode events, negative identity), not only at the flagged events.
- **Missing comparison:** the same subset decode on fold 0 is still queued. Until it finishes I cannot say how much of fold 0's score sg16-19 carried.

### 5. Do the fold-0 conclusions hold?
- **"Artifacts explain 2-14% of the score":** holds for fold 2 (5-11%). It understates fold 4:
  - flagged and jerk windows explain 4-25% there, depending on the control;
  - the shanks that develop the common-mode problem (sg16-19) carry about 80% of the fold-4 score with zero Local.
- **"About 75% of information is non-local":** holds or is stronger in every fold (65-92%; 88-91% in fold 4).
- **"The Local part is real":** holds for folds 0 and 2. Local running is +58 and +108, and maps are stable without flagged spikes. In fold 4 it holds only for sg21-23 (+35.5 Local running); the 7-shank Local running is negative (−62).

### 6. Cleanest whole-session treatment (post hoc, no refits)
- **Drop sg16-19 for the whole session, and drop flagged ±10 ms windows at decode on sg21-23.**
- Measured on fold 4 (300 s): info 420.7 → 115.2; Local 39.1 → 42.3; Local running −62 → +35.5; cov95 0.49 → 0.77. The window drop on sg21-23 costs nothing extra (98.4 against 98.2 for random windows).
- Dropping flagged windows on all shanks without removing the shanks is not enough: 290 info, Local running −38, cov95 0.57.
- **Cost on fold 0 is still unmeasured** (job queued). sg16-19 were clean in fold 0, with identity 5.6 / 4.9 / 6.8 / 8.5 nats/s, so dropping them costs some real Local information there. A per-fold rule (drop sg16-19 from fold 1 on) would keep it, but needs whole-session fits that exclude those shanks' later spikes.

Scripts: `flag_timecourse.py`, `comp_flagfree.py`, `run_fold_pipeline.sh` (per fold), `run_f0_keep.sh`, `decode_arms_pfc.py --keep` (electrode subsets), `make_span_controls.py --out`. Outputs are in `out/dec_f2/`, `out/dec_f4/` and `logs/` in `/cumulus/edeno/lowocc/benchmark/priors/artifact_audit/pfc/`.

**Batch 2 (James PFC) has started, not finished.** No accelerometer on James, so the flags are common-mode only. The state labels are built from speed (`labels/binlabels_james_0914_02_r1_pfc.npz`), and the noise bins for sg4-11 were launched before the outage. The James audit and the cross-session statement will come as a second report.
