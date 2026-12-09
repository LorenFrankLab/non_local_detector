# Symmetric replay-content check (content_symmetric, 2026-12-09)

Folder: `/cumulus/edeno/lowocc/benchmark/priors/content_symmetric/`. Rule: `RULE.md` (13:15 PST, sha256 in
`RULE.sha256`, written before any symmetric number). Tables: `out/tables.md`, `out/RESULTS_DRAFT.md`, `out/results.json`.
Runner finished 14:44 PST (`markers/run_all.done`, 0 failed steps, 168/168 gates pass).

## Short answer

- **No variant matches the K=64 content within the seed-refit churn under the symmetric rule.** That includes K=128 and
  the variants whose old one-sided verdict was PASS (dup, all, nb_a8).
- **Counting gained events does not rescue the benchmark KDE.**
  - SFA03: all four judges say FEWER. The KDE loses 383–632 supported events and gains 177–201. Seed churn: lost
    84–112, gained 92–108.
  - RS58: the judges split by model family. The probe and markGLM judges say FEWER: net −191 and −220 vs churn +16 and +20.
    Both KDE judges say MORE: net +317 [+224, +407] at 2 cm and +195 [+103, +283] at 6 cm. RS58 is "not shown" (needs
    ≥ 3 of 4 judges), so the pair is "not shown".
  - The four panel sessions have the probe judge only. The KDE is FEWER there on all four (net −117 to −638 vs
    churn −23 to +14).
- **The one variant that finds MORE supported content is hist1, on SFA03 only.**
  - SFA03: MORE under all four judges (net +194 to +298 vs churn −4 to +10).
  - RS58: FEWER under both KDE judges and not distinguishable from churn under the other two.
  - So at the pair level it is "not shown".
- **FEWER on both sessions** (count-based): arm C, nb_a8, nb_train and mean_lap.
- **Measured: the old one-sided check was anchored, as suspected.** The seed refit gains about as many supported events
  as it loses (RS58 85 vs 69, SFA03 106 vs 101 under J1; net +16 and +5). So the "lost" count alone halves the churn's
  disagreement. Several variants mostly delete events and gain almost none. Examples: nb_a8 gains 14–24, dup 2–12,
  mean_lap 14–22.
- **Inferred: judge family matters for the KDE in a way it did not for the one-sided verdicts.**
  - On RS58 the KDE's own events are mostly unsupported under the probe-family judges: 36% supported under J1, 34%
    under J3.
  - The same events are mostly supported under the KDE judges: 62% under J2, 52% under J2b.
  - The K=64 events score similarly under all four: 63% / 60% / 53% / 62%.
  - "Supported" is agreement with group-B spikes *under a judge model*, and here that agreement depends on the judge's
    family.

## Definitions (RULE.md; identical for every decoder)

- **Events.** A decoder's events are runs where P(NL-C) + P(NL-F) > 0.8 for ≥ 20 observed rows (40 ms). They use
  A-restricted acausal decodes, per split direction. This is `ccscore.events`, unchanged.
- **Support.** The support of an event of D under judge J is the sum over its rows of
  [s_id_J(D's own posterior) − ID_J(Local at the tracked position)]. The event is supported if the sum is > 0.
- **Overlap.** One event overlaps another if they share at least one row (`ccscore.kept_mask`).
- **Pair quantities** for a pair (R = K64, V), per judge:
  - lost = supported R events not overlapped by V (the old L);
  - gained = supported V events not overlapped by R;
  - net = gained − lost.
  - Also reported: event and supported counts, support nats, matched counts, unmatched events and their supported
    fraction.
- **Pooling.** Both splits are summed. Folds 0/2/4 are summed (pairs 1, 3, 4). Pair 2 is fold 0 only.
- **Churn S.** The seed refit (K=64, `mark_random_state=1`) against the same R.
- **Intervals.** 10 s blocks by event start, keyed by fold. The block universe is every block with an event start of
  R, V or S. Blocks are resampled within fold, 2000 draws, seed 0, paired between V and S. 95% percentile intervals.
- **Decision rules.**
  - **WITHIN churn:** dL = lost_V − lost_S ≤ 0, dG ≤ 0 and d|net| = |net_V| − |net_S| ≤ 0 (point estimates); `*` marks
    borderline.
  - **MORE:** net_V > 0 and the lower bound of net_V − |net_S| > 0.
  - **FEWER:** net_V < 0 and the upper bound of net_V + |net_S| < 0.
  - **Session level:** the label must hold under ≥ 3 of 4 judges.
  - **Pair level:** the label must hold on both RS58 and SFA03.
- **Judges.**
  - J1: probe_l10.
  - J2: KDE 2 cm.
  - J2b: KDE 6 cm.
  - J3: markGLM_l10.

## Reproduction and checks (all pass)

- **Old lost counts reproduced exactly with the symmetric code.**
  - content_check_robustness `verdict.json`: 540/540 cells (L and Lc, every variant × churn × judge, fold 0 and pooled).
  - panel_kde_churn: 18/18. Examples: RS58 KDE 316 vs seed 69, SFA03 597 vs 101, SC104 765 vs 92.
  - kde_baseline_check: 8/8. RS58 Seed/A/C/D: 15/132/117/110. SFA03: 21/181/190/180.
- **Symmetry identity.** gained(R, V) == lost(V, R): 54/54 at stage 1, and again in the final run.
- **Simulated-event self-test.** Hand-built posteriors with known counts gave lost 2, gained 2, matched 4/4, supported-both 4.
- **Re-decodes reproduced the stored decodes of the same fits.**
  - GPU (KDE f0/2/4, arms C and D): J1 s_id ≤ 2.8e-14 per row, states 0. Gate: 1e-4 / 1e-5.
  - CPU (dup, all, hist1, mean_lap): J1 s_id and states diff 0.
  - The fold-0 KDE J3 from the GPU re-decode vs checks2's CPU decode: ≤ 1.9e-3 per row. This is the known GPU/CPU gap;
    reported, not gated.
- **R events.** CC face vs checks2 K64 face give identical events on all 12 session × fold × split cells.

## Results (pooled folds 0/2/4 unless noted)

All entries are V / S (S = seed churn), with the 95% interval of net_V. Labels: W = WITHIN, B = BEYOND, M = MORE,
F = FEWER, ND = not distinguishable.

### Pair 1: benchmark KDE vs K64

| session | judge | lost | gained | net V [95%] / S | within | more |
|---|---|---|---|---|---|---|
| RS58 | J1 | 316 / 69 | 125 / 85 | −191 [−284, −111] / +16 | B | F |
| RS58 | J2 | 139 / 101 | 456 / 106 | +317 [+224, +407] / +5 | B | M |
| RS58 | J2b | 185 / 90 | 380 / 93 | +195 [+103, +283] / +3 | B | M |
| RS58 | J3 | 331 / 68 | 111 / 88 | −220 [−313, −138] / +20 | B | F |
| SFA03 | J1 | 597 / 101 | 177 / 106 | −420 [−508, −337] / +5 | B | F |
| SFA03 | J2 | 383 / 84 | 201 / 92 | −182 [−252, −113] / +8 | B | F |
| SFA03 | J2b | 406 / 86 | 191 / 96 | −215 [−293, −139] / +10 | B | F |
| SFA03 | J3 | 632 / 112 | 190 / 108 | −442 [−532, −355] / −4 | B | F |

- Session labels: RS58 not shown (2 F, 2 M); SFA03 FEWER.
- Fold 0 only: RS58 not shown (2 FEWER); SFA03 FEWER (4 of 4).

### Pair 1: K128 vs K64

| session | judge | lost | gained | net V [95%] / S | within | more |
|---|---|---|---|---|---|---|
| RS58 | J1 | 97 / 69 | 94 / 85 | −3 [−28, +22] / +16 | B (dL,dG) | ND |
| RS58 | J2 | 115 / 101 | 106 / 106 | −9 [−40, +21] / +5 | B* | ND |
| RS58 | J2b | 116 / 90 | 101 / 93 | −15 [−46, +16] / +3 | B | ND |
| RS58 | J3 | 103 / 68 | 92 / 88 | −11 [−36, +15] / +20 | B (dL,dG) | ND |
| SFA03 | J1 | 148 / 101 | 125 / 106 | −23 [−55, +9] / +5 | B | ND |
| SFA03 | J2 | 128 / 84 | 102 / 92 | −26 [−56, +3] / +8 | B | ND |
| SFA03 | J2b | 125 / 86 | 111 / 96 | −14 [−43, +15] / +10 | B | ND |
| SFA03 | J3 | 156 / 112 | 126 / 108 | −30 [−62, +1] / −4 | B | ND |

- K128 loses and gains a few dozen more events than the seed does. Its net is not distinguishable from churn under
  any judge.

### Pair 2: kde_baseline_check arms (fold 0)

| arm | session | J1 net V / S | J2 | J2b | J3 | session label |
|---|---|---|---|---|---|---|
| C | RS58 | −87 [−155, −35] / +9 | −39 / −1 (ND) | −49 / +2 | −93 / +13 | FEWER (3 of 4) |
| C | SFA03 | −177 / +5 | −153 / −1 | −142 / +0 | −184 / +8 | FEWER |
| D | RS58 | −72 [−145, −21] / +9 | +13 [−35, +52] / −1 (ND) | −17 [−73, +28] / +2 (ND) | −78 / +13 | not shown |
| D | SFA03 | −168 / +5 | −146 / −1 | −128 / +0 | −181 / +8 | FEWER |

- Lost / gained under J1: C RS58 117 / 30 (seed 15 / 24); D RS58 110 / 38.
- Pair labels: C finds FEWER; D not shown.

### Pair 3: content_check_robustness variants

Net V / S under J1, J2, J2b, J3; session labels for RS58 / SFA03.

| variant | RS58 net (J1, J2, J2b, J3) | SFA03 net (J1, J2, J2b, J3) | session labels | pair |
|---|---|---|---|---|
| amp | −194, −250, −220, −189 | −65, −25, −26, −77 | FEWER / not shown | not shown |
| dup | −24, −34, −31, −22 | −35, −29, −33, −35 | not shown / not shown | not shown |
| all | −6, −13, −14, −4 | −33, −26, −28, −32 | not shown / not shown | not shown |
| nb_a8 | −83, −108, −95, −95 | −90, −72, −64, −89 | FEWER / FEWER | FEWER |
| nb_train | −125, −152, −136, −128 | −185, −139, −131, −199 | FEWER / FEWER | FEWER |
| hist1 | −51, −148, −99, −31 | +290, +194, +236, +298 | not shown / MORE | not shown |
| mean_lap | −69, −90, −85, −70 | −225, −193, −183, −245 | FEWER / FEWER | FEWER |

Seed churn net: RS58 +16, +5, +3, +20; SFA03 +5, +8, +10, −4.

- **dup** gains only 2–12 supported events against the churn's 85–108. Its RS58 lost count is 26 vs 69, so dL and dG
  pass. It fails only on |net| (24 vs 16; borderline).
- **all** is WITHIN on RS58 under J1 and J3 (borderline), but not under the KDE judges, and not on SFA03.
- **nb_a8** creates almost no events outside R: 33 / 30 unmatched V events. It only removes events, so its net is
  negative by construction.
  - Its total supported nats are close to R's: SFA03 19180 vs 18704 under J1.
  - The count-based FEWER therefore overstates its content cost. This is inferred; net nats are reported, not deciding.
- **hist1** makes more events on SFA03 than R: 4078 vs 3343. It has 1277 unmatched events, of which 422 are supported
  under J1 (33%).
  - Net nats are +1166 vs churn +50 (J1) and +773 vs −50 (J2b).
  - On RS58 it has fewer supported events than R: 1569 vs 1767 (J1).

### Pair 4: panel sessions (probe judge only; per-judge labels only)

| session | KDE lost / gained (S) | KDE net (S) | J1 label | K128 net (S) | K128 J1 label |
|---|---|---|---|---|---|
| SC104 CA1 | 765 / 127 (92 / 69) | −638 [−807, −486] (−23) | B, FEWER | +16 [−19, +51] (−23) | B (dL,dG), ND |
| IM-1871 | 302 / 185 (93 / 107) | −117 [−161, −71] (+14) | B, FEWER | −9 [−37, +20] (+14) | B (dL), ND |
| RS45 | 277 / 106 (84 / 84) | −171 [−225, −122] (+0) | B, FEWER | −7 [−37, +24] (+0) | B, ND |
| IM-1994 | 191 / 36 (60 / 61) | −155 [−194, −118] (+1) | B, FEWER | −7 [−31, +17] (+1) | B*, ND |

No other judge exists for these sessions, so no session-level verdict is claimed (RULE.md 3).

## Verdicts under RULE.md

| pair | within churn | more content |
|---|---|---|
| KDE vs K64 | no | not shown (SFA03 FEWER; RS58 judge-split) |
| K128 vs K64 | no | not shown (ND everywhere) |
| arm C | no | FEWER |
| arm D | no | not shown (SFA03 FEWER; RS58 not shown) |
| amp | no | not shown (RS58 FEWER) |
| dup | no | not shown |
| all | no | not shown |
| nb_a8 | no | FEWER |
| nb_train | no | FEWER |
| hist1 | no | not shown (SFA03 MORE; RS58 not) |
| mean_lap | no | FEWER |
| panel KDE, panel K128 | incomplete (J1 only) | incomplete |

The pre-stated test for "V finds MORE independently supported content than R" is net > 0 beyond churn under ≥ 3 of 4
judges. It is met on SFA03 by hist1 and nowhere else.

## Skipped or limited

- Nothing was skipped for lack of a posterior.
  - The KDE, C and D had only J1 stored. They were re-decoded on GPU with all four judges.
  - dup, all, hist1 and mean_lap were re-decoded on CPU with patched copies of their own decoders.
- Panel sessions (pair 4) are J1 only. No KDE or markGLM judge was ever built for them. Building them is a separate job
  and was not in scope.

## Timings and resources

- **GPU.** 20 split-decodes, 83–100 s each, 13:15–13:46 PST: **0.52 GPU-h** total (budget 2 GPU-h). One GPU at a time
  (3 or 2) under the eval lock protocol. Peak RSS 7–17 GB.
- **CPU, stage B.** 24 split-decodes (HT and PR lanes in parallel, 2 cores each, cores 92–93 and 94–95), 13:46–14:44:
  **58 min wall**, about 4.5–5 min and 13–14 GB RSS each.
- **CPU, scoring.** symscore.py takes ~50 s and peaks at 6 GB.
- **Cores.** 92–95. They were free at 13:10. Other studies were on 32–35 and 80–87; finished studies had used 72–79
  and 88–91.
- **Wall time.** 13:07–14:45 PST.

## What was built

- `scripts/symscore.py`: the symmetric scorer.
  - Events, overlap and support use ccscore definitions.
  - It runs the paired bootstrap and the decision rules.
  - It also runs the gates: lost reproduction against three studies, the symmetry identity, the self-test and the
    re-decode gates.
- `scripts/make_patched.py` generates `scripts/patched/zdecode_j.py`. It is a copy of kde_baseline_check's `zdecode.py`
  that writes here and adds s_id for all four judges.
- `scripts/make_patched_htpr.py` generates `hdecode_j.py` and `prdecode_j.py`, copies of the history_terms and
  predictive_rates decoders that also score all judges.
- All patches are asserted single-occurrence edits. Model, likelihood and decode are unchanged.
- Runner: `run_all.sh`, helpers `scripts/lib.sh` and `scripts/env.sh`, smoke test `scripts/smoke_gpu.sh`.

## Caveats

- **One seed draw.** The churn is a single seed refit. WITHIN needs all three point estimates (lost, gained, |net|)
  ≤ that one draw.
  - Inferred: even a second seed refit would often fail this. Each quantity alone is a near coin flip against one draw.
  - So "not within churn" is a strict bar. MORE and FEWER, which use intervals, are the more informative labels.
- **Counts, not nats.** net counts events.
  - A variant that merely deletes events (nb_a8) is FEWER even when its total supported nats match R.
  - A variant that fragments or adds many short events gets more chances to gain. hist1 on SFA03 has 22% more events.
  - Net nats are in the tables but do not decide.
- **The support threshold is > 0 nats.** No chance-level baseline was measured, i.e. how often a random non-local
  window is "supported". The supported fraction of unmatched events is reported as a partial guide.
- **Family-matched judging (RS58 KDE).** The KDE judges reward the KDE decoder's events and the probe-family judges
  reward the probe decoder's.
  - The 2 cm KDE judge is known to favour spread posteriors (RULE_ADDENDUM of content_check_robustness).
  - The 6 cm judge also says MORE, though.
  - Measured: the split is not an artefact of R's events. K64 events are supported at similar rates under all judges.
  - Not determined: whether the KDE judges see real content that the mixture misses, or share the KDE decoder's bias.
- **hist1's MORE is one session.** It reverses on RS58.

## Resume / rerun

- Everything is done (`markers/run_all.done`). To rerun or resume:
  `ssh breeze 'tmux new -d -s content_symmetric "bash /cumulus/edeno/lowocc/benchmark/priors/content_symmetric/run_all.sh"'`
  Finished steps are skipped.
- Tables only (~1 min):
  `ssh breeze 'cd /cumulus/edeno/lowocc/benchmark/priors/content_symmetric && source scripts/env.sh && run scripts/symscore.py'`

## What's next (suggestions, not started)

- Build a KDE-6 cm and markGLM judge for the four panel sessions. That makes pair 4 decidable.
- Measure a chance-level support rate. Score shifted copies of each decoder's events against the same judge.
- Add a second seed refit to turn the churn into a distribution. This needs GPU: about 1 h per RS58 fit and 1.5 h per
  SFA03 fit.
- Look at RS58 KDE-gained events directly. Do their B-shank spikes form sequences, or is it diffuse support?
