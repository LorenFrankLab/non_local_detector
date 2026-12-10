# Symmetric content check of the supervised feature space (content_symmetric_sup, 2026-12-09)

Folder: `/cumulus/edeno/lowocc/benchmark/priors/content_symmetric_sup/` (breeze). Rule: `RULE.md`, written 16:33 PST
before any number of this study (sha256 in `RULE.sha256`; no amendments). Scripted results: `out/RESULTS_DRAFT.md`,
`out/results.json`. Runner finished 16:48 PST: `markers/run_all.done`, 49/49 gates pass.

## Short answer

- **P1 (sup12 K=64) does not find different supported events. It finds about the same ones, minus a few.**
  - It gains as many supported events outside R as the seed refit does (J1: 26 vs 24 RS58, 32 vs 26 SFA03).
  - It loses about 30 more supported R events than the seed does (44 vs 15 RS58, 54 vs 21 SFA03).
  - Net, it has 18–39 fewer supported events than R, out of 420–610 supported, under every judge on both sessions.
    The seed's net is −1 to +13.
- **Under the rule this is not "FEWER".** Only the 2 cm KDE judge says FEWER (on both sessions). J1, J2b and J3 say
  not distinguishable from churn. So both sessions are "not shown", and the pair is "not within churn, not shown".
- **P1 drops mostly unsupported events.** It makes fewer events than R (842 vs 953 RS58, 849 vs 892 SFA03).
  - Its supported count is nearly unchanged under the probe-family judges (J1: 606 vs 610 and 555 vs 557).
  - So its supported fraction is higher: J1 72% vs 64% (RS58), 65% vs 62% (SFA03). The KDE judges show little change.
- **P3 (sup12 K=128) and P2 (pca12 K=64) look the same in kind.** Neither gains beyond churn. Each loses a little more
  than churn. Both are "not shown" on both sessions. P2's excess loss is the smallest (+8 to +21 events).
- **The stored pca16 K=128 behaves the same way** (J1 lost 29 / 41, gained about at seed level, ND under every judge). So this pattern
  comes with any change of features or K. It is not specific to supervision.

## Labels (fold 0; W/B = within/beyond churn; ND = not distinguishable)

| V | session | J1 probe | J2 KDE 2 cm | J2b KDE 6 cm | J3 markGLM | session |
|---|---|---|---|---|---|---|
| P1 sup12 K64 | RS58 | B, ND | B, FEWER | B, ND | B, ND | not within; not shown |
| P1 sup12 K64 | SFA03 | B, ND | B, FEWER | B, ND | B, ND | not within; not shown |
| P3 sup12 K128 | RS58 | B, ND | B, FEWER | B, ND | B, ND | not within; not shown |
| P3 sup12 K128 | SFA03 | B, ND | B, ND | B, FEWER | B, ND | not within; not shown |
| P2 pca12 K64 | RS58 | B, ND | B*, ND | B, ND | B, ND | not within; not shown |
| P2 pca12 K64 | SFA03 | B, ND | B, FEWER | B, ND | B, ND | not within; not shown |
| pca16 K128 (stored) | RS58 / SFA03 | B, ND | B*/B, ND | B*/B, ND | B, ND | not within; not shown |
| benchmark KDE (stored) | RS58 | B, FEWER | B, ND | B, ND | B, FEWER | not within; not shown |
| benchmark KDE (stored) | SFA03 | B, FEWER | B, FEWER | B, FEWER | B, FEWER | not within; FEWER |

Pair level: P1, P3 and P2 are all "within churn: no; more content: not shown".

## Lost / gained / net (V [95%] / seed churn S)

| V | session | judge | lost | gained | net V [95%] / S | f = net_V + \|net_S\| [95%] |
|---|---|---|---|---|---|---|
| P1 | RS58 | J1 | 44 / 15 | 26 / 24 | −18 [−32, −2] / +9 | −9 [−28, +12] |
| P1 | RS58 | J2 | 57 / 32 | 18 / 31 | −39 [−53, −26] / −1 | −38 [−47, −16] |
| P1 | RS58 | J2b | 50 / 27 | 21 / 29 | −29 [−45, −12] / +2 | −27 [−40, +1] |
| P1 | RS58 | J3 | 47 / 19 | 25 / 32 | −22 [−37, −6] / +13 | −9 [−30, +14] |
| P1 | SFA03 | J1 | 54 / 21 | 32 / 26 | −22 [−40, −3] / +5 | −17 [−36, +11] |
| P1 | SFA03 | J2 | 56 / 20 | 28 / 19 | −28 [−47, −10] / −1 | −27 [−42, −3] |
| P1 | SFA03 | J2b | 46 / 18 | 26 / 18 | −20 [−36, −4] / +0 | −20 [−32, +3] |
| P1 | SFA03 | J3 | 56 / 22 | 33 / 30 | −23 [−41, −6] / +8 | −15 [−36, +10] |
| P3 | RS58 | J1 / J2 / J2b / J3 | 49 / 51 / 48 / 51 | 31 / 24 / 26 / 31 | −18 / −27 / −22 / −20 | ND / FEWER / ND / ND |
| P3 | SFA03 | J1 / J2 / J2b / J3 | 62 / 59 / 58 / 64 | 40 / 33 / 27 / 42 | −22 / −26 / −31 / −22 | ND / ND / FEWER / ND |
| P2 | RS58 | J1 / J2 / J2b / J3 | 36 / 40 / 41 / 40 | 24 / 24 / 16 / 29 | −12 / −16 / −25 / −11 | all ND |
| P2 | SFA03 | J1 / J2 / J2b / J3 | 38 / 39 / 30 / 42 | 24 / 14 / 19 / 26 | −14 / −25 / −11 / −16 | ND / FEWER / ND / ND |
| S (seed) | RS58 | J1 / J2 / J2b / J3 | 15 / 32 / 27 / 19 | 24 / 31 / 29 / 32 | +9 / −1 / +2 / +13 | — |
| S (seed) | SFA03 | J1 / J2 / J2b / J3 | 21 / 20 / 18 / 22 | 26 / 19 / 18 / 30 | +5 / −1 / +0 / +8 | — |

FEWER needs the upper bound of f below 0. For P1 that holds only under J2. Full rows (dL, dG, d|net|, m, net nats,
unmatched events) are in `out/RESULTS_DRAFT.md`.

## Supported fraction of each model's own events (J1 probe; other judges in RESULTS_DRAFT)

| session | R K64 | seed | P1 | P3 | P2 | pca16 K128 | KDE |
|---|---|---|---|---|---|---|---|
| RS58 | 610/953 (64%) | 605/939 (64%) | 606/842 (72%) | 634/880 (72%) | 610/908 (67%) | 590/883 (67%) | 357/792 (45%) |
| SFA03 | 557/892 (62%) | 561/912 (62%) | 555/849 (65%) | 565/846 (67%) | 533/885 (60%) | 549/861 (64%) | 412/571 (72%) |

J3 gives the same picture: P1 71% vs R 64% (RS58), 67% vs 64% (SFA03). Under the KDE judges P1 is within 4 points
of R.

## Different or worse? (plain reading)

- **Measured:**
  - The "lost +29 / +33" of the one-sided check is real, but it is not replaced by other supported events: gained
    stays at seed level.
  - So P1 is not "different events". It is the same supported content minus about 3–7% of supported events, plus
    about 100 (RS58) or 40 (SFA03) fewer unsupported events.
  - The pre-stated test cannot call that FEWER under 3 of 4 judges. Only the 2 cm KDE judge does.
- **Measured, reported but not deciding:** P1's events carry more total support than R's under the probe-family
  judges, and less under the KDE judges.
  - J1: RS58 19670 vs 19181 nats (seed 19415); SFA03 7178 vs 6366 (seed 6291).
  - J2 KDE 2 cm: RS58 26593 vs 27443; SFA03 7276 vs 7824.
- **Inferred:**
  - P1 is a slightly more conservative event detector. It drops weakly supported events and keeps a few fewer
    supported ones.
  - That is "slightly fewer", not "worse content" and not "new content".
  - It is the same kind of change as K=128 or a pca12 basis, a bit larger.
  - The KDE-family judges are the ones that penalise it, as with the KDE decoder in content_symmetric (judge
    family matters).

## Checks (all pass, 49/49)

- **content_symmetric reproduced exactly.** Its fold-0 cells for pca16 K128 and the KDE match in every number and
  label (all judges, V, S, d, labels; 4/4). This covers R, S, the judges and the code path.
- **feature_space one-sided lost counts reproduced exactly (J1, fold 0; 10/10):** P1 44/54, P2 36/38, P3 49/62,
  seed 15/21, K128 29/41.
- **Re-decodes of the stored P1/P2/P3 fits match the stored feature_space decodes.** J1 s_id and states differ by 0
  in all 12 split-decodes; the gate is 1e-4 / 1e-5.
- **Smoke.** The 20 s slice matches the stored decode to 3.7e-6 away from the slice edge. Edge rows differ by up to
  0.21, as expected for a truncated acausal slice.
- **Symmetry identity** gained(R, V) == lost(V, R): 24/24. symscore selftest passes.

## Resources

- **GPU.** 13 decodes (1 smoke and 12 full), 74–124 s each: **1285 GPU-s = 0.36 GPU-h** (budget ~3).
  - breeze only: GPUs 9, 6 and 5 through eval/gpulock_breeze, at most 2 at once.
  - All locks were released.
- **CPU.** Cores 92–95, nice 19, ionice idle. Scoring takes ~15 s.
- **Wall time.** 16:36–16:48 PST.

## What was built

- **`scripts/make_patched.py`** generates `scripts/patched/zdecode_j.py`. It is feature_space's `zdecode.py` with
  content_symmetric's edits: output here, and s_id for all four judges.
- **`scripts/symscore_sup.py`** imports content_symmetric's `symscore.py` unchanged. It adds a P1/P2/P3 loader and
  the gates.
- **Runner and helpers:** `run_all.sh`, `scripts/lib.sh`, `scripts/env.sh`.
- **Decodes:** `out/dec/<ds>/f0/<split>/probe_*.npz`.

## Caveats

- One seed draw for churn. Fold 0 only. Two sessions; held-out windows of 242 s and 300 s.
- Counts, not nats, decide. A detector that drops weak events loses count without losing much support.
- "Supported" means agreement with group-B spikes under a judge model, and it depends on the judge family.

## Resume / rerun

- Everything is done. To rerun (finished steps are skipped):
  `ssh breeze 'tmux new -d -s content_sym_sup "bash /cumulus/edeno/lowocc/benchmark/priors/content_symmetric_sup/run_all.sh"'`
- Scoring only:
  `ssh breeze 'cd /cumulus/edeno/lowocc/benchmark/priors/content_symmetric_sup && source scripts/env.sh && run scripts/symscore_sup.py'`
