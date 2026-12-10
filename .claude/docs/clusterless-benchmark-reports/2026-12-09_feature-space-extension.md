# sup12 extension: stage 1 (RS58, SFA03; folds 0/2/4). Agent report, 2026-12-09

Folder: `/cumulus/edeno/lowocc/benchmark/priors/feature_space/ext/` (breeze). Rule: `../RULE_ADDENDUM.md` (17:05:57
PST, before any fold-2/4 number; sha256 dbbbc013...) and `../RULE_ADDENDUM_AMEND1.md` (gate G3 event-tie tolerance,
17:30, before any fold-2/4 P1 number). Scripted results: `out/RESULTS_DRAFT.md`, `out/results.json`.

## Verdict

**Stage 1: FAIL under the pre-stated rule, so stage 2 (panel) was not run.**
- Scores pass on both sessions: P1 - R pooled over folds 0/2/4 is above churn on ID and RA, and no fold is
  significantly worse.
- Content: SFA03 is "not shown" (passes); **RS58 is FEWER under all 4 judges pooled** (fails condition c).
- The RS58 FEWER comes from fold 4, where P1 = sup8: FEWER under all 4 judges in that fold alone; folds 0 and 2 are
  "not shown" (descriptive per-fold breakdown, not part of the rule).

## Scores (P1 - R, nats/s, 95% 10 s block bootstrap within fold)

| session | fold | P1 | ID | RA | churn S - R ID / RA |
|---|---|---|---|---|---|
| RS58 | 0 | sup12, 3 SD | +10.3 [+6.8, +13.7] | +5.7 [+3.7, +7.6] | -0.8 / +0.5 |
| RS58 | 2 | sup12, 3 SD | +8.4 [+6.6, +10.1] | +5.2 [+4.0, +6.5] | -1.9 / -1.2 |
| RS58 | 4 | sup8, 3 SD | +9.5 [+5.8, +13.1] | +5.5 [+3.6, +7.4] | -0.6 / -0.4 |
| RS58 | pooled | | **+9.3 [+7.6, +11.0]** | **+5.4 [+4.5, +6.4]** | -1.1 / -0.4 |
| SFA03 | 0 | sup12, 3 SD | +6.1 [+3.4, +9.6] | +6.8 [+5.4, +8.5] | -2.1 / -0.5 |
| SFA03 | 2 | sup12, 3 SD | +2.0 [-0.8, +4.2] | +3.4 [+1.8, +5.4] | -0.3 / +0.2 |
| SFA03 | 4 | sup8, 3 SD | +2.9 [+1.0, +4.6] | +2.7 [+1.5, +3.9] | -0.5 / -0.3 |
| SFA03 | pooled | | **+3.9 [+2.4, +5.5]** | **+4.3 [+3.5, +5.2]** | -1.1 / -0.2 |

Inner selection (training folds only) chose sup12 at 3 SD at fold 2 and sup8 at 3 SD at fold 4 on both sessions
(fold 4 inner Local info: sup8 287.8 vs sup12 277.4 nats/s on RS58; 117.0 vs 115.4 on SFA03).

## Content (symmetric check; content_symmetric symscore unchanged; R = K64, S = seed refit; pooled folds 0/2/4)

| session | judge | lost V / S | gained V / S | net V [95%] / S | label |
|---|---|---|---|---|---|
| RS58 | J1 probe | 182 / 69 | 89 / 85 | -93 [-125, -62] / +16 | FEWER |
| RS58 | J2 KDE 2 cm | 226 / 101 | 68 / 106 | -158 [-193, -124] / +5 | FEWER |
| RS58 | J2b KDE 6 cm | 195 / 90 | 70 / 93 | -125 [-157, -93] / +3 | FEWER |
| RS58 | J3 markGLM | 178 / 68 | 84 / 88 | -94 [-125, -64] / +20 | FEWER |
| SFA03 | J1 probe | 203 / 101 | 156 / 106 | -47 [-94, +1] / +5 | ND |
| SFA03 | J2 KDE 2 cm | 177 / 84 | 124 / 92 | -53 [-94, -12] / +8 | ND |
| SFA03 | J2b KDE 6 cm | 167 / 86 | 139 / 96 | -28 [-66, +9] / +10 | ND |
| SFA03 | J3 markGLM | 207 / 112 | 157 / 108 | -50 [-95, -5] / -4 | ND |

RS58 per fold (J1 lost / gained / net, descriptive): f0 44 / 26 / -18 (not shown); f2 45 / 38 / -7 (not shown);
f4 93 / 25 / -68 [-93, -44] (FEWER under all 4). J1 supported events, RS58 pooled: R 1767 of 2820, P1 1724 of 2482,
seed 1748 of 2804. SFA03 pooled: R 2057 of 3343, P1 2021 of 3201, seed 2034 of 3347.

## Gates (all pass)

- G1: fold-0 SUP features rebuilt by the fold-generic code equal the stored fold-0 features exactly (0.0, both sessions).
- G2: pca16 recomputed vs stored, per fold, below 1e-4; Y noise = I.
- G3: full re-decode of R for folds 2/4 vs the stored decodes: s_id of all 4 judges within 2e-4 per row and 4e-4
  nats/s summed, state within 5e-5. Events are identical except one RS58 f2 event that ends 1 row apart at a float
  tie (P(NL) 0.79999787 vs 0.80000836). The gate was amended for such ties before any fold-2/4 P1 number (AMEND1).
- G4: fold-0 cells reproduce the feature_space P1-K64 and Seed-K64 intervals and the content_symmetric_sup fold-0 P1
  content cell exactly.

## Incidents

- The RS58 lane stopped on the strict G3 event check; it was resumed in a second tmux session after the amendment.
- tables2.py had a bug in the P1 loader (dict has no .files) that stopped both lanes after the fold-2 decodes. No
  result was affected; it was fixed and the runner relaunched (finished steps skipped).

## Resources

- GPU: 11,282 s logged = 3.1 GPU-h (budget ~6; projection 12,100 s). breeze only; GPUs 4-9 via eval/gpulock_breeze,
  at most 2 at once; every claim released. CPU cores 84-87, nice 19, ionice idle.
- Wall time: 17:13-19:10 PST.

## Resume

Done; stage 2 is blocked by the rule. To rerun (finished steps are skipped; tables are recomputed):
`ssh breeze 'tmux new -d -s feature_space2 "bash /cumulus/edeno/lowocc/benchmark/priors/feature_space/ext/scripts/run_all.sh"'`

## Post hoc diagnostic (descriptive only; stage-1 verdict stands), RS58 fold 4

sup12 fixed (D12) vs sup8 (the selected P1); same fold-4 projection, probe_l10 K=64, same decoder. Table: ext/out/diag_sup12_f4.md / .json.
D12 - R ID +10.2 [+6.9, +13.7], RA +6.5 [+4.5, +8.4]; P1 - D12 ID -0.8 [-3.0, +1.0], RA -1.0 [-2.4, +0.4].
Content vs R: D12 is FEWER under all 4 judges (J1 net -56 [-78, -34] vs seed -10); sup8 J1 -68 [-93, -44]. So the fold-4
loss is mostly not specific to sup8: sup12 shows most of it (net -49 to -78 vs -62 to -95), sup8 adds ~20 more lost events.
GPU 1241 s (0.34 h).
