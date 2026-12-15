# Handoff: judge-response diagnostic and component-projection study

## Goal
Find out why the 6 cm KDE judge (`kde6`) does not move on running identity (ID_run), since it alone
decided every RS58 "judge-dependent" result (sup12, csp16, position-dependent means), before testing
more mark-model ideas.

## Current state (all finished, nothing running)
- Component projection (csp16, cwp16): both arms no-go on RS58 and SFA03 fold 0, 3 seeds each.
  Report: `.claude/docs/clusterless-benchmark-reports/2026-12-14_component-projection.md` (commit fbe43ad9).
  Server folder: `/cumulus/edeno/lowocc/benchmark/priors/component_projection/` (`out/verdict.json`).
- Judge-response diagnostic (CPU only, stored decodes, pre-stated rule, RS58 fold 0 only): finished
  2026-12-14 18:17 PST. Report: `.claude/docs/clusterless-benchmark-reports/2026-12-14_judge-response.md`
  (commit 71442a52). Server folder: `/cumulus/edeno/lowocc/benchmark/priors/judge_response/`
  (`RULE.md` sha256 279e0095…, `out/RESULTS_DRAFT.md`, `out/results.json`, `out/posthoc_blur.txt`,
  `markers/report.done`).
- Finding: `kde6` does not register posterior sharpness within ~20 cm of the animal (6 cm blur +0.3
  [−2.1, +2.2] vs −18 to −23 for the other judges; moving 25% of near mass to remote +2.9 vs −9 to −15)
  but does register remote correction (ratio 0.68, band 0.67–1.5). ~85% of running posterior mass is
  within 20 cm, so under the all-four-judges rule only gains that fix remote errors can pass ID_run.
  Position-dependent means is different: judges disagree about specific remote mass (kde6 −0.75).
  Relocation-vs-pattern decomposition was order-dependent everywhere; gives no label.

## Branches
- `docs/clusterless-benchmark-findings`: my commits fbe43ad9 and 71442a52 are on origin. Nothing of
  mine uncommitted. (`.vscode/settings.json` modified on the Mac is not mine.)

## Running jobs
None.

## Next steps (in order, each needs Eric's approval)
1. Run the planted-change part (reading A) on SFA03 fold 0 and folds 2 and 4 of both sessions:
   CPU only, stored baseline decodes, same scripts in `judge_response/scripts/` under a short
   addendum to RULE.md (do not edit RULE.md; it is frozen). About an hour of CPU on breeze, cores
   20–27, `nice -n 19 ionice -c3`.
2. If it holds, Eric decides whether `kde6`'s "0" should count against a change on ID_run.
3. Add the Dec 11–14 reports to `.claude/docs/clusterless-model-findings.md`.

## Decisions waiting on Eric
- Whether to change the four-judge rule for ID_run (nothing changed).
- Whether to run step 1.

## Gotchas
- Stored `__q.npy` posteriors are float16: gate G1 limit had to be 0.15 nats/s (not 0.05); disclosed
  in RULE.md section 1.
- RULE.md section 7 erratum: the gate-only run ended ~18:09, not 18:12 (still before the 18:10:33 freeze).
- Seed-vs-seed NULL pairs show 1–3 nats/s decomposition terms with no real change; don't read
  within-ring pattern terms as signal.
- Final-check reserve sessions (Toby 0319, IM-1478, SC101 sg8–19, CH89) stay untouched.
