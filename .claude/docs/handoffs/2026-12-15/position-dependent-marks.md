# Handoff: position-dependent mark models on K=64 (stages 1-3), 2026-12-15

## Goal

Test whether letting a probe-mixture component's marks depend on position improves clusterless decoding beyond the
stored K=64 fits (60 µV, whitened pca16, 10 cm prior). The user approved three stages, each with a rule frozen before
any result:

1. A no-refit screen of position-dependent component means.
2. A learned mark-by-position term on top of K=64 (the "tilted mixture").
3. Position-dependent means inside the mixture's EM, as package code. This opens only if stage 1's decode test
   reads "better".

## Current state: finished, nothing running

| study | breeze folder | result |
|---|---|---|
| Stage 1 screen | `/cumulus/edeno/lowocc/benchmark/priors/position_means/` | passes on a proxy score (tracked-position information): RS58 +66, SFA03 +41 nats/s (arm B) |
| Stage 1 decode test | `/cumulus/edeno/lowocc/benchmark/priors/position_means_decode/` | **tie** on RS58 fold 0, leaning positive (curated-unit judges +6 on identity while running; no running deficit; less mass at a wrong position). SFA03 not run, by rule. 4.74 GPU-h |
| Stage 2 tilted mixture | `/cumulus/edeno/lowocc/benchmark/priors/mark_position_interaction/` | **tie** on both sessions: RS58 split (worse while running on 3 of 4 judges, better still); SFA03 +1 to +7 on every judge, 1 of 3 fits better. Both raise mass near a wrongly supplied position. 9.88 GPU-h |
| Stage 3 | none | stays closed |

Each study folder has `RULE.md` (frozen, hashed), `STATUS.md` (dated notes and the reads), `out/RESULTS_DRAFT_*.md`,
`out/verdict_*.json`. Spot-check scripts: `position_means_decode/dev/spot_dirs.py`, `dev/chk_summary.py`;
`mark_position_interaction/dev/spot_sfa03.py`.

## Branches

- `docs/clusterless-benchmark-findings`: on GitHub, at 71442a52 or later. My commits c5c437e4 (screen report),
  366fbc4d (decode-test report) and 0388ce99 (stage 2 report) are there. Reports are in
  `.claude/docs/clusterless-benchmark-reports/2026-12-14_{position-means-screen,position-means-decode,mark-position-interaction}.md`,
  each with a line in `.claude/docs/clusterless-model-findings.md`.
- No package code was written. Nothing of mine is uncommitted. `.vscode/settings.json` is modified on the Mac but not
  by me; I left it alone.

## Running jobs

None. tmux sessions `pmd` and `mpi` on breeze have exited ("RS58 fold 0 is not read as better" and "ALL DONE").

## Next steps (only if the user wants to continue; none is approved)

1. CPU-only, no rule written yet (offered to the user, no answer): on RS58, check whether the tilted mixture's
   per-shank held-out mark gain (`mark_position_interaction/models/rs58_06_r3/f0/tilt_s*_n0.json`, field
   `electrodes.<shank>.held_gain`) predicts where K=128 helps. That would tell whether the SFA03 gain is just too few
   components.
2. Untested and each would need its own rule and GPU budget: K=128 on SFA03 under refitted transitions (as the
   comparison for stage 2's SFA03 gain); the shift model on SFA03 (about 5.6 GPU-h); longer training of the tilted
   mixture (most shanks stop at the 12,000-step cap).

## Decisions waiting on the user

- Whether to run step 1, or to close this line of work. My recommendation: close it. Both models came out within a
  few nats/s of K=64, about what K=128 gives.

## Gotchas

- The judging_v2 scored tables sum the two decode directions; a per-direction recomputation gives half the value.
- "Better" needs "+" on all four counted judges. The 6 cm KDE judge does not respond to changes within about 20 cm of
  the animal (`2026-12-14_judge-response.md`), so changes that only sharpen near the animal read as ties.
- "Missing inputs: 1" in stage 2's scoring is a check artifact (`chk_w0`) decoded in one direction, not a study arm.
- Reserve sessions (Toby 0319, IM-1478, SC101 sort groups 8-19, CH89) were not touched and must not be.
