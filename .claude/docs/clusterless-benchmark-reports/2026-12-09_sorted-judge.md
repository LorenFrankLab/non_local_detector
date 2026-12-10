# Curated-unit content judge J4 (2026-12-09)

The curated-unit judge (J4) mostly does not support the RS58 KDE events that only the KDE judges support. Of those 613 events, J4 supports 10.9% [7.8, 14.1]. That is near chance (5.9%) and the events none of the four judges support (5.4%). Events all four judges support are at 73.5%. On these events J4 agrees with the mixture judges (J1 probe, J3 markGLM), not the KDE judges.

The run finished on breeze (tmux `sorted_judge`, 2026-12-09 20:46). `markers/run_all.done` exists. The log has no FAIL lines; grep counts one match, which is the summary line "FAIL lines in log: 0". All 10 gates pass. GPU use was 0.58 GPU-h, one GPU at a time, on breeze only.

**Which sessions have usable curated units (step 1)**
- **RS58 and SFA03 CA1** are the two usable sessions, and J4 ran on both. Their curation is automatic only: MountainSort metrics, pass meaning nn_noise_overlap ≤ 0.1. Nobody curated the CA1 shanks by hand.
- **B-shank units, the same in every fold:**
  - RS58: 144 units when B is the odd shanks and 183 when B is the even shanks. Only RS58 has the stricter unit tier, with 91 and 112 units.
  - SFA03: 97 and 93 units. Sort groups 8, 9, 11 and 12 are thin, with 3 to 6 units each.
- **Clock alignment:** the median offset is 0 samples on every shank.
- **Separation from A:** every unit's peak channel is on its own B group, never on A. B-unit spikes have an A-side detection within 0.2 ms about 3 percentage points above chance.
- **Other candidates:**
  - SC104 CA1 is the only session with real manual curation (FigURL, merges applied). It has J1-only symmetric decodes, so I did not apply J4 there.
  - RS45 and IM-1871 have metric-only curation.
  - IM-1994 has no sorting that covers the session.
  - j16 has v0 automatic curation, and the `_sortedHPC1` cache has no duplicates. It has no symmetric decodes.
  - The new hexmaze unit caches did not exist yet. I did not touch new4/.

**Judge design (step 2)**
- It uses the package sorted-spikes detector (pr275 snapshot), fit on B-shank units only. Folds, grid, environment and the 500 Hz bins are the same as the existing judges.
- Rows outside the sorting's valid times count as neutral.
- Scoring reuses ccscore's identity support and events exactly. Re-decodes reproduce 140/140 cells, and lost/gained counts match content_symmetric in 160/160.
- **Likelihood choice:** five candidates (KDE at 2, 3.5 and 6 cm; GLM at default smoothness; GLM with smoothness length 10). I compared them within training data only: held-out Local identity info on training blocks 1 and 3, against a position-free null. GLM with smoothness length 10 won in all 12 cells, for example 524 vs 464 for the best KDE on RS58 fold 0.

**Validation against the gates frozen in RULE.md (step 3), all pass**
- **G1, Local support while running (nats/s):**
  - RS58: 52.3 [31.5, 69.7] with B = odd shanks, 46.0 [10.3, 72.6] with B = even.
  - SFA03: 43.2 and 45.4, higher than any clusterless judge.
- **G2, chance:** I shifted events in time to non-event periods.
  - RS58: K64 events 51.4% supported vs 2.1% chance.
  - SFA03: 52.7% vs 10.6% chance.
  - On RS58 the KDE judges support shifted events more often (17% and 14%) than J1/J3 (4%).
- **G3, refit stability:** agreement between judges fit on the two halves of training, as kappa, is 0.63 (RS58) and 0.66 (SFA03).
- **G4, agreement on K64's own events:**
  - RS58: J4 51.4% vs 52.9–62.7% for the four clusterless judges, kappa 0.27–0.45.
  - SFA03: J4 52.7%, kappa 0.33–0.42.

**Symmetric table (step 4)**
Net V vs K64, pooled folds 0/2/4, seed-refit churn after the slash. Columns: J1 probe / J2 KDE 2 cm / J2b KDE 6 cm / J3 markGLM / J4 curated units.

| Variant | Session | J1 / J2 / J2b / J3 | J4 [95% CI] |
|---|---|---|---|
| KDE | RS58 | −191 F / +317 M / +195 M / −220 F | −188 [−274, −116] / +4 FEWER |
| KDE | SFA03 | all FEWER | −363 [−452, −274] / −9 FEWER |
| K128 | both | all ND | ND |
| Arm C | RS58 / SFA03 | | −76 / −158 FEWER |
| Arm D | RS58 / SFA03 | | −67 / −156 FEWER |
| amp | RS58 / SFA03 | | −133 FEWER / −66 ND |
| dup | both | all ND | ND |
| all | both | all ND | ND |
| nb_a8 | both | | FEWER |
| nb_train | both | | FEWER |
| mean_lap | both | | FEWER |
| hist1 | RS58 | J1, J3 ND; J2, J2b FEWER | −43 ND |
| hist1 | SFA03 | all MORE | +231 MORE |

For the RS58 KDE pair, the J4 variants also come out FEWER: −165 (first-half fit), −162 (second-half fit) and −141 (stricter units). Outside the RS58 KDE pair and hist1, J4 gives the same labels as the mixture judges.

**The question, in detail**
- **RS58:** 613 KDE events are supported only by the KDE judges, and J4 supports 10.9% of them. On the 130 events only the mixture judges support, J4 support is 73.1%.
- **SFA03:** 117 such events, 42.7% [33.1, 54.2] supported. Chance is 11.7%, none-supported 17.4%, all-four 74.6%.
- **Rule label:** "PARTLY" on both sessions. That is what the pre-stated rule says for a value above chance and the none set but closer to none. On RS58 it means about 89% of those events lack curated-unit support.

**Caveats**
- RS58 and SFA03 curation is automatic, not manual.
- A breeze-wide kill of all edeno processes at 15:33, run by another agent, killed my smoke run. I relaunched, and nothing was lost.
- No package code changes, no pushes, and Spyglass was read-only.

**Paths** (in `/cumulus/edeno/lowocc/benchmark/priors/sorted_judge/`)
- `RESULTS_DRAFT.md` and `tables_final.md` (full tables) in `out/`
- `out/results_final.json`
- `RULE.md` and `RULE.sha256` (frozen rules and gates)
- `out/checks.json` (alignment and separation)
- `inventory/inventory.json` (curated-unit inventory)
- `out/judges/<ds>/f<f>/<sp>/` (judge matrices)
- `out/select/` (likelihood choice)
- `scripts/` (sjlib, sjudge, sselect, sjscore, sjcheck, sjpost, make_patched)
- `run_all.sh`, `logs/run_all.log`
