# Re-scoring earlier conclusions under identity while running and the rate-adjusted score

Subagent report, saved 2026-12-06. Text is the agent's own; reading only, nothing was run.

---

Several earlier conclusions only hold on one session, and on fold 0 of RS58 the supervised projection shows no loss of non-local content.

All re-decodes ran on breeze in two 2-core runners (cores 56–59, nice 19, idle IO), 07:39–10:52. That was 148 re-decodes plus 12 posterior-MAP decodes, about 6.5 runner-hours. Nothing was left out, j16 was skipped as asked, and there were no failures.

Every re-decode reproduces its stored score: count part within 2.6e-6, full score within 1.5e-5 (float32 precision), and all 196 count-split files load and are finite. Identity while running comes from the stored per-row files, paired on rows.

### Part A: paired differences pooled over folds 0/2/4
Columns are identity while running / gain-adjusted full, with 95% intervals; "n.s." means the interval includes 0.

| Comparison | RS58 | SFA03 CA1 | Verdict |
|---|---|---|---|
| 60 − 100 µV, pca16 probe | +3.8 [0.2, 6.9] / **+14.7 [11.3, 18.3]** | +3.1 [0.6, 5.6] / **−1.0 [−3.0, 1.0]**; running −3.5 [−6.3, −0.9] | Session-dependent |
| 60 − 100 µV, amplitudes | +10.2 / +17.8 | **−7.8 / −5.3** | Reverses on SFA03 |
| pca16 − amplitudes, 100 µV | −0.5 n.s. / −1.1 [−2.1, −0.1] | +3.6 / +3.1 | Sessions disagree |
| pca16 − amplitudes, 60 µV | **−7.0 / −4.2** | **+14.5 / +7.4** | Sessions reverse |
| probe − flow, 60 µV | −1.0 n.s. / −2.0 [−3.0, −1.0] | +1.2 n.s. / −0.6 n.s. | Flow ≥ probe on RS58 only; tie on SFA03 |
| probe − flow, 100 µV | ties | +0.9 / +0.7 (probe slightly ahead) | Small disagreement |
| probe − mark GLM, 60 µV | +4.4 / +4.4 | +9.0 / +7.4 | Holds on both |
| flow − mark GLM, 60 µV | +5.3 / +6.4 | +7.8 / +8.0 | Holds on both |
| mark GLM gap at 100 µV | 0 to +1.8 | 0 to +1.8 | Small on both |
| K128 − K64, probe, 60 µV | +2.1 / +2.0 | +3.1 / +3.4 | Holds |
| K128 − K64, flow, 60 µV | +1.8 / +0.7 n.s. | +3.9 / +2.5 | Holds |
| K128 − K64, probe, 100 µV | tie | −1.0 / −0.2 | No help |
| K256 − K64, 60 µV (RS58 fold 0 only) | +4.9 / +3.2 | — | |
| per-contact temporal PCs − pca16, 100 µV | **+2.9 / +2.8** | **−5.9 / −4.2** | Sessions reverse |
| amplitudes + pca16 − pca16 | tie | tie / −0.9 | Tie |
| 32 wide PCs − pca16 | tie | tie / +0.6 | Tie |

**The named conclusions:**
- **"60 µV is better than 100 µV":** session-dependent. It holds on RS58. On SFA03 there is a small identity gain on pca16 but no gain-adjusted full gain (the raw +7.6 there is shared rate). With amplitudes, 60 µV is worse on SFA03.
- **"pca16 is the best general mark":** does not hold across sessions. pca16 wins clearly on SFA03 at both thresholds; on RS58 amplitudes win at 60 µV and tie at 100 µV.
- **"Amplitudes beat pca16 on RS58":** holds at 60 µV on both deciding scores. This reverses the primary score's RS58 ranking.
- **"flow ≥ probe > mark GLM":** "probe and flow > mark GLM" holds at 60 µV on both sessions. "Flow ≥ probe" holds on RS58 at 60 µV (gain-adjusted full only) and is a tie on SFA03.
- **"K = 128 helps on probes":** holds at 60 µV only.
- **"No feature-panel arm beats pca16":** session-dependent. It fails on RS58, where per-contact temporal PCs win, and holds on SFA03, where they lose.

**Flagged session disagreements:** 60 vs 100 µV (pca16 gain-adjusted full; amplitudes on both scores), pca16 vs amplitudes at both thresholds, per-contact temporal PCs, and probe vs flow at 100 µV.

### Part B: does the supervised projection hurt non-local content? (RS58 fold 0, 60 µV)
Row sets follow the matched-K pca16 decoder. Differences are projection − pca16.

- **Still, non-local-dominated bins (27% of time):** a tie for all four models. Identity ranges from −2.7 (replaced K128, [−7.8, 7.6]) to +3.1 (all states), and every gain-adjusted full interval includes 0.
- **Ripple-proxy bins (528 bins, about 1 s):** point estimates are positive (identity +4 to +151; gain-adjusted full +71 to +98 except appended at −13). Only replaced K128's identity interval excludes 0 (+139 [31, 278]); the sample is far too small to rely on.
- **Running, non-local-dominated bins (25%, the theta-sequence-like case):** the projection is better. Identity is +6.0 to +10.8 and gain-adjusted full +6.6 to +10.0, all excluding 0.
- **Running, Local-dominated bins (contrast):** +4.3 to +6.9 for the replaced and all-states projections; appended ties.
- **P(non-local):** slightly lower with the replaced and all-states projections. Still non-local bins go from 0.90 to 0.85–0.86, running non-local bins from 0.86 to 0.78–0.80, and ripple bins from 0.785 to about 0.75. Appended is unchanged.
- **Non-local MAP agreement** (bins both models call non-local): replaced and all states sit a median 3.0 cm from pca16, with 75.5–76.7% within 10 cm. The ordinary-churn reference (pca16 K128 vs K64) is 81.3% within 10 cm, and appended is at that level (80.8%).

**Answer:** on this fold the projection predicts which of the other shanks' cells fire during non-local periods as well as pca16 while still, and better while running. That is evidence against the concern. The caveats are the 5–8 point lower P(non-local) for the replaced and all-states projections and the tiny ripple sample.

### Output
- `checks2/out/rescoring.md` has Part A per fold and pooled, Part B, and the conclusions. The conclusions are hand-written and appended after the generated part, so re-running `rescore.py` overwrites them.
- `out/standard_tables.md` is regenerated with new columns for gain-adjusted full (all and running), shown as "(n = folds)" where computed and "–" where not, including all of j16.
- The README has a short re-scoring note.
- New scripts: `rescore.py` and `map_decode.py`; `standard_tables.py` is updated.
- The runners have finished and no processes of mine are running.
