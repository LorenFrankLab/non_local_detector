# Standard tables with common-events columns and per-shank breakdown

Subagent report, saved 2026-12-05. Text is the agent's own; reading only, nothing was run.

---

## checks2: fixed-target columns and a per-shank breakdown are now part of the standard tables

The tables are generated at `/cumulus/edeno/lowocc/benchmark/checks2/out/standard_tables.md`. I messaged the pilot agent (af524faae2dbe3af2) once, so it can link them.

**Coverage.** FT is filled for:
- RS58 and SFA03 CA1, folds 0/2/4: probe_l10, flow_l10 and markglm_l10 on pca16, and probe_l10 and markglm_l10 on amp, at both thresholds;
- every K128 fit and the one K256 fit per threshold (RS58 fold 0);
- the panel arms (per-contact temporal PCs, amp + pca16, pca32) on RS58 and SFA03;
- SFA03 PFC fold 0.

j16 is partial: probe_l10 folds 0/2 and markglm_l10 fold 0. The rest is in the queue.

All work ran on CPU only, 4 cores, nice 19 / ionice idle. I moved the queue runner to **breeze** (cores 56–59, tmux `checks2`) at 01:11 because zephyr's load was about 140. **It is still running** the remaining queued work: j16 fold-4 decodes, KDE fold-0 decodes, SFA03 with the line-pickup shanks, then j16 pilot cells, j16 panel arms and the j16 K128 fit.

The j16 fold-4 judges the 50 µV agent needs exist: `out/ft/j16_0710_02_r1/f4/alt_AB` and `alt_BA`, both with `meta.npz`. A VPN outage from about 08:40 to 09:40 PST did not interrupt the queue.

### Deliverables
1. **One command per run:** `scripts/ft_run.py <run stem>`. It works for any `pilot/runs*` stem, including K128/K256, panel and PFC.
   - Judges and the flat reference are cached per dataset and fold. The command builds them if missing, runs both restricted decodes, and writes `out/ft_std/<dataset>/<tag>_f<fold>.json`.
   - It prints, for the probe_l10 and markglm_l10 judges: full overall, identity while running, and count, with both directions summed and 10 s block-bootstrap intervals.
   - **Refusal:** it exits with code 2 and a message when a decoder shank is a target shank, when the fit belongs to another fold (the span would be training data), when a stream is not one shank, for unknown feature families, and for the self-scoring variant. I tested the first three refusals.
   - It reproduces the earlier RS58 f0 thr60 numbers exactly.
   - **Bug fixed:** on SFA03 PFC the two judges use different package snapshots, so the first PFC run failed. Judges now run in separate processes and their `meta.npz` files are merged.
2. **Per-shank table:** `scripts/pershank_table.py <stem>`.
   - **Without any decode** (from the run's JSON and `_components.json`): training and held events, effective components, Local split into identity and multi-unit parts, while running and still.
   - **With `scripts/pershank_decode.py <stem>`:** it adds information alone (each shank decoded alone against its own flat) and the flag column.
   - **Cost:** one restricted decode per shank, about 90 s each on 4 cores for a 300 s span. That is about 11 min for SFA03 PFC (7 shanks) and 14 min for RS58 (11 shanks).
   - Check: on RS58 the restricted decode's Local equals the components' Local exactly.
   - **The flag as you specified it (Local over all time ≤ 0) does not single out sg16–19 on SFA03 PFC** (thr60 pca16 probe_l10, 300 s spans):
     - fold 0: it flags sg16 and sg22;
     - fold 2: it flags sg16–19;
     - fold 4: it flags sg16 and sg17.
   - With Local while running ≤ 0 instead, it flags sg16–19 in folds 0 and 4 but only sg16 in fold 2.
   - **The implemented flag fires on either test and shows which one.** It catches sg16–19 in all three folds, with one extra hit: sg22 in fold 0, whose still-period Local is negative while its running Local is +11.
   - Information alone for sg16–19 is 8–33 nats/s in fold 0, 5–29 in fold 2 and 70–88 in fold 4.
3. **Table generator:** `scripts/standard_tables.py`. It puts the pilot's primary columns next to the FT columns and adds per-shank sections. It reads the pilot's outputs only.
4. **README:** `checks2/README.md`, in the terms of my last report.

### Headline rows
Means over folds 0/2/4. "Info" is the primary score in nats/s. FT columns are under the probe judge: full / identity while running / count, in nats/s.

| Run | Info | FT full | FT identity running | FT count |
|---|---|---|---|---|
| RS58 thr100 pca16 probe_l10 | 270.8 | 93.2 | 28.2 | 46.1 |
| RS58 thr60 pca16 probe_l10 | 775.1 | 115.5 | 31.9 | 63.3 |
| RS58 thr60 pca16 flow_l10 | 809.1 | 117.6 | 32.9 | 63.9 |
| RS58 thr60 pca16 markglm_l10 | 660.1 | 109.5 | 27.6 | 61.6 |
| RS58 thr60 amp probe_l10 | 691.8 | 117.0 | **39.0** | 59.8 |
| RS58 K128 thr60 probe_l10 | 816.5 | 117.7 | 34.1 | 63.2 |
| RS58 K128 thr60 flow_l10 | 842.1 | 118.6 | 34.7 | 63.9 |
| RS58 panel thr100 per-contact PCs, probe_l10 | 279.7 | 95.7 | 31.1 | 45.3 |
| SFA03 thr100 pca16 probe_l10 | 114.6 | 24.7 | 12.4 | 8.6 |
| SFA03 thr60 pca16 probe_l10 | 356.6 | 32.3 | 15.5 | 19.1 |
| SFA03 thr60 pca16 flow_l10 | 371.9 | 32.5 | 14.3 | 19.2 |
| SFA03 thr60 pca16 markglm_l10 | 327.0 | 23.6 | 6.5 | 18.1 |
| SFA03 thr60 amp probe_l10 | 371.7 | 23.1 | **1.0** | 17.8 |
| SFA03 K128 thr60 probe_l10 | 367.0 | 35.3 | 18.6 | 18.8 |
| SFA03 panel thr100 per-contact PCs, probe_l10 | 122.3 | 20.2 | 6.5 | 8.0 |
| SFA03 PFC thr60 pca16 probe_l10, fold 0 only | 219.9 | **−33.2** [−41.1, −26.7] | −25.5 | −9.1 |
| j16 f0 thr100 / thr60 pca16 probe_l10 | — | 6.6 / 16.7 | −3.3 / −2.7 | — |

What the rows say:
- **60 µV:** it gives 2.9–3.1× the primary score but only 1.24–1.31× the full FT score, and +3.1 to +3.7 on identity while running.
- **Flow vs probe:** about +2 on RS58 and a tie on SFA03.
- **K128 vs K64:** +2 to +3 FT.
- **Amp vs pca16 at 60 µV disagrees between sessions on identity while running.** Amp is better on RS58 (39.0 vs 31.9) and much worse on SFA03 (1.0 vs 15.5).
- **SFA03 per-contact PCs:** ranked first by the primary score but below pca16 on FT (20.2 vs 24.7; identity while running 6.5 vs 12.4).
- **SFA03 PFC fold 0 scores below the flat decoder,** although its primary score is 219.9. Its A group contains the flagged sg16 and sg18.
- **j16 has little power:** identity while running is about 0 or negative.

### Notes
- The PFC row in the table shows a three-fold primary mean (250.2) next to the fold-0-only FT value.
- SFA03 FT values cover the first 300 s of each fold, while primary scores cover the full fold.
- Logs record only what ran (`logs/q_ft.log`).
