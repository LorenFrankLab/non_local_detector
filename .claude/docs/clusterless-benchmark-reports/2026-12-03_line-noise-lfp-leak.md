# line-noise-lfp-leak

Agent report recovered from the session transcript (agent `a1431f8994ae997e6`). Working folder: `/cumulus/edeno/lowocc/benchmark/priors/line_lfp_leak/`. 4 message(s), 2026-12-03 13:57 to 2026-12-03 14:46 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 4 (2026-12-03 13:57 UTC)**

Line noise and LFP leakage: no effect on RS58 or j16. SFA03 has real mains contamination on two shanks and a 300 Hz peak on a block of others, so this is a data-hygiene item rather than a model fix. Note that the 60 Hz fundamental should already be removed by the extraction filter, and the harmonics are the real signal.

**What I built and ran**
- **Spike-rate spectrum.** For every shank I took the Welch spectrum of the 0.5 ms spike-count series (8 s windows, so mains drift doesn't matter). I compared the peak at 60k Hz (k = 1..16) to neighbouring frequencies and used off-line control frequencies as the null. I did this for all spikes, for 60-100 µV only, and for >100 µV only. The control ratio never exceeded 1.35.
- **Locking strength.** For each 8 s window I took the best-frequency Rayleigh R at 60/120/180/300 Hz, subtracted an off-line null, and split by amplitude bin (60-80, 80-100, >100 µV).
- **Consequence.** I compared extreme/background spikes per 1000 held-out spikes by shank in the pilot fold-0 GOF files, SFA03 thr100 amp.
- **Filter settings.** The extraction README doesn't state them; the only reference is a comment in `extract/check_outputs.py` saying the bandpass is 600-6000 Hz. I did not check the recording preprocessing parameters in the database. The extraction does no line-noise removal.

**Results**
- **RS58 (11 shanks) and j16 (15 tetrodes): no line locking.**
  - Peak ratios at 60-960 Hz are 1.3 or below, equal to the control.
  - Rate modulation depth is 0 within noise in all amplitude bins.
  - 60-80 µV-only spikes do not lock more.
- **SFA03, sort groups 14 and 15 (streams 12 and 13): strongly contaminated.**
  - Peak ratios in sg14 are 20/21/14 at 60/120/180 Hz, then 8.8 at 300 Hz and 6.5 at 420 Hz.
  - Peak ratios in sg15 are 33/67/32 at 60/120/180 Hz, then 21 at 300 Hz and 9 at 420 Hz.
  - The spike rate is modulated about 40-100% at 60, 120, 180 and 300 Hz in every amplitude bin, including >100 µV (depth 0.5-0.67 in sg15).
  - So most detections on these shanks are phase-locked to pickup, not only the near-threshold ones.
  - These are the same two shanks the panel notes already flag for adjacent-contact noise correlation of 0.36-0.39.
  - sg12 is mildly affected (peak ratio 2.6, depth about 0.1).
- **SFA03, sg0-9: 300 Hz peak without a 60 Hz line.**
  - The 300 Hz peak ratio is 2.6-9.8 (depth 0.1-0.3, strongest in 60-80 µV spikes), and the 420 Hz ratio is 1.2-2.3.
  - Both frequencies are below the 600 Hz high-pass, so this looks like residual pickup near threshold.
  - It is modest, but it is the only amplitude-dependent pattern I found.
  - sg11 is clean.
- **LFP and theta.**
  - No LFP is in the caches, so I used the 6-10 Hz spike-rate peak as a proxy.
  - The theta peak ratio is similar for 60-100 µV and >100 µV spikes (RS58 1.9 vs 2.1, j16 3.2 vs 3.6, SFA03 1.8 vs 1.6).
  - I see no excess in small spikes beyond physiology, and a 600 Hz high-pass should not pass theta or ripple.
  - I could not test ripple-band leakage and did not check mark shapes.
- **Consequence for the models (SFA03 thr100 amp, fold 0, extreme/background spikes per 1000 held-out spikes).**
  - The comparison is sg15 against the other 12 shanks pooled. sg15 plus sg14 are only 4.3% of held-out thr100 spikes but about 11% of thr60 spikes.

  | Model | sg15 | Other 12 shanks pooled |
  |---|---|---|
  | KDE | 0.2 | 0.4 |
  | Mark GLM | 46.9 | 7.0 |
  | `probe_l10` | 16.9 | 1.4 |

  - sg14 is not elevated: mark GLM 11.9, `probe_l10` 1.5.
  - The extreme set is not dominated by locked spikes. In the mark GLM, shanks 8, 9 and 3 are as high or higher (86.6, 43.1, 33.2 per 1000), and none of those has a line.
  - I did not label individual spikes or test whether the extreme ones are the line-locked ones. Shank-level enrichment is the only evidence, so this is not causal.

**Verdict.** No effect on RS58 and j16. On SFA03 the contamination is real but confined to sg14 and sg15, plus a 300 Hz bump on sg0-9, and it is the model-dependent minority of the extreme-spike story. I do not recommend a notch or a phase-locked background term.

**Cheapest action.** Flag or exclude SFA03 sg14 and sg15 (about 4% of thr100 spikes and about 11% of thr60 spikes) and re-score. The PSD check is a few minutes per session and could go into the extraction gate as a line-peak flag. The decisive test is a fold-0 re-decode of SFA03 with sg14 and sg15 dropped, compared with removing the same number of random spikes from other shanks. That is CPU-only and needs the checks agent's decode script.

**For the locality agent.** I did not build a per-spike line-phase label. For their common-mode score, only sg14 and sg15 (and weakly sg12) are candidates for being explained by line pickup.

**Files**
- Everything is in `/cumulus/edeno/lowocc/benchmark/priors/line_lfp_leak/` on zephyr.
- Report: `REPORT.md` (a short summary; no figures).
- Scripts: `line_psd.py`, `mod_depth.py`, `mod_depth2.py`, `enrich.py`, `enrich2.py`.
- Results: `line_psd.json`, `mod_depth.log` (partial: crashed after sg14 60-80), `mod_depth2.log` (the rerun that completed sg14, sg15 and the RS58 cases).
- tmux sessions `prior_line_lfp`, `prior_line_lfp2` and `prior_line_lfp3` have all finished.
- `mod_depth.json` and `mod_depth2.json` were never written. The jobs were stopped or crashed before finishing, so the log files hold those numbers.
- The j16 modulation-depth results are not in any log; only the RS58 and SFA03 rows completed. The j16 line check rests on the PSD run.

---

**Message 2 of 4 (2026-12-03 14:21 UTC)**

Part 1 (the extraction-gate line flag) is finished and was taken over by agent a78246106be26ce18. Part 2 (the spikes-only SFA03 re-decode) is not finished, so I have no result on whether sg14 and sg15 hurt beyond having fewer spikes. At handback only one decode had completed.

**Gate line-peak flag (follow-up 1)**
- **Handover:** main split the work after I started. a78246106be26ce18 now owns the extraction gate. Its `extract/line_noise.py` replaces my `line_check.py`, and `panel/gate.py` now calls it. It said my `line_check.py` and its test are deleted and the extract tests pass (28). It will re-backfill `gate.json` and `summary.json` itself.
- **Do not trust the current `data/*/gate.json` yet.** My backfill wrote `line_peaks` fields into all 11 sessions, and that agent is to replace them. Pre-backfill copies are in `gate_backup/<session>/`.
- **Backups:**
  - `/cumulus/edeno/lowocc/benchmark/extract.pre-linecheck-2026-12-03.tgz` holds `extract/` and `panel/gate.py` as they were before my edits.
  - `gate_backup/` is under `/cumulus/edeno/lowocc/benchmark/priors/line_lfp_leak/`.
- **Test state:** before the handover, `extract/` had 27 tests passing (24 existing plus my 3 synthetic ones: clean Poisson not flagged, drifting 60 Hz locking flagged, too few spikes).
- **Backfill result with my version** (flag = any spectral peak ratio above 2 at 60/120/180/300/420 Hz; depth is the rate-modulation depth):
  - `sfa03_0904_08_r4_ca1`: sg0-9 and sg12 flag at 300 Hz only (ratio 2.6-9.8, depth 0.13-0.29). sg14 flags at 120 Hz (ratio 21, depth 0.56). sg15 flags at 120 Hz (ratio 67, depth 0.76).
  - `sfa03_0904_08_r4_pfc`: sg16-19 and sg21-23 flag at 300 Hz only (ratio 11-20, depth 0.14-0.32).
  - The other 9 sessions flag nothing: `ch105`, `im1871`, `im1994`, `j16`, `jacob`, `james_pfc`, `rs45`, `rs58`, `sc104_ca1`. Their maximum ratio is 1.3 or below and the control maximum is 1.39 or below.

**SFA03 re-decode (follow-up 2): incomplete**
- **Design:** the script is `redecode_drop_shanks.py`, which uses the checks agent's `decodelib.decode` with no refit. Variants are:
  - `orig`;
  - `drop_line`: all spikes of streams 12 and 13 (sg14, sg15), which is 71,624 of 1,002,986 held-out thr60 spikes;
  - `rand_other_s0`, `rand_other_s1`, `rand_other_s2`: the same number of spikes removed at random from the other streams.
- **Only result so far:** `thr60_pca16_probe_f0__orig` — info vs flat 417.0 per s, Local 175.3 per s (running 357.8 per s), coverage_95 0.703, median MAP error 7.97 cm, mean P(non-local) while running 0.605.
- **Why it stalled:** each decode takes about 421 s on the loaded host. The full queue is 8 cells × 5 decodes, roughly 5 hours, and I could not wait for it.
- **What continues:**
  - The queue `run_redecode2.sh` is still running in tmux `prior_line_lfp6` on 4 cores (cores 88-91). It runs pca16 first, then amp, for probe and markglm at thr60 and thr100.
  - Outputs go to `redecode/<cell>__<variant>.json` and `.npz`.
  - I told a78246106be26ce18 to read those files directly rather than wait for a table.
  - amp is not cheap at this decode cost. The pca16 cells finish after about 2.3 h. Kill the queue once `thr100_pca16_markglm_f0__rand_other_s2.json` exists if you don't want amp.
- **A caveat on what this test measures:** `drop_line` removes only the spikes, so the model still expects sg14 and sg15 spikes and may read their absence as evidence. a78246106be26ce18's electrode-removed re-decode is the primary test and mine is the secondary one.

**Files**
- Everything is in `/cumulus/edeno/lowocc/benchmark/priors/line_lfp_leak/` on zephyr.
- Appended to `REPORT.md`: follow-up 1 and the incomplete follow-up 2.
- Scripts: `redecode_drop_shanks.py`, `run_redecode2.sh`.
- `run_redecode.sh` was the first launch, which failed because `CUDA_VISIBLE_DEVICES=` makes JAX's CUDA plugin error out.
- Failed-launch log: `redecode_failed1.log`.
- Live log: `redecode.log`. Backfill log: `backfill.log`.

---

**Message 3 of 4 (2026-12-03 14:41 UTC)**

Work handed over; the full report was already delivered in my previous handback. Short recap: (1) gate line flag is done and now owned by a78246106be26ce18 (extract/line_noise.py, panel/gate.py wired; my backfill flagged only sfa03_0904_08_r4_ca1 and sfa03_0904_08_r4_pfc; backups in /cumulus/edeno/lowocc/benchmark/extract.pre-linecheck-2026-12-03.tgz and priors/line_lfp_leak/gate_backup/). (2) The spikes-only SFA03 re-decode is unfinished: only thr60_pca16_probe_f0 orig completed (info 417.0/s, Local 175.3/s, cov95 0.703, MAP err 7.97 cm, P(NL) running 0.605); the queue is still running in tmux prior_line_lfp6 on zephyr, writing to /cumulus/edeno/lowocc/benchmark/priors/line_lfp_leak/redecode/, and a78246106be26ce18 reads it. REPORT.md in that directory has both follow-ups appended.

---

**Message 4 of 4 (2026-12-03 14:46 UTC)**

Handed over; the full report was delivered in my earlier handbacks. Summary: gate line flag is done and now owned by a78246106be26ce18. The spikes-only SFA03 re-decode is unfinished: only thr60_pca16_probe_f0 orig completed. The queue is still running in tmux prior_line_lfp6 on zephyr, writing to /cumulus/edeno/lowocc/benchmark/priors/line_lfp_leak/redecode/. REPORT.md in that directory has both follow-ups.
