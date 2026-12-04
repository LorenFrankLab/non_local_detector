# line-noise-gate-and-sfa03-redecode

Agent report recovered from the session transcript (agent `a78246106be26ce18`). Working folder: `/cumulus/edeno/lowocc/benchmark/priors/line_lfp_leak/followup/`. 6 message(s), 2026-12-03 14:12 to 2026-12-03 15:30 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 6 (2026-12-03 14:12 UTC)**

Heads-up from the line follow-up agent: a1431f8994ae997e6 (line_lfp_leak) is already doing both follow-ups in parallel with me. At 06:04 it added extract/line_check.py, rewired panel/gate.py and backfilled line_peaks into every data/*/gate.json and summary.json (backups in priors/line_lfp_leak/gate_backup/). It is now running SFA03 re-decodes on breeze cores 88-91. Its version doesn't match the brief you gave me. Its flag is binary, it checks only 60/120/180/300/420 Hz, and it computes depth only at the best harmonic, with no mild/strong level and no 300 Hz-only label. Its re-decode removes sg14/15 spikes only, so the model keeps their expected-count term; that is not the electrode-removed primary you asked for. I've told it so and proposed this split: I replace line_check with my spec-complete extract/line_noise.py (tests pass) in gate.py, and I run the electrode-removed re-decode, keeping its spikes-only runs as the secondary. Tell me if you want otherwise. Until it answers, I'm leaving gate.py and the data folders alone.

---

**Message 2 of 6 (2026-12-03 15:07 UTC)**

## Summary
Both follow-ups are partly done.
- **Gate:** the line-pickup flag is in the extraction gate, and 9 of the 11 kept sessions are clean; only the two SFA03 sessions flag.
- **Re-decode:** the thr60 pca16 cells are finished for both models. Removing sg14+15 as whole electrodes improves position decoding, while every control makes it worse. So those shanks hurt point decoding and add almost no Local evidence, though removing them still costs some total info vs flat.
- **Not finished:** the thr100 pca16 cells were still running when I handed back. amp is skipped, as you said (no spikes-only secondary for amp).

The first agent (a1431f8994ae997e6) had started the same two follow-ups. We split as you said: I own the gate and the electrode-removed re-decode, and its spikes-only re-decode is the secondary result.

Work dir: `/cumulus/edeno/lowocc/benchmark/priors/line_lfp_leak/followup/`. Its `REPORT.md` has both parts. One deviation: `REPORT.md` is a new file in the followup dir, not appended to the first agent's `../REPORT.md`. tmux sessions:
- `prior_line_followup` on breeze:
  - window `elec` runs the electrode queue on cores 12-15 (nice 19, idle IO).
  - window `stopamp` kills that queue once the last pca16 cell is written.
- `prior_line_followup_watch` on zephyr stops the first agent's queue `prior_line_lfp6` once `redecode/thr100_pca16_markglm_f0__rand_other_s2.json` exists.

## 1. Line-pickup flag in the gate
**Files changed**
- **New `extract/line_noise.py`.** It checks each stream twice: on all low-threshold spikes, and on the high-threshold subset alone.
  - *Peak ratio:* Welch spectrum of the 0.5 ms spike-count series (8.192 s windows). The ratio is the peak within ±0.3 Hz over the median 2–6 Hz away, at 60k Hz for k = 1..16 (so 300 and 420 Hz are included). The same ratio at 60k+30 Hz is the off-line control.
  - *Modulation depth:* Rayleigh depth at 60/120/180/300 Hz and at every harmonic whose ratio crosses 2. Per 8 s window it takes the maximum over ±0.4 Hz for mains drift, then subtracts the same statistic at f+7.3 Hz.
  - *Output:* a flag only, nothing is dropped. The flag text says "300 Hz only (no 60/120/180 Hz peak)" when that is the case.
- **`panel/gate.py`** writes `shanks[i].line_noise`, puts the flag sentence in `shanks[i].flags`, and adds `rules.line_noise`.
- **Deleted** the first agent's parallel `extract/line_check.py` and its test.
- **`extract/README.md`** has a new "Line pickup (flag only)" section and updated script and test rows.

**Thresholds**

| level | rule | where it came from |
|---|---|---|
| detected | ratio ≥ 2 | controls ≤ 1.35 in the first study, ≤ 1.41 across all 11 sessions here |
| mild | detected and depth ≥ 0.05 | clean shanks' depth ≤ 0.03; sg12 comes out mild (60 Hz ratio 2.56, depth 0.11) |
| strong | detected and depth ≥ 0.4 | sg14/15 depths 0.44–0.78; the 300 Hz peak on sg0–9 is 0.12–0.31 |

Depth is needed as well as the ratio because the ratio grows with spike rate: a 500 Hz stream reaches ratio 2 at a depth of only about 0.05.

**Tests.** `extract/tests/test_line_noise.py` has 4 tests:
- clean Poisson train: not flagged;
- injected 60 Hz locking (depth 0.6): strong, with the depth recovered within 0.1;
- 300 Hz-only locking (depth 0.25): mild, flagged as "300 Hz only";
- locking only in the high-threshold subset still flags the stream.

Across 10 more seeds the clean-train control ratio stayed ≤ 1.57 and the depth ≤ 0.043. The full extract suite passes (28 tests: 24 existing plus 4 new). `gate.py` ran end to end on a copy of j16 (`gatecopy_j16/`), and its `gate.json` matches the stored one except for the line fields.

**Backups**
- `/cumulus/edeno/lowocc/benchmark/extract.pre-line-2026-12-03.tgz` (extract/ already included the first agent's `line_check.py`);
- `followup/gate.py.pre-line-2026-12-03`;
- `followup/data_backup_pre_line_noise_2026-12-03/` (each session's `gate.json` and `summary.json` before my backfill);
- the first agent's own backups `../gate_backup/` and `extract.pre-linecheck-2026-12-03.tgz` are kept.

**Backfill.** I backfilled every `data/*/gate.json` and `summary.json`:
- Starting point is the first agent's pre-line copies, after asserting the current files differed from them only by its `line_peaks` fields.
- No `line_peaks` field remains anywhere.
- Nothing was re-extracted.
- Scripts: `backfill_line_noise.py`, with per-session results in `sessions/*.json`.

**11-session flag table** (`flag_table.md`)

| session | flagged streams |
|---|---|
| ch105, im1871, im1994, j16, jacob, james, rs45, rs58, sc104 CA1 | none (unflagged max peak ratio ≤ 1.45, controls ≤ 1.41) |
| SFA03 CA1 | sg14 strong (60–720 Hz; ratio 21.2, depth 0.62); sg15 strong (60–780 Hz; 66.8, 0.78); sg12 mild (60, 300, 420 Hz; 4.8, 0.18); sg0–9 mild, 300 Hz only (sg4–7 also 420 and 660 Hz; ratio 2.6–9.8, depth 0.12–0.31) |
| SFA03 PFC | sg16–19 and sg21–23 mild, 300/420/660 Hz only (ratio 10.8–20.3, depth 0.14–0.34); sg17 also has a 120 Hz peak (ratio 2.09) |

The PFC result agrees with the first agent's flags on sg16–19 and sg21–23 at 300 Hz (ratio 11–20).

## 2. SFA03 re-decode: do sg14+15 hurt?
**Setup**
- Full 687 s held-out fold 0, already-fitted models (no refit), checks agent's `decodelib.decode`, 4 cores.
- Each variant took about 5 minutes, so I did not shorten the time span.
- Script: `followup/redecode_electrodes.py`.

**Electrode removal (primary).** Each removed electrode loses its mark mixture, rate coefficients, rate maps, mark dimension, mean rate and mark reference. The expected-count term is recomputed from the remaining electrodes, and the flat model is rebuilt from the reduced model.
- I checked this is exact: per time bin and for every state, the full model's log likelihood equals "without sg14+15" plus "only sg14+15" to 1.7e-7 relative (`additivity_thr60_pca16_probe.log`).

**Controls**
- My added control removes the 3 disjoint pairs of other electrodes whose held-out spike counts are closest to sg14+15's 71.6k: streams 3+8 (74k), 1+9 (87k) and 0+10 (106k). sg12 is excluded because it is mildly contaminated itself.
- Secondary variants come from the first agent's runs: removing sg14+15's spikes only, and removing the same number of random spikes from other shanks (3 seeds).

**thr60 pca16 probe mixture** (changes from orig; ranges are over 3 pairs or 3 seeds)

| variant | info vs flat | Local | Local running / still | cov95 | MAP err (cm) | P(NL) running / still |
|---|---|---|---|---|---|---|
| orig (absolute) | 417.0 | 175.3 | 357.8 / 30.7 | 0.703 | 7.97 | 0.605 / 0.279 |
| sg14+15 electrodes removed | −21.7 | +4.4 | +0.2 / +7.7 | +0.012 | −0.64 | +0.009 / −0.030 |
| 2 other electrodes removed | −50.5 [−65, −41] | −24.6 [−29, −18] | −45 / −9 | +0.017 [0.011, 0.026] | +0.68 [0.49, 0.85] | −0.006 / −0.006 |
| sg14+15 spikes only removed | −36.7 | −5.0 | +4.7 / −12.7 | −0.002 | +0.25 | −0.030 / −0.007 |
| same number of random spikes removed | −56.4 [−56.6, −56.3] | −23.5 | −50.5 / −2.0 | +0.010 | +0.32 [0.28, 0.34] | −0.039 / −0.018 |

**thr60 pca16 mark GLM** (spikes-only variants not finished when I handed back)

| variant | info vs flat | Local | Local running / still | cov95 | MAP err (cm) | P(NL) running / still |
|---|---|---|---|---|---|---|
| orig (absolute) | 402.0 | 166.7 | 331.1 / 36.5 | 0.726 | 8.92 | 0.626 / 0.322 |
| sg14+15 electrodes removed | −30.5 | −0.9 | −12.4 / +8.3 | +0.014 | −0.64 | −0.005 / −0.038 |
| 2 other electrodes removed | −47.2 [−62, −39] | −23.1 [−26, −18] | −40 / −9 | +0.010 | +1.10 [0.81, 1.45] | −0.003 / +0.004 |

**Verdict at thr60**
- **Yes, sg14+15 hurt, beyond the effect of having fewer spikes.** Removing them as electrodes lowers MAP error by 0.64 cm with both models, while every control raises it (+0.3 to +1.45 cm). Local evidence is unchanged or slightly up, against −18 to −29 nats/s for the controls.
- **They still carry some total information.** Info vs flat drops by 22–31 nats/s without them, less than half the controls' drop of 40–65.
- **No sign the change suppresses non-local spikes.** P(non-local) moves by at most 0.04 in either direction, and still-period Local improves by about 8 nats/s.

## Still running
- The thr100 pca16 electrode cells for both models are still running on breeze. When the queue ends, rerun `summarize_redecode.py > redecode_tables.md` to get the full table.
- The first agent's spikes-only queue on zephyr will stop by itself after the thr100 pca16 mark GLM cell.

Key paths:
- `/cumulus/edeno/lowocc/benchmark/priors/line_lfp_leak/followup/REPORT.md`
- `/cumulus/edeno/lowocc/benchmark/priors/line_lfp_leak/followup/flag_table.md`
- `/cumulus/edeno/lowocc/benchmark/priors/line_lfp_leak/followup/redecode_tables.md`
- `/cumulus/edeno/lowocc/benchmark/priors/line_lfp_leak/followup/redecode_elec/`
- `/cumulus/edeno/lowocc/benchmark/extract/line_noise.py`
- `/cumulus/edeno/lowocc/benchmark/extract/tests/test_line_noise.py`
- `/cumulus/edeno/lowocc/benchmark/panel/gate.py`

---

**Message 3 of 6 (2026-12-03 15:08 UTC)**

## Summary
This adds one result to the report I already delivered; read that report first. All of its content still stands.

The first agent's spikes-only run for the thr60 pca16 mark GLM cell (sg14+15's spikes removed, electrodes kept in the model) has finished:

| variant | info vs flat | Local | Local running | cov95 | MAP err (cm) | P(NL) running |
|---|---|---|---|---|---|---|
| orig | 402.0 | 166.7 | 331.1 | 0.726 | 8.92 | 0.626 |
| sg14+15 spikes removed | 363.1 | 158.4 | 323.3 | 0.718 | 9.47 | 0.602 |
| change | −39 | −8 | −8 | −0.008 | +0.55 | −0.024 |

Removing only the spikes makes MAP error worse (+0.55 cm). Removing sg14+15 as whole electrodes makes it better (−0.64 cm), and costs less info vs flat (−30.5 instead of −39). The difference arises because the model still expects spikes from those two shanks and reads their absence as evidence. The probe mixture at thr60 showed the same pattern: +0.25 cm for spikes only against −0.64 cm for whole electrodes. So the whole-electrode removal is the right primary result.

## Still to do
The thr100 pca16 cells are still running on breeze. Once they finish, rerun `summarize_redecode.py > redecode_tables.md` in `/cumulus/edeno/lowocc/benchmark/priors/line_lfp_leak/followup/` to get the complete table.

---

**Message 4 of 6 (2026-12-03 15:16 UTC)**

## Summary
One more control result on top of my two earlier reports; nothing else changed. In the thr60 pca16 mark GLM cell, the first random seed is done: dropping 71,624 random spikes from the other shanks costs more than dropping sg14+15's spikes. The probe mixture shows the same pattern.

## Change from orig (thr60 pca16 mark GLM, fold 0)

| variant | info vs flat | Local | Local running | cov95 | MAP err (cm) | P(NL) running |
|---|---|---|---|---|---|---|
| orig (absolute values) | 402.0 | 166.7 | 331.1 | 0.726 | 8.92 | 0.626 |
| sg14+15 spikes removed, electrodes kept | −39 | −8 | −8 | −0.008 | +0.55 | −0.024 |
| same number of random spikes removed from the other shanks (seed 0) | −56 | −22 | −47 | +0.014 | +0.37 | −0.040 |
| sg14+15 removed as whole electrodes (earlier report) | −30.5 | −0.9 | −12.4 | +0.014 | −0.64 | −0.005 |

## What this means
- **Spikes-only removal vs random removal:** dropping sg14+15's spikes costs less information and Local evidence than dropping random spikes, but it raises MAP error more.
- **Why MAP error rises:** the model still expects spikes from sg14+15, so their absence counts as evidence.
- **Whole-electrode removal:** this is the only variant that lowers MAP error and leaves Local almost unchanged. It is the primary result, as stated before.

## Still running
- **Mark GLM thr60 controls:** seeds 1 and 2.
- **thr100 pca16 cells:** both the electrode queue on breeze and the first agent's spikes-only queue on zephyr.
- **Shutdown:** watchers stop both queues after the thr100 pca16 cells.
- **Full table:** once they finish, run `summarize_redecode.py > redecode_tables.md` in `/cumulus/edeno/lowocc/benchmark/priors/line_lfp_leak/followup/`.

---

**Message 5 of 6 (2026-12-03 15:23 UTC)**

## Summary
The thr100 pca16 probe-mixture cell is done, and it matches the thr60 result: removing sg14+15 as whole electrodes costs almost nothing, while removing other shanks of similar size costs clearly more and makes position decoding worse. This adds one cell to my earlier reports; nothing in them changes.

At thr100, sg14 and sg15 hold 9,390 held-out spikes, 4.3% of the total. The control pairs, chosen to match that count, are streams 3+9 (9,291 spikes), 2+8 (12,233) and 7+10 (20,785).

## Results
I compare against the pilot's own decode of the same fit (from its run JSON). The CPU "orig" re-decode for this cell comes from the first agent's queue and isn't finished, so the reference numbers below may move slightly.

| variant | info vs flat | Local | Local running | cov95 | MAP err (cm) | P(NL) running |
|---|---|---|---|---|---|---|
| pilot orig | 135.8 | 83.7 | 159.0 | 0.871 | 8.69 | 0.404 |
| sg14+15 electrodes removed | 132.0 (−3.8) | 83.6 (−0.1) | 159.5 (+0.5) | 0.886 (+0.015) | 8.43 (−0.26) | 0.393 (−0.011) |
| streams 3+9 removed | 116.7 (−19.2) | 74.5 (−9.2) | 138.7 | 0.883 | 9.11 (+0.42) | 0.404 |
| streams 2+8 removed | 113.7 (−22.1) | 69.2 (−14.5) | 129.3 | 0.878 | 9.50 (+0.81) | 0.409 |
| streams 7+10 removed | 123.7 (−12.2) | 76.1 (−7.6) | 146.0 | 0.876 | 9.08 (+0.39) | 0.389 |

## Verdict so far
At thr100, sg14+15 contribute almost no information and slightly worsen decoding. Without them, MAP error drops by 0.26 cm, while every control pair raises it by 0.39 to 0.81 cm. With the thr60 probe-mixture and mark-GLM cells, that makes three of four pca16 cells with the same verdict: these two shanks hurt point decoding beyond the effect of having fewer spikes.

## Still running
- **thr100 pca16 mark GLM, electrode removal:** on breeze. The `stopamp` watcher skips amp afterwards.
- **First agent's spikes-only queue:** on zephyr. It stops itself after the thr100 pca16 mark GLM random seed 2.

When both finish, run `summarize_redecode.py > redecode_tables.md` in `/cumulus/edeno/lowocc/benchmark/priors/line_lfp_leak/followup/` to get the full table with CPU orig baselines.

---

**Message 6 of 6 (2026-12-03 15:30 UTC)**

## Summary
Nothing new since my last report: my live watch on the breeze decode queue has expired and I am not renewing it. The three earlier reports stand. On three of the four pca16 cells finished so far, removing sg14+15 as whole electrodes lowers MAP error and leaves Local evidence about unchanged, while every control makes decoding worse. The fourth (thr100 mark GLM, below) is still running.

## Still running
The jobs do not depend on my watch and will finish on their own:
- **breeze, tmux `prior_line_followup`:** the electrode-removed decode for thr100 pca16 mark GLM. The `stopamp` window then kills the queue, so amp is skipped.
- **zephyr, tmux `prior_line_lfp6`:** the first agent's spikes-only and random-removal decodes. The watcher session `prior_line_followup_watch` stops that queue once `redecode/thr100_pca16_markglm_f0__rand_other_s2.json` exists.

When both are done, run `summarize_redecode.py > redecode_tables.md` in `/cumulus/edeno/lowocc/benchmark/priors/line_lfp_leak/followup/` to get the full table, with each variant compared to its CPU orig decode. That folder's `REPORT.md` has the thr60 results; the thr100 numbers are only in my later reports so far.
