# Stress tests on today's clusterless models: baselines (Track S, 2026-12-11)

Status: the GPU part is finished (9.85 of 10 GPU-h used). Some CPU decodes are still running; they are listed under
"Still running". Sessions:

- RS58 `rs58_06_r3` and SFA03 `sfa03_0904_08_r4_ca1` (probes): 3 folds and 3 K=64 seeds.
- Four new non-confirmation sessions: two probes, `jacob_0618_02_r1` (40 µm pitch) and `rs64_0703_01_r1_ca1` (26 µm),
  and two tetrode sessions, `rn2_1108_01_r1` and `bravelu_0505_01_r1_hf`. They have folds 0 and 2 and one K=64 seed
  (seed 0), so they have no seed term (see "Limits").

No confirmation session was read. The package was not modified.

## Summary

1. **An unrecognised dead contact is the most damaging single stress.**
   - On all six sessions, a peak contact replaced by real noise breaks or collapses the probe mixture.
   - The same contact, known and marginalised, costs 3–55 nats/s.
   - Detecting a failed contact is the clearest robustness target.
2. **Drift sensitivity depends on the session.** With the shank ends handled fairly (see 3), 10 µm of drift costs:
   - RS58 −45/−67, SFA03 −63/−96 (break);
   - rs64 −13/−21;
   - jacob 0.
   - 20 µm breaks every probe session except jacob, whose clean decode is weak (MAP error 35.5 cm while running).
3. **The harness's drift rule overstated small-drift costs on two sessions.** I found and fixed this today.
   - Under `drift`, a contact whose target moves past the shank end becomes pure noise.
   - On rs64, 99% of one stream's spikes peak on the top contact. That rule alone cost −26 nats/s at 2 µm.
   - A clamped variant (`driftc`) holds the end contact's own signal. Under it, 2 µm costs ≈ 0 on all four probes.
   - `drift` is a pessimistic bound and `driftc` an optimistic one.
4. **Artifacts and little training data are mild.**
   - Transients at ≤ 2/s cost ≤ 11 nats/s, and line pickup at 70 µV costs ≤ 28.
   - Training on 10% of the time costs −44/−9 on RS58 and −17/−8 on SFA03 (3 folds).
   - Training on 50% costs ≤ 10.
   - Early→late with a 40% gap costs −10/−4 (SFA03).
5. **The benchmark KDE degrades less than the mixture** under an unrecognised dead contact on all three sessions where
   it was decoded (RS58, SFA03, jacob; both judges agree). It also degrades less under 10 µm drift on SFA03 and jacob,
   and on RS58 under the 6 cm judge only.

## Scores

- Each score is the paired change of one fit, stressed minus clean, in nats/s.
- Both split directions are summed, divided by one direction's seconds, and averaged over folds.
- A cell reads "probe judge / 6 cm KDE judge".
- RS58 and SFA03 report the mean of the K=64 seeds 0/1/2, with intervals from a 10 s block bootstrap plus a seed
  term. Their seed spread is ≤ 1.2 nats/s (ID_run).
- The new sessions have one seed and bootstrap intervals only.

### Test-time stresses, probe mixture K=64 (ID_run)

| stress | RS58 (3 folds) | SFA03 (3 folds) | rs64 (2 folds) | jacob (2 folds) | rn2, tetrodes (2 folds) | bravelu, tetrodes (2 folds) |
|---|---|---|---|---|---|---|
| clean level vs oracle | +35 / +42 | +10 / −9 | +54 / +16 | +11 / +11 | +46 / +23 | +29 / +45 |
| clean MAP error running | 7.8 cm | 10.6 cm | 21.4 cm | 35.5 cm | 21.4 cm | 5.7 cm |
| drift 2 µm | −0.7 / −1.6 | −6.2 / −3.8 | **−38 / −50** (edge rule) | −3.7 / −4.8 (edge rule) | n/a | n/a |
| drift 10 µm | **−37 / −60** | **−51 / −69** | **−46 / −62** (edge rule) | −5.4 / −7.1 | n/a | n/a |
| drift 20 µm | **−285 / −417** | **−99 / −111** | **−64 / −81** | −15 / −18 | n/a | n/a |
| dead peak contact, noise (k = 1) | **−196 / −282** | **−48 / −50** | **−112 / −89** | −14 / −15 | **−135 / −109** | **−403 / −388** |
| same, marginalised (k = 1) | −20 / −6 | −13 / −10 | −41 / −26 | −3.0 / −3.2 | **−55 / −38** | **−47 / −34** |
| dead noise k = 4 | **−213 / −306** | **−68 / −67** | **−175 / −96** | −23 / −20 | whole tetrode | whole tetrode |
| marginalised k = 4 | −53 / −15 | −30 / −25 | −63 / −30 | −7.3 / −7.1 | whole tetrode | whole tetrode |
| transient 2/s | −2.5 / −3.0 | −6.7 / −6.6 | −11 / −8.8 | −2.1 / −1.4 | −7.0 / −4.8 | −8.4 / −7.0 |
| line 70 µV | −3.4 / −3.0 | −21 / −21 | −9.8 / −19 | −8.5 / −8.2 | −28 / −23 | −9.0 / −4.8 |

- Bold marks a cost of at least 30 nats/s under both judges.
- Every cell above is "−" under both judges, except RS58 drift 2 µm (0/−) and bravelu line 70 µV (−/0).
- On tetrodes, k = 4 kills every contact of every A tetrode: the A group goes silent and the score is about
  −2,000 to −5,500. That is total failure, not a graded stress.
- The tetrode sessions show line pickup at 40 µV *improving* the score slightly: bravelu +5.6/+5.5 (RA_all +15),
  rn2 +1.0/+0.2. I have not explained this.
- Full tables:
  - `out/tt3f_mix.md` (RS58/SFA03, mixture and amplitude mixture, 3 folds);
  - `out/new4_k64.md` (new sessions);
  - curves in `out/plots_3f/` and `out/plots_new4/`.

### The end-of-shank rule (`drift` vs `driftc`, fold 0, seed 0)

| ID_run | RS58 | SFA03 | rs64 | jacob |
|---|---|---|---|---|
| spikes peaking on the end contact (largest stream share) | ≤ 2% | 24% top, 36% bottom | 99% (stream 7, the largest) | 60% (stream 7) |
| drift 2 / driftc 2 | −1.4 / −0.3 | −8.8 / −1.7 | −26 / −0.3 | −4.6 / −0.1 |
| drift 10 / driftc 10 | −46 / −45 | −75 / −63 | −36 / −13 | −5.9 / 0.0 |
| drift 20 / driftc 20 | −317 / −317 | −108 / −87 | −55 / −34 | −15 / −15 |

- The cells give probe-judge values. The 6 cm judge agrees: `out/driftc_view/driftc_f0.md` and `driftc_f0_rs58.md`.
- RS58 is unaffected, so its drift curve stands.
- For rs64 and jacob, read the `driftc` row.
- For SFA03, most of the cost is real, but 7 of the 9 nats/s at 2 µm come from the edge rule.
- In INTERFACE.md, `driftc` is documented as "drift with the shank-end contacts held". I added it today, and it uses
  the same noise draws as `drift`.

### Refit stresses (probe mixture)

| refit | RS58 | SFA03 |
|---|---|---|
| little data 10% (3 folds, seed 0) | −44 / −9.0 | −17 / −8.2 |
| little data 10% (fold 0, 3 seeds) | −47 / −11 | −12 / −5.5 (0 under kde6) |
| little data 25% (fold 0, seed 0) | −30 / −3.1 (0) | −9.1 / −0.7 (0) |
| little data 50% (3 folds, seed 0) | −10 / −1.0 (0) | −2.4 / +1.0 (0) |
| early→late, gap 0 (folds 0 and 4, seed 0) | – | −2.6 / +0.2 (0) |
| early→late, gap 20% of the session | – | −9.1 / −2.4 (0) |
| early→late, gap 40% (3 seeds) | – | −10 / −4.3 |

- Little data costs much more under the probe judge than under the 6 cm KDE judge.
- Early→late with a 40% gap costs about as much as training on 25% of the data, roughly a quarter of what 10 µm of
  drift costs.
- Replay content mostly holds: 64–90% of event rows are shared both ways, against 6–10% churn between seeds. The
  most content is lost under SFA03 10% (66% of stressed event rows fall inside clean events).
- Tables: `out/refit_view/refit_f0.md`, `refit_3f.md`, `el_f04.md`.

### Benchmark KDE against the mixture (KDE change minus mixture change; positive = the KDE degrades less)

| stress | RS58 (folds 0, 2) | SFA03 (folds 0, 2) | jacob (fold 0) |
|---|---|---|---|
| dead noise k = 1 | **+102 / +221** | **+23 / +29** | **+10 / +11** |
| marginalised k = 1 | **+30 / +14** | +1.3 / −7.0 (0) | – |
| drift 10 | +8.8 (0) / **+44** | **+33 / +51** | **+4.8 / +6.4** |
| drift 20 | **+130 / +261** | −14 / −6.6 (0) | – |
| transient 0.5/s | 0 / 0 | – | – |

- Bold cells are positive under both judges.
- The KDE starts lower on RS58: its clean ID_run is −80 against +34 for the mixture under the probe judge. Part of its
  smaller loss is having less to lose.
- After the stress, the KDE's level is higher than the mixture's in these cases:
  - SFA03: dead noise k = 1 and drift 10 µm;
  - RS58: under the 6 cm judge.
- Tables: `out/kde_view/kde_f02.md`, `kde_new_f0.md`.

### Amplitude-feature probe mixture (RS58/SFA03, 3 folds)

- **Unrecognised stresses.** The amplitude mixture degrades more than the pca16 mixture under drift and dead-noise
  contacts. Examples: SFA03 drift 10, −155 against −51; SFA03 dead noise k = 8, −424 against −91.
- **Known dead contacts.** It marginalises them better: RS58 k = 8, −44 against −246; SFA03 k = 1–4, +7 to +20
  better, with both judges agreeing.
- **Earlier unexplained result.** On fold 0 alone, SFA03's amplitude mixture appeared to improve under 70 µV line
  pickup. That does not hold over 3 folds (0/0).

## Limits

- **New sessions have one seed.** Only jacob fold 0 has a second seed, giving a content churn of 10–11%. Their
  intervals have no seed term, so a small "−" there is weaker than on RS58/SFA03. The cut was forced by GPU cost: a
  K=64 fit takes 350–1,400 s of GPU, growing with training seconds and spike count, so the new-session seeds did not
  fit in the budget.
- **Seed coverage of the refits:**
  - little data: 3 seeds at 10% and 50% on fold 0; seed 0 only elsewhere;
  - 25%: fold 0 only;
  - early→late: 3 seeds at the 40% gap; seed 0 for the other gaps.
- **Two fits are shared rather than refitted.**
  - SFA03's 50% little-data fit on fold 4 has exactly the training set of early→late gap 0 on fold 4, so one fit serves
    both.
  - On fold 0 the two training sets differ by one spike in one of 14 streams, and again one fit serves both.
- **Not run:**
  - cross-session transfer (no budget left);
  - cortex;
  - the mark GLM;
  - new-session seeds 1 and 2 (except jacob f0 seed 1).
- **No more GPU.** I stopped at the 9.8 GPU-h cap. Ledger, Track S total 35,472 s (9.85 h):
  - little-data refits: 3.58 h;
  - early→late: 2.32 h;
  - new-session K=64 fits: 1.88 h;
  - new-session thr100 judge fits: 1.55 h;
  - smoke runs: 0.28 h;
  - jacob seed 1: 0.24 h.

## Still running (CPU, self-driving tmux; rescore with the commands in AGENT_REPORT.md)

- KDE test-time decodes on RS58/SFA03: 64 of 120 done. Fold 2 is partial and fold 4 has not started.
- KDE decodes on the new sessions: 11 of 96 done.
- KDE little-data and early→late clean decodes: 2 of 48 done.
- Zephyr's CPUs were saturated by another job at nice 0, and breeze rebooted at about 11:04–11:31. Its RAM is 4 TB,
  and the cause is unknown. These CPU pieces are therefore slow, likely several more hours.

## Harness fixes today (all validated)

- **Tetrode stresses.** A tetrode stream that loses every spike under a stress (e.g. 4 dead contacts) crashed the pca
  transform (empty reshape). Fixed, then checked on rn2: k = 4 now scores as total failure.
- **Lane race on GPU markers.** My second GPU runner (run_gpu_s2) marked a step done whenever another lane held its
  claim. I caught this within 2 minutes, before any GPU time was spent. I removed the four false markers and replaced
  the runner (run_gpu_s3).
- **Breeze reboot.** Steps in flight on breeze were released and rerun. The 33 decode outputs written around the
  crash all load cleanly.
- **`driftc`.** Added as described above. The `drift` path is unchanged: its matrices are bit-identical to before.

Files: `/cumulus/edeno/lowocc/benchmark/learned/stress/` (`AGENT_REPORT.md`, `INTERFACE.md`, `out/`).
