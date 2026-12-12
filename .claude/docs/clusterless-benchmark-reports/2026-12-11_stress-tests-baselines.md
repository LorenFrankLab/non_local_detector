# Stress tests on today's clusterless models: baselines (Track S, 2026-12-11)

Status: finished. GPU 9.85 of 10 GPU-h; all CPU (KDE) decodes in and rescored 2026-12-12. Sessions:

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
5. **The benchmark KDE degrades less than the mixture** under an unrecognised dead contact on all six sessions,
   tetrodes included (both judges agree), and under 10 µm drift on every probe session (RS58 under the 6 cm judge
   only). Once the dead contact is known and marginalised the difference mostly vanishes. With little training data
   the KDE degrades more (RS58 10%: −37 / −61).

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

### Benchmark KDE against the mixture (final, all CPU decodes in)

Cells: KDE change minus mixture change in ID_run, "probe judge / 6 cm KDE judge". Positive means the KDE degrades
less. RS58 and SFA03 use folds 0/2/4 and the mixture's 3 seeds; the four new sessions use folds 0/2 and one seed.
Bold cells are positive under both judges with intervals excluding 0. Drift uses the pessimistic `drift` rule.
Tables: `out/final_old.md`, `out/final_new.md`; curves in `out/plots_final/`.

| stress | RS58 | SFA03 | jacob | rs64 | rn2 (tet) | bravelu (tet) |
|---|---|---|---|---|---|---|
| dead noise k = 1 (unrecognised) | **+85 / +197** | **+21 / +23** | **+5.7 / +5.6** | **+56 / +39** | **+45 / +24** | **+97 / +109** |
| dead noise k = 4 | **+75 / +196** | **+21 / +18** | – | – | – | – |
| marginalised k = 1 (known) | **+25 / +8.8** | +1.5 / −6.7 | 0 / 0 | −22 / −5.3 | +6.2 / −3.8 | 0 / 0 |
| marginalised k = 4 | **+45 / +14** | −1.6 / −20 | – | – | – | – |
| drift 5 µm | −4.2 / +3.3 | **+6.2 / +7.0** | – | – | – | – |
| drift 10 µm | +4.7 (0) / +38 | **+28 / +45** | **+3.2 / +4.4** | **+12 / +42** | – | – |
| drift 20 µm | **+113 / +236** | −9.2 / −8.2 (0) | – | – | – | – |
| line pickup 70 µV | +1.5 (0) / +2.6 | **+8.4 / +9.8** | −1.9 / +2.5 | −1.9 (0) / +5.3 | **+25 / +12** | **+6.0 / +5.1** |
| transients 0.5/s (2/s on new sessions) | 0 / 0 | 0 / 0 | +0.9 / +0.6 | 0 / 0 | −2.4 / −2.1 | −11 / −9.6 |
| little data 10% | −37 / −61 | −8.5 / −13 | – | – | – | – |
| little data 50% | −4.4 / −12 | −3.0 / −5.0 | – | – | – | – |

Clean levels, ID_run "mixture / KDE" (probe judge; 6 cm judge):

| | RS58 | SFA03 | jacob | rs64 | rn2 | bravelu |
|---|---|---|---|---|---|---|
| probe judge | +34 / −83 | +8.9 / +8.5 | +11 / +8.3 | +54 / +19 | +46 / +32 | +29 / −7.9 |
| 6 cm judge | +41 / +9.9 | −8.9 / +0.9 | +11 / +10 | +16 / +37 | +23 / +22 | +45 / +23 |

- **An unrecognised dead contact hurts the KDE much less on all six sessions, under both judges.** Tetrodes included.
  The mixture's per-spike evidence is sharper, so one contact turned to noise drives it further from the truth.
- **Once the contact is known and marginalised, the advantage shrinks or reverses.** RS58 still favours the KDE;
  rs64 favours the mixture (−22 / −5.3); the rest are near 0. So the mixture's loss is mostly about detecting the
  failure, which the contact-flag study addresses (`2026-12-11_prospective-contact-flags.md`).
- **Drift of 10 µm hurts the KDE less on every probe session** (RS58 only under the 6 cm judge). At 20 µm RS58's
  mixture breaks and the KDE does not; on SFA03 both break about equally.
- **Little training data hurts the KDE more** (RS58 10%: −37 / −61). This fits the pooling explanation of the gap: the
  KDE has no way to borrow strength when spikes are sparse.
- **Artifacts are small either way.** Line pickup slightly favours the KDE (tetrodes most); transients at 2/s slightly
  favour the mixture on the tetrodes.
- **Levels:** clean, the mixture leads on 4 of 6 sessions under the probe judge (RS58 by 117). Under a stress it can
  fall below the KDE: RS58, SFA03, rs64 and bravelu under dead noise k = 1, and SFA03 under drift 10.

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

## CPU decodes (finished 2026-12-11 18:06 PST)

All KDE decodes finished; the final rescore ran 2026-12-12 (`out/final_old.*`, `out/final_new.*`, `out/plots_final/`).
The KDE little-data refits are scored above. Early→late is not in the final tables for the KDE: `sscore` has no
early→late label for it, so the KDE-vs-mixture comparison there is still unscored.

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
