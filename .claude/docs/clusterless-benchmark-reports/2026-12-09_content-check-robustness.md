# Are the non-local content verdicts judge-dependent? (content_check_robustness, 2026-12-09)

Folder: `/cumulus/edeno/lowocc/benchmark/priors/content_check_robustness/`. Decision rule: `RULE.md` (written
2026-12-08 19:32 PST, before scoring) and `RULE_ADDENDUM.md` (20:07 PST, before scoring). All numbers:
`out/tables_seedf0only.md` / `out/verdict_seedf0only.json` (frozen copy of the state reported here);
`out/tables.md` / `out/RESULTS_DRAFT.md` are rewritten when the folds 2/4 seed runner finishes (see "Still running").

## Short answer

**Mostly no. The churn baseline matters far more than the judge.**

- **Measured.** With the published churn (K=128 vs K=64), every alternative judge reproduces every published
  verdict on folds 0/2/4 pooled, as the studies pooled them. Fold-0-only variants (R8, R2, ni) are scored on fold 0.
  On fold 0 alone, two judges disagree for nb_a8 only. Its published PASS was pooled, and on fold 0 the original
  judge also gives FAIL there.
- **Formal answer under RULE.md: "partly".**
  - Judge-dependent variants on fold 0:
    - Judge set (a) (probe, 2 cm KDE, markGLM): nb_a8, R2, mean_lap, ni.
    - Judge set (b) (probe, 6 cm KDE, markGLM): nb_a8 and ni only.
  - Each of these judge flips is a single cell, i.e. one variant × one churn. That gives 4 of 39 cells in set (a)
    and 2 of 39 in set (b). In every such cell the deciding difference is a few events, with a 95% interval that
    includes 0.
- **Churn dependence is large and systematic.** The three churns lose very different numbers of supported events
  (fold 0, original judge, RS58 / SFA03):
  - seed refit: 15 / 21
  - K=128: 29 / 41
  - amp features: 86 / 77
  - The ~3–6× range between the three churns flips 7 of 13 variants.
- **Inferred: which verdicts are robust.**
  - Wide-margin verdicts hold under every judge and every churn:
    - FAIL: R8 (the chosen population-modes rank), ELBO, ELBO-mm.
    - PASS: hist0.25, pb_mm.
  - Verdicts that are not robust to the churn, with their fold-0 status:
    - nb_train and hist1 FAIL vs K128 and seed but PASS vs amp.
    - mean_lap FAILs vs K128 and seed. It PASSes vs amp under three of the four judges; the 2 cm KDE fails it.
    - dup, all, nb_a8 and ni PASS vs K128 (nb_a8 pooled) and vs amp, but FAIL vs the seed churn.
  - The seed refit is the cleanest estimate of plain refit noise. Against it, the "no more content lost than a refit"
    claims for the duplicate term and neural intensity do not hold on fold 0. The SFA03 margins for dup are 19 vs 21
    events and share 1.44% vs 0.93%, with intervals spanning 0.

## What was compared

**Events (unchanged from count_evidence).** Face-value K=64 pca16 probe_l10 A-restricted decode; P(non-local) > 0.8
for ≥ 40 ms; both split directions. RS58 fold 0 has 953 events; SFA03 CA1 fold 0 has 892.

**Support under judge J.** An event is "supported" when the face posterior's B-identity score beats the Local state at
the tracked position. A decoder "loses" an event if none of its own events overlaps it.

**Quantities.**
- L = number of lost supported events.
- FB = lost supported events where the face decode beats the decoder on B identity (same judge).
- share = support nats lost / all support nats.

**Judges.**

| judge | what it is | oracle − flat identity, nats/s (RS58 AB, BA; SFA03 AB, BA) |
|---|---|---|
| J1 probe_l10 (original) | pca16 probe mixture K=64, fitted on the B shanks | 49.7, 37.4; 16.3, 25.9 |
| J2 KDE 2 cm (stored) | thr100 pca16 whitened mark KDE, 3 noise-SD marks, 2 cm position | 14.0, **−12.1**; 5.5, 18.8 |
| J2b KDE 6 cm | same KDE, position kernel rebuilt at 6 cm from its stored samples (RULE_ADDENDUM) | 59.0, 39.5; 17.3, 27.6 |
| J3 markGLM_l10 | mark-mixture GLM (checks2 files) | 43.7, 34.6; 16.3, 20.2 |

J2 at 2 cm is close to uninformative on RS58, and negative on alt_BA. Under RULE.md it still counts, because its sum over
splits (+1.85 nats/s) is > 0. That is why the addendum reports both judge sets.

**Churns (the bar a variant must not exceed).**
- K128: stored K=128 refit; the published churn.
- seed: K=64 refit with `mark_random_state=1`, same package snapshot pr275. New here, fold 0 only so far.
- amp: stored thr60 amp-feature probe_l10 K=64.

**Bootstrap.** Paired 10 s block bootstrap, stratified by fold, 2000 draws, seed 0.

## Per-verdict results (fold 0; the original study's criterion; outcome per judge for churns K128 / seed / amp)

L is shown as variant/churn for the original judge J1 under each churn, then for the 6 cm KDE judge J2b.

| verdict (criterion) | published | J1 | J2 2cm | J2b 6cm | J3 | J1 L, RS58: K128 / seed / amp | J1 L, SFA03: K128 / seed / amp | holds? |
|---|---|---|---|---|---|---|---|---|
| NB nb_train (FB & share) | FAIL | F/F/P | F/F/P | F/F/P | F/F/P | 58/29, 58/15, 58/86 | 63/41, 63/21, 63/77 | yes vs K128 and seed under all judges; flips to PASS vs amp |
| NB nb_a8 (FB & share) | PASS (pooled 0/2/4) | F/F/P | F/F/P | P/F/P | P/F/P | 38/29, 38/15, 38/86 | 31/41, 31/21, 31/77 | pooled vs K128: PASS under all 4 judges; fold 0: judge- and churn-dependent; FAILs vs seed under all judges |
| Pop. modes R8 (FB & share) | FAIL | F/F/F | F/F/F | F/F/F | F/F/F | 111/29, 111/15, 111/86 | 102/41, 102/21, 102/77 | yes, robust |
| Pop. modes R2 (reported) | FAIL | F/F/F | F/F/P | F/F/F | F/F/F | 86/29, 86/15, 86/86 | 75/41, 75/21, 75/77 | yes, except 2 cm KDE vs amp |
| History dup (count & share) | PASS | P/F/P | P/F/P | P/F/P | P/F/P | 7/29, 7/15, 7/86 | 19/41, **19/21**, 19/77 | holds vs K128 and amp under all judges; FAILs vs seed on SFA03 (share) under all judges |
| History all (count & share) | PASS | P/F/P | P/F/P | P/F/P | P/F/P | 5/29, 5/15, 5/86 | 18/41, **18/21**, 18/77 | same as dup |
| Pred. rates elbo_mm (count) | FAIL | all F | all F | all F | all F | 77/29, 77/15, 77/86 | 114/41, 114/21, 114/77 | yes, robust (RS58 alone would pass vs amp) |
| Pred. rates elbo (count) | FAIL | all F | all F | all F | all F | 90/29, 90/15, 90/86 | 136/41, 136/21, 136/77 | yes, robust |
| Pred. rates hist1 (count) | FAIL | F/F/P | F/F/P | F/F/P | F/F/P | 39/29, 39/15, 39/86 | 49/41, 49/21, 49/77 | churn-dependent: PASS vs amp |
| Pred. rates hist0.25 (count) | PASS | all P | all P | all P | all P | 7/29, 7/15, 7/86 | 13/41, 13/21, 13/77 | yes, robust |
| Pred. rates pb_mm (count) | PASS | all P | all P | all P | all P | 4/29, 4/15, 4/86 | 5/41, 5/21, 5/77 | yes, robust |
| Pred. rates mean_lap (count) | FAIL | F/F/P | F/F/F | F/F/P | F/F/P | 33/29, 33/15, 33/86 | 70/41, 70/21, 70/77 | churn-dependent: PASS vs amp, except under the 2 cm KDE |
| Neural intensity ni_F2 (count & share; RS58 only) | PASS | P/F/P | P/P/P | P/P/P | P/F/P | 23/29, 23/15, 23/86 | – | vs K128 and amp: yes under all judges; vs seed: FAIL under probe and markGLM, PASS under both KDEs |

### Notes on the borderline cells, with 95% intervals

These cells decide the "partly".

**nb_a8, J1 vs J2b/J3 at K128, fold 0.**
- RS58, J1: FB 21 vs 19, Δ[−9,+15], so C_fb fails by 2 events. Share 0.64% vs 0.98%.
- Under J2b, FB 24 vs 28 passes. Under J3, FB 20 vs 21 passes.
- Pooled 0/2/4 vs K128, all four judges pass:
  - J1, RS58: FB 57 vs 64, Δ[−26,+12].
  - J1, SFA03: FB 70 vs 107, Δ[−58,−15].
- Against seed, FAIL under all judges on both sessions:
  - J1, RS58: L 38 vs 15, ΔL[+10,+38]. FB 21 vs 10, Δ[−1,+25].
  - J1, SFA03: FB 21 vs 15, Δ[−4,+16].

**ni_F2 vs seed (RS58).**
- J1: L 23 vs 15, ΔL[−4,+21]; share 0.76% vs 0.62%.
- J3: L 25 vs 19; share 0.87% vs 0.52%.
- J2b passes: L 20 vs 27, share 1.01% vs 2.46%.
- These are two different event sets with intervals spanning 0. It is a judge flip at the size of the noise.

**dup vs seed, SFA03.**
- J1: L 19 vs 21, ΔL[−12,+8] (passes count). Share 1.44% vs 0.93%, Δ[−0.38,+1.59] (fails share).
- J2b and J3 give the same outcome.

**R2 / mean_lap under the 2 cm KDE.**
- R2 vs amp, SFA03: the 2 cm KDE gives PASS; the other judges give FAIL with intervals spanning 0.
- mean_lap vs amp: the 2 cm KDE gives FAIL; the other judges give PASS*.
- Neither flip appears with the 6 cm KDE.

## Pooled folds 0/2/4 (K128 and amp churns only so far)

Original judge J1, lost supported events as variant vs churn, RS58 / SFA03. Pooled K128 lost 97 / 148; pooled amp lost
261 / 283.

| variant | vs K128, RS58 | vs K128, SFA03 | outcome vs K128, all 4 judges | vs amp, all 4 judges |
|---|---|---|---|---|
| nb_train | 152 vs 97 | 237 vs 148 | FAIL | PASS (SFA03 PASS*) |
| nb_a8 | 107 vs 97 | 104 vs 148 | PASS (RS58 PASS*) | PASS |
| dup | 26 vs 97 | 47 vs 148 | PASS | PASS |
| all | 22 vs 97 | 47 vs 148 | PASS | PASS |
| elbo_mm | 227 vs 97 | 395 vs 148 | FAIL | FAIL (SFA03 395 vs 283; RS58 alone passes) |
| elbo | 273 vs 97 | 497 vs 148 | FAIL | FAIL |
| hist1 | 163 vs 97 | 132 vs 148 | FAIL (RS58) | PASS |
| hist0.25 | 43 vs 97 | 39 vs 148 | PASS | PASS |
| pb_mm | 19 vs 97 | 19 vs 148 | PASS | PASS |
| mean_lap | 83 vs 97 | 247 vs 148 | FAIL (SFA03) | PASS (SFA03 PASS*) |

Measured: with the published churn, every judge reproduces every published verdict when pooled as the studies pooled.

## Event-level agreement between judges (fold 0, face events)

| session | pair | supported (a / b / both) | agreement | κ | Spearman of support |
|---|---|---|---|---|---|
| RS58 | probe vs markGLM | 610 / 614 / 562 | 0.895 | 0.77 | 0.95 |
| RS58 | probe vs KDE 2 cm | 610 / 581 / 451 | 0.697 | 0.35 | 0.57 |
| RS58 | probe vs KDE 6 cm | 610 / 506 / 403 | 0.675 | 0.34 | 0.39 |
| SFA03 | probe vs markGLM | 557 / 570 / 510 | 0.880 | 0.74 | 0.91 |
| SFA03 | probe vs KDE 2 cm | 557 / 452 / 394 | 0.752 | 0.50 | 0.64 |
| SFA03 | probe vs KDE 6 cm | 557 / 422 / 358 | 0.705 | 0.42 | 0.57 |

How much the lost-supported event sets of the same decoder overlap across judges (|both| / |either|, fold 0, RS58):

| decoder | probe vs KDE 6 cm | probe vs markGLM |
|---|---|---|
| K128 | 25/42 | 28/35 |
| seed | 15/27 | 13/21 |
| R8 | 74/158 | 92/137 |
| nb_a8 | 25/50 | 33/47 |

SFA03 is similar (`out/tables.md`, last table).

- **Measured.** markGLM is not an independent judge: it labels nearly the same events as supported as the probe judge
  does (κ ≈ 0.75). The KDE judges are independent in this sense:
  - They label roughly a third of the events differently (κ 0.34–0.50).
  - On RS58, about half the lost-supported events differ between the probe judge and the 6 cm KDE.
- **Inferred.** Which individual events count as "real content" is strongly judge-dependent. The totals the verdicts
  use (L, FB, share relative to a churn) are not, because each judge's churn moves with its variant. That is why
  verdicts rarely flip even though the event lists disagree.

## What was built and checked

- `scripts/kjudge.py` builds the KDE judge identity matrices, with an optional rebuilt position kernel. It reproduces
  the stored probe_l10 judge to 3.8e-6 nats per row, and its oracle − flat identity to 49.74 nats/s (checks2: 49.74).
- `scripts/jdecode.py` runs A-restricted decodes of the stored fits, scored under all four judges:
  - face, nb_train, nb_a8
  - the K128, amp and seed churns
- `scripts/patched/pmdecode_j.py` is a population-modes decoder that also scores the other judges.
  - The population_modes fits are read-only.
  - It writes only to this folder.
- `scripts/ccscore.py` covers events, support, L/FB/share, the bootstrap, classification and agreement.
- Reproduction checks (`out/tables.md`, Checks), max over all cells:
  - Face and K128 states, and J1 s_id, against count_evidence: 0.
  - States against checks2: ≤ 5.9e-6.
  - J3 s_id against checks2: ≤ 2.7e-6.
  - Study face states against this folder's: ≤ 1.6e-6.
  - Re-decoded NB / population-mode J1 s_id against stored: ≤ 3.4e-5.
  - The published fold-0 J1/K128 numbers are reproduced exactly.
- Seed refits (GPU, one at a time, lock protocol):
  - RS58 f0: 3702 s EM.
  - SFA03 f0 finished 23:27.
  - Decodes took ~1.5 min per split.

## Caveats

- **The seed churn is one seed on fold 0.** It is a single draw of refit noise. A second seed could land anywhere
  between ~15 and ~29 events (RS58). The four flips it causes (dup, all, nb_a8, ni) all have intervals that include 0.
- **nb_a8's fold-0 reference is FAIL, though the published verdict is PASS.** The published PASS pooled folds 0/2/4,
  and this reproduces it. The fold-0 FAIL is FB 21 vs 19.
- **ni_F2 was only ever run on RS58 fold 0**, so it has no pooled check.
- **The 2 cm KDE judge was the planned J2.** Using it as the deciding second judge is what makes R2 and mean_lap
  "judge-dependent" in set (a). Neither flip appears with the 6 cm rebuild, which is about as informative as the probe
  judge.
- **"Lost" counts against different churns are not interchangeable.** The share of supported nats lost by K128 under
  J2b (2.98% RS58) is ~3× that under J1 (0.98%), because the KDE spreads support over fewer, larger events.

## Still running (the RULE requires it)

RULE.md says folds 2/4 seed refits run only if the seed churn is what makes a fold-0 classification non-robust. That
is the case for dup, all, nb_a8 and ni (ni has no folds 2/4, so it stays fold-0 only).

- **Launched** 2026-12-09 03:03 PST in tmux `content_check_f24` on breeze:
  `bash run_folds24_seed.sh > logs/run_folds24_seed.log 2>&1`.
- **Jobs:** four K=64 seed-1 refits (RS58 and SFA03, folds 2 and 4), on one GPU at a time under the lock protocol,
  then eight decodes, then `ccscore.py`.
- **Cost:** about 5 GPU-hours (fold-0 sizes: RS58 ~1 h, SFA03 ~1.5 h per fit). Expected done around 08:30–09:30 PST
  if a GPU stays free.
- **When it finishes:**
  - `out/RESULTS_DRAFT.md` gives the pooled classification with all three churns, replacing "incomplete: 6/9".
  - `out/compact_final_pooled.txt` is the readable dump.
  - Done marker: `markers/run_folds24_seed.done`.
- **The question it answers:** do dup, all and nb_a8 still lose no more content than a same-model seed refit when
  pooled over three folds? Pooled K128 and amp already pass all three under every judge.

## FINAL pooled folds 0/2/4 vs seed-refit churn (2026-12-09 ~08:35 PST; out/compact_final_pooled.txt)
SFA03 fold-4 seed refit landed 07:27. Supported events lost, variant vs seed churn, all four judges:
- History dup and all: PASS on both sessions under every judge (SFA03 under the KDE judges PASS*, interval reaches 0).
  The fold-0 SFA03 dup FAIL vs seed does not hold pooled (RS58 26 vs 69, SFA03 47 vs 101 under the probe judge).
- nb_a8: inconclusive — FAIL*/PASS* with intervals including 0 (RS58 107 vs 69, SFA03 104 vs 101, probe judge).
- nb_train, hist1, mean_lap: FAIL vs seed (e.g. nb_train 152 vs 69 RS58, 237 vs 101 SFA03).
