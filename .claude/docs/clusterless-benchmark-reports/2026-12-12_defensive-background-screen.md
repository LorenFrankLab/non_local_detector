# Defensive background and heavier tails for the probe mixture at predict time (2026-12-12)

Status: finished at stage 1 (fold 0 screen). Every arm failed the frozen rule, so stage 2 (folds 2 and 4) did not
run. CPU only: 60 decode jobs, 11.4 core-lane hours (5 lanes of 6 threads on breeze, 15:44–18:06 PST).
**GPU-h used: 0.** No refits. The package was not changed. Server folder:
`/cumulus/edeno/lowocc/benchmark/priors/defensive_background/` (`RULE.md`, `FREEZE.txt`, `scripts/`, `out/`).

## Question and how it differs from earlier tests

Under an unrecognised dead contact (k = 1) and under 10 µm drift, the probe mixture loses far more than the KDE.
Hypothesis: the mixture's per-spike evidence is overconfident. A corrupted spike has no plausible "atypical
everywhere" explanation, so it pushes the posterior to wrong positions. The model already has a position-independent
background β·q(m) (Student-t q, ν = 3), but β = 5e-13 Hz. Gap decomposition (d3) showed this is a numerical floor that
does nothing in practice.

Earlier related results:
- Tempering, shrinkage and constant position-free intensity terms traded information and non-local content for
  calibration.
- The constant control of the history-terms study cost 13–40% of own-flat information.
- Fitted Student-t components lost 7.2 nats/s (RS58, tail_df = 5) and 15–38 nats/s at 60 µV.

All of those were judged on clean data only. This screen asks a different question: does a defensive term limit
*stress* damage at an acceptable *clean* cost? It uses the stored fits, both judge families, and Track S's paired
stressed − clean scores.

## Arms (frozen before any arm was decoded)

- **bg01, bg05, bg20.** β_e = ρ/(1 − ρ)·Λ̄_e, where Λ̄_e is the stream's training mean rate stored by the fit.
  - The background is then the share ρ = 1%, 5% or 20% of the stream's mean total intensity.
  - On RS58's A streams Λ̄_e is 145–372 Hz, so β_e is 1.5–3.8 Hz, 7.6–20 Hz or 36–93 Hz.
  - β enters both places the package uses the floor:
    - each spike's term, logaddexp(components, log β_e + log q_e(m));
    - the expected count, dt·Σβ_e, in the Local and non-local states. No-Spike is unchanged.
- **t5.** The fitted Gaussian mixtures are evaluated with the package's heavy-tailed factored density, tail_df = 5,
  with the fitted parameters as scales. Predict-time only.
- **Default.** Track S's stored decodes, linked rather than rerun. My patched script with ρ = 0 reproduces them to
  ≤ 1e-6 (state and every judge id).
- **Data.** Stored K=64 pca16 probe_l10 fits, seeds 0/1/2, fold 0. RS58 `rs58_06_r3` and SFA03
  `sfa03_0904_08_r4_ca1`. Both split directions.
- **Stresses.** clean, dead_noise:1, drift:10, driftc:10, line:70, transient:2.

Rule (frozen 15:43 PST with sha256 of the rule and all three scoring/decoding scripts, `FREEZE.txt`). An arm passes
only if (a), (b) and (c) all hold on both sessions under both judge families (probe_l10, kde6):

- **(a)** It removes ≥ 30% of the default's dead k = 1 ID_run loss, with the gain's 95% interval above 0, and its
  RA_all gain is ≥ 0.
- **(b)** Its clean ID_run and RA_all are ≥ default − seed spread.
- **(c)** It loses no more supported clean events than seed churn, and its supported count is not lower by more than
  the default's seed count spread.

## Verdict: all four arms FAIL on fold 0 (no stage 2)

| arm | (a) share of dead k=1 ID_run loss removed, RS58 probe / kde6, SFA03 probe / kde6 | (b) clean | (c) content | result |
|---|---|---|---|---|
| bg01 | 15% / 10%, 21% / 24% | pass | pass | FAIL (a) |
| bg05 | 21% / 18%, 29% / 35% | pass | pass | FAIL (a) |
| bg20 | 27% / 28%, 29% / 38% | **FAIL**: RA_all −5.5 to −6.6 on both sessions (seed spread 0.5–2.1) | RS58 probe: 30 lost vs churn 22 | FAIL (a, b, c) |
| t5 | 39% / 43%, **29.8%** / 52% | pass, and clean *improves* | **FAIL** on all 4 cells: 26–38 lost vs churn 20–28 | FAIL (a: SFA03 probe just below 30%; c) |

Default dead k = 1 loss on fold 0 (ID_run, mean of 3 seeds): RS58 −242 [−308, −177] / −351 [−446, −258], SFA03
−61 [−77, −46] / −71 [−99, −48] nats/s.

## What the numbers say

### 1. A larger background helps a little, and the help saturates

Gains in ID_run under dead k = 1, nats/s, probe / kde6 judge:

| | bg01 | bg05 | bg20 |
|---|---|---|---|
| RS58 | +36 / +34 | +51 / +62 | +66 / +98 |
| SFA03 | +13 / +17 | +18 / +25 | +18 / +27 |

- On SFA03, going from 5% to 20% adds nothing. Four times more background removes no further loss.
- Drift 10 µm (`drift` / `driftc` nearly identical):
  - RS58: 7–22% of the loss removed;
  - SFA03: nothing (−3% to +3%).
- Line pickup at 70 µV improves: SFA03 ID_run +5.6 / +7.1 / +9.1 for bg01 / bg05 / bg20; on RS58 the loss is
  already small.
- Transients at 2/s: about +1 nats/s, against losses of 2–10.

### 2. The clean cost appears at 20%, and it is in RA_all and immobility, not running identity

- bg01 and bg05 are free on clean data:
  - running identity changes by −0.6 to +0.6;
  - RA_all by −1.3 to +0.2;
  - immobile identity by up to −2.6.
- bg20 costs:
  - RA_all −5.5 [−7.2, −4.0] (RS58) and −6.1 / −6.6 (SFA03);
  - immobile identity −11 to −14;
  - curated-unit judge RA_all −35 on RS58.
- **Likely cause:** the added expected count dt·Σβ in the Local and non-local states. At ρ = 20% it is about
  0.7 nats per 2 ms row against No-Spike on RS58. P(No-Spike) while immobile rises 0.035 → 0.055 on RS58 and
  0.105 → 0.140 on SFA03.
- **What I did not test:** a spike-term-only background would remove this cost but is not a proper point process.

### 3. Heavier tails (t5) do more than any background and improve clean scores, but cost replay content

- **Dead k = 1:** removes 30–52% of the loss.
- **Drift 10 µm:** removes 72–75% of the loss on RS58 and 16–19% on SFA03.
- **Clean scores rise** on both sessions, under both families and the curated judge:
  - ID_run +1.3 to +6.9;
  - RA_all +1.5 to +5.0;
  - ID_imm +0.8 to +6.0.
- **This contradicts the earlier fit-time result** (Student-t EM components cost 7.2 nats/s, or 15–38 at 60 µV).
  The difference is that here the Gaussian EM solution is kept and only the evaluation tails change. That reading
  is inferred, not tested.
- **Content fails.** t5 has 7–10% fewer clean events (RS58 879 vs 953 for seed 0), and P(NL) while running falls
  0.647 → 0.623. It loses 35 / 34 (RS58) and 38 / 26 (SFA03) default supported events, against churn of 22 / 28
  and 28 / 21.
- **The lost events are the weak ones** (post hoc, `out/evcheck_f0.txt`):
  - median duration 46–54 ms, against 132–170 ms for kept events;
  - median judged support 1.1–2.7 nats, against 3.4–11.5;
  - t5 adds 64–72 events of its own, about half of them supported.
- **Reading:** t5 makes single spikes less decisive, so short, weakly supported non-local events drop below the
  0.8 / 40 ms event threshold. Whether that is a loss of real replay or of marginal events is not settled.

### 4. Competing-position evidence (H7, fold 0 seed 0, running 100 ms windows of the decoder group's evidence)

- An unrecognised dead contact makes the evidence remote-dominated in most running windows: far-dominated share
  0.095 → 0.617 on RS58 and 0.111 → 0.493 on SFA03.
- The arms reduce this only slightly:
  - bg01 / bg05 / bg20: −0.027 / −0.044 / −0.064 (RS58) and −0.036 / −0.057 / −0.078 (SFA03);
  - t5: −0.133 [−0.169, −0.102] and −0.081 [−0.102, −0.061].
- On clean data no arm moves the far-dominated share by more than 0.005.

### 5. What this says about the hypothesis (inference)

- **The "atypical everywhere" mechanism is only a minor part of the dead-contact damage.**
- A position-independent background can only rescue spikes that the mixture scores as unlikely under every component.
- The saturation on SFA03, and the windows staying ≥ 0.41 far-dominated at ρ = 20%, suggest something else. Most
  corrupted spikes still look *typical of some other component*: losing the peak contact moves a mark onto another
  unit's cluster, which has its own place field. Such spikes look normal, so no background can bound them.
- Tails help more because they also flatten evidence *between* components.
- Not checked directly, which would confirm it: per corrupted spike, whether its best component is a different one
  from its clean best component and whether its mixture density stays above β·q(m).

### 6. KDE-versus-mixture gap on clean data (fold 0, ID_run, probe / kde6 judge)

- **Default mixture minus KDE:** RS58 +116 / +32, SFA03 −4.9 / −18.6.
- **The background arms** move this by less than 1 nats/s, except bg20 (−0.5 / −0.1 RS58, −2.0 / −2.0 SFA03).
- **t5** widens the mixture's lead: RS58 +118 / +39, and on SFA03 the gap narrows to −3.6 / −13.0.
- **Under dead k = 1 the mixture stays far behind the KDE with every arm.** t5 removes about 40% of the RS58 loss,
  against a mixture−KDE difference in degradation of 85 / 197 nats/s over 3 folds.

## Not run (needs refits) and their GPU cost

- **Student-t components fitted by EM.**
  - The stored Gaussian K=64 fits took 9,743 GPU-s (RS58) + 16,231 (SFA03) for fold 0 × 3 seeds, i.e. 7.2 GPU-h.
  - Folds 0/2/4 took 20.4 GPU-h.
  - The heavy-tailed E-step (5-point scale quadrature) should cost about 1.5–3× more. Estimate: 11–22 GPU-h on
    fold 0, 30–60 on all folds.
  - The earlier fit-time result was negative on clean data.
- **An EM-fitted background weight β.**
  - The package fixes β at fit; this needs a package change plus refits, about 7 GPU-h on fold 0.
  - The far-field study found a fitted broad background takes ≤ 0.3% weight.

## Possible next steps (not run; your call)

1. t5 on folds 2/4: CPU only, about 1.5 h on 5 lanes, within the approved scope. It cannot pass the frozen rule
   unless content changes.
2. A predict-time tail grid (ν = 10, 20), to look for a setting that keeps the clean and stress gains with less
   content loss. This would be a new rule.
3. The per-spike component-switch check in section 5, to test the mechanism directly (CPU).
4. A spike-term-only background (no count term), to separate the No-Spike cost from the defensive effect in bg20.

## Caveats

- Fold 0 only. Intervals are 10 s block bootstrap plus a seed term over 3 seeds. Seed spreads (clean, fold 0): 0.5–4.3
  nats/s.
- The default's clean decodes and stressed decodes come from Track S. They were checked against my code path to 1e-6,
  so the paired differences are exact.
- t5 is not a fitted model. Its parameters are Gaussian EM estimates reinterpreted as t-scales.
- H7 uses seed 0 only. It also differs from gap_decomp in two ways: it is computed on the A-group non-local
  likelihood of each split, and visited bins are taken from training occupancy (nearest bin centre).
- Event matching for (c) is at event level (any row overlap), which differs from sscore's row shares. It is defined
  in `RULE.md` and was frozen.

## Files (breeze, `priors/defensive_background/`)

- **Rule and scripts:**
  - `RULE.md`, `FREEZE.txt`;
  - `scripts/bgdec.py`: Track S `sdec.py` plus the predict-time patch and H7 output; changes marked DEFBG;
  - `scripts/bgscore.py`, `scripts/bgverdict.py`, `scripts/bgtable.py`, `scripts/evcheck.py` (post hoc);
  - runners `run_f0.sh`, `run_f24.sh` (unused), `lib.sh`, `link_defaults.sh`.
- **Results:**
  - `out/screen_f0.json`, `out/verdict_f0.md`, `out/tables_f0.md` (every score × judge × stress, content, P(NS),
    H7), `out/evcheck_f0.txt`;
  - decodes in `out/dec/`; default links point into `learned/stress/out/dec/`.
- **Logs:** `logs/runner.log`.
