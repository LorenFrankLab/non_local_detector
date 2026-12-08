# Population modes: spikes in a bin that share a hidden population mode

Folder: `/cumulus/edeno/lowocc/benchmark/priors/population_modes/` on breeze. CPU only (cores 40–43, nice 19,
ionice idle). No GPU was used. Nothing outside this folder was written.
Full tables: `out/tables.md`. Scripted verdict: `out/RESULTS_DRAFT.md`. Pre-stated rule: `STOP_RULE.md`.

## Short answer

- **Shared population modes fit the data much better.** On held-out RS58 bins at the tracked position, the log
  likelihood rises by 356 (R=2), 479 (R=4) and 552 (R=8) nats/s. BIC on training bins picks R=8.
- **They do not stand in for position.** I(mode; position bin) beats its shift null by 0.05 nats against H(mode) =
  1.8 nats. The modes are mostly population rate and composition.
- **On RS58 fold 0 they improve identity while running by +6 to +9.5 nats/s.** That is more than any negative-
  binomial gain gives on the same rows (+4.1 to +5.5). Rate-adjusted full is flat (+0.5 to +1.2, intervals include 0).
- **The within-bin over-confidence gap shrinks by a third** (1.90 to 1.30 nats at R=8), while the gap before
  the bin's spikes stays near 0.
- **They fail the content check.** They lose 63–87 supported non-local events where face value beats them on the
  held-out shanks, against 19 for churn. Support lost is 1.8–2.9% against 1.0%. P(non-local) while running falls from
  0.65 to 0.47–0.52.
- **SFA03 CA1 fold 0 repeats the pattern, with larger score gains.**
  - Identity running +8.7 [6.0, 11.5]; rate-adjusted full +13.1 [10.6, 15.8].
  - Content loss is again beyond churn: 75 vs 30 events, 4.2% vs 2.2% of support.
- **Verdict (pre-stated rule): not a candidate.** Content fails on both sessions; scores and guard pass on both.
  Folds 2 and 4 were not run.

## What was built (exact model)

Per 2 ms bin t, a hidden mode z ∈ {1..R}. It is constant within the bin and i.i.d. across bins, with prior π_z.

- λ(x, m | z) = Σ_k λ_k(x) w_kz g_k(m) + β q(m),  w_kz ≥ 0.
- L_t(x) = Σ_z π_z Π_i [λ(x, m_i | z) Δ] exp(−Δ Λ(x | z)),  Λ(x | z) = Σ_k λ_k(x) w_kz + β_tot.
- Scale is fixed by Σ_z π_z w_kz = 1 for every component k. So the mode-averaged intensity is the stored fit's,
  and R=1 is the stored fit (w = 1).
- λ_k, g_k and β q are the stored pca16 probe_l10 K=64 60 µV fit's, unchanged. k runs over all shanks' components
  (704 on RS58).
- Every per-spike term comes from the fit's own package functions. These are the component log densities, the GLM
  rates at the spike-time position (Local) and the interior-bin rate maps (non-local), the background log
  intensity and the decode rows. With w = 1 the rebuild matches the package log likelihood to ≤ 4e-6 relative.
- **Fitting.** ECM on training bins (every observed row outside the held-out fold) at the tracked position, all
  shanks. Latents: the bin's mode and, given the mode, which component (or the background) emitted each spike.
  - CM-1: w_kz = A'_kz / (B'_kz + ν_k π_z), with ν_k solving Σ_z π_z w_kz = 1.
  - CM-2: π maximizing Q with u_kz = π_z w_kz held fixed.
  - Priors: w_kz ~ Gamma(5, 5) (mean 1, weak), π ~ Dirichlet(2).
  - Acceleration: SQUAREM, with a safeguard that keeps the objective monotone. Stop when the objective gains
    < 1e-6 nats/bin per cycle. One random start per R; modes are ordered by π.
- **Decoding.** For each state column: LL_R = LL_package + [logsumexp_z(log π_z + ℓ_z) − ℓ_1].
  - ℓ_z is the per-bin log likelihood under mode z, rebuilt from the per-spike terms. ℓ_1 is the same rebuild
    with w = 1.
  - So R=1 is the package likelihood exactly, and face value reproduces the count_evidence face decodes exactly
    (max diff 0 on every score and state probability).
  - Local uses the tracked position. Non-Local Continuous and Fragmented use every interior bin.
  - The result goes through the fit's own `predict`, as in cedecode.py.
- **No-Spike is unchanged.** Its intensity, no_spike_rate·q_e(m), has no place components for w to scale.
- **A-restricted decodes** use the rows of w that belong to A's components, with the same π. B's spikes integrate
  out of every mode exactly, because each mode's B intensity is a proper point process.

## Checks on simulated data (measured; `out/sim_check.json`, `out/sim_true.json`)

The simulation draws from the generative model itself: a 1-D track, 4 shanks × 16 components, 2-D Gaussian marks,
2.2 spikes/bin, 200k training bins and 100k test bins.

- **Three true modes:**
  - True π = (0.6, 0.3, 0.1). Mode 2: a random 30% of components ×2.5. Mode 3: shanks 0–1 ×2.5, the others ×0.6.
  - Held-out gain over R=1, in nats/s:

    | R | 2 | 3 | 4 |
    |---|---|---|---|
    | gain | 2.75 ± 0.19 | 3.71 ± 0.21 | 3.67 ± 0.22 |

  - The true parameters give 3.98 ± 0.22, so R=3 recovers 93% of the achievable gain, and R=4 adds nothing.
  - log w correlates with the truth at 0.91 / 0.88 / 0.98 after matching modes.
  - Fitted π is (0.42, 0.39, 0.19) against the true (0.6, 0.3, 0.1). The modes are weak in this simulation (gain
    0.008 nats/bin), so π is only roughly identified.
  - Per-bin mode accuracy is 0.59, against 0.64 with the true parameters.
- **Independent data (true R=1):**
  - Held-out gain is −0.11 ± 0.04 (R=2), −0.17 ± 0.04 (R=3) and −0.25 ± 0.05 (R=4) nats/s, so extra modes are not
    supported.
  - π stays near uniform, which means the modes are interchangeable copies.
- **Not checked:** BIC in the simulation. The real-data R choice uses BIC on training bins, as the rule says.
- **Real-data rebuild with w = 1, against the package:**
  - Local: ≤ 2.4e-6 relative (1.2e-4 nats).
  - Non-local: ≤ 4.1e-6 relative (2.4e-4 nats).
  - The C and F columns are identical.
  - The spikes in the 39 missing rows are dropped, as the package drops those rows.
- **A bug fixed during the work:** for marks far from every component, log g ≈ −1e4 while the heavy-tailed
  background stays finite, which overflowed exp(bq − max). Scaling by max(place terms, background) fixed it.

## RS58 fold 0 (60 µV, 242 s held out; measured)

**Mode fits.** Gains are held-out log likelihood at the tracked position against R=1, all shanks, nats/s.

| R | π | held-out gain [95%] | running | still | train gain |
|---|---|---|---|---|---|
| 2 | 0.58 / 0.42 | +356 [259, 474] | 245 | 423 | 232 |
| 4 | 0.43 / 0.36 / 0.11 / 0.10 | +479 [364, 618] | 325 | 571 | 335 |
| 8 | 0.29 … 0.03 | +552 [436, 693] | 414 | 634 | 414 |

BIC on training bins: R=8 is best, by 3e5 over R=4.

**What the modes are (held-out; measured).**
- R=2 splits low-rate and high-rate bins:
  - Low-rate mode: mean count 3.6/bin, 72% still, every shank's rate ×0.53–0.73.
  - High-rate mode: 9.2/bin, every shank ×1.38–1.64.
- R=8 adds composition, not just gain:
  - A burst mode (π 0.03, 13.4 spikes/bin, 68% still): every shank ×3–4.6, most likely sharp-wave bursts
    (inferred).
  - Two modes where shanks 3 and 6 rise together (×2), the others ×0.8–1.
  - One mode where shank 10 is ×2.2.
  - Within a shank, the SD of log w is 0.7–1.2. So the modes change which components fire, not only how many.
- **Guard: I(mode; position) minus its shift null.**

  | R | all rows | running rows | H(mode) |
  |---|---|---|---|
  | 2 | 0.031 | 0.011 | 0.65 |
  | 4 | 0.041 | 0.020 | 1.18 |
  | 8 | 0.052 | 0.023 | 1.81 |

  - The rule allows up to 0.1·H(mode), so the guard passes at every R.
  - Mutual information is largest with the total count (0.26–0.39 nats). It is small with speed (0.04–0.06) and
    with immobility (0.03–0.05).
- **Switching.** The MAP mode changes in 25% (R=2) to 57% (R=8) of consecutive bins, against 46–80% if modes were
  i.i.d. So the modes persist, with mean dwell 4 bins (8 ms) at R=2. The model treats them as i.i.d., which is a
  misfit (see "What's next").

**Common-events score, variant − face value** (nats/s, both directions, 10 s block bootstrap). NB rows are
count_evidence's decodes of the same rows, for context.

| variant | identity running | identity still | rate-adjusted full | raw full | count part |
|---|---|---|---|---|---|
| R2 | +6.1 [3.5, 8.6] | +0.9 [−2.8, 4.8] | +0.5 [−2.9, 3.6] | −12.9 | −14.4 |
| R4 | +7.6 [4.8, 10.6] | +3.3 [−1.8, 8.2] | +1.2 [−2.9, 5.0] | −16.2 | −18.7 |
| **R8 (chosen)** | **+9.5 [6.8, 12.2]** | +3.6 [−1.7, 9.0] | **+1.2 [−3.3, 5.1]** | −16.8 | −19.6 |
| NB a=8 (context) | +4.1 [3.3, 5.0] | +2.8 | +2.7 [1.3, 3.9] | −3.6 | −4.8 |
| NB train (context) | +5.5 [4.3, 6.8] | +4.3 | +3.4 [1.3, 5.1] | −6.4 | −7.9 |

Face value against the fixed reference: identity running 34.7, rate-adjusted full 101.1.

**Non-local content** (A-restricted decodes, both directions; 953 face events).

| variant | kept | lost supported (face beats variant on B) | support lost | P(NL) running / still / ripple |
|---|---|---|---|---|
| R2 | 76.5% | 86 (63) | 1.8% | 0.52 / 0.38 / 0.73 |
| R4 | 71.7% | 110 (84) | 2.7% | 0.48 / 0.36 / 0.71 |
| R8 | 71.0% | 111 (87) | 2.9% | 0.47 / 0.36 / 0.70 |
| NB a=8 | 89.7% | 38 (21) | 0.6% | 0.60 / 0.41 / 0.76 |
| churn K128 | 91.8% | 29 (19) | 1.0% | 0.66 / 0.42 / 0.77 |
| face | – | – | – | 0.65 / 0.43 / 0.78 |

When an event is kept, its non-local MAP does not move: median shift 0 cm, 80–85% within 10 cm.

**All-shank decodes** (running rows, p(x | non-local); report only).

| | gap before the bin's spikes | gap after | within-bin gap | marginal LL vs face | cov95 | HPD95 | MAP err | P(NL) running |
|---|---|---|---|---|---|---|---|---|
| face | 0.30 | 2.20 | 1.90 | 0 | 0.594 | 106 cm² | 5.9 cm | 0.785 |
| R2 | 0.10 | 1.57 | 1.47 | +127 nats/s | 0.666 | 141 | 6.1 | 0.640 |
| R4 | 0.01 | 1.36 | 1.35 | +195 | 0.691 | 150 | 6.0 | 0.591 |
| R8 | −0.04 | 1.26 | 1.30 | +247 | 0.703 | 150 | 5.9 | 0.590 |

## SFA03 CA1 fold 0 (60 µV, first 300 s of the held-out fold, 14 shanks; measured)

**Mode fits.**

| R | held-out gain [95%] | running | still | train gain |
|---|---|---|---|---|
| 2 | +229 [212, 249] | 205 | 244 | 237 |
| 4 | +335 [311, 362] | 308 | 352 | 374 |
| 8 | +455 [424, 489] | 431 | 469 | 474 |

BIC picks R=8.

**What the modes are.**
- R=2: a low mode (1.8 spikes/bin, every shank ×0.46–0.81) and a high mode (6.6/bin, ×1.6–2.7).
- At R=4 and R=8, one mode (π 0.05–0.06) raises only electrodes 12–13 by ×8. These are sg14/sg15, the shanks with
  strong mains pickup that checks2 keeps out of both split groups.
  - So the model found the line-noise artifact as a population mode (measured loading).
  - Calling it an artifact rests on the earlier artifact audit (inferred).
  - It does not enter the A-restricted decodes, because sg14/15 are in neither group. It does enter the
    all-shank decodes.
- Other modes are shank subsets: sg5–7 together ×2–4.5, and sg1 alone ×4.5. Within a shank, the SD of log w is
  0.8–1.7.

**Guard and switching.**
- Position MI minus its null: 0.024 / 0.028 / 0.042 nats at R = 2 / 4 / 8, against H(mode) 0.52 / 0.85 / 1.52.
  Within running rows the excess is up to 0.035. The guard passes.
- MI with count is 0.27–0.37 nats, with speed 0.03–0.04.
- The MAP mode switches in 21–48% of bins, against 34–68% if modes were i.i.d.

**Common-events score, variant − face value** (nats/s).

| variant | identity running | identity still | rate-adjusted full | raw full | count part |
|---|---|---|---|---|---|
| R2 | +7.5 [5.2, 10.2] | +13.5 | +10.6 [8.5, 12.7] | +1.7 | −5.7 |
| R4 | +9.0 [6.2, 12.4] | +13.9 | +11.3 [9.5, 13.1] | +1.8 | −5.6 |
| **R8 (chosen)** | **+8.7 [6.0, 11.5]** | +17.5 | **+13.1 [10.6, 15.8]** | +1.7 | −7.5 |
| NB a=8 (context) | +2.6 [2.1, 3.0] | +5.0 | +3.8 [3.2, 4.4] | +1.6 | −0.1 |
| NB train (context) | +5.5 [4.3, 6.7] | +16.0 | +10.5 [8.7, 12.5] | +3.1 | −1.6 |

Face value against the fixed reference: identity running 20.6, rate-adjusted full 16.1. Face reproduces the
count_evidence face decodes to ≤ 4e-7.

**Non-local content** (892 face events).

| variant | kept | lost supported (face beats variant on B) | support lost | P(NL) running / still / ripple |
|---|---|---|---|---|
| R2 | 83.3% | 75 (51) | 2.6% | 0.48 / 0.23 / 0.89 |
| R4 | 79.3% | 90 (57) | 3.2% | 0.45 / 0.22 / 0.88 |
| R8 | 76.0% | 102 (75) | 4.2% | 0.42 / 0.21 / 0.87 |
| NB a=8 | 93.7% | 31 (21) | 1.1% | 0.57 / 0.22 / 0.91 |
| NB train | 85.9% | 63 (43) | 2.2% | 0.52 / 0.21 / 0.90 |
| churn K128 | 90.4% | 41 (30) | 2.2% | 0.60 / 0.23 / 0.91 |
| face | – | – | – | 0.60 / 0.23 / 0.91 |

**All-shank decodes** (running rows, p(x | non-local); report only).

| | gap before | gap after | within-bin gap | marginal LL vs face | cov95 | HPD95 | MAP err | P(NL) running |
|---|---|---|---|---|---|---|---|---|
| face | 0.21 | 1.64 | 1.44 | 0 | 0.687 | 202 cm² | 7.4 cm | 0.702 |
| R2 | −0.02 | 1.05 | 1.07 | +139 nats/s | 0.768 | 281 | 7.3 | 0.606 |
| R4 | −0.12 | 0.85 | 0.97 | +216 | 0.792 | 290 | 6.9 | 0.570 |
| R8 | −0.17 | 0.69 | 0.86 | +308 | 0.808 | 334 | 7.0 | 0.514 |

At R=8 the predictive before the bin turns slightly under-confident (−0.17).


## Verdict against the pre-stated rule

- Rule: `STOP_RULE.md`, written before any scoring.
  - R is chosen by BIC on training bins.
  - Identity running and rate-adjusted full must be no worse than face value, and at least one better.
  - Supported events lost where face beats the variant must be ≤ churn, and the share of support lost ≤ churn's.
  - Guard: position MI minus its null ≤ 0.1·H(mode).
- RS58 (R=8):
  - Scores pass: identity +9.5 [6.8, 12.2]; rate-adjusted full +1.2, interval includes 0.
  - Guard passes.
  - **Content fails:** 87 lost events against churn's 19; support lost 2.9% against 1.0%.
- SFA03 (R=8):
  - Scores pass: identity +8.7 [6.0, 11.5]; rate-adjusted full +13.1 [10.6, 15.8].
  - Guard passes.
  - **Content fails:** 75 lost events against churn's 30; support lost 4.2% against 2.2%.
- The non-chosen R=2 also fails content on both sessions: 63 vs 19 on RS58, 51 vs 30 on SFA03.
- **Not a candidate.** Folds 2 and 4 were not run, as the rule says. The pipeline is complete; nothing needs to run
  after the reboot.

## Reading (inferred, not measured)

- The modes capture what the over-counting work predicted: shared rate and shared composition changes, much of it
  during immobility. That lifts the held-out likelihood a lot and moves the posterior toward calibration.
- On identity while running they beat NB: +9.5 against +5.5 on the same rows. That is in the range of the
  supervised projection (+3.7 to +8.5, a different comparison).
- The cost is the same as NB's, only larger: they explain away co-activation that face value read as non-local
  evidence.
  - Some of the lost events are supported by the held-out shanks, so real non-local content is lost.
  - The count part drops 14–20 nats/s, three times NB's drop. So the modes also absorb rate that tracks position
    or state, not only shared gain.
- On SFA03 the modes also beat NB on rate-adjusted full (+13.1 vs +10.5) and on identity (+8.7 vs +5.5), at
  similar or larger content cost.
- On SFA03 the mixture spends a mode on the sg14/15 mains-pickup artifact. A population-mode model can absorb
  shared artifacts as their own mode, which is the model-side handling of common-mode artifacts the user asked for.
- I.i.d. modes ignore persistence (8 ms dwell). A sharp-wave burst then counts as many independent "burst-mode"
  bins, with no transition cost to enter it.

## Caveats

- Fold 0 only, on two sessions. One random start per R, so the fitted modes are one local optimum.
- The Gamma(5, 5) prior and Dirichlet(2) were not tuned.
- The modes are fitted at the tracked position on training bins, most of them Local, and are then applied in the
  non-local columns.
- Churn is a single kind (K=128 vs K=64), and "supported" uses one judge (the thr100 probe).
- The within-bin gap here is computed from the package's causal posterior and one-step predictive. Its face value
  (2.20 nats) differs from the incremental-information report's 2.71, which used its own sequential filter and
  row selection. Compare variants within this table only.
- Held-out training-free mark log likelihood was not computed. The held-out log likelihood at the tracked
  position (table above) is the closest score here.

## What's next (suggestions)

1. **A Markov mode.** Give z a transition matrix and put it into the HMM state (state × mode), or run a forward
   pass over modes inside the likelihood. The measured persistence says i.i.d. is wrong. A sticky burst mode should
   stop sharp-wave bins from each re-paying the mode prior.
2. **Mode-aware content check.** Split the lost events by the decoder's posterior mode, to see whether they sit in
   the burst mode.
3. **Restrict w to composition only** (Σ_k λ̄_k w_kz fixed per shank and mode). This separates the identity gain
   from the count absorption. If the identity gain survives and the content loss shrinks, that is the version to
   test.

## Files

- **Scripts** (`scripts/`):
  - `pmlib.py`: model, per-spike terms, ECM with SQUAREM, non-local per-mode likelihood.
  - `pmfit.py`: fits, held-out gain, guard statistics.
  - `pmdecode.py`: A-restricted and all-shank decodes through the fit's own predict.
  - `pmtable.py`: tables, verdict, RESULTS_DRAFT.
  - `sim_check.py`, `sim_true.py`.
  - `env.sh`.
- **Runner:** `run_all.sh`, resumable with `.done` markers. The launch command is in `STATUS.md`.
- **Outputs** (`out/`):
  - `<dataset>/f0/{fit.json, fit.npz, alt_AB/, alt_BA/, full/}`.
  - `tables.md`, `verdict.json`, `RESULTS_DRAFT.md`, `sim_*.json`.
- **Logs:** `logs/`.
