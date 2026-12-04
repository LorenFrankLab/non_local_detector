# incremental-information

Agent report recovered from the session transcript (agent `abb9efcd7ade604e1`). Working folder: `/cumulus/edeno/lowocc/benchmark/priors/incremental_info/`. 1 message(s), 2026-12-03 18:48 to 2026-12-03 18:48 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-03 18:48 UTC)**

## Incremental per-spike information: which spikes are over-counted

The report is at `/cumulus/edeno/lowocc/benchmark/priors/incremental_info/REPORT.md`. Next to it are `TABLES.md`, `TABLES_whatif.md`, the figures in `figs/` and the scripts in `scripts/`.

Everything ran on breeze on 4 cores under nice 19 and idle IO, never more than one heavy job at a time. The tmux session `prior_incremental` has finished and closed. No package edits, no commits.

**Verdict:** the over-counting is mostly shared across all spikes, not concentrated in a few bad classes. A correction that scales with how many spikes arrive in a bin (shared gain or tempering) addresses most of it. A same-shank short-lag term is the best fix aimed at a specific class.

### What I built
1. **Sequential within-bin filter (`incr_engine.py`).** For each cell:
   - The fit's own `predict` gives the one-step predictive posterior, the log likelihood and the causal posterior.
   - Each 2 ms bin is then split into terms that come from the algorithm's own predict function: the predict step, a no-spike update for each gap between spikes (the expected-count term spread over the bin by elapsed time), and each spike's term in spike-time order.
   - Checks: the terms rebuild the package log likelihood to relative error 7e-6 to 1e-4, which is float32 rounding. The rebuilt final posterior matches the package causal posterior to at most 1.5e-5 to 6.7e-5.
   - My first version applied the whole-bin expected-count term before any spike. That assumes the bin had no spikes, which is false when it did, and it made first-in-bin spikes look under-counted. I replaced it with the gap-by-gap version; the old run is in `out/nsfirst/`.
2. **Per-spike measures and controls.** For each spike: isolated information, incremental information (entropy drop), KL(after‖before), and Δℓ at the animal's bin. These are computed for p(x | non-local) (the primary measure), for the marginal position, and for coarse 9 cm and 21 cm cells. CIs come from bootstrapping 10 s blocks. Each class is compared with a matched control (same rank in bin, speed band and population-rate quintile), with and without also matching on lag to the previous same-shank spike.
3. **Spike classes.** I reused the other agents' labels:
   - Superposition agent: `pairclass` verdicts, for every pair 1–13 samples apart, separating double detections from true two-unit overlaps, as the user asked. First and second spike of each pair are kept apart.
   - Burst agent: burst-follower flag (φ > 0.3). My φ reproduces theirs exactly on j16.
   - Locality agent (common-mode artifact, pfar, pco), axonal agent (component classes), and the pilot's GOF extreme classes.
   - SFA03 line-noise shanks sg14/sg15, 60 µV-only vs ≥100 µV, amplitude decile.
4. **Cells.** RS58 thr60 and thr100 pca16, probe and mark GLM (full 242 s fold); SFA03 thr60 pca16 probe (first 300 s, because the full 687 s fold went over 40 GB); j16 thr100 amp probe. All shanks, fold 0.
5. **What-if re-decodes (`reweight.py`).** I rebuilt each cell's likelihood with per-spike weights and a likelihood power α, then ran it through the fit's own `predict`. The unmodified rebuild matches the package posterior to ≤1e-4. Each fix is compared with removing the same number of random spikes.

### Key numbers (running, p(x | non-local))

**1. The overconfidence is created by the observations within each bin.**
- The one-step predictive posterior is close to calibrated: E[−H] − E[log p(x_true)] is 0.32 nats at RS58 thr60 probe and between −0.16 and 0.23 in the other cells.
- After the bin's spikes, the filter posterior is not: 2.71 nats (RS58 thr60 probe), 2.05 (thr60 GLM), 2.25 (SFA03), 0.98 / 0.68 (RS58 thr100 probe / GLM), 0.23 (j16).
- The gap grows with spikes per bin: 8.1 at RS58 thr60, 4.1 at SFA03, 2.4 at RS58 thr100, 0.85 on j16.

**2. Every spike class is over-counted.**
- The ratio E[Δℓ]/E[KL] over all spikes (1 means calibrated) is −0.57 (RS58 thr60 probe), −0.48 (GLM), −1.10 (SFA03), −0.20 / −0.04 (RS58 thr100 probe / GLM), and −0.23 (j16).
- At thr60, coarse 9 cm and 21 cm cells do not rescue it (RS58 −0.20 / −0.07; SFA03 −0.83 / −0.60). So it is not just a theta-sweep-sized offset.

**3. Same-shank lag effect.** Compared with matched controls, a spike's ratio drops by these amounts depending on how soon it follows another spike on the same shank:

| Lag to previous same-shank spike | Ratio minus matched control |
|---|---|
| 1–2 samples | −1.6 to −2.1 |
| 3–6 samples | −0.9 to −1.2 |
| 7–13 samples | −0.4 to −1.0 |
| 14–27 samples | −0.2 to −0.35 |
| more than 2 ms | +0.1 to +0.6 (better than average) |

- Consecutive same-shank updates move together: correlation 0.73–0.81 at 1–2 samples, falling to 0.1–0.3 beyond 5 ms.
- A spike equally close to a spike on another shank is not over-counted (+0.06 to +0.50 vs control, correlation about 0.20).

**4. Double detections vs two-unit overlaps.**
- The second spike of a double detection is the worst class: ratio −2.1 (RS58 probe), −2.0 (GLM), −2.9 (SFA03), about −1.4 to −1.5 vs control.
- The second spike of a true two-unit overlap is also over-counted: −1.4 / −1.5 / −2.4, which is −0.76 to −1.1 vs control.
- The first spike of either pair is fine (+0.06 to +0.38 vs control).
- Once lag is matched, two-unit seconds are no worse than any other spike at the same lag (+0.01 to +0.12).
- Double-detection seconds stay worse only at RS58 thr60 (−0.45 [−0.69, −0.22] probe; −0.24 [−0.50, 0.02] GLM); at SFA03 they are −0.06.
- Only 27% of double-detection pairs share a mark-only MAP component. Deduplicating by component label would miss most of them.

**5. 60 µV-only vs ≥100 µV spikes (the paper comparison).** 60 µV-only spikes carry 51–67% of the isolated information of large spikes, and the same ~60% of the incremental information:

| Cell | Isolated info, 60-only vs ≥100 (nats) | Incremental info, 60-only vs ≥100 (nats) |
|---|---|---|
| RS58 thr60 probe | 0.33 vs 0.52 | 0.14 vs 0.23 |
| SFA03 thr60 probe | 0.62 vs 0.93 | 0.26 vs 0.43 |

- So the paper's "less isolated but similar incremental" does not hold here.
- 60 µV-only spikes are also over-counted relative to large spikes: lag-matched −0.23 (RS58 probe), −0.28 (GLM), −0.46 (SFA03). It is a smooth amplitude gradient: decile 1 is −0.22 to −0.28, decile 10 is +0.24 to +0.59.

**6. Other classes (lag-matched).**
- Component class: "wide" (pyramidal-like) spikes are close to calibrated, +0.46 to +0.73. "Narrow" and "very narrow" are over-counted, −0.16 to −0.51.
- Burst followers are over-counted at thr60 only: −0.21 (RS58 probe), −0.22 (GLM), −0.62 (SFA03).
- SFA03 common-mode artifacts are −2.45, about −3 nats per spike, but only 0.3% of spikes.
- SFA03 line-noise shanks: −0.72; 5% of spikes and 9% of the over-counting budget.
- Spikes within 13 samples of a same-shank spike are 15–16% of spikes but carry 25–33% of the over-counting budget. Beyond what the controls predict, no class accounts for more than 15% of the budget.

**7. What-if re-decodes** (change in log score at the animal's bin, causal / acausal, in nats):

| Fix | RS58 thr60 probe | SFA03 thr60 probe | Others |
|---|---|---|---|
| Likelihood power α = 0.5 | +0.66 / +0.80 (gap 2.71 → 0.65) | +0.49 / +0.62 | RS58 thr100 best is α = 0.85, only +0.04 / +0.06 |
| Likelihood power α = 0.85 or 0.7 | — | — | j16 is hurt: −0.10 / −0.11 at α = 0.85, −0.26 / −0.29 at α = 0.7 |
| Soft lag kernel, w = 1 − exp(−lag/10 samples) | +0.13 / +0.06 | +0.34 / +0.34 (55–75% of the best tempering gain) | RS58 thr100 and GLM within ±0.1 of random removal |
| Drop second of double detection | +0.04 / +0.03 (random −0.01 / −0.01) | +0.19 / +0.19 (random +0.05 / +0.06) | — |
| Drop burst followers | +0.00 / +0.07 | +0.19 / +0.26 | — |

- Tempering also lowers P(non-local) in still periods with high population rate (likely replay), from 0.88 to 0.64 at RS58 thr60, α = 0.5. The lag kernel costs less here at SFA03 (0.84 vs 0.75 for α = 0.5).
- Adding α = 0.7 on top of the lag kernel does not beat α = 0.7 alone at RS58.
- MAP error barely moves for any fix at RS58 and SFA03. The fixes change how much the posterior is trusted, not where it points.
- I discarded the "drop all 60 µV-only spikes" run. The model still expects those spikes in its expected count, and they are 70% of spikes, so the result is meaningless.
- SFA03 log scores are floored at 1e-10: 0.18% of its running rows have an exactly zero float32 posterior at the truth.

### What the full version would look like
1. **Shared gain per bin.** Marginalize a gamma-distributed multiplicative gain shared by all components in a bin. The expected-count term then becomes −(a + N_t)·log(1 + Δt·Λ(x)/b) instead of −Δt·Λ(x). This tempers more when many spikes arrive together, which is what a fixed α cannot do across cells.
   - Where: the expected-count term in the probe-mixture predict (`clusterless_probe_mixture.py`, around line 3905) and the mark GLM predict.
   - a and b are fit on training bins.
2. **Position-free same-shank component.** Add κ(lag)·q(m) to each spike's background through the per-spike `log_background` that `add_electrode_spike_terms` already carries. κ comes from the same-shank cross-correlogram excess at short lags.
   - No mixture refit is needed. The extra expected count does not depend on position, so it cancels.
3. Burst state, artifact down-weighting and line-noise handling are small, local wins. Line noise is better fixed at the data level.

### Next decisive test
Run variants 1 and 2 above in the same re-decode harness. Score them on log score at the truth, coverage and MAP error while running, and on P(non-local) at ripple times and high-population-rate still rows. Compare against a global α chosen on training data.
- Cost: about 1 h of CPU per RS58 or SFA03 cell, and about 10 min per variant on j16.

### Caveats
- Δℓ at the animal's bin assumes the represented position is the animal's while running. The coarse-cell results bound the theta-sweep effect at thr60.
- Contexts not stratified (for example theta phase) could still contribute to class differences.
- Locality and axonal labels exist only for thr100 rows.
- The double-detection / overlap verdicts cover lags 1–13 samples only.
- One fold per cell.
