# nb-shared-gain

Agent report recovered from the session transcript (agent `adc9af8dfdbc17188`). Working folder: `/cumulus/edeno/lowocc/benchmark/priors/nb_gain/`. 1 message(s), 2026-12-04 05:10 to 2026-12-04 05:10 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-04 05:10 UTC)**

## NB shared gain and same-shank lag term: partial report (VPN dropped)

At about 20:15 PST zephyr and breeze stopped answering. General internet still works, so the UCSF VPN dropped. I waited about 1 h 50 min and could not reconnect. **Two of the four fold-0 cells are finished and analysed: RS58 thr100 and RS58 thr60 (pca16 probe).** Everything else is in tmux `prior_nb_gain` on zephyr, which should still be running unless the host has a problem (its window `q1` runs SFA03 then j16; `q3` waits for q1 and then runs the per-shank-gain and gain + α variants on fold 0, followed by folds 2/4 for RS58 thr60, RS58 thr100 and SFA03). Nothing on SFA03, j16 or folds 2/4 below is a result.

To finish when the VPN is back:
- `python scripts/nbtable.py out/main` and `python scripts/nbtable.py out/extra`, in `/cumulus/edeno/lowocc/benchmark/priors/nb_gain/`, with the pilot venv `/cumulus/edeno/clusterless_high_d/.venv/bin/python`.
- `python scripts/nbfig.py figs/tradeoff_f0.png out/main/*__summary.json`.

The subagent harness blocked writing REPORT.md, so this message is the report.

### Verdict so far
- **Shared gain at RS58 thr100: promising.** The gain variant (memory set on training counts) sits above the whole global-α curve. It gains more log score than any α, including the best α picked on the held-out fold, and costs less P(non-local) at ripples.
- **Shared gain at RS58 thr60: no better than α.** It sits on the α trade-off curve: it ties the α chosen on training data on acausal log score, is worse causally, and keeps more replay events.
- **The gain's ceiling equals dropping the count term entirely.** Most of the over-confidence at thr60 comes from the per-spike identity (mark) evidence, which no shared gain can touch.
- **Same-shank lag term with κ from the training autocorrelogram: no effect** on RS58 (+0.01 to +0.02 nats).

### What I built (scripts in `/cumulus/edeno/lowocc/benchmark/priors/nb_gain/scripts/`)
- `nbdecode.py` re-decodes a saved pilot fit on CPU (≤4 cores, cores 60–63, `nice 19`, idle IO; peak memory about 6 GB at RS58 thr100). It rebuilds the likelihood from the algorithm's own terms, as `incremental_info/scripts/reweight.py` does, and passes it to the fit's own `predict()`.
- **Reproduction check passes:** my unmodified rebuild matches the package posterior to 1.5–7.7e-5. The per-row log normalizers sum to the package marginal likelihood (difference 3e-5). RS58 thr60 gives info 707.80, causal gap 2.71 and coverage 0.567, the same as the checks and incremental-info agents.
- **Flat model:** a frozen-mark flat is rebuilt with each variant's count term and α, so "info vs flat" compares like with like.
- **Scores, all while running (>4 cm/s):**
  - log score at the animal's bin, for p(x | non-local) (causal and acausal) and for the marginal position;
  - 95% coverage, median HPD95 area, median MAP error;
  - info vs flat, Local per second (running and still);
  - P(non-local) at ripple rows (still rows with LFP ripple z > 3, as in pnlcheck) and at still rows in the top 5% of population rate;
  - non-local events (P > 0.8 for ≥ 40 ms) and how many base events are kept.
- CIs are 10 s block bootstraps (`nbtable.py`).
- `nbfig.py` plots the trade-off (log-score gain vs P(non-local) cost; α curve vs the other variants). `nb_sim3.py` is the simulation check.

### Derivation (short)
- **Model.** Spikes in a bin of width Δt are Poisson with intensity g·λ_s(x, m). The gain g ~ Gamma(a, b) is shared by every electrode and component.
- **Integrating g out** gives
  log p = Σ_j log λ_s(x, m_j)Δt − (a+N)·log(1 + Δt·Λ_s(x)/b) + [logΓ(a+N) − logΓ(a) − N·log b].
  The bracket is the same for every state and position, so it cancels in the posterior.
- **Effect on the evidence.** Only the expected-count term changes. At its peak, its curvature is multiplied by a/(a+N), so count evidence is discounted more in bins with more spikes. The identity terms log(λ_k/Λ) are untouched, because a gain common to all components cancels out of which component fired.
- **Gain shared over a window.** A discounted gamma filter with memory 1/(1−γ) bins, holding the hypothesis x fixed over that memory. The count term becomes
  a_p·log b_p(x) − (a_p+N)·log(b_p(x)+μ(x)), with a_p = a + Σ_{k≥1} γ^k N_{t−k} and b_p(x) = b + μ(x)·Σ_{k≥1} γ^k.
  γ = 0 is the per-bin version. As γ → 1 with a vague prior, the count term disappears.
- **Fitting.** (a, b) for each γ maximize the predictive likelihood of all-electrode training-bin counts, given the fit's own Local expected count at the animal's position, over every training row. γ is chosen by the same likelihood. No held-out data are used.
- **Simulation check** (100 place cells, about 5 spikes per bin, filter using the true transition):
  - No gain: Poisson is calibrated (gap 0.013, coverage 0.963).
  - Gain shared over ~50 ms (CV 0.5): Poisson gap 0.101, coverage 0.945. The gain model with γ = 0.9 (picked on training counts) gives gap 0.012, coverage 0.963, log score +0.071. That beats every α (best +0.005).
  - Per-bin gain with true a = 3: fitted a = 3.06, gap 0.013 → −0.003.
  - **Even a strong shared gain produces only ~0.1 nats of over-confidence** in the simulation, because most of the information is identity.

### Training fits
| Cell | Per-bin a (= b) | Best γ (memory) and its a | Training LL per row vs Poisson | Running vs still, γ = 0 |
|---|---|---|---|---|
| RS58 thr100 | 4.2 | 0.9 (~20 ms), a = 1.7 | +0.113 (per-bin +0.028) | a 7.4 vs 1.9; mean gain 1.07 vs 0.89 |
| RS58 thr60 | 3.6 | 0.7 (~7 ms), a = 1.7 | +0.42 | — |

- SFA03 training only: per-bin a = 1.9, training LL +0.26 per row vs Poisson.
- The fitted mean gain is 1.00 everywhere.
- Training LL omits log N!, which is the same for the gain model and Poisson, so the differences are valid.

**Autocorrelogram excess (the input to κ):** same-shank autocorrelograms are *below* their 1–2 ms level at lags 1–2 samples. The only excess is at 3–7 samples:
- RS58 thr100: median ρ 0.05 (3–4 samples) and 0.14 (5–6);
- RS58 thr60: 0.16 (5–6 samples), zero elsewhere;
- SFA03: about 6× the 1–2 ms level at 6 samples (raw check);
- j16: excess at 3–7 samples.

So **κ taken from the autocorrelogram cannot reproduce the over-counting at 1–2 samples** that the incremental-info agent found. That redundancy is correlated evidence, not extra co-firing.

### Results, fold 0
Δ is variant minus base with 95% block CI; log scores are E[log p(x_true | non-local)] while running.

**RS58 thr100 pca16 probe f0** (242 s; base acausal gap 1.56, causal 0.98, coverage 0.750, P(non-local) at ripples 0.706, at high-rate still rows 0.811, 422 events):

| Variant | Δ causal | Δ acausal | cov95 | Ripple P(NL) (Δ) | High-rate still (Δ) | Events kept | Info/s |
|---|---|---|---|---|---|---|---|
| α 0.95 | +0.02 | +0.03 [0.01, 0.05] | 0.763 | 0.698 (−0.01) | 0.791 | 395 | 223 |
| α 0.85 (best α on held-out) | +0.04 | +0.06 [−0.00, 0.13] | 0.791 | 0.679 (−0.03 [−0.06, −0.01]) | 0.745 (−0.07) | 351 | 189 |
| α 0.7 | +0.00 | +0.05 | 0.837 | 0.649 (−0.06) | 0.676 | 274 | 143 |
| gain, per bin | +0.03 [0.01, 0.06] | +0.06 [0.01, 0.11] | 0.765 | 0.699 (−0.01) | 0.787 (−0.02) | 403 | 223 |
| **gain, γ = 0.9** | **+0.07 [−0.00, 0.15]** | **+0.13 [0.00, 0.28]** | 0.788 | **0.696 (−0.01 [−0.03, 0.01])** | 0.759 (−0.05) | **380** | 195 |
| gain γ 0.96 / 0.98 / 0.99 | +0.06 | +0.13 | 0.789 | 0.697–0.699 | ~0.757 | 375–379 | 194 |
| lag, mark-matched (κ from ACG) | +0.00 | +0.00 | 0.751 | 0.706 | 0.806 | 420 | 238 |
| lag, literal κ·q(m) | 0.00 | 0.00 | 0.751 | 0.708 | 0.810 | 420 | 247 |
| lag, exp kernel (τ = 10 samples) | −0.01 | −0.02 | 0.755 | 0.703 | 0.794 | 407 | 231 |
| gain by running/still, per bin | −0.03 | −0.03 | 0.758 | 0.702 | 0.794 | 397 | 216 |
| gain γ 0.9 + mark-matched lag | +0.06 | +0.13 | 0.789 | 0.695 | 0.752 | 377 | 192 |

- MAP error is unchanged everywhere (6.9–7.1 cm, α ≤ 0.6 up to 8.0). HPD area rises 230 → 274 cm² with the windowed gain, vs 345 at α 0.85.
- **α chosen on training data = 1.0**: the in-sample fold-1 decode is nearly calibrated (gap 0.17 vs 1.56 held-out). So at thr100 most of the over-confidence only shows out of sample.

**RS58 thr60 pca16 probe f0** (base acausal gap 3.41, causal 2.71, coverage 0.567, ripple 0.841, high-rate still 0.878, 549 events):

| Variant | Δ causal | Δ acausal | cov95 | Ripple P(NL) (Δ) | High-rate still | Events kept | Info/s |
|---|---|---|---|---|---|---|---|
| α 0.85 | +0.34 | +0.34 | 0.613 | 0.800 (−0.04) | 0.840 | 470 | 561 |
| **α 0.7 (chosen on training)** | **+0.56 [0.42, 0.69]** | **+0.60 [0.48, 0.74]** | 0.671 | **0.763 (−0.08 [−0.16, −0.03])** | 0.787 | **367** | 427 |
| α 0.5 | +0.65 | +0.79 | 0.777 | 0.663 (−0.18) | 0.635 | 235 | 269 |
| α 0.4 | +0.63 | +0.83 | 0.835 | 0.647 | 0.579 | 185 | 199 |
| gain, per bin | +0.32 | +0.41 | 0.619 | 0.787 (−0.05) | 0.832 | 454 | 530 |
| **gain, γ = 0.7 (chosen on training)** | **+0.42 [0.30, 0.54]** | **+0.57 [0.37, 0.75]** | 0.641 | **0.761 (−0.08 [−0.18, −0.03])** | 0.809 | **439** | 449 |
| gain γ 0.8–0.98 | +0.42 | +0.57 | 0.642–0.644 | 0.758–0.761 | ~0.80 | 426–435 | ~446 |
| **count term dropped** | +0.43 | +0.58 | 0.643 | 0.710 (−0.13) | 0.793 | 435 | 445 |
| lag, mark-matched / literal | +0.02 / +0.01 | +0.02 / +0.01 | 0.569 | 0.838 / 0.840 | 0.875 | 537 / 548 | 700 / 718 |
| lag, exp kernel (τ = 10) | +0.13 [0.09, 0.16] | +0.08 | 0.584 | 0.815 (−0.03) | 0.843 | 485 | 619 |
| gain by running/still, per bin | +0.23 | +0.29 | 0.608 | 0.782 | 0.831 | 447 | 514 |
| gain γ 0.7 + mark-matched lag | +0.43 | +0.58 | 0.644 | 0.754 | 0.797 | 425 | 442 |
| gain γ 0.7 + exp-kernel lag | +0.44 | +0.53 | 0.656 | 0.738 | 0.743 | 368 | 372 |

- Marginal-position log score: α 0.7 gives +1.53, the windowed gain +0.83. α moves more probability to Local while running (P(non-local) running 0.77 → 0.53, vs 0.68 with the gain).
- MAP error is flat (6.0–6.2 cm).
- The in-sample training span is also over-confident at thr60 (gap 1.75), so training data can choose α here (0.7).

### Reading
1. **Shared gain.** It discounts only the count evidence, and it does so adaptively. Its best version reaches the count-free ceiling: γ from 0.7 to 0.99 all land within 0.01 nats of dropping the count term.
   - At thr100 that ceiling is above the whole α curve: +0.13 vs ≤ +0.06, with smaller ripple and event losses. It keeps 90% of events, against 83% for α at less gain.
   - At thr60 it equals α chosen on training on acausal log score (+0.57 vs +0.60) with the same ripple cost (0.761 vs 0.763). It keeps 80% of events against 67% and has a smaller high-rate-still loss (0.809 vs 0.787). It is worse causally (+0.42 vs +0.56) and on the marginal score.
   - **About 2.6 of the 3.4 nats acausal gap at thr60 is left by every gain variant.** That remainder is identity (mark) over-counting.
   - Removing the count term costs ripple P(non-local) (0.710): part of the replay evidence is count-based. The gamma gain keeps more of it than dropping counts outright (0.761).
2. **Lag term from the autocorrelogram excess: useless on RS58,** because there is essentially no excess at 1–2 samples. The a-priori exponential kernel (π = exp(−lag/10 samples), mixed with the mark-matched position-free intensity) gives +0.08/+0.13 at thr60 and −0.02 at thr100, and costs 12% of events at thr60. SFA03, with its 6× double-detection peak, is the cell where the autocorrelogram-based κ could matter; that run was in progress when the connection dropped.
3. **A running/still mean gain hurts** at both thresholds. A per-shank gain and gain + training-chosen α were coded (`--extra`) and are queued, not yet run.
4. **α chosen on training data is not portable.** It is 1.0 at thr100, because the fit is calibrated in-sample there, and 0.7 at thr60. The gain needs no tuning on held-out data and does no harm where the decoder is already near calibration (thr100).

### Package change, if adopted
- **Probe mixture** (`src/non_local_detector/likelihoods/clusterless_probe_mixture.py`, predict): the non-local expected-count term `-durations[:, None] * (summed_ground_process_intensity + background_rate(...))` is at L3906–3910. The Local term `-durations * (expected_rate + background_rate)` is at L4192–4196, after `add_electrode_spike_terms` at L4173.
- **Mark GLM** (`clusterless_mark_glm.py`): the same terms at L1314–1318 and L1444–1447.
- **Change:** replace −μ with the discounted gamma-gain count term. This needs the per-bin all-electrode count N_t (a histogram of all spike times on `time_edges`) and the discounted history (a lax.scan or IIR filter over rows, done before the per-row-block loop). The cross-electrode sum is already available as `summed_ground_process_intensity`.
- **No-Spike state:** its likelihood comes from `predict_no_spike_log_likelihood`, called from `models/base.py` about L1918. It would need the same count term with μ = λ_ns·Δt, so the constant terms stay consistent across states.
- **Parameters** (a, b, γ) are fitted at encoding time from training counts and the Local expected count: 3 scalars, under a minute of CPU.
- **Not recommended:** an autocorrelogram-based lag term.

### Next decisive tests
1. Read the queued outputs. These decide whether the gain is safer than α when the spike count per bin is low (j16) and whether it holds across folds:
   - SFA03 f0: per-bin gain, γ grid, lag terms;
   - j16 f0: where α hurt earlier;
   - `out/extra`: per-shank gain, and gain + training-chosen α on the three probe cells;
   - folds 2/4: RS58 thr60, RS58 thr100, SFA03 thr60. These also give an α chosen on other folds' held-out data.
   - **Expected cost:** about 1 h per probe cell and about 3 h for j16 on 4 cores.
2. **The identity remainder needs a different model term.** Two candidates, which would also explain why thr100 is calibrated in-sample but not held-out:
   - component-level gain, i.e. per-component tempering;
   - rate-map predictive uncertainty (Laplace).
   - **Cheap check:** decode the fold-0 span with the fold-2 fit (in-sample for it) vs the fold-0 fit (held-out), so the spikes are identical. `--train-fold` is implemented; about 30 min per cell.

### Files (`/cumulus/edeno/lowocc/benchmark/priors/nb_gain/`)
- Scripts: `scripts/nbdecode.py`, `nbtable.py`, `nbfig.py`, `nb_sim3.py`, `env.sh`, queues `q1.sh` / `q3.sh`.
- Logs: `logs/*.log` (`nb_sim3.log` for the simulation).
- Outputs: `out/main/<cell>__summary.json` (all numbers, gain fits, ρ bands, autocorrelograms, training-span α curve), plus `<cell>__held__<variant>.npz` and `__rows.npz` (per-row arrays for the bootstraps); `out/extra/` for the queued extra variants.
- Figure: `figs/tradeoff_f0.png` (RS58 cells only).
- tmux session: `prior_nb_gain`.

Caveats:
- One fold per finished cell.
- Log scores floored at 1e-10 in the bootstraps; RS58 has no rows at zero.
- The window gain holds non-local positions fixed over its memory (7–20 ms).
- Ripple rows come from a single LFP channel (581 rows per RS58 cell).

---

## Appendix

Tables for all cells, produced after the report by `scripts/nbtable.py out/main` and `out/extra` (2026-12-04)

```text

### j16_0710_02_r1__thr100_amp_probe_f0  (alpha chosen on training span: acausal 1.0, causal 1.0)
NB fits: g=0.0: a=2.33, b=2.34, train LL/row +0.0090 vs Poisson; g=0.9: a=1.36, b=1.36, train LL/row +0.0411 vs Poisson; g=0.98: a=2.41, b=2.43, train LL/row +0.0252 vs Poisson

| variant | Δ logp NL causal | Δ logp NL acausal | Δ logp marg | cov95 | med HPD95 cm² | MAP err cm | info/s (Δ) | Local run / still per s | P(NL) ripple (Δ) | P(NL) still hi-pop (Δ) | events kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.840 | 6496 | 13.6 | 106.7 (+0.0 [+0.0, +0.0]) | 117 / 23 | 0.258 (+0.00 [+0.00, +0.00]) | 0.850 (+0.00 [+0.00, +0.00]) | 411/411 (411) |
| alpha_0.85 | -0.10 [-0.14, -0.06] | -0.11 [-0.17, -0.05] | +0.49 [+0.41, +0.57] | 0.868 | 7958 | 15.1 | 82.9 (-23.9 [-27.5, -20.1]) | 100 / 19 | 0.183 (-0.07 [-0.12, -0.04]) | 0.783 (-0.07 [-0.10, -0.04]) | 294/411 (301) |
| alpha_0.7 | -0.26 [-0.33, -0.17] | -0.29 [-0.41, -0.16] | +0.94 [+0.76, +1.10] | 0.901 | 9093 | 17.4 | 62.8 (-44.0 [-50.5, -37.0]) | 82 / 16 | 0.124 (-0.13 [-0.19, -0.08]) | 0.695 (-0.15 [-0.21, -0.10]) | 198/411 (195) |
| alpha_0.5 | -0.51 [-0.64, -0.38] | -0.58 [-0.77, -0.35] | +1.42 [+1.17, +1.70] | 0.939 | 9894 | 22.0 | 40.7 (-66.0 [-76.4, -55.2]) | 59 / 11 | 0.085 (-0.17 [-0.24, -0.12]) | 0.522 (-0.33 [-0.41, -0.23]) | 89/411 (88) |
| nb_g0.0 | -0.02 [-0.04, -0.00] | -0.04 [-0.08, -0.00] | +0.12 [+0.09, +0.16] | 0.846 | 6972 | 14.1 | 97.9 (-8.8 [-10.6, -7.1]) | 109 / 22 | 0.237 (-0.02 [-0.03, -0.01]) | 0.822 (-0.03 [-0.04, -0.02]) | 367/411 (357) |
| nb_g0.9 | -0.08 [-0.13, -0.02] | -0.03 [-0.15, +0.08] | +0.40 [+0.30, +0.52] | 0.880 | 8046 | 14.5 | 74.5 (-32.2 [-39.2, -25.9]) | 80 / 18 | 0.218 (-0.04 [-0.10, +0.02]) | 0.662 (-0.19 [-0.26, -0.13]) | 309/411 (310) |
| nb_g0.98 | -0.08 [-0.15, -0.03] | -0.04 [-0.16, +0.09] | +0.42 [+0.32, +0.55] | 0.882 | 8121 | 14.6 | 73.4 (-33.3 [-40.7, -26.9]) | 78 / 18 | 0.221 (-0.04 [-0.09, +0.02]) | 0.662 (-0.19 [-0.26, -0.13]) | 309/411 (354) |
| lag_pf | -0.00 [-0.00, -0.00] | -0.00 [-0.01, -0.00] | +0.00 [+0.00, +0.00] | 0.840 | 6496 | 13.7 | 106.7 (-0.0 [-0.1, -0.0]) | 117 / 23 | 0.257 (-0.00 [-0.00, -0.00]) | 0.850 (+0.00 [-0.00, +0.00]) | 411/411 (411) |
| lag_exp10 | -0.00 [-0.01, -0.00] | -0.01 [-0.01, -0.00] | +0.01 [+0.01, +0.02] | 0.840 | 6558 | 13.7 | 106.3 (-0.4 [-0.6, -0.3]) | 117 / 23 | 0.255 (-0.00 [-0.01, -0.00]) | 0.846 (-0.00 [-0.01, -0.00]) | 408/411 (410) |
| nb_g0.9+lag_pf | -0.08 [-0.14, -0.02] | -0.03 [-0.15, +0.07] | +0.41 [+0.31, +0.53] | 0.880 | 8054 | 14.5 | 74.5 (-32.3 [-39.3, -26.0]) | 80 / 18 | 0.217 (-0.04 [-0.10, +0.01]) | 0.662 (-0.19 [-0.26, -0.13]) | 307/411 (307) |

base: causal logp -6.085 gap 0.23; acausal logp -5.758 gap 0.95; base check vs package: causal 6.686151027679443e-05, acausal 9.942054748535156e-05; ripple rows 952, hi-pop still rows 2913
gaps (causal / acausal): base 0.23/0.95; alpha_0.85 0.05/0.68; alpha_0.7 -0.11/0.35; alpha_0.5 -0.24/-0.06; nb_g0.0 0.18/0.90; nb_g0.9 0.04/0.58; nb_g0.98 0.03/0.56; lag_pf 0.22/0.95; lag_exp10 0.22/0.95; nb_g0.9+lag_pf 0.04/0.58
training span (in-sample) acausal logp: base -6.113, alpha_0.85 -6.260, alpha_0.7 -6.399, alpha_0.5 -6.594
followers with rho>0: 0.005 of spikes, mean pi 0.15; rho median over shanks: 1-2: 0.00, 3-4: 0.00, 5-6: 0.00, 7-9: 0.00, 10-13: 0.00, 14-19: 0.00, 20-29: 0.00

### rs58_06_r3__thr100_pca16_probe_f0  (alpha chosen on training span: acausal 1.0, causal 1.0)
NB fits: g=0.0: a=4.23, b=4.23, train LL/row +0.0278 vs Poisson; g=0.9: a=1.68, b=1.70, train LL/row +0.1127 vs Poisson; g=0.96: a=2.16, b=2.16, train LL/row +0.0908 vs Poisson; g=0.98: a=2.53, b=2.49, train LL/row +0.0734 vs Poisson; g=0.99: a=4.59, b=4.73, train LL/row +0.0553 vs Poisson

| variant | Δ logp NL causal | Δ logp NL acausal | Δ logp marg | cov95 | med HPD95 cm² | MAP err cm | info/s (Δ) | Local run / still per s | P(NL) ripple (Δ) | P(NL) still hi-pop (Δ) | events kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.750 | 230 | 6.9 | 241.1 (+0.0 [+0.0, +0.0]) | 313 / -18 | 0.706 (+0.00 [+0.00, +0.00]) | 0.811 (+0.00 [+0.00, +0.00]) | 422/422 (422) |
| alpha_0.95 | +0.02 [-0.00, +0.04] | +0.03 [+0.01, +0.05] | +0.17 [+0.16, +0.19] | 0.763 | 256 | 7.0 | 223.1 (-18.0 [-19.8, -16.2]) | 297 / -17 | 0.698 (-0.01 [-0.02, -0.00]) | 0.791 (-0.02 [-0.03, -0.01]) | 395/422 (391) |
| alpha_0.85 | +0.04 [-0.02, +0.10] | +0.06 [-0.00, +0.13] | +0.51 [+0.44, +0.57] | 0.791 | 345 | 7.1 | 189.0 (-52.1 [-57.0, -47.0]) | 266 / -15 | 0.679 (-0.03 [-0.06, -0.01]) | 0.745 (-0.07 [-0.11, -0.03]) | 351/422 (343) |
| alpha_0.7 | +0.00 [-0.12, +0.14] | +0.05 [-0.09, +0.21] | +0.97 [+0.81, +1.13] | 0.837 | 1035 | 7.6 | 142.5 (-98.6 [-108.2, -88.1]) | 219 / -13 | 0.649 (-0.06 [-0.11, -0.02]) | 0.676 (-0.13 [-0.21, -0.06]) | 274/422 (242) |
| alpha_0.6 | -0.05 [-0.19, +0.13] | +0.03 [-0.16, +0.26] | +1.23 [+0.99, +1.43] | 0.874 | 2290 | 7.9 | 114.4 (-126.7 [-140.7, -112.8]) | 188 / -11 | 0.629 (-0.08 [-0.15, -0.03]) | 0.624 (-0.19 [-0.29, -0.09]) | 243/422 (204) |
| alpha_0.5 | -0.12 [-0.30, +0.08] | -0.02 [-0.26, +0.24] | +1.47 [+1.14, +1.75] | 0.909 | 3219 | 8.0 | 88.5 (-152.6 [-169.7, -135.4]) | 156 / -9 | 0.609 (-0.10 [-0.18, -0.05]) | 0.564 (-0.25 [-0.39, -0.13]) | 208/422 (154) |
| alpha_0.4 | -0.23 [-0.42, -0.02] | -0.10 [-0.39, +0.24] | +1.70 [+1.31, +2.08] | 0.943 | 3750 | 7.9 | 64.7 (-176.4 [-198.2, -154.9]) | 125 / -7 | 0.594 (-0.11 [-0.21, -0.06]) | 0.499 (-0.31 [-0.47, -0.16]) | 177/422 (110) |
| nb_g0.0 | +0.03 [+0.01, +0.06] | +0.06 [+0.01, +0.11] | +0.12 [+0.09, +0.15] | 0.765 | 248 | 6.9 | 223.1 (-18.1 [-21.5, -14.4]) | 293 / -13 | 0.699 (-0.01 [-0.01, -0.00]) | 0.787 (-0.02 [-0.04, -0.01]) | 403/422 (382) |
| nb_g0.9 | +0.07 [-0.00, +0.15] | +0.13 [+0.00, +0.28] | +0.19 [+0.12, +0.26] | 0.788 | 274 | 7.0 | 195.3 (-45.8 [-62.2, -29.9]) | 250 / -10 | 0.696 (-0.01 [-0.03, +0.01]) | 0.759 (-0.05 [-0.10, -0.01]) | 380/422 (302) |
| nb_g0.96 | +0.06 [-0.01, +0.15] | +0.13 [+0.01, +0.28] | +0.20 [+0.13, +0.27] | 0.789 | 283 | 7.0 | 194.6 (-46.5 [-63.2, -30.7]) | 250 / -10 | 0.697 (-0.01 [-0.03, +0.01]) | 0.757 (-0.05 [-0.11, -0.01]) | 379/422 (323) |
| nb_g0.98 | +0.06 [-0.01, +0.14] | +0.13 [-0.00, +0.29] | +0.20 [+0.14, +0.27] | 0.789 | 283 | 7.0 | 194.4 (-46.8 [-62.1, -30.6]) | 250 / -10 | 0.698 (-0.01 [-0.03, +0.01]) | 0.756 (-0.05 [-0.10, -0.01]) | 377/422 (331) |
| nb_g0.99 | +0.06 [-0.01, +0.14] | +0.13 [+0.00, +0.29] | +0.20 [+0.13, +0.27] | 0.789 | 283 | 7.0 | 194.3 (-46.8 [-60.5, -30.2]) | 250 / -10 | 0.699 (-0.01 [-0.03, +0.01]) | 0.757 (-0.05 [-0.11, -0.01]) | 375/422 (333) |
| lag_pf | +0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.01] | +0.03 [+0.02, +0.03] | 0.751 | 230 | 6.9 | 238.1 (-3.0 [-3.6, -2.5]) | 311 / -18 | 0.706 (-0.00 [-0.00, +0.00]) | 0.806 (-0.00 [-0.01, -0.00]) | 420/422 (423) |
| lag_q | -0.00 [-0.00, +0.00] | +0.00 [-0.00, +0.00] | +0.01 [+0.00, +0.01] | 0.751 | 230 | 6.9 | 246.7 (+5.6 [+4.2, +7.2]) | 319 / -12 | 0.708 (+0.00 [-0.00, +0.01]) | 0.810 (-0.00 [-0.00, +0.00]) | 420/422 (422) |
| lag_exp10 | -0.01 [-0.01, +0.00] | -0.02 [-0.03, -0.00] | +0.10 [+0.08, +0.12] | 0.755 | 248 | 7.0 | 231.3 (-9.8 [-11.6, -8.0]) | 301 / -14 | 0.703 (-0.00 [-0.01, -0.00]) | 0.794 (-0.02 [-0.03, -0.01]) | 407/422 (411) |
| nb_state_g0 | -0.03 [-0.05, -0.01] | -0.03 [-0.06, -0.01] | +0.14 [+0.12, +0.17] | 0.758 | 256 | 7.1 | 216.4 (-24.7 [-31.1, -17.8]) | 281 / -11 | 0.702 (-0.00 [-0.01, +0.00]) | 0.794 (-0.02 [-0.04, +0.00]) | 397/422 (375) |
| nb_g0.0+lag_pf | +0.03 [+0.00, +0.06] | +0.06 [+0.01, +0.11] | +0.15 [+0.12, +0.18] | 0.767 | 256 | 6.9 | 220.1 (-21.1 [-24.7, -17.6]) | 291 / -12 | 0.698 (-0.01 [-0.02, -0.00]) | 0.784 (-0.03 [-0.05, -0.01]) | 402/422 (386) |
| nb_g0.0+lag_exp10 | +0.02 [-0.01, +0.05] | +0.04 [-0.01, +0.08] | +0.24 [+0.20, +0.26] | 0.769 | 274 | 7.1 | 213.7 (-27.4 [-32.0, -22.5]) | 281 / -9 | 0.696 (-0.01 [-0.02, -0.00]) | 0.770 (-0.04 [-0.07, -0.02]) | 382/422 (368) |
| nb_g0.9+lag_pf | +0.06 [-0.01, +0.15] | +0.13 [+0.01, +0.28] | +0.22 [+0.15, +0.29] | 0.789 | 283 | 7.0 | 192.4 (-48.7 [-64.4, -33.3]) | 248 / -9 | 0.695 (-0.01 [-0.03, +0.01]) | 0.752 (-0.06 [-0.12, -0.02]) | 377/422 (299) |
| nb_g0.9+lag_exp10 | +0.05 [-0.02, +0.13] | +0.11 [-0.02, +0.26] | +0.30 [+0.23, +0.36] | 0.794 | 301 | 7.1 | 186.7 (-54.4 [-69.4, -38.4]) | 238 / -6 | 0.688 (-0.02 [-0.05, +0.00]) | 0.732 (-0.08 [-0.15, -0.03]) | 362/422 (277) |

base: causal logp -5.056 gap 0.98; acausal logp -4.774 gap 1.56; base check vs package: causal 2.014636993408203e-05, acausal 1.6868114471435547e-05; ripple rows 581, hi-pop still rows 3925
gaps (causal / acausal): base 0.98/1.56; alpha_0.95 0.85/1.43; alpha_0.85 0.61/1.16; alpha_0.7 0.25/0.71; alpha_0.6 0.01/0.37; alpha_0.5 -0.20/0.04; alpha_0.4 -0.39/-0.28; nb_g0.0 0.86/1.42; nb_g0.9 0.74/1.24; nb_g0.96 0.74/1.24; nb_g0.98 0.74/1.24; nb_g0.99 0.74/1.24; lag_pf 0.96/1.55; lag_q 0.97/1.56; lag_exp10 0.93/1.52; nb_state_g0 0.93/1.50; nb_g0.0+lag_pf 0.85/1.40; nb_g0.0+lag_exp10 0.82/1.37; nb_g0.9+lag_pf 0.73/1.23; nb_g0.9+lag_exp10 0.70/1.19
training span (in-sample) acausal logp: base -4.380, alpha_0.95 -4.397, alpha_0.85 -4.436, alpha_0.7 -4.509, alpha_0.6 -4.576, alpha_0.5 -4.668, alpha_0.4 -4.791
followers with rho>0: 0.037 of spikes, mean pi 0.19; rho median over shanks: 1-2: 0.00, 3-4: 0.05, 5-6: 0.14, 7-9: 0.00, 10-13: 0.00, 14-19: 0.00, 20-29: 0.00

### rs58_06_r3__thr100_pca16_probe_f2  (alpha chosen on training span: acausal None, causal None)
NB fits: g=0.0: a=4.14, b=4.15, train LL/row +0.0289 vs Poisson; g=0.9: a=1.74, b=1.75, train LL/row +0.1148 vs Poisson

| variant | Δ logp NL causal | Δ logp NL acausal | Δ logp marg | cov95 | med HPD95 cm² | MAP err cm | info/s (Δ) | Local run / still per s | P(NL) ripple (Δ) | P(NL) still hi-pop (Δ) | events kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.738 | 283 | 7.3 | 280.5 (+0.0 [+0.0, +0.0]) | 234 / 127 | 0.738 (+0.00 [+0.00, +0.00]) | 0.775 (+0.00 [+0.00, +0.00]) | 364/364 (364) |
| alpha_0.85 | +0.03 [-0.01, +0.06] | +0.02 [-0.02, +0.05] | +0.42 [+0.38, +0.46] | 0.777 | 548 | 7.7 | 227.2 (-53.3 [-57.1, -49.7]) | 199 / 108 | 0.711 (-0.03 [-0.04, -0.02]) | 0.734 (-0.04 [-0.07, -0.02]) | 293/364 (276) |
| alpha_0.7 | +0.02 [-0.05, +0.08] | +0.01 [-0.07, +0.09] | +0.80 [+0.71, +0.88] | 0.819 | 1610 | 8.1 | 178.2 (-102.3 [-109.5, -95.7]) | 164 / 89 | 0.678 (-0.06 [-0.10, -0.04]) | 0.685 (-0.09 [-0.14, -0.05]) | 230/364 (208) |
| alpha_0.6 | -0.02 [-0.11, +0.07] | +0.01 [-0.10, +0.11] | +1.02 [+0.89, +1.15] | 0.852 | 2582 | 8.4 | 147.9 (-132.7 [-142.1, -123.0]) | 141 / 76 | 0.653 (-0.08 [-0.15, -0.05]) | 0.637 (-0.14 [-0.23, -0.07]) | 195/364 (172) |
| alpha_0.5 | -0.06 [-0.18, +0.04] | -0.01 [-0.15, +0.15] | +1.22 [+1.03, +1.39] | 0.884 | 3307 | 8.5 | 119.0 (-161.5 [-172.8, -149.1]) | 117 / 64 | 0.640 (-0.10 [-0.17, -0.06]) | 0.610 (-0.17 [-0.27, -0.09]) | 162/364 (137) |
| nb_g0.0 | +0.07 [+0.03, +0.11] | +0.08 [+0.04, +0.13] | +0.14 [+0.10, +0.19] | 0.755 | 327 | 7.3 | 259.1 (-21.4 [-23.8, -18.8]) | 239 / 115 | 0.736 (-0.00 [-0.01, +0.01]) | 0.755 (-0.02 [-0.03, -0.01]) | 337/364 (319) |
| nb_g0.9 | +0.15 [+0.06, +0.24] | +0.25 [+0.11, +0.39] | +0.24 [+0.11, +0.37] | 0.790 | 416 | 7.5 | 215.0 (-65.6 [-76.9, -51.4]) | 230 / 65 | 0.744 (+0.01 [-0.05, +0.04]) | 0.657 (-0.12 [-0.19, -0.07]) | 304/364 (263) |
| lag_pf | -0.00 [-0.00, +0.00] | -0.00 [-0.01, -0.00] | +0.02 [+0.01, +0.02] | 0.738 | 292 | 7.3 | 278.5 (-2.0 [-2.4, -1.7]) | 232 / 128 | 0.739 (+0.00 [-0.00, +0.00]) | 0.772 (-0.00 [-0.01, -0.00]) | 358/364 (360) |
| lag_exp10 | -0.01 [-0.02, +0.00] | -0.03 [-0.05, -0.01] | +0.09 [+0.07, +0.11] | 0.742 | 310 | 7.4 | 271.4 (-9.1 [-10.3, -7.9]) | 225 / 136 | 0.731 (-0.01 [-0.01, -0.00]) | 0.765 (-0.01 [-0.02, +0.00]) | 341/364 (346) |
| nocount | +0.14 [+0.05, +0.24] | +0.24 [+0.10, +0.38] | +0.24 [+0.12, +0.38] | 0.789 | 424 | 7.6 | 213.7 (-66.8 [-78.8, -53.1]) | 230 / 64 | 0.726 (-0.01 [-0.08, +0.03]) | 0.654 (-0.12 [-0.20, -0.07]) | 300/364 (248) |
| nb_g0.9+lag_pf | +0.14 [+0.06, +0.23] | +0.24 [+0.11, +0.39] | +0.26 [+0.15, +0.39] | 0.791 | 424 | 7.6 | 213.2 (-67.4 [-78.7, -53.1]) | 228 / 66 | 0.743 (+0.00 [-0.06, +0.04]) | 0.652 (-0.12 [-0.20, -0.07]) | 303/364 (263) |
| nb_g0.9+lag_exp10 | +0.13 [+0.05, +0.23] | +0.22 [+0.09, +0.36] | +0.37 [+0.26, +0.50] | 0.797 | 495 | 7.7 | 207.5 (-73.0 [-85.0, -59.7]) | 221 / 73 | 0.732 (-0.01 [-0.07, +0.03]) | 0.599 (-0.18 [-0.27, -0.11]) | 285/364 (242) |

base: causal logp -5.513 gap 1.31; acausal logp -5.357 gap 2.04; base check vs package: causal 1.531839370727539e-05, acausal 1.3619661331176758e-05; ripple rows 597, hi-pop still rows 3158
gaps (causal / acausal): base 1.31/2.04; alpha_0.85 0.81/1.54; alpha_0.7 0.43/1.03; alpha_0.6 0.20/0.71; alpha_0.5 -0.02/0.37; nb_g0.0 0.96/1.65; nb_g0.9 0.77/1.35; lag_pf 1.31/2.03; lag_exp10 1.28/2.00; nocount 0.78/1.35; nb_g0.9+lag_pf 0.76/1.35; nb_g0.9+lag_exp10 0.72/1.30
followers with rho>0: 0.036 of spikes, mean pi 0.17; rho median over shanks: 1-2: 0.00, 3-4: 0.06, 5-6: 0.11, 7-9: 0.00, 10-13: 0.00, 14-19: 0.00, 20-29: 0.00

### rs58_06_r3__thr100_pca16_probe_f4  (alpha chosen on training span: acausal None, causal None)
NB fits: g=0.0: a=4.20, b=4.20, train LL/row +0.0281 vs Poisson; g=0.9: a=1.78, b=1.80, train LL/row +0.1118 vs Poisson

| variant | Δ logp NL causal | Δ logp NL acausal | Δ logp marg | cov95 | med HPD95 cm² | MAP err cm | info/s (Δ) | Local run / still per s | P(NL) ripple (Δ) | P(NL) still hi-pop (Δ) | events kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.727 | 310 | 8.1 | 268.9 (+0.0 [+0.0, +0.0]) | 221 / 40 | 0.745 (+0.00 [+0.00, +0.00]) | 0.741 (+0.00 [+0.00, +0.00]) | 406/406 (406) |
| alpha_0.85 | +0.03 [-0.00, +0.05] | +0.03 [-0.00, +0.06] | +0.51 [+0.45, +0.56] | 0.769 | 593 | 8.6 | 216.0 (-52.9 [-56.2, -49.5]) | 188 / 34 | 0.719 (-0.03 [-0.05, -0.01]) | 0.674 (-0.07 [-0.10, -0.03]) | 325/406 (332) |
| alpha_0.7 | +0.01 [-0.06, +0.06] | +0.03 [-0.04, +0.09] | +0.93 [+0.82, +1.04] | 0.814 | 1601 | 9.2 | 168.3 (-100.6 [-106.4, -94.2]) | 154 / 28 | 0.692 (-0.05 [-0.10, -0.02]) | 0.602 (-0.14 [-0.23, -0.05]) | 250/406 (238) |
| alpha_0.6 | -0.02 [-0.10, +0.05] | +0.01 [-0.09, +0.11] | +1.18 [+1.02, +1.34] | 0.843 | 2538 | 9.5 | 139.1 (-129.9 [-137.8, -122.0]) | 132 / 24 | 0.674 (-0.07 [-0.13, -0.02]) | 0.565 (-0.18 [-0.28, -0.08]) | 202/406 (186) |
| alpha_0.5 | -0.06 [-0.18, +0.03] | -0.00 [-0.15, +0.14] | +1.42 [+1.21, +1.61] | 0.873 | 3281 | 9.6 | 111.6 (-157.3 [-167.8, -146.9]) | 110 / 20 | 0.647 (-0.10 [-0.17, -0.04]) | 0.528 (-0.21 [-0.31, -0.11]) | 172/406 (149) |
| nb_g0.0 | +0.09 [+0.04, +0.15] | +0.13 [+0.07, +0.21] | +0.15 [+0.11, +0.20] | 0.749 | 363 | 8.1 | 247.4 (-21.6 [-24.2, -19.1]) | 232 / 104 | 0.733 (-0.01 [-0.02, -0.00]) | 0.709 (-0.03 [-0.05, -0.02]) | 381/406 (370) |
| nb_g0.9 | +0.23 [+0.11, +0.39] | +0.39 [+0.23, +0.59] | +0.25 [+0.14, +0.41] | 0.787 | 433 | 7.9 | 203.7 (-65.3 [-78.5, -51.4]) | 212 / 77 | 0.720 (-0.03 [-0.07, +0.03]) | 0.614 (-0.13 [-0.19, -0.08]) | 340/406 (311) |
| lag_pf | -0.00 [-0.01, +0.00] | -0.01 [-0.02, -0.00] | +0.02 [+0.01, +0.02] | 0.728 | 318 | 8.2 | 267.0 (-1.9 [-2.2, -1.6]) | 219 / 41 | 0.740 (-0.01 [-0.01, -0.00]) | 0.738 (-0.00 [-0.01, -0.00]) | 400/406 (404) |
| lag_exp10 | -0.01 [-0.02, -0.00] | -0.03 [-0.04, -0.02] | +0.09 [+0.08, +0.11] | 0.731 | 336 | 8.3 | 258.7 (-10.2 [-11.5, -8.8]) | 209 / 46 | 0.732 (-0.01 [-0.03, -0.00]) | 0.727 (-0.01 [-0.02, -0.01]) | 383/406 (391) |
| nocount | +0.24 [+0.12, +0.39] | +0.40 [+0.23, +0.60] | +0.25 [+0.15, +0.41] | 0.789 | 433 | 7.9 | 202.2 (-66.7 [-79.4, -53.3]) | 212 / 76 | 0.691 (-0.05 [-0.12, +0.03]) | 0.603 (-0.14 [-0.20, -0.09]) | 337/406 (282) |
| nb_g0.9+lag_pf | +0.23 [+0.11, +0.37] | +0.38 [+0.23, +0.57] | +0.26 [+0.16, +0.41] | 0.788 | 442 | 7.9 | 202.1 (-66.8 [-79.3, -54.2]) | 210 / 78 | 0.716 (-0.03 [-0.08, +0.04]) | 0.602 (-0.14 [-0.20, -0.09]) | 338/406 (302) |
| nb_g0.9+lag_exp10 | +0.22 [+0.10, +0.37] | +0.36 [+0.20, +0.55] | +0.34 [+0.23, +0.48] | 0.791 | 495 | 8.0 | 195.3 (-73.6 [-85.9, -60.6]) | 200 / 82 | 0.687 (-0.06 [-0.14, +0.01]) | 0.560 (-0.18 [-0.28, -0.11]) | 330/406 (299) |

base: causal logp -6.633 gap 2.42; acausal logp -6.534 gap 3.19; base check vs package: causal 1.6614794731140137e-05, acausal 2.0176172256469727e-05; ripple rows 432, hi-pop still rows 3261
gaps (causal / acausal): base 2.42/3.19; alpha_0.85 2.06/2.79; alpha_0.7 1.69/2.34; alpha_0.6 1.45/2.01; alpha_0.5 1.23/1.67; nb_g0.0 1.07/1.79; nb_g0.9 0.81/1.40; lag_pf 2.41/3.19; lag_exp10 2.39/3.18; nocount 0.81/1.39; nb_g0.9+lag_pf 0.81/1.39; nb_g0.9+lag_exp10 0.78/1.36
followers with rho>0: 0.038 of spikes, mean pi 0.17; rho median over shanks: 1-2: 0.00, 3-4: 0.02, 5-6: 0.15, 7-9: 0.00, 10-13: 0.00, 14-19: 0.00, 20-29: 0.00

### rs58_06_r3__thr60_pca16_probe_f0  (alpha chosen on training span: acausal 0.7, causal 0.7)
NB fits: g=0.0: a=3.62, b=3.63, train LL/row +0.2386 vs Poisson; g=0.7: a=1.74, b=1.76, train LL/row +0.4194 vs Poisson; g=0.8: a=1.91, b=1.92, train LL/row +0.3943 vs Poisson; g=0.9: a=2.33, b=2.34, train LL/row +0.3302 vs Poisson; g=0.96: a=2.97, b=2.93, train LL/row +0.2406 vs Poisson; g=0.98: a=3.73, b=3.68, train LL/row +0.1864 vs Poisson

| variant | Δ logp NL causal | Δ logp NL acausal | Δ logp marg | cov95 | med HPD95 cm² | MAP err cm | info/s (Δ) | Local run / still per s | P(NL) ripple (Δ) | P(NL) still hi-pop (Δ) | events kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.567 | 97 | 6.1 | 707.8 (+0.0 [+0.0, +0.0]) | 691 / -47 | 0.841 (+0.00 [+0.00, +0.00]) | 0.878 (+0.00 [+0.00, +0.00]) | 549/549 (549) |
| alpha_0.95 | +0.12 [+0.11, +0.14] | +0.12 [+0.10, +0.14] | +0.23 [+0.22, +0.24] | 0.582 | 97 | 6.0 | 657.6 (-50.1 [-53.7, -46.4]) | 656 / -45 | 0.825 (-0.02 [-0.04, -0.01]) | 0.867 (-0.01 [-0.02, -0.01]) | 514/549 (529) |
| alpha_0.85 | +0.34 [+0.28, +0.39] | +0.34 [+0.29, +0.40] | +0.72 [+0.69, +0.76] | 0.613 | 115 | 6.0 | 561.3 (-146.5 [-157.1, -135.5]) | 587 / -40 | 0.800 (-0.04 [-0.08, -0.02]) | 0.840 (-0.04 [-0.06, -0.02]) | 470/549 (495) |
| alpha_0.7 | +0.56 [+0.42, +0.69] | +0.60 [+0.48, +0.74] | +1.53 [+1.44, +1.62] | 0.671 | 150 | 6.2 | 426.8 (-281.0 [-301.5, -259.2]) | 483 / -33 | 0.763 (-0.08 [-0.16, -0.03]) | 0.787 (-0.09 [-0.13, -0.05]) | 367/549 (383) |
| alpha_0.6 | +0.63 [+0.48, +0.82] | +0.72 [+0.54, +0.92] | +2.05 [+1.93, +2.17] | 0.719 | 203 | 6.4 | 344.7 (-363.1 [-390.9, -336.2]) | 414 / -28 | 0.693 (-0.15 [-0.29, -0.06]) | 0.719 (-0.16 [-0.23, -0.09]) | 282/549 (296) |
| alpha_0.5 | +0.65 [+0.41, +0.88] | +0.79 [+0.54, +1.08] | +2.52 [+2.33, +2.68] | 0.777 | 389 | 6.8 | 268.9 (-438.9 [-474.3, -400.6]) | 345 / -24 | 0.663 (-0.18 [-0.34, -0.08]) | 0.635 (-0.24 [-0.36, -0.14]) | 235/549 (228) |
| alpha_0.4 | +0.63 [+0.36, +0.91] | +0.83 [+0.51, +1.17] | +2.95 [+2.67, +3.22] | 0.835 | 1415 | 7.0 | 199.2 (-508.6 [-552.9, -462.9]) | 276 / -19 | 0.647 (-0.19 [-0.36, -0.09]) | 0.579 (-0.30 [-0.43, -0.17]) | 185/549 (156) |
| nb_g0.0 | +0.32 [+0.24, +0.40] | +0.41 [+0.30, +0.55] | +0.66 [+0.58, +0.74] | 0.619 | 115 | 6.0 | 529.9 (-177.9 [-195.6, -159.4]) | 545 / -24 | 0.787 (-0.05 [-0.11, -0.02]) | 0.832 (-0.05 [-0.07, -0.02]) | 454/549 (452) |
| nb_g0.7 | +0.42 [+0.30, +0.54] | +0.57 [+0.37, +0.75] | +0.83 [+0.72, +0.93] | 0.641 | 115 | 6.1 | 449.4 (-258.4 [-288.9, -227.6]) | 465 / -23 | 0.761 (-0.08 [-0.18, -0.03]) | 0.809 (-0.07 [-0.11, -0.04]) | 439/549 (409) |
| nb_g0.8 | +0.42 [+0.30, +0.54] | +0.57 [+0.38, +0.75] | +0.83 [+0.71, +0.95] | 0.642 | 124 | 6.1 | 448.3 (-259.5 [-292.2, -227.0]) | 464 / -23 | 0.761 (-0.08 [-0.18, -0.03]) | 0.806 (-0.07 [-0.11, -0.04]) | 435/549 (419) |
| nb_g0.9 | +0.42 [+0.30, +0.53] | +0.57 [+0.39, +0.77] | +0.85 [+0.74, +0.96] | 0.643 | 124 | 6.1 | 447.2 (-260.6 [-293.7, -228.1]) | 463 / -23 | 0.760 (-0.08 [-0.18, -0.03]) | 0.803 (-0.07 [-0.12, -0.04]) | 434/549 (460) |
| nb_g0.96 | +0.42 [+0.31, +0.52] | +0.57 [+0.39, +0.76] | +0.86 [+0.75, +0.98] | 0.644 | 124 | 6.1 | 446.1 (-261.7 [-292.0, -228.6]) | 463 / -23 | 0.759 (-0.08 [-0.18, -0.03]) | 0.801 (-0.08 [-0.12, -0.05]) | 429/549 (478) |
| nb_g0.98 | +0.42 [+0.30, +0.53] | +0.57 [+0.39, +0.77] | +0.87 [+0.76, +0.99] | 0.644 | 124 | 6.1 | 445.5 (-262.3 [-293.8, -225.6]) | 463 / -23 | 0.758 (-0.08 [-0.18, -0.03]) | 0.801 (-0.08 [-0.12, -0.05]) | 426/549 (491) |
| lag_pf | +0.02 [+0.02, +0.03] | +0.02 [+0.01, +0.03] | +0.05 [+0.05, +0.06] | 0.569 | 97 | 6.1 | 699.9 (-7.9 [-9.1, -6.7]) | 685 / -41 | 0.838 (-0.00 [-0.01, -0.00]) | 0.875 (-0.00 [-0.01, -0.00]) | 537/549 (543) |
| lag_q | +0.01 [+0.00, +0.01] | +0.01 [+0.00, +0.01] | +0.02 [+0.02, +0.03] | 0.568 | 97 | 6.1 | 718.1 (+10.3 [+8.8, +11.7]) | 711 / -39 | 0.840 (-0.00 [-0.00, +0.00]) | 0.876 (-0.00 [-0.00, +0.00]) | 548/549 (550) |
| lag_exp10 | +0.13 [+0.09, +0.16] | +0.08 [+0.02, +0.14] | +0.44 [+0.36, +0.53] | 0.584 | 106 | 6.2 | 618.8 (-89.0 [-105.6, -72.8]) | 561 / -12 | 0.815 (-0.03 [-0.06, -0.01]) | 0.843 (-0.03 [-0.06, -0.02]) | 485/549 (501) |
| nb_state_g0 | +0.23 [+0.17, +0.29] | +0.29 [+0.21, +0.38] | +0.60 [+0.54, +0.65] | 0.608 | 106 | 6.2 | 514.3 (-193.5 [-212.2, -173.9]) | 537 / -26 | 0.782 (-0.06 [-0.12, -0.02]) | 0.831 (-0.05 [-0.07, -0.02]) | 447/549 (445) |
| nocount | +0.43 [+0.31, +0.54] | +0.58 [+0.38, +0.78] | +0.85 [+0.74, +0.97] | 0.643 | 124 | 6.1 | 444.6 (-263.2 [-293.4, -229.1]) | 463 / -23 | 0.710 (-0.13 [-0.23, -0.06]) | 0.793 (-0.08 [-0.12, -0.05]) | 435/549 (396) |
| nb_g0.0+lag_pf | +0.34 [+0.25, +0.41] | +0.43 [+0.31, +0.55] | +0.72 [+0.64, +0.80] | 0.623 | 115 | 6.1 | 522.6 (-185.2 [-203.8, -167.8]) | 539 / -18 | 0.776 (-0.06 [-0.14, -0.02]) | 0.824 (-0.05 [-0.08, -0.03]) | 450/549 (445) |
| nb_g0.0+lag_exp10 | +0.37 [+0.29, +0.44] | +0.40 [+0.28, +0.52] | +1.14 [+1.03, +1.25] | 0.636 | 124 | 6.5 | 448.5 (-259.3 [-290.3, -230.3]) | 415 / 11 | 0.743 (-0.10 [-0.22, -0.04]) | 0.765 (-0.11 [-0.17, -0.07]) | 400/549 (392) |
| nb_g0.7+lag_pf | +0.43 [+0.30, +0.56] | +0.58 [+0.42, +0.78] | +0.89 [+0.78, +1.01] | 0.644 | 124 | 6.1 | 442.2 (-265.6 [-297.8, -232.5]) | 459 / -17 | 0.754 (-0.09 [-0.20, -0.03]) | 0.797 (-0.08 [-0.13, -0.05]) | 425/549 (391) |
| nb_g0.7+lag_exp10 | +0.44 [+0.31, +0.55] | +0.53 [+0.35, +0.71] | +1.32 [+1.17, +1.44] | 0.656 | 141 | 6.5 | 371.7 (-336.1 [-379.8, -290.6]) | 335 / 12 | 0.738 (-0.10 [-0.21, -0.04]) | 0.743 (-0.13 [-0.21, -0.09]) | 368/549 (343) |

base: causal logp -5.687 gap 2.71; acausal logp -5.689 gap 3.41; base check vs package: causal 6.896257400512695e-05, acausal 7.659196853637695e-05; ripple rows 581, hi-pop still rows 3806
gaps (causal / acausal): base 2.71/3.41; alpha_0.95 2.51/3.25; alpha_0.85 2.12/2.91; alpha_0.7 1.51/2.33; alpha_0.6 1.08/1.86; alpha_0.5 0.65/1.33; alpha_0.4 0.22/0.75; nb_g0.0 2.18/2.82; nb_g0.7 2.00/2.58; nb_g0.8 2.00/2.57; nb_g0.9 1.99/2.57; nb_g0.96 1.99/2.56; nb_g0.98 1.98/2.55; lag_pf 2.67/3.38; lag_q 2.70/3.40; lag_exp10 2.44/3.24; nb_state_g0 2.30/2.96; nocount 1.99/2.56; nb_g0.0+lag_pf 2.15/2.80; nb_g0.0+lag_exp10 1.95/2.67; nb_g0.7+lag_pf 1.97/2.55; nb_g0.7+lag_exp10 1.79/2.45
training span (in-sample) acausal logp: base -4.365, alpha_0.95 -4.326, alpha_0.85 -4.270, alpha_0.7 -4.240, alpha_0.6 -4.252, alpha_0.5 -4.292, alpha_0.4 -4.363
followers with rho>0: 0.100 of spikes, mean pi 0.10; rho median over shanks: 1-2: 0.00, 3-4: 0.00, 5-6: 0.16, 7-9: 0.00, 10-13: 0.00, 14-19: 0.00, 20-29: 0.00

### rs58_06_r3__thr60_pca16_probe_f2  (alpha chosen on training span: acausal None, causal None)
NB fits: g=0.0: a=3.55, b=3.56, train LL/row +0.2463 vs Poisson; g=0.9: a=2.37, b=2.39, train LL/row +0.3409 vs Poisson

| variant | Δ logp NL causal | Δ logp NL acausal | Δ logp marg | cov95 | med HPD95 cm² | MAP err cm | info/s (Δ) | Local run / still per s | P(NL) ripple (Δ) | P(NL) still hi-pop (Δ) | events kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.538 | 97 | 6.5 | 822.6 (+0.0 [+0.0, +0.0]) | 396 / 194 | 0.883 (+0.00 [+0.00, +0.00]) | 0.841 (+0.00 [+0.00, +0.00]) | 494/494 (494) |
| alpha_0.85 | +0.34 [+0.29, +0.39] | +0.30 [+0.27, +0.32] | +0.67 [+0.65, +0.70] | 0.580 | 115 | 6.5 | 665.2 (-157.4 [-164.0, -150.6]) | 336 / 165 | 0.855 (-0.03 [-0.07, -0.01]) | 0.817 (-0.02 [-0.05, -0.01]) | 416/494 (418) |
| alpha_0.7 | +0.59 [+0.50, +0.71] | +0.54 [+0.46, +0.63] | +1.39 [+1.32, +1.46] | 0.633 | 159 | 6.9 | 518.9 (-303.7 [-317.6, -289.8]) | 277 / 136 | 0.812 (-0.07 [-0.17, -0.02]) | 0.794 (-0.05 [-0.09, -0.02]) | 324/494 (336) |
| alpha_0.6 | +0.71 [+0.56, +0.88] | +0.68 [+0.56, +0.81] | +1.86 [+1.77, +1.96] | 0.675 | 230 | 7.2 | 427.7 (-394.9 [-413.0, -376.5]) | 237 / 117 | 0.791 (-0.09 [-0.21, -0.04]) | 0.760 (-0.08 [-0.14, -0.04]) | 281/494 (284) |
| alpha_0.5 | +0.80 [+0.58, +1.03] | +0.82 [+0.64, +1.03] | +2.28 [+2.15, +2.40] | 0.721 | 478 | 7.5 | 341.6 (-481.0 [-503.5, -458.4]) | 198 / 97 | 0.773 (-0.11 [-0.24, -0.05]) | 0.730 (-0.11 [-0.19, -0.05]) | 240/494 (235) |
| nb_g0.0 | +0.56 [+0.42, +0.69] | +0.64 [+0.49, +0.79] | +0.77 [+0.67, +0.87] | 0.591 | 115 | 6.5 | 630.0 (-192.6 [-208.2, -176.7]) | 389 / 201 | 0.823 (-0.06 [-0.17, -0.01]) | 0.819 (-0.02 [-0.05, -0.00]) | 419/494 (424) |
| nb_g0.9 | +0.74 [+0.54, +0.93] | +0.92 [+0.67, +1.13] | +1.02 [+0.85, +1.18] | 0.619 | 124 | 6.6 | 524.9 (-297.6 [-330.8, -261.6]) | 365 / 141 | 0.803 (-0.08 [-0.21, -0.02]) | 0.799 (-0.04 [-0.08, -0.02]) | 402/494 (417) |
| lag_pf | +0.02 [+0.01, +0.02] | +0.01 [-0.00, +0.02] | +0.04 [+0.03, +0.05] | 0.539 | 97 | 6.5 | 814.1 (-8.5 [-9.6, -7.3]) | 390 / 201 | 0.878 (-0.01 [-0.02, -0.00]) | 0.838 (-0.00 [-0.01, -0.00]) | 485/494 (489) |
| lag_exp10 | +0.13 [+0.08, +0.18] | +0.04 [-0.04, +0.11] | +0.45 [+0.37, +0.52] | 0.552 | 106 | 6.8 | 728.6 (-94.0 [-106.7, -81.2]) | 298 / 267 | 0.832 (-0.05 [-0.13, -0.01]) | 0.811 (-0.03 [-0.05, -0.01]) | 407/494 (437) |
| nocount | +0.75 [+0.55, +0.94] | +0.92 [+0.67, +1.15] | +1.01 [+0.86, +1.18] | 0.619 | 124 | 6.6 | 522.4 (-300.2 [-331.1, -267.3]) | 365 / 141 | 0.790 (-0.09 [-0.23, -0.03]) | 0.800 (-0.04 [-0.08, -0.01]) | 406/494 (388) |
| nb_g0.9+lag_pf | +0.76 [+0.56, +0.94] | +0.93 [+0.70, +1.14] | +1.08 [+0.92, +1.24] | 0.621 | 124 | 6.6 | 517.2 (-305.3 [-334.8, -272.1]) | 359 / 148 | 0.801 (-0.08 [-0.21, -0.02]) | 0.791 (-0.05 [-0.09, -0.02]) | 399/494 (423) |
| nb_g0.9+lag_exp10 | +0.77 [+0.57, +0.98] | +0.85 [+0.62, +1.07] | +1.56 [+1.41, +1.73] | 0.641 | 150 | 7.2 | 446.8 (-375.8 [-408.9, -340.9]) | 267 / 214 | 0.776 (-0.11 [-0.25, -0.04]) | 0.680 (-0.16 [-0.24, -0.11]) | 318/494 (351) |

base: causal logp -6.650 gap 3.66; acausal logp -6.840 gap 4.53; base check vs package: causal 4.482269287109375e-05, acausal 4.3451786041259766e-05; ripple rows 597, hi-pop still rows 3040
gaps (causal / acausal): base 3.66/4.53; alpha_0.85 3.02/4.00; alpha_0.7 2.35/3.38; alpha_0.6 1.88/2.88; alpha_0.5 1.39/2.31; nb_g0.0 2.63/3.42; nb_g0.9 2.34/3.03; lag_pf 3.63/4.51; lag_exp10 3.39/4.40; nocount 2.33/3.03; nb_g0.9+lag_pf 2.30/3.01; nb_g0.9+lag_exp10 2.11/2.92
followers with rho>0: 0.101 of spikes, mean pi 0.10; rho median over shanks: 1-2: 0.00, 3-4: 0.00, 5-6: 0.16, 7-9: 0.00, 10-13: 0.00, 14-19: 0.00, 20-29: 0.00

### rs58_06_r3__thr60_pca16_probe_f4  (alpha chosen on training span: acausal None, causal None)
NB fits: g=0.0: a=3.64, b=3.65, train LL/row +0.2383 vs Poisson; g=0.9: a=2.45, b=2.46, train LL/row +0.3304 vs Poisson

| variant | Δ logp NL causal | Δ logp NL acausal | Δ logp marg | cov95 | med HPD95 cm² | MAP err cm | info/s (Δ) | Local run / still per s | P(NL) ripple (Δ) | P(NL) still hi-pop (Δ) | events kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.528 | 115 | 7.4 | 749.6 (+0.0 [+0.0, +0.0]) | -385 / -2441 | 0.863 (+0.00 [+0.00, +0.00]) | 0.816 (+0.00 [+0.00, +0.00]) | 657/657 (657) |
| alpha_0.85 | +0.30 [+0.26, +0.35] | +0.27 [+0.23, +0.32] | +0.73 [+0.69, +0.77] | 0.573 | 133 | 7.4 | 601.6 (-148.0 [-153.9, -141.4]) | -327 / -2075 | 0.817 (-0.05 [-0.09, -0.02]) | 0.755 (-0.06 [-0.10, -0.03]) | 555/657 (556) |
| alpha_0.7 | +0.52 [+0.42, +0.62] | +0.47 [+0.40, +0.54] | +1.44 [+1.37, +1.51] | 0.624 | 195 | 7.7 | 465.8 (-283.8 [-296.1, -270.9]) | -269 / -1709 | 0.786 (-0.08 [-0.15, -0.03]) | 0.674 (-0.14 [-0.24, -0.05]) | 454/657 (443) |
| alpha_0.6 | +0.62 [+0.49, +0.75] | +0.55 [+0.45, +0.66] | +1.88 [+1.78, +1.98] | 0.666 | 301 | 8.1 | 382.0 (-367.6 [-384.5, -348.4]) | -231 / -1465 | 0.765 (-0.10 [-0.17, -0.05]) | 0.632 (-0.18 [-0.28, -0.07]) | 389/657 (371) |
| alpha_0.5 | +0.68 [+0.50, +0.83] | +0.63 [+0.50, +0.76] | +2.32 [+2.18, +2.47] | 0.712 | 672 | 8.5 | 303.6 (-446.0 [-468.1, -422.6]) | -192 / -1220 | 0.755 (-0.11 [-0.19, -0.05]) | 0.575 (-0.24 [-0.36, -0.11]) | 333/657 (311) |
| nb_g0.0 | +0.53 [+0.39, +0.71] | +0.68 [+0.50, +0.87] | +0.78 [+0.67, +0.92] | 0.597 | 133 | 7.1 | 569.8 (-179.8 [-199.4, -161.3]) | 361 / 183 | 0.822 (-0.04 [-0.07, -0.02]) | 0.751 (-0.06 [-0.12, -0.02]) | 576/657 (543) |
| nb_g0.9 | +0.77 [+0.54, +1.03] | +1.01 [+0.75, +1.33] | +1.03 [+0.86, +1.28] | 0.639 | 141 | 7.0 | 470.5 (-279.1 [-322.1, -239.1]) | 353 / 155 | 0.806 (-0.06 [-0.11, -0.00]) | 0.733 (-0.08 [-0.14, -0.03]) | 547/657 (554) |
| lag_pf | +0.01 [+0.00, +0.01] | -0.00 [-0.01, +0.01] | +0.04 [+0.03, +0.04] | 0.528 | 115 | 7.4 | 741.6 (-8.0 [-9.1, -6.8]) | -392 / -2435 | 0.857 (-0.01 [-0.01, -0.00]) | 0.815 (-0.00 [-0.00, +0.00]) | 646/657 (647) |
| lag_exp10 | -0.01 [-0.05, +0.03] | -0.12 [-0.20, -0.04] | +0.30 [+0.23, +0.38] | 0.530 | 124 | 7.8 | 654.7 (-94.9 [-106.3, -82.5]) | -513 / -2398 | 0.807 (-0.06 [-0.11, -0.02]) | 0.801 (-0.02 [-0.03, +0.00]) | 578/657 (603) |
| nocount | +0.79 [+0.57, +1.05] | +1.03 [+0.75, +1.32] | +1.03 [+0.85, +1.26] | 0.641 | 141 | 7.0 | 468.0 (-281.6 [-320.5, -238.4]) | 353 / 154 | 0.787 (-0.08 [-0.14, -0.01]) | 0.728 (-0.09 [-0.14, -0.04]) | 549/657 (477) |
| nb_g0.9+lag_pf | +0.78 [+0.55, +1.03] | +1.01 [+0.73, +1.29] | +1.07 [+0.90, +1.31] | 0.640 | 150 | 7.0 | 463.2 (-286.4 [-325.3, -248.3]) | 345 / 161 | 0.804 (-0.06 [-0.12, -0.01]) | 0.730 (-0.09 [-0.13, -0.04]) | 540/657 (536) |
| nb_g0.9+lag_exp10 | +0.70 [+0.49, +0.94] | +0.83 [+0.60, +1.07] | +1.33 [+1.19, +1.51] | 0.642 | 168 | 7.6 | 388.1 (-361.5 [-398.5, -322.4]) | 224 / 198 | 0.776 (-0.09 [-0.15, -0.03]) | 0.698 (-0.12 [-0.18, -0.07]) | 462/657 (463) |

base: causal logp -9.369 gap 6.26; acausal logp -9.532 gap 7.09; base check vs package: causal 4.780292510986328e-05, acausal 4.902482032775879e-05; ripple rows 432, hi-pop still rows 3154
gaps (causal / acausal): base 6.26/7.09; alpha_0.85 5.67/6.63; alpha_0.7 5.06/6.08; alpha_0.6 4.64/5.67; alpha_0.5 4.20/5.19; nb_g0.0 2.57/3.31; nb_g0.9 2.18/2.81; lag_pf 6.24/7.08; lag_exp10 6.15/7.14; nocount 2.17/2.79; nb_g0.9+lag_pf 2.16/2.81; nb_g0.9+lag_exp10 2.10/2.87
followers with rho>0: 0.101 of spikes, mean pi 0.10; rho median over shanks: 1-2: 0.00, 3-4: 0.00, 5-6: 0.16, 7-9: 0.00, 10-13: 0.00, 14-19: 0.00, 20-29: 0.01

### sfa03_0904_08_r4_ca1__thr60_pca16_probe_f0  (alpha chosen on training span: acausal 0.6, causal 0.6)
NB fits: g=0.0: a=1.89, b=1.89, train LL/row +0.2640 vs Poisson; g=0.7: a=1.52, b=1.53, train LL/row +0.3744 vs Poisson; g=0.8: a=1.74, b=1.74, train LL/row +0.3537 vs Poisson; g=0.9: a=2.22, b=2.22, train LL/row +0.3033 vs Poisson; g=0.96: a=3.15, b=3.17, train LL/row +0.2265 vs Poisson; g=0.98: a=4.37, b=4.43, train LL/row +0.1757 vs Poisson

| variant | Δ logp NL causal | Δ logp NL acausal | Δ logp marg | cov95 | med HPD95 cm² | MAP err cm | info/s (Δ) | Local run / still per s | P(NL) ripple (Δ) | P(NL) still hi-pop (Δ) | events kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.680 | 220 | 8.1 | 427.2 (+0.0 [+0.0, +0.0]) | 410 / 18 | 0.931 (+0.00 [+0.00, +0.00]) | 0.903 (+0.00 [+0.00, +0.00]) | 650/650 (650) |
| alpha_0.95 | +0.10 [+0.09, +0.11] | +0.11 [+0.10, +0.13] | +0.20 [+0.19, +0.22] | 0.695 | 229 | 7.9 | 394.0 (-33.2 [-37.6, -28.9]) | 389 / 17 | 0.926 (-0.01 [-0.01, -0.00]) | 0.894 (-0.01 [-0.02, -0.00]) | 596/650 (599) |
| alpha_0.85 | +0.27 [+0.23, +0.31] | +0.31 [+0.26, +0.35] | +0.62 [+0.58, +0.66] | 0.726 | 264 | 7.7 | 331.7 (-95.5 [-111.9, -82.7]) | 348 / 15 | 0.912 (-0.02 [-0.04, -0.00]) | 0.874 (-0.03 [-0.04, -0.02]) | 524/650 (541) |
| alpha_0.7 | +0.44 [+0.35, +0.52] | +0.52 [+0.43, +0.60] | +1.28 [+1.19, +1.35] | 0.778 | 387 | 7.7 | 248.3 (-178.9 [-208.7, -155.2]) | 287 / 13 | 0.894 (-0.04 [-0.08, -0.01]) | 0.834 (-0.07 [-0.10, -0.05]) | 399/650 (423) |
| alpha_0.6 | +0.48 [+0.36, +0.60] | +0.59 [+0.48, +0.72] | +1.69 [+1.59, +1.80] | 0.816 | 668 | 7.9 | 199.1 (-228.1 [-266.7, -195.8]) | 246 / 11 | 0.884 (-0.05 [-0.09, -0.02]) | 0.796 (-0.11 [-0.14, -0.08]) | 328/650 (348) |
| alpha_0.5 | +0.49 [+0.35, +0.63] | +0.62 [+0.47, +0.76] | +2.06 [+1.92, +2.21] | 0.854 | 1459 | 8.1 | 154.6 (-272.6 [-321.8, -233.9]) | 205 / 9 | 0.877 (-0.05 [-0.10, -0.02]) | 0.754 (-0.15 [-0.19, -0.11]) | 253/650 (269) |
| alpha_0.4 | +0.45 [+0.29, +0.62] | +0.60 [+0.43, +0.77] | +2.37 [+2.19, +2.54] | 0.895 | 2426 | 8.3 | 114.6 (-312.7 [-367.2, -264.7]) | 164 / 7 | 0.872 (-0.06 [-0.11, -0.02]) | 0.706 (-0.20 [-0.25, -0.15]) | 198/650 (214) |
| nb_g0.0 | +0.24 [+0.20, +0.27] | +0.30 [+0.26, +0.35] | +0.44 [+0.37, +0.51] | 0.731 | 255 | 7.8 | 349.0 (-78.2 [-96.1, -59.9]) | 356 / 24 | 0.925 (-0.01 [-0.02, +0.00]) | 0.889 (-0.01 [-0.03, -0.00]) | 560/650 (574) |
| nb_g0.7 | +0.28 [+0.22, +0.34] | +0.37 [+0.30, +0.43] | +0.40 [+0.30, +0.50] | 0.737 | 255 | 7.8 | 334.9 (-92.3 [-119.1, -67.6]) | 326 / 26 | 0.935 (+0.00 [-0.01, +0.02]) | 0.892 (-0.01 [-0.04, +0.01]) | 576/650 (653) |
| nb_g0.8 | +0.28 [+0.22, +0.34] | +0.36 [+0.31, +0.43] | +0.41 [+0.31, +0.51] | 0.737 | 255 | 7.8 | 334.5 (-92.7 [-123.0, -68.4]) | 325 / 26 | 0.935 (+0.00 [-0.02, +0.02]) | 0.891 (-0.01 [-0.04, +0.01]) | 575/650 (663) |
| nb_g0.9 | +0.28 [+0.22, +0.33] | +0.36 [+0.29, +0.42] | +0.41 [+0.30, +0.51] | 0.738 | 255 | 7.9 | 334.1 (-93.1 [-122.6, -68.4]) | 325 / 26 | 0.935 (+0.00 [-0.01, +0.02]) | 0.887 (-0.02 [-0.04, +0.00]) | 573/650 (698) |
| nb_g0.96 | +0.27 [+0.21, +0.33] | +0.36 [+0.30, +0.42] | +0.42 [+0.32, +0.53] | 0.738 | 255 | 7.9 | 333.7 (-93.5 [-122.3, -69.2]) | 324 / 26 | 0.935 (+0.00 [-0.01, +0.02]) | 0.887 (-0.02 [-0.04, +0.00]) | 573/650 (722) |
| nb_g0.98 | +0.27 [+0.21, +0.33] | +0.36 [+0.29, +0.42] | +0.42 [+0.32, +0.53] | 0.738 | 255 | 7.9 | 333.4 (-93.8 [-122.5, -70.0]) | 324 / 26 | 0.936 (+0.00 [-0.01, +0.02]) | 0.889 (-0.01 [-0.04, +0.01]) | 570/650 (713) |
| lag_pf | +0.21 [+0.18, +0.25] | +0.22 [+0.17, +0.26] | +0.52 [+0.47, +0.56] | 0.703 | 237 | 7.8 | 355.9 (-71.3 [-83.1, -60.5]) | 387 / 50 | 0.907 (-0.02 [-0.06, -0.00]) | 0.861 (-0.04 [-0.06, -0.03]) | 546/650 (577) |
| lag_q | +0.04 [+0.03, +0.06] | +0.04 [+0.03, +0.06] | +0.08 [+0.06, +0.09] | 0.682 | 220 | 8.0 | 452.6 (+25.4 [+21.5, +29.7]) | 472 / 47 | 0.930 (-0.00 [-0.00, -0.00]) | 0.900 (-0.00 [-0.01, -0.00]) | 636/650 (638) |
| lag_exp10 | +0.24 [+0.19, +0.29] | +0.25 [+0.19, +0.30] | +0.60 [+0.54, +0.66] | 0.707 | 237 | 7.9 | 343.3 (-83.9 [-99.5, -70.6]) | 374 / 53 | 0.905 (-0.03 [-0.05, -0.01]) | 0.860 (-0.04 [-0.06, -0.03]) | 540/650 (575) |
| nb_state_g0 | +0.20 [+0.16, +0.25] | +0.26 [+0.21, +0.30] | +0.55 [+0.48, +0.62] | 0.725 | 264 | 8.0 | 344.3 (-82.9 [-103.2, -64.7]) | 344 / 24 | 0.928 (-0.00 [-0.02, +0.01]) | 0.893 (-0.01 [-0.03, +0.00]) | 559/650 (607) |
| nocount | +0.28 [+0.22, +0.34] | +0.37 [+0.30, +0.43] | +0.41 [+0.29, +0.53] | 0.737 | 255 | 7.8 | 331.7 (-95.5 [-124.4, -69.9]) | 324 / 26 | 0.918 (-0.01 [-0.03, +0.01]) | 0.891 (-0.01 [-0.04, +0.01]) | 578/650 (676) |
| nb_g0.0+lag_pf | +0.40 [+0.33, +0.47] | +0.48 [+0.40, +0.55] | +1.10 [+0.98, +1.20] | 0.757 | 308 | 7.8 | 282.3 (-144.9 [-176.8, -118.2]) | 333 / 56 | 0.900 (-0.03 [-0.06, -0.01]) | 0.816 (-0.09 [-0.13, -0.05]) | 463/650 (489) |
| nb_g0.0+lag_exp10 | +0.41 [+0.33, +0.49] | +0.49 [+0.41, +0.58] | +1.20 [+1.08, +1.32] | 0.763 | 325 | 7.9 | 271.5 (-155.7 [-192.7, -127.8]) | 320 / 59 | 0.896 (-0.04 [-0.07, -0.01]) | 0.812 (-0.09 [-0.14, -0.06]) | 452/650 (476) |
| nb_g0.7+lag_pf | +0.44 [+0.35, +0.52] | +0.55 [+0.46, +0.64] | +1.15 [+1.00, +1.29] | 0.769 | 316 | 7.8 | 266.1 (-161.1 [-196.2, -130.3]) | 303 / 58 | 0.902 (-0.03 [-0.06, -0.01]) | 0.812 (-0.09 [-0.14, -0.05]) | 481/650 (527) |
| nb_g0.7+lag_exp10 | +0.44 [+0.35, +0.53] | +0.56 [+0.46, +0.67] | +1.26 [+1.10, +1.41] | 0.775 | 343 | 7.9 | 256.3 (-170.9 [-212.6, -134.5]) | 290 / 61 | 0.900 (-0.03 [-0.06, -0.01]) | 0.805 (-0.10 [-0.16, -0.05]) | 471/650 (528) |

base: causal logp -6.940 gap 3.25; acausal logp -6.772 gap 3.78; base check vs package: causal 3.0219554901123047e-05, acausal 3.0368566513061523e-05; ripple rows 557, hi-pop still rows 4600
gaps (causal / acausal): base 3.25/3.78; alpha_0.95 3.05/3.60; alpha_0.85 2.69/3.25; alpha_0.7 1.27/1.90; alpha_0.6 0.78/1.27; alpha_0.5 0.44/0.85; alpha_0.4 0.13/0.43; nb_g0.0 1.69/2.16; nb_g0.7 1.60/2.05; nb_g0.8 1.60/2.05; nb_g0.9 1.60/2.05; nb_g0.96 1.60/2.05; nb_g0.98 1.60/2.05; lag_pf 2.86/3.43; lag_q 3.17/3.72; lag_exp10 2.81/3.38; nb_state_g0 1.72/2.21; nocount 1.60/2.04; nb_g0.0+lag_pf 1.31/1.79; nb_g0.0+lag_exp10 1.27/1.76; nb_g0.7+lag_pf 1.24/1.69; nb_g0.7+lag_exp10 1.20/1.64
training span (in-sample) acausal logp: base -5.543, alpha_0.95 -5.480, alpha_0.85 -5.369, alpha_0.7 -4.982, alpha_0.6 -4.767, alpha_0.5 -4.781, alpha_0.4 -4.825
followers with rho>0: 0.193 of spikes, mean pi 0.48; rho median over shanks: 1-2: 0.84, 3-4: 1.04, 5-6: 2.08, 7-9: 1.10, 10-13: 0.48, 14-19: 0.15, 20-29: 0.00

### sfa03_0904_08_r4_ca1__thr60_pca16_probe_f2  (alpha chosen on training span: acausal None, causal None)
NB fits: g=0.0: a=1.95, b=1.95, train LL/row +0.2536 vs Poisson; g=0.9: a=2.22, b=2.23, train LL/row +0.2941 vs Poisson

| variant | Δ logp NL causal | Δ logp NL acausal | Δ logp marg | cov95 | med HPD95 cm² | MAP err cm | info/s (Δ) | Local run / still per s | P(NL) ripple (Δ) | P(NL) still hi-pop (Δ) | events kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.680 | 255 | 8.1 | 315.9 (+0.0 [+0.0, +0.0]) | 241 / 7 | 0.961 (+0.00 [+0.00, +0.00]) | 0.963 (+0.00 [+0.00, +0.00]) | 848/848 (848) |
| alpha_0.85 | +0.16 [+0.12, +0.21] | +0.19 [+0.14, +0.24] | +0.60 [+0.54, +0.65] | 0.717 | 334 | 7.9 | 236.2 (-79.7 [-88.5, -71.5]) | 205 / 6 | 0.945 (-0.02 [-0.03, -0.01]) | 0.950 (-0.01 [-0.02, -0.01]) | 723/848 (724) |
| alpha_0.7 | +0.23 [+0.14, +0.31] | +0.25 [+0.16, +0.33] | +1.19 [+1.08, +1.31] | 0.755 | 536 | 8.2 | 168.4 (-147.5 [-164.6, -132.2]) | 169 / 5 | 0.927 (-0.03 [-0.05, -0.02]) | 0.927 (-0.04 [-0.05, -0.03]) | 593/848 (570) |
| alpha_0.6 | +0.21 [+0.10, +0.33] | +0.18 [+0.02, +0.32] | +1.52 [+1.35, +1.67] | 0.777 | 905 | 8.7 | 130.1 (-185.8 [-208.4, -165.6]) | 145 / 4 | 0.910 (-0.05 [-0.08, -0.03]) | 0.909 (-0.05 [-0.07, -0.04]) | 513/848 (451) |
| alpha_0.5 | +0.17 [+0.03, +0.33] | +0.10 [-0.11, +0.29] | +1.82 [+1.58, +2.02] | 0.805 | 1670 | 9.6 | 96.9 (-219.0 [-246.3, -192.9]) | 120 / 4 | 0.890 (-0.07 [-0.12, -0.04]) | 0.879 (-0.08 [-0.12, -0.06]) | 441/848 (345) |
| nb_g0.0 | +0.28 [+0.12, +0.53] | +0.42 [+0.24, +0.69] | +0.53 [+0.45, +0.63] | 0.746 | 378 | 7.9 | 256.6 (-59.3 [-72.4, -47.7]) | 239 / 31 | 0.945 (-0.02 [-0.04, -0.00]) | 0.965 (+0.00 [-0.01, +0.01]) | 757/848 (715) |
| nb_g0.9 | +0.32 [+0.08, +0.64] | +0.50 [+0.22, +0.86] | +0.55 [+0.42, +0.73] | 0.772 | 440 | 8.3 | 251.8 (-64.1 [-82.6, -45.7]) | 235 / 41 | 0.940 (-0.02 [-0.05, +0.00]) | 0.962 (-0.00 [-0.01, +0.01]) | 751/848 (757) |
| lag_pf | +0.06 [+0.03, +0.10] | -0.02 [-0.08, +0.03] | +0.43 [+0.38, +0.48] | 0.683 | 281 | 8.4 | 248.5 (-67.4 [-77.8, -57.9]) | 215 / 16 | 0.946 (-0.02 [-0.03, -0.01]) | 0.946 (-0.02 [-0.03, -0.01]) | 736/848 (751) |
| lag_exp10 | +0.08 [+0.05, +0.12] | +0.01 [-0.04, +0.07] | +0.46 [+0.41, +0.51] | 0.687 | 290 | 8.4 | 246.9 (-69.0 [-80.2, -58.7]) | 212 / 18 | 0.944 (-0.02 [-0.03, -0.01]) | 0.946 (-0.02 [-0.02, -0.01]) | 736/848 (756) |
| nocount | +0.33 [+0.10, +0.67] | +0.51 [+0.21, +0.90] | +0.55 [+0.41, +0.72] | 0.773 | 431 | 8.3 | 248.0 (-67.9 [-88.5, -48.7]) | 235 / 41 | 0.910 (-0.05 [-0.09, -0.01]) | 0.962 (-0.00 [-0.01, +0.01]) | 761/848 (662) |
| nb_g0.9+lag_pf | +0.31 [+0.06, +0.64] | +0.41 [+0.14, +0.81] | +1.18 [+1.04, +1.34] | 0.785 | 756 | 9.2 | 188.4 (-127.5 [-151.9, -104.0]) | 209 / 50 | 0.906 (-0.05 [-0.12, -0.01]) | 0.896 (-0.07 [-0.12, -0.04]) | 633/848 (606) |
| nb_g0.9+lag_exp10 | +0.31 [+0.06, +0.62] | +0.42 [+0.14, +0.79] | +1.20 [+1.04, +1.36] | 0.786 | 791 | 9.4 | 189.1 (-126.8 [-150.6, -103.6]) | 206 / 52 | 0.899 (-0.06 [-0.13, -0.02]) | 0.889 (-0.07 [-0.13, -0.05]) | 630/848 (608) |

base: causal logp -5.784 gap 1.95; acausal logp -5.698 gap 2.59; base check vs package: causal 7.155537605285645e-05, acausal 4.118680953979492e-05; ripple rows 891, hi-pop still rows 5671
gaps (causal / acausal): base 1.95/2.59; alpha_0.85 1.47/2.15; alpha_0.7 1.03/1.75; alpha_0.6 0.79/1.55; alpha_0.5 0.55/1.30; nb_g0.0 1.29/1.80; nb_g0.9 1.18/1.62; lag_pf 1.76/2.52; lag_exp10 1.73/2.48; nocount 1.17/1.61; nb_g0.9+lag_pf 0.99/1.50; nb_g0.9+lag_exp10 0.98/1.48
followers with rho>0: 0.194 of spikes, mean pi 0.54; rho median over shanks: 1-2: 1.11, 3-4: 1.11, 5-6: 2.13, 7-9: 1.08, 10-13: 0.46, 14-19: 0.15, 20-29: 0.00

### sfa03_0904_08_r4_ca1__thr60_pca16_probe_f4  (alpha chosen on training span: acausal None, causal None)
NB fits: g=0.0: a=1.95, b=1.95, train LL/row +0.2545 vs Poisson; g=0.9: a=2.23, b=2.24, train LL/row +0.2961 vs Poisson

| variant | Δ logp NL causal | Δ logp NL acausal | Δ logp marg | cov95 | med HPD95 cm² | MAP err cm | info/s (Δ) | Local run / still per s | P(NL) ripple (Δ) | P(NL) still hi-pop (Δ) | events kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.643 | 404 | 11.5 | 346.4 (+0.0 [+0.0, +0.0]) | 184 / 78 | 0.895 (+0.00 [+0.00, +0.00]) | 0.946 (+0.00 [+0.00, +0.00]) | 826/826 (826) |
| alpha_0.85 | +0.29 [+0.25, +0.32] | +0.30 [+0.27, +0.34] | +0.61 [+0.55, +0.67] | 0.682 | 431 | 10.6 | 258.6 (-87.8 [-99.3, -75.9]) | 156 / 66 | 0.872 (-0.02 [-0.04, -0.01]) | 0.929 (-0.02 [-0.02, -0.01]) | 678/826 (679) |
| alpha_0.7 | +0.48 [+0.39, +0.56] | +0.52 [+0.44, +0.60] | +1.30 [+1.18, +1.41] | 0.722 | 580 | 10.6 | 184.7 (-161.7 [-184.7, -139.7]) | 129 / 54 | 0.845 (-0.05 [-0.09, -0.03]) | 0.902 (-0.04 [-0.07, -0.03]) | 512/826 (530) |
| alpha_0.6 | +0.54 [+0.41, +0.68] | +0.59 [+0.45, +0.74] | +1.74 [+1.56, +1.91] | 0.750 | 861 | 11.0 | 142.9 (-203.4 [-229.7, -175.8]) | 110 / 47 | 0.803 (-0.09 [-0.17, -0.05]) | 0.872 (-0.07 [-0.11, -0.04]) | 424/826 (434) |
| alpha_0.5 | +0.57 [+0.42, +0.75] | +0.61 [+0.44, +0.81] | +2.14 [+1.91, +2.37] | 0.780 | 1406 | 11.7 | 107.0 (-239.4 [-271.7, -207.6]) | 92 / 39 | 0.761 (-0.13 [-0.24, -0.07]) | 0.826 (-0.12 [-0.18, -0.08]) | 341/826 (340) |
| nb_g0.0 | +0.25 [+0.18, +0.32] | +0.32 [+0.23, +0.41] | +0.54 [+0.47, +0.62] | 0.699 | 571 | 11.4 | 266.9 (-79.4 [-98.6, -61.5]) | 159 / 84 | 0.865 (-0.03 [-0.05, -0.01]) | 0.932 (-0.01 [-0.03, -0.00]) | 713/826 (679) |
| nb_g0.9 | +0.27 [+0.16, +0.39] | +0.35 [+0.20, +0.50] | +0.62 [+0.50, +0.74] | 0.717 | 721 | 12.3 | 249.7 (-96.6 [-122.5, -70.5]) | 147 / 88 | 0.863 (-0.03 [-0.07, +0.01]) | 0.909 (-0.04 [-0.06, -0.02]) | 698/826 (686) |
| lag_pf | +0.23 [+0.18, +0.28] | +0.19 [+0.10, +0.25] | +0.56 [+0.50, +0.61] | 0.656 | 369 | 11.0 | 273.2 (-73.1 [-85.5, -61.6]) | 181 / 88 | 0.868 (-0.03 [-0.05, -0.01]) | 0.927 (-0.02 [-0.03, -0.01]) | 670/826 (697) |
| lag_exp10 | +0.25 [+0.20, +0.29] | +0.22 [+0.15, +0.28] | +0.60 [+0.54, +0.65] | 0.660 | 378 | 10.9 | 269.5 (-76.8 [-91.1, -64.6]) | 180 / 92 | 0.864 (-0.03 [-0.06, -0.02]) | 0.923 (-0.02 [-0.03, -0.01]) | 669/826 (698) |
| nocount | +0.28 [+0.16, +0.40] | +0.35 [+0.20, +0.51] | +0.61 [+0.47, +0.72] | 0.717 | 712 | 12.3 | 247.0 (-99.3 [-126.8, -70.4]) | 147 / 88 | 0.827 (-0.07 [-0.11, -0.01]) | 0.908 (-0.04 [-0.07, -0.01]) | 715/826 (643) |
| nb_g0.9+lag_pf | +0.42 [+0.27, +0.58] | +0.44 [+0.25, +0.63] | +1.42 [+1.26, +1.59] | 0.730 | 712 | 12.5 | 190.1 (-156.2 [-189.5, -123.3]) | 144 / 98 | 0.759 (-0.14 [-0.25, -0.04]) | 0.794 (-0.15 [-0.22, -0.09]) | 541/826 (540) |
| nb_g0.9+lag_exp10 | +0.43 [+0.27, +0.57] | +0.43 [+0.25, +0.62] | +1.46 [+1.28, +1.64] | 0.726 | 686 | 12.8 | 190.2 (-156.2 [-193.0, -124.3]) | 143 / 102 | 0.736 (-0.16 [-0.29, -0.05]) | 0.780 (-0.17 [-0.24, -0.10]) | 548/826 (544) |

base: causal logp -6.186 gap 2.27; acausal logp -6.189 gap 2.90; base check vs package: causal 2.771615982055664e-05, acausal 2.3424625396728516e-05; ripple rows 505, hi-pop still rows 4619
gaps (causal / acausal): base 2.27/2.90; alpha_0.85 1.76/2.45; alpha_0.7 1.26/2.00; alpha_0.6 0.95/1.68; alpha_0.5 0.65/1.38; nb_g0.0 1.80/2.37; nb_g0.9 1.70/2.24; lag_pf 1.91/2.66; lag_exp10 1.89/2.62; nocount 1.71/2.24; nb_g0.9+lag_pf 1.39/2.05; nb_g0.9+lag_exp10 1.38/2.07
followers with rho>0: 0.197 of spikes, mean pi 0.52; rho median over shanks: 1-2: 0.99, 3-4: 1.08, 5-6: 2.07, 7-9: 1.07, 10-13: 0.47, 14-19: 0.15, 20-29: 0.00

### rs58_06_r3__thr100_pca16_probe_f0  (alpha chosen on training span: acausal 1.0, causal 1.0)
NB fits: g=0.0: a=4.23, b=4.23, train LL/row +0.0278 vs Poisson; g=0.9: a=1.68, b=1.70, train LL/row +0.1127 vs Poisson

| variant | Δ logp NL causal | Δ logp NL acausal | Δ logp marg | cov95 | med HPD95 cm² | MAP err cm | info/s (Δ) | Local run / still per s | P(NL) ripple (Δ) | P(NL) still hi-pop (Δ) | events kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.750 | 230 | 6.9 | 241.1 (+0.0 [+0.0, +0.0]) | 313 / -18 | 0.706 (+0.00 [+0.00, +0.00]) | 0.811 (+0.00 [+0.00, +0.00]) | 422/422 (422) |
| nb_g0.9 | +0.07 [-0.01, +0.15] | +0.13 [+0.01, +0.28] | +0.19 [+0.12, +0.26] | 0.788 | 274 | 7.0 | 195.3 (-45.8 [-61.0, -29.2]) | 250 / -10 | 0.696 (-0.01 [-0.03, +0.01]) | 0.759 (-0.05 [-0.11, -0.01]) | 380/422 (302) |
| nbshank_g0.9 | -1.04 [-1.17, -0.91] | -1.32 [-1.59, -1.01] | +2.11 [+1.52, +2.73] | 0.870 | 3281 | 42.3 | 93.4 (-147.7 [-197.1, -108.2]) | 255 / -2 | 0.000 (-0.71 [-0.85, -0.48]) | 0.000 (-0.81 [-0.88, -0.72]) | 0/422 (0) |
| nb_g0.9+alpha_0.85 | +0.07 [-0.05, +0.19] | +0.16 [-0.01, +0.34] | +0.68 [+0.60, +0.77] | 0.825 | 486 | 7.3 | 152.2 (-88.9 [-106.4, -69.4]) | 213 / -8 | 0.668 (-0.04 [-0.08, -0.01]) | 0.685 (-0.13 [-0.19, -0.07]) | 325/422 (227) |
| nb_g0.9+alpha_0.7 | +0.02 [-0.13, +0.20] | +0.13 [-0.10, +0.36] | +1.11 [+0.93, +1.27] | 0.870 | 1663 | 7.7 | 114.2 (-126.9 [-148.4, -106.4]) | 175 / -7 | 0.629 (-0.08 [-0.13, -0.04]) | 0.604 (-0.21 [-0.30, -0.12]) | 260/422 (155) |

base: causal logp -5.056 gap 0.98; acausal logp -4.774 gap 1.56; base check vs package: causal 2.014636993408203e-05, acausal 1.6868114471435547e-05; ripple rows 581, hi-pop still rows 3925
gaps (causal / acausal): base 0.98/1.56; nb_g0.9 0.74/1.24; nbshank_g0.9 0.83/0.84; nb_g0.9+alpha_0.85 0.42/0.87; nb_g0.9+alpha_0.7 0.09/0.46
training span (in-sample) acausal logp: nb_g0.9 -4.445, nb_g0.9+alpha_0.95 -4.467, nb_g0.9+alpha_0.85 -4.515, nb_g0.9+alpha_0.7 -4.602, nb_g0.9+alpha_0.6 -4.673, nb_g0.9+alpha_0.5 -4.761
followers with rho>0: 0.037 of spikes, mean pi 0.19; rho median over shanks: 1-2: 0.00, 3-4: 0.05, 5-6: 0.14, 7-9: 0.00, 10-13: 0.00, 14-19: 0.00, 20-29: 0.00

### rs58_06_r3__thr60_pca16_probe_f0  (alpha chosen on training span: acausal 0.95, causal 0.85)
NB fits: g=0.0: a=3.62, b=3.63, train LL/row +0.2386 vs Poisson; g=0.7: a=1.74, b=1.76, train LL/row +0.4194 vs Poisson

| variant | Δ logp NL causal | Δ logp NL acausal | Δ logp marg | cov95 | med HPD95 cm² | MAP err cm | info/s (Δ) | Local run / still per s | P(NL) ripple (Δ) | P(NL) still hi-pop (Δ) | events kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.567 | 97 | 6.1 | 707.8 (+0.0 [+0.0, +0.0]) | 691 / -47 | 0.841 (+0.00 [+0.00, +0.00]) | 0.878 (+0.00 [+0.00, +0.00]) | 549/549 (549) |
| nb_g0.7 | +0.42 [+0.30, +0.53] | +0.57 [+0.39, +0.78] | +0.83 [+0.72, +0.94] | 0.641 | 115 | 6.1 | 449.4 (-258.4 [-289.4, -225.6]) | 465 / -23 | 0.761 (-0.08 [-0.18, -0.03]) | 0.809 (-0.07 [-0.11, -0.04]) | 439/549 (409) |
| nbshank_g0.7 | -0.73 [-0.95, -0.52] | -0.74 [-1.14, -0.30] | +4.01 [+3.32, +4.71] | 0.704 | 1680 | 39.3 | 191.1 (-516.7 [-680.7, -380.9]) | 538 / -16 | 0.000 (-0.84 [-0.93, -0.71]) | 0.000 (-0.88 [-0.93, -0.81]) | 0/549 (0) |
| nb_g0.7+alpha_0.95 | +0.50 [+0.37, +0.63] | +0.66 [+0.46, +0.85] | +1.06 [+0.96, +1.18] | 0.655 | 124 | 6.0 | 415.4 (-292.4 [-326.3, -257.5]) | 441 / -22 | 0.750 (-0.09 [-0.19, -0.03]) | 0.788 (-0.09 [-0.14, -0.05]) | 416/549 (377) |
| nb_g0.7+alpha_0.85 | +0.63 [+0.47, +0.79] | +0.79 [+0.56, +1.03] | +1.54 [+1.42, +1.66] | 0.686 | 141 | 6.1 | 351.3 (-356.5 [-391.4, -318.4]) | 395 / -20 | 0.723 (-0.12 [-0.24, -0.05]) | 0.754 (-0.12 [-0.18, -0.08]) | 356/549 (321) |
| nb_g0.7+alpha_0.7 | +0.73 [+0.48, +0.95] | +0.91 [+0.62, +1.24] | +2.18 [+2.02, +2.35] | 0.739 | 212 | 6.5 | 264.3 (-443.5 [-486.7, -396.6]) | 325 / -16 | 0.695 (-0.15 [-0.30, -0.06]) | 0.687 (-0.19 [-0.27, -0.12]) | 268/549 (238) |

base: causal logp -5.687 gap 2.71; acausal logp -5.689 gap 3.41; base check vs package: causal 6.896257400512695e-05, acausal 7.659196853637695e-05; ripple rows 581, hi-pop still rows 3806
gaps (causal / acausal): base 2.71/3.41; nb_g0.7 2.00/2.58; nbshank_g0.7 2.06/2.06; nb_g0.7+alpha_0.95 1.83/2.44; nb_g0.7+alpha_0.85 1.50/2.13; nb_g0.7+alpha_0.7 0.97/1.61
training span (in-sample) acausal logp: nb_g0.7 -4.169, nb_g0.7+alpha_0.95 -4.164, nb_g0.7+alpha_0.85 -4.168, nb_g0.7+alpha_0.7 -4.205, nb_g0.7+alpha_0.6 -4.249, nb_g0.7+alpha_0.5 -4.318
followers with rho>0: 0.100 of spikes, mean pi 0.10; rho median over shanks: 1-2: 0.00, 3-4: 0.00, 5-6: 0.16, 7-9: 0.00, 10-13: 0.00, 14-19: 0.00, 20-29: 0.00

### sfa03_0904_08_r4_ca1__thr60_pca16_probe_f0  (alpha chosen on training span: acausal 0.7, causal 0.7)
NB fits: g=0.0: a=1.89, b=1.89, train LL/row +0.2640 vs Poisson; g=0.7: a=1.52, b=1.53, train LL/row +0.3744 vs Poisson; g=0.9: a=2.22, b=2.22, train LL/row +0.3033 vs Poisson

| variant | Δ logp NL causal | Δ logp NL acausal | Δ logp marg | cov95 | med HPD95 cm² | MAP err cm | info/s (Δ) | Local run / still per s | P(NL) ripple (Δ) | P(NL) still hi-pop (Δ) | events kept |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | 0.680 | 220 | 8.1 | 427.2 (+0.0 [+0.0, +0.0]) | 410 / 18 | 0.931 (+0.00 [+0.00, +0.00]) | 0.903 (+0.00 [+0.00, +0.00]) | 650/650 (650) |
| nb_g0.7 | +0.28 [+0.22, +0.34] | +0.37 [+0.30, +0.42] | +0.40 [+0.30, +0.51] | 0.737 | 255 | 7.8 | 334.9 (-92.3 [-116.6, -68.6]) | 326 / 26 | 0.935 (+0.00 [-0.01, +0.02]) | 0.892 (-0.01 [-0.04, +0.01]) | 576/650 (653) |
| nbshank_g0.7 | -0.58 [-0.68, -0.47] | -0.77 [-0.91, -0.63] | +3.20 [+2.82, +3.62] | 0.795 | 2329 | 50.3 | 145.6 (-281.6 [-337.5, -233.8]) | 321 / 30 | 0.007 (-0.92 [-0.96, -0.88]) | 0.003 (-0.90 [-0.93, -0.87]) | 0/650 (0) |
| nb_g0.7+alpha_0.85 | +0.46 [+0.38, +0.54] | +0.58 [+0.49, +0.67] | +1.09 [+0.96, +1.21] | 0.779 | 325 | 7.7 | 257.2 (-170.1 [-209.7, -137.7]) | 277 / 22 | 0.920 (-0.01 [-0.03, +0.01]) | 0.845 (-0.06 [-0.10, -0.02]) | 482/650 (525) |
| nb_g0.7+alpha_0.7 | +0.53 [+0.41, +0.65] | +0.67 [+0.56, +0.81] | +1.71 [+1.56, +1.87] | 0.824 | 650 | 7.8 | 190.7 (-236.5 [-286.2, -195.8]) | 228 / 18 | 0.892 (-0.04 [-0.08, -0.01]) | 0.797 (-0.11 [-0.15, -0.06]) | 370/650 (403) |

base: causal logp -6.940 gap 3.25; acausal logp -6.772 gap 3.78; base check vs package: causal 3.0219554901123047e-05, acausal 3.0368566513061523e-05; ripple rows 557, hi-pop still rows 4600
gaps (causal / acausal): base 3.25/3.78; nb_g0.7 1.60/2.05; nbshank_g0.7 1.56/1.58; nb_g0.7+alpha_0.85 1.13/1.60; nb_g0.7+alpha_0.7 0.68/1.12
training span (in-sample) acausal logp: nb_g0.7 -4.957, nb_g0.7+alpha_0.95 -4.925, nb_g0.7+alpha_0.85 -4.880, nb_g0.7+alpha_0.7 -4.857, nb_g0.7+alpha_0.6 -4.865, nb_g0.7+alpha_0.5 -4.897
followers with rho>0: 0.193 of spikes, mean pi 0.48; rho median over shanks: 1-2: 0.84, 3-4: 1.04, 5-6: 2.08, 7-9: 1.10, 10-13: 0.48, 14-19: 0.15, 20-29: 0.00
```
