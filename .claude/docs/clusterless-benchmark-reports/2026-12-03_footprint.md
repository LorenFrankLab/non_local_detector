# footprint

Agent report recovered from the session transcript (agent `a8a698342e732e7c7`). Working folder: `/cumulus/edeno/lowocc/benchmark/priors/footprint/`. 1 message(s), 2026-12-03 15:35 to 2026-12-03 15:35 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-03 15:35 UTC)**

## Prior 4 (footprint) result: not promising for decoding

The physics shows up clearly in the fitted components, and a soft footprint prior on covariances gives a small, consistent mark-density gain. That gain does not reach position information.

The REPORT.md write was blocked for subagents, so the full report is below. Everything is in `/cumulus/edeno/lowocc/benchmark/priors/footprint/`: scripts in `src/`, results in `step1/`, `step2/`, `posthoc/`, `step3/`, and figures `fig1_footprint_examples.png`, `fig2_excess_capture.png`, `fig3_shrinkage.png`. Shared fits are in `fits/*_footprint.npz` with `fits_README.md`. No jobs are left running; the tmux session `prior_footprint` has ended. CPU only, ≤ 4 cores, nice 19.

**Tests built**
1. **Physics in fitted components.** Fold-0 probe pickles (RS58 and SFA03, thr100 and thr60 amp, all shanks). I fit footprint models to each component mean in the noise metric. Then I split each component's covariance above the measured noise into amplitude-scaling, depth-shift and footprint-derivative directions. Controls: a random subspace and the top eigenvectors.
2. **Mark density.** Mark-only EM, 20 iterations from the pickle's 64 components, on 8 shanks. I compared covariance rules on held-out fold-0 log p(m), paired against full covariance, plus joint tests. I also applied the same shrinkage post hoc to the pickles on all 25 shanks.
3. **Decoder.** Re-decoded the whole held-out fold with post-hoc shrunk covariances, using the checks agent's `decodelib`. The unmodified re-decode reproduces the pilot exactly: 215.42 and 124.45 nats/s.

**Step 1: the physics is there**
- **Monopole is wrong.** Its distance runs to the 1 µm bound; real footprints fall off much faster than 1/r.
- **A generalized decay fits well:** a(z) = s(1+((z−z0)/h)²)^(−g/2) + b.
  - Explained fraction of the mean on selected components: RS58 0.98 [0.94, 0.99], residual 0.57 of one spike's noise per contact. SFA03 0.88 [0.76, 0.95], residual 2.3. Monopole: 0.93 and 0.84.
  - Shape: g ≈ 5, h ≈ 37 µm (RS58) and 26 µm (SFA03).
  - a(d)/a(0) at 25 / 50 / 100 µm: 0.46 / 0.11 / 0.009 on RS58, 0.35 / 0.06 / 0.007 on SFA03.
  - SFA03's poorer fits are not propagation (the axonal agent checked). They include multi-peaked means and components peaking at the probe's end contact.
- **Covariance above noise**, fraction captured (RS58 / SFA03):
  - random 3-D (chance): 0.10 / 0.09
  - amplitude scaling: 0.34 / 0.28
  - depth shift: 0.11 / 0.11
  - scale + ∂z0 + ∂h: 0.58 / 0.48
  - plus ∂g: 0.64 / 0.52
  - top-3 eigenvectors (best possible): 0.73 / 0.75
  - The top eigenvector's |cos| with amplitude scaling is 0.86 / 0.67.
  - The depth-shift part is per-spike jitter, not drift: the drift agent measures rigid motion SD 0.07–0.6 µm.
- **The noise floor is right.** For components with ≥ 3000 effective spikes, the smallest unfloored eigenvalue is 0.95× (RS58) and 0.94× (SFA03) the expected sampling edge. So measured noise matches the marks, and flooring eigenvalues at it is not what makes components "too wide".

**Step 2: mark density, Δ nats/spike vs the package's full-covariance rule (shanks better / 8)**

| Covariance rule | Δ (shanks > 0) |
|---|---|
| No noise floor | −1.01 (0/8) |
| Factor analysis, rank 3 / rank 8 | −0.27 / −0.05 |
| Pure footprint structure: noise + scale + ∂z0 + ∂h | −0.66 (0/8) |
| Same, with free complement scale | −0.15 |
| **Full covariance shrunk toward footprint target, τ = 30** | **+0.082 (8/8)**; median shank about +0.03 |
| Same, τ = 100 / 300 / 1000 | +0.109 (7/8) / +0.062 / −0.11 |
| Control: shrink toward noise, τ = 100 / 300 | −0.08 (0/8) / −0.23 |
| Control: shrink toward rank-3 factor analysis, τ = 30 | 0.000 (4/8) |
| Hard local support, R = 130 / 260 µm | −0.34 / −0.25 |
| Hard support with background off-support means (as the package) | −1.44 (0/8) |
| Footprint prior on the means | +0.015 (noise level) |

- **Where the gain comes from: small components.**
  - SFA03 s3 (+0.40): 92% comes from 3 components with 88–210 training spikes, all at the probe's end contact, each gaining about 10 nats per held-out spike.
  - Elsewhere the median per-spike gain is +0.04–0.07 nats.
- **Post hoc on all 25 shanks, τ = 30:** +0.020 (10/11, RS58) and +0.093 (13/14, SFA03). Shanks with ≥ 80k training spikes gain only +0.002–0.01. Toward-noise and rank-3 targets are worse. The footprint target loses only on SFA03 s13, which has multi-peaked means.
- **Joint tests do not move:** median ratio 0.933 → 0.935, max |r| 0.131 → 0.130. Every rule that pushes the median ratio toward 1 lowers held-out likelihood. So the "too wide core" is not a covariance-estimation error. It is consistent with tails or component overlap inflating the Gaussian width — relevant to the tail and burst agents.

**Step 3: decoder, Δ nats/s (seed noise is 1.1–1.3)**

| Variant | RS58 (242 s) | SFA03 (687 s) |
|---|---|---|
| Footprint τ = 30 | +0.22 | −0.21 |
| Footprint τ = 100 | +0.51 | −0.47 |
| Control: shrink toward noise, τ = 100 (worse marks) | +0.17 | −1.01 |
| Control: rank-3 factor analysis, τ = 30 | +0.06 | −0.15 |

- The control that makes the mark density worse moves RS58 by a similar amount, so these changes carry no signal.
- MAP error and 95% coverage are unchanged.
- P(non-local) is unchanged: mean |Δ| while still is ≤ 0.004, so no non-local evidence is absorbed.
- The mark gains cancel against the frozen flat, which shares the covariances.

**What the full version would look like**
- **Model:** a MAP M-step for each component's whitened covariance.
  - Σ_k = clamp≥1((τ T_k + n_k S_k)/(τ + n_k)), with T_k = I + Q_k clamp≥0(Q_kᵀ S_k Q_k − I) Q_kᵀ.
  - Q_k = orth(W [a_k, ∂a/∂z0, ∂a/∂h]) from the generalized-decay fit to the unwhitened mean.
  - One parameter, τ ≈ 30–100 pseudo-spikes, chosen by inner validation. Two-column probes would add x0.
- **Where:** `clusterless_probe_mixture.py`, the full-support full-rank path (`_mark_m_step` and `_mark_m_step_full_device`), after the moments and before the floor. It needs `contact_positions` passed in without turning on local supports.
- **Cost:** about 64 warm-started small least-squares fits per electrode per M-step, plus small eigen work. Negligible next to the E-step.

**Next decisive test and its cost.** Only data-starved settings could benefit: K = 128, the 39-dim waveform-shape features, or low-spike shanks such as SFA03 s8/s9 (4–5k training spikes). That needs the prior inside the joint EM: a branch change of about 30 lines plus GPU refits, roughly 20 min per fold, 3 folds × 2 datasets ≈ 2 GPU-hours. Given the null post-hoc result on the default configuration, I would not prioritize it.

**Coordination:** footprint fits went to the locality, drift, superposition and axonal agents; locality got the decay ratios it asked for.

Files are in `/cumulus/edeno/lowocc/benchmark/priors/footprint/`:
- REPORT.md — not written; the report is this message
- fig1_footprint_examples.png
- fig2_excess_capture.png
- fig3_shrinkage.png
- fits_README.md
- src/ (fplib.py, markem.py and the step scripts)
