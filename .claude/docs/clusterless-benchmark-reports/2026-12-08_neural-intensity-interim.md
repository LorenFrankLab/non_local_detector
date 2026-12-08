# Neural intensity (component-free conditional intensity, full point-process likelihood) — report, pre-reboot

Folder: `/cumulus/edeno/lowocc/benchmark/priors/neural_intensity/` (breeze). Status 2026-12-08 ~07:00 PST: model
built, simulated checks done, decode/scoring pipeline validated end to end. **No real-data result yet.** Per the
coordinator's later instruction, the GPU parts of the real run were not launched before the reboot. They are packaged as one
self-driving runner (`scripts/run_all.sh`; launch command in STATUS.md). After it finishes, it writes the tables and the
computed verdict to `out/RESULTS_DRAFT.md`.

## What was built (exact model)

Per shank (electrode group) e:

    lambda_e(x, m) = Lambda_e(x) * p_theta,e(m | x) + beta * q_e(m)

- **Lambda_e(x) = exp(phi(x)' w_e).** phi is the stored K=64 fit's eigenmode basis (238 modes, interpolated at
  continuous positions as the package does it). Penalty: 0.5 w' P w, with P the fit's own 10 cm Whittle–Matérn prior
  (`rate_map_penalty_matrix(basis, env, Phi, 10, 2.0)`, diagonal).
- **p_theta(m | x)** is a conditional normalizing flow over the 16-D pca16 mark.
  - Coordinates: the fit's noise-whitened coordinates y = whiten(m). The density on raw m adds log|det whitener|,
    the same convention as the package's mixture densities.
  - Then a per-dimension affine standardization (training mean and SD).
  - Then L rational-quadratic-spline coupling layers. Each layer is preceded by a learned orthogonal (Cayley) rotation.
    The RQS and Cayley code is copied from the flow mixture (#272, `pkgflow275` `clusterless_flow_mixture.py`). The base
    distribution is N(0, I).
  - Conditioner: an MLP on the conditioning half of the rotated mark plus a position path
    z_l(x) = (e(x) W_s) W_l. Here e(x) = phi(x)[1:] * P[1:]^(-1/2), the eigenmodes scaled by the prior SD.
    W_s (237 × R) is shared by all layers and has the Gaussian penalty 0.5 · alpha · |W_s|^2. So each bottleneck
    unit, as a function of x, is a draw from alpha^(-1) times the fit's own 10 cm prior. Smoothness in x comes from
    the same prior as the rate maps.
  - The last conditioner layer starts at zero, so the flow starts as the identity.
- **beta q(m)** is the package background: RATE_EPS_HZ times the mark-reference density. It is unchanged.
- **Count term.** p_theta is normalized for every x, so ∫ lambda dm = Lambda(x) + beta exactly. There is no Monte
  Carlo, unlike A2 in the MDN prototype.
- **Training: two stages.** Both stages use only training rows; the held-out fold is evaluated only for curves.
  1. Lambda by Newton on the ground-process likelihood:
     Σ_i log(Lambda(x_i) + beta) − dt Σ_t (Lambda(x_t) + beta) − 0.5 w'Pw.
     This is the exact marginal likelihood of the spike times.
  2. p_theta given Lambda by Adam on
     Σ_i log(Lambda(x_i) p_theta(m_i | x_i) + beta q(m_i)) − penalties.
     The count term does not depend on theta, so this is the exact point-process likelihood in theta.
     - Penalties: weight decay wd on the network weights, alpha on W_s.
     - Early stopping: on inner-validation spikes, defined as every 5th 30 s block of the training span (as in `mdn/`).
       The held-out fold is never used for selection.
     - Learning rate: dropped ×0.3 twice on plateaus, restarting from the best parameters.
  - Two stages vs the joint MLE: they differ only through the background mixing weight in the mark term. That weight
    is negligible at beta = RATE_EPS_HZ.
- **Chosen hyperparameters ("F2"; selected on the simulated check below, not on real held-out data):**
  - flow: L = 10 layers, hidden 64, 8 spline bins, spline box ±10 standardized units;
  - position path: bottleneck R = 16, alpha = 10;
  - optimizer: lr 3e-4, wd 1e-3, batch 4096, 2 lr drops.
- **Decoding.** `NIModel` implements the interface of `mdn/scripts/mdnlib.make_likelihood`. The package's own HMM
  therefore decodes it: transitions, No-Spike, missing rows and posteriors.
  - Local is evaluated at the tracked continuous position.
  - Non-local columns use log p(m_i | bin) for every spike and all 548 bins. This is computed as one vmapped flow
    evaluation over bins per spike chunk, cached per chunk, so the common-events decodes reuse it.

## Checks done

**1. Pipeline reproduction (real data, measured).** The stored K=64 fit's frozen-mark flat, passed through our
likelihood callback:
- marginal log likelihood −11730330.86, against the package decode's −11730330.65 (count_evidence `full/` file);
- the difference is 0.2 nats in 1.2e7.

**2. End-to-end smoke (real data, tiny 60-step flow, measured).** Every stage ran:
- training on all 11 shanks;
- frozen-flat check;
- all-shank decode, 125 s;
- both common-events splits, about 48 s each;
- tables and verdict.

Through our scoring code, the stored K=64 and K=128 rows reproduce the published levels:
- K=64: identity while running 34.7, raw full 133.9;
- K=128: 137.3;
- K=128 − K=64: +3.5 [1.4, 5.6].

The smoke model itself is untrained and meaningless (FAIL by large margins, as expected).

The runner itself was also tested on this tiny slice:
- `MODE=smoke run_all.sh`: lock claim and release, every step, the results draft, and resume (a rerun skips the done
  steps).
- The position-free step on RS58.
- The SFA03 fold 0 path: 14 shanks, 300 s common-events span, sg14/15 excluded. Through our code the stored SFA03 K=64
  rows reproduce identity while running 20.6, rate-adjusted full 16.1 and raw full 34.4.

**3. Simulated, well-separated truth (`scripts/sim.py`, measured).**
- Truth: 24 Gaussian place-tuned units in 16-D on RS58's real trajectory and basis.
- Lambda is recovered almost exactly: "model Lambda × true p(m|x)" is within 0.3 nats/s of the truth in every run.
- p_theta is not recovered. At about 190k spikes, the model reaches 78 nats/s above the flow flat, against 166–186 for
  the truth.

**4. Simulated, realistic truth (`scripts/sim2.py`, measured).**
- Truth: shank 0's stored K=64 probe mixture, i.e. its own rate maps and Gaussian components, on the real trajectory;
  176k spikes.
- Held-out point-process log likelihood at the tracked position, in nats/s minus the true flat:

| hp | truth | model | flat flow | per-spike position info (cond − free) vs truth |
|---|---|---|---|---|
| first try (L8 H128, alpha 1, no bottleneck) | 47.1 | −114.9 | −134.1 | 0.098 vs 0.279 |
| L6 H64 R16 alpha 10, box 10 | 47.1 | −68.6 | −92.2 | 0.127 |
| L10 (F) | 47.1 | −60.0 | −86.7 | 0.147 |
| L16 | 47.1 | −63.3 | −89.9 | 0.146 |
| **L10 + 2 lr drops (F2, chosen)** | 47.1 | **−55.9** | −81.1 | 0.137 |

  Other variants also lost: isotropic scaling, more bins, wider box, H128, L12/H96 (table in `out/RESULTS_DRAFT.md`).

- **The model never beats the truth (passes).**
- **It does not recover the truth (fails).** It sits 103 nats/s below the truth and 56 nats/s below even the true flat.
- The deficit is mostly in the mark density: the position-free flow is 0.53 nats/spike below the true marginal
  density.
- The flow captures about half of the per-spike position information: 0.14 against 0.28 nats/spike.
- Capacity, depth and regularization changes moved this by at most 10–15 nats/s.

## Inference (not measured on real data)

On data generated by a Gaussian mixture, the component-free spline flow loses badly to the mixture in mark density,
and it gets only half the position information. Real pca16 marks are not exactly a mixture (the flow warp helped
#272). Still, this predicts that the real-data run will likely fail the rule against K=64. The real run is the test.

## Stop rule

Written before any real-data scoring, in `STOP_RULE.md`. The model passes a session when:
- identity while running and the rate-adjusted full score are both not worse than K=64 (no 95% interval wholly below 0);
- at least one of them is better (interval wholly above 0);
- the supported non-local events lost are ≤ churn (K=128 vs K=64) in both count and support share.

The order is RS58 fold 0 first, then SFA03 fold 0 only if RS58 passes, then folds 2/4 only if both pass. The runner
computes this in `niresults.py`.

## Cost

- Non-local evaluation: 127 µs per spike for all 548 bins with the tiny flow, including compile, on a shared GPU.
- The chosen flow is about 5× larger. That gives an estimated 0.5–1 ms per spike, or about 6–11 min for the 676k
  RS58 held-out spikes.
- Training: about 3–6 min per shank on an A100 (simulated shank: 5–8 min with the lr drops).
- The frozen-flat (mixture) reference decode is CPU-heavy: about 1.5 min on RS58 and 14 min on SFA03's 687 s.
- These are estimates from the smoke and simulation runs, not measured on the chosen configuration on real data.

## Caveats

- Hyperparameters were tuned on one simulated shank, whose truth is a Gaussian mixture. That favours mixture-like
  inductive biases the flow lacks.
- Two-stage training, not the joint MLE.
- The background mixing weight is ignored in stage 1.
- No real-data number exists yet.

## Files

- `scripts/`: `nilib.py`, `nimodel.py`, `nijob.py`, `sim.py`, `sim2.py`, `nitable.py`, `niresults.py`, `run_all.sh`,
  `env.sh`.
- `out/sim/`: the simulation JSONs.
- `out/runs`, `out/ce`, `out/params`: smoke outputs (tags `smoke`, `smoke_runner`).
- `STOP_RULE.md`, `STATUS.md`.


## Real-data verdict (added 2026-12-08, from the runner's scripted `out/RESULTS_DRAFT.md`, generated 08:26 PST)

### Common-events and content tables

nats/s, acausal, both split directions summed, probe_l10 judge; fixed reference = the stored A-restricted thr100 pca16 probe_l10 frozen-mark flat. Pooled = mean over available folds (95% interval: 10 s block bootstrap). 'ni' = the neural intensity; K=64 / K=128 = the stored pca16 probe_l10 fits at face value.

### RS58 — ni_F2 (folds [0])

| decoder | identity running | identity still | rate-adjusted full | rate-adj. full, running | raw full | count part |
|---|---|---|---|---|---|---|
| K=64 | 34.7 [22.2, 46.4] | 118.5 [82.5, 156.7] | 101.1 [70.1, 138.1] | 46.5 [32.6, 61.4] | 133.9 [92.9, 183.5] | 66.3 [48.5, 88.3] |
| ni | 7.8 [-6.5, 21.5] | 111.0 [73.5, 150.9] | 84.1 [51.6, 122.6] | 18.9 [3.5, 36.0] | 110.6 [71.6, 157.3] | 60.2 [45.6, 78.5] |
| K=128 | 37.5 [24.0, 49.9] | 122.5 [85.1, 162.1] | 104.4 [73.0, 141.9] | 49.4 [35.0, 65.0] | 137.3 [95.5, 188.7] | 66.3 [48.4, 88.4] |
| **ni − K=64** | -26.9 [-32.8, -21.7] | -7.5 [-11.0, -3.9] | -17.0 [-21.0, -13.3] | -27.6 [-33.4, -22.4] | -23.3 [-28.4, -18.5] | -6.1 [-10.4, -2.4] |
| **ni − K=128** | -29.7 [-35.7, -24.2] | -11.5 [-14.5, -8.4] | -20.3 [-24.5, -16.4] | -30.4 [-36.2, -25.1] | -26.7 [-32.8, -20.9] | -6.1 [-10.6, -2.4] |
| K=128 − K=64 | +2.7 [-0.1, +5.6] | +4.0 [+2.0, +6.2] | +3.3 [+1.3, +5.4] | +2.8 [-0.1, +5.7] | +3.5 [+1.4, +5.6] | +0.0 [-0.5, +0.6] |

Non-local content of the A-restricted decodes (K=64 events; support = B identity under K=64's posterior minus Local at the tracked position; churn = K=128 vs K=64):

| decoder | P(NL) running | P(NL) still | P(NL) ripple | K=64 events | kept | lost supported | of which K=64 beats on B identity | lost unsupported | support lost (share) | NL MAP within 10 cm (median shift cm) |
|---|---|---|---|---|---|---|---|---|---|---|
| ni | 0.762 | 0.484 | 0.821 | 953 | 898 (94.2%) | 23 | 19 | 32 | 146 (0.8%) | 57.9% (6.7) |
| churn K=128 | 0.656 | 0.423 | 0.774 | 953 | 875 (91.8%) | 29 | 19 | 49 | 189 (1.0%) | 81.3% (3.0) |
| K=64 | 0.647 | 0.431 | 0.776 | 953 | 953 (100.0%) | 0 | 0 | 0 | 0 (0.0%) | – |

All-shank held-out decode, fold 0 (report only): info vs the K=64 frozen-mark flat 1438.4 (running 1974.8, still 1117.1); Local 709.6 (running 1352.5); cov95 0.535; MAP error 6.39 cm; P(NL) running 0.848, still 0.580.



### Verdict against STOP_RULE.md (computed)

- RS58 (folds [0]): identity running ni − K64 -26.9 [-32.8, -21.7]; rate-adjusted full -17.0 [-21.0, -13.3]; lost supported events 23 (churn 29), support share lost 0.8% (churn 1.0%). Conditions 1-4: False, False, False, True -> **FAIL**.
- SFA03 CA1: not run.
