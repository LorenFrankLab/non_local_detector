# History terms in the clusterless conditional intensity: agent report

Folder: `/cumulus/edeno/lowocc/benchmark/priors/history_terms/` (breeze). CPU only (cores 60-63, nice 19, ionice
idle). No GPU was used. No Spyglass access, no repo edits.

## Bottom line
- **The refractoriness and burst terms do nothing useful.** On RS58 fold 0, refractoriness costs a little
  (identity while running -0.1 nats/s, rate-adjusted -0.3 [-0.4, -0.1]). The burst mark gain is null.
  Their fitted training gains are ~0.002 nats/spike. On SFA03 the fit drives refractoriness depth to ~0.
- **A position-free detector double-detection term helps.** It explains a spike 1 to 2.5 samples after a
  same-shank spike with a nearly identical mark as a re-trigger of the detector. On RS58 fold 0 it passes the
  pre-stated rule: identity while running +1.1 [+0.5, +1.6] nats/s, rate-adjusted full +0.6 [+0.1, +1.1],
  content well inside churn (7 vs 29 lost supported events). `all` (refr + burst + dup) also passes, slightly
  weaker.
- **It also passes on SFA03 CA1 fold 0, with a larger effect.** Identity while running +2.4 [+1.4, +3.8]
  nats/s on a face value of 20.6, rate-adjusted full +1.9 [+1.3, +2.6] on 16.1 (about 12% of each). Lost
  supported events 19 vs churn 41.
- **The effect size differs by session.** On RS58 it is 3% of identity while running (+1.1 of 34.7)
  and under 1% of rate-adjusted full (+0.6 of 101.1); on SFA03 it is about 12% of both, which has
  twice the duplicate rate (pi_dup 1.9% vs 0.9%).
- **The mechanism is checked per spike.** The gain comes from the duplicate term only: 1.7% of RS58 spikes
  have a same-shank spike at most 2.5 samples earlier. For the 56% of those that the model assigns to the
  duplicate term, the per-spike position-evidence range falls from 3.8 to 0.13 nats.

## Model
Per shank, with k the stored probe-mixture components (pca16, probe_l10, K=64) and H_t the shank's spike history:

    lambda(t, x, m | H_t) = sum_k lambda_k(x) E_k[ R_k(u_k) N(m; s0 + a_k(u_k)(mu_k - s0), Sigma_k) ]
                            + lambda_dup(t, m | H_t) + beta q(m),          u_k = t - t_k^last

- **Refractoriness** R_k(u) = 1 - s_k (1 - rho(u)), rho(u) = 0 for u < d, 1 - exp(-(u - d)/tau_r) after.
- **Burst gain** a_k(u) = 1 - (1 - a0_k) exp(-u/tau_a). It scales the clip, so it moves the expected mark toward
  the silence point s0.
- **Centring of pca16.** pca16 is m = (clip - mean clip) V / sd, which is affine in the clip. A clip scaled by a
  maps to s0 + a (m - s0), where s0 is the mark of an all-zero clip. s0 is computed per shank as the intercept of
  an exact least-squares map from the stored clips to the stored marks (relative residual ~1e-5 on every shank).
- **Soft attribution.** E_k averages over which earlier spike was component k's last one:
  P_k(last = j) = r_jk prod_{j<l<t} (1 - r_lk). The responsibilities r_jk are mark-only (frozen-flat mean rates,
  background included), so the history does not depend on position and the HMM stays first-order.
- **Double detections (added).** lambda_dup = sum over same-shank parents 0 < t - t_j <= 2.5 samples of
  (pi_dup / L) N(m; m_j, s_dup^2 W^-2), with W the noise whitener. Position-free. Its compensator is pi_dup per
  spike in every state, so it cancels in the posterior.
- **Classes.** s and a0 are shared within amplitude classes (component mean peak < 100, 100-150, >= 150 uV);
  d, tau_r and tau_a are shared per session and fold. At most 11 parameters.
- **Off = stored model exactly** (s = 0, a0 = 1, pi_dup = 0). Checked: max |log phi| and max deficit are 0.

### Effect on identity evidence and on the count term
With LL_s = sum_j log p_s(m_j) + N log mu_s - mu_s:
- **Identity.** Spike j's component posterior at x is proportional to lambda_k(x) g_k(m_j) phi_jk, where
  phi_jk = E[R_k exp((a - 1) B_jk - (a^2 - 1) C_k / 2)] over the last spike, with
  B_jk = (y_j - s0)' P_k (mu_k - s0) and C_k = (mu_k - s0)' P_k (mu_k - s0) in whitened coordinates (P_k is the
  package's own quadratic form; checked to ~1e-11).
- **Count.** The expected count loses sum_k lambda_k(x) times the bin integral of
  sum_j P_k(last = j) s_k (1 - rho). The short silence after a spike counts less against the places where the
  just-fired component fires. The duplicate term adds pi_dup per spike to every state's count, which cancels.

### Refractoriness in plain language
- A neuron cannot fire twice within about a millisecond.
- If a second, nearly identical detection arrives 1 to 2 samples after the first on the same shank, the component
  that explained the first spike cannot have produced it.
- Something else must explain it: another neuron whose mark fits (close spikes can come from different neurons, and
  the model keeps that possibility), or the detector re-triggering on the same waveform, which says nothing new
  about position.
- Without the history, the second detection counts as a fresh firing of the same place cell. Its place evidence is
  counted twice.
- With it, the spike stays in the likelihood. Nothing is dropped, merged or down-weighted after the fact.
- On the real data, the measured refractoriness itself barely matters; the re-trigger explanation is what matters.

## Fitting
- Penalized maximum likelihood of the point-process likelihood at the tracked position (Local rates at the spike
  positions), JAX float64, L-BFGS-B, on training rows only: every 6th 2 s block, at most 8000 spikes per shank.
- Priors centred on the measured values: d 0.7 ms (log-sd 0.5), tau_r 1 ms (0.5), tau_a 30 ms (0.5),
  logit s 0 (sd 1.5), 1 - a0 = 0.10 (log-sd 0.5), pi_dup 1% (logit-sd 2), s_dup 2 (log-sd 1).
- Decoding: Delta log-likelihood is added to the package's own log likelihood through
  `compute_log_likelihood`, then the fit's own predict runs. The base reconstruction matches the package to
  relative 2.6e-6.

## Simulation checks (measured; `out/sim/`)
Oracle model: 6 units and 4 hash components, ~100,000 spikes, true d 1 ms, tau_r 1 ms, tau_a 30 ms, a0 0.88.

| check | without duplicates | with 5% of unit spikes duplicated (983 copies) |
|---|---|---|
| `all`: d / tau_r (ms) | 1.07 / 0.79 | 1.09 / 0.88 |
| `all`: unit refractory depth s | 0.988 | 0.986 |
| `all`: a0 unit / tau_a (ms) | 0.878 / 29.4 | 0.873 / 28.7 |
| `all`: pi_dup / s_dup | 4.9e-5 (true 0) / – | 0.0094 (true ~0.0098) / 0.717 (true 0.707) |
| `refr` only: unit depth s | 0.988 | **0.060** (duplicates make the fit turn refractoriness off) |
| held-out gain, `all` (nats/spike) | 0.056 | 0.103 |
| duplicates' position-evidence range (nats), base -> `all` | – | 4.13 -> 0.003 |
| other spikes' range (nats), base -> `all` | 1.12 -> 1.13 | 1.12 -> 1.12 |

- Terms off reproduce the stored model exactly (max |log phi| = 0, max deficit = 0).
- Binned compensator deficits match per-spike totals to relative 1e-6.
- Without duplicates, the duplicate term stays off (pi_dup 5e-5).

## Reproduction checks (measured)
- Face value here vs count_evidence's face value: max per-row difference 0.0 nats in s_full / s_id / s_cnt.
- RS58 f0 all-shank decode: own-flat 727.7 (pilot 727.67); marginal LL -11554083.4 (pilot -11554083.2).
- Package log-density check: max |difference| ~1e-11.

## Real-data results
Scored with count_evidence's cetable functions unchanged. Common-events score: acausal, both split directions
summed, probe_l10 judge, fixed reference. 95% intervals from a 10 s block bootstrap. nats/s.

### RS58 fold 0 (fitted parameters)
| variant | d (ms) | tau_r (ms) | s by class (<100, 100-150, >=150 uV) | a0 by class | tau_a (ms) | pi_dup | s_dup | training gain (nats/spike) |
|---|---|---|---|---|---|---|---|---|
| refr | 2.78 | 0.30 | 0.003, 0.49, 0.80 | – | – | – | – | 0.0019 |
| burst | – | – | – | 0.952, 0.916, 0.940 | 4.7 | – | – | 0.0012 |
| both | | | | | | – | – | 0.0029 |
| dup | – | – | – | – | – | 0.0085 | 1.01 | 0.0626 |
| all | 2.64 | 0.36 | 0.007, 0.48, 0.79 | 0.948, 0.919, 0.942 | 4.7 | 0.0085 | 1.01 | 0.0655 |

### RS58 fold 0: paired difference vs face value
| variant | identity running | rate-adjusted full | rate-adj. full, running | content: lost supported (churn 29) / share (churn 0.98%) | PASS |
|---|---|---|---|---|---|
| refr | -0.1 [-0.3, +0.0] | -0.3 [-0.4, -0.1] | -0.5 [-0.7, -0.3] | 0 / 0.00% | no |
| burst | -0.0 [-0.1, +0.1] | +0.1 [+0.0, +0.1] | -0.0 [-0.1, +0.1] | 1 / 0.03% | no |
| both | -0.2 [-0.3, +0.0] | -0.2 [-0.3, -0.1] | -0.5 [-0.7, -0.3] | 0 / 0.00% | no |
| dup | +1.1 [+0.5, +1.6] | +0.6 [+0.1, +1.1] | +1.4 [+1.0, +2.0] | 7 / 0.17% | **yes** |
| all | +0.9 [+0.4, +1.5] | +0.4 [-0.0, +0.8] | +1.0 [+0.5, +1.5] | 5 / 0.15% | **yes** |

Face value vs the fixed reference: identity running 34.7 [22.2, 46.4], rate-adjusted full 101.1 [70.1, 138.1].

Reported, not deciding (all-shank decodes): own-flat information face 727.7, dup 716.0, all 723.3, refr 735.0;
cov95 0.594 to 0.596; running MAP error 5.9 cm for all; running over-confidence gap (predictive / causal /
acausal, nats) face 0.30 / 2.20 / 3.06, dup 0.30 / 2.16 / 3.03, all 0.31 / 2.18 / 3.05. The history terms do
not close the within-bin over-confidence gap; they shrink the causal and acausal gaps by ~0.03 nats.

### RS58 fold 0: per-spike mechanism (held out, variant `all`; `out/diag/rs58_f0_all.json`)
- 1.68% of spikes have a same-shank spike at most 2.5 samples earlier. The model gives 56% of them a duplicate
  weight above 0.5.
- For those, the position-evidence range falls from 3.81 to 0.13 nats, and the contrast at the animal's bin from
  0.39 to 0.01 nats.
- The duplicate candidates' total contrast falls from 23.0 to 13.1 nats/s.
- Spikes with a previous spike 2.5 samples to 3 ms earlier (61.6%) and all other spikes (36.8%) are unchanged
  (contrast 987.7 -> 987.8 and 430.8 -> 430.9 nats/s).

### SFA03 CA1 fold 0 (fitted parameters)
Close same-shank pairs (a spike at most 2.5 samples after the previous one) are common: sg15 16%, sg12 10%,
sg14 5%, other shanks 0.3% to 3.4%. sg14 and sg15 carry strong mains pickup and are excluded from the
common-events split groups (checks2 `SPLIT_EXCLUDE_SG`), so the scores below do not include them.

| variant | d (ms) | tau_r (ms) | s by class (<100, 100-150, >=150 uV) | a0 by class | tau_a (ms) | pi_dup | s_dup | training gain (nats/spike) |
|---|---|---|---|---|---|---|---|---|
| refr | 0.76 | 0.94 | 0.001, 0.009, 0.019 | – | – | – | – | -0.0001 |
| burst | – | – | – | 0.985, 0.982, 0.968 | 18.0 | – | – | 0.0006 |
| both | 0.75 | 0.94 | 0.001, 0.009, 0.019 | 0.985, 0.982, 0.968 | 18.0 | – | – | 0.0005 |
| dup | – | – | – | – | – | 0.0188 | 0.71 | 0.2005 |
| all | 0.78 | 0.93 | 0.002, 0.010, 0.020 | 0.980, 0.982, 0.966 | 16.4 | 0.0188 | 0.71 | 0.2011 |

The fit turns refractoriness off on SFA03 (depth 0.2% to 2%), and the fitted burst attenuation 1 - a0 is 1.5% to 3%.

### SFA03 CA1 fold 0: paired difference vs face value
| variant | identity running | rate-adjusted full | rate-adj. full, running | content: lost supported (churn 41) / share (churn 2.15%) | PASS |
|---|---|---|---|---|---|
| refr | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] | -0.0 [-0.0, -0.0] | 0 / 0.00% | no |
| burst | +0.1 [-0.0, +0.1] | +0.0 [-0.0, +0.0] | +0.0 [-0.0, +0.1] | 2 / 0.06% | no |
| both | +0.1 [-0.0, +0.1] | +0.0 [-0.0, +0.0] | +0.0 [-0.0, +0.1] | 2 / 0.06% | no |
| dup | +2.4 [+1.4, +3.8] | +1.9 [+1.3, +2.6] | +3.0 [+1.9, +4.5] | 19 / 1.44% | **yes** |
| all | +2.4 [+1.4, +3.9] | +1.9 [+1.3, +2.6] | +3.1 [+1.9, +4.6] | 18 / 1.43% | **yes** |

Face value vs the fixed reference: identity running 20.6 [14.2, 26.6], rate-adjusted full 16.1 [12.6, 19.7].
So dup adds about 12% to both deciding scores on SFA03. Identity while still also improves (+0.6 [+0.1, +1.0]),
and so does the count part (+0.4 [+0.2, +0.6]).

Reproduction: face value here vs count_evidence's face value, max per-row difference 2e-7 nats.

Reported, not deciding (all-shank decodes, all 14 shanks including sg14/15): own-flat information face 424.7,
dup 388.1, all 388.7, refr 424.8; cov95 0.687 (face) vs 0.692 (dup); running MAP error 7.35 vs 7.28 cm; events
697 (face) vs 671 (dup, 664 of the face events kept). Running over-confidence gap (predictive / causal / acausal,
nats): face 0.21 / 1.64 / 2.41, dup and all 0.19 / 1.49 / 2.27. Here the duplicate term does shrink the
sequential over-confidence gap, by about 9% for the causal filter. The drop in own-flat information (-37 nats/s)
is what removing double-counted evidence should look like: the flat model gets the same duplicate term, and
duplicates' position evidence was being counted twice.

### SFA03 CA1 fold 0: per-spike mechanism (held out, all 14 shanks, variant `all`; `out/diag/sfa03_f0_all.json`)
- 3.4% of spikes have a same-shank spike at most 2.5 samples earlier. The model gives 55% of them a duplicate
  weight above 0.5.
- For those, the position-evidence range falls from 5.05 to 0.21 nats, and the contrast at the animal's bin from
  0.52 to 0.02 nats.
- The duplicate candidates' total contrast falls from 32.5 to 18.6 nats/s.
- Spikes with a previous spike 2.5 samples to 3 ms earlier (40.6%) and all other spikes (56.0%) are unchanged
  (contrast 224.2 -> 224.3 and 310.0 -> 310.1 nats/s).

## Verdict against the pre-stated rule (`STOP_RULE.md`, written before any scoring)
Measured, computed by `scripts/httable.py` into `out/verdict.json`:

| session, fold | passes | fails |
|---|---|---|
| RS58 60 uV, fold 0 | dup, all | refr, burst, both |
| SFA03 CA1 60 uV, fold 0 | dup, all | refr, burst, both |
| RS58 60 uV, folds 0 and 2 pooled | dup, all | refr, burst, both |

RS58 fold 2 replicates fold 0 (measured):

| variant | fold | identity running | rate-adjusted full |
|---|---|---|---|
| dup | 0 | +1.1 [+0.5, +1.6] | +0.6 [+0.1, +1.1] |
| dup | 2 | +1.1 [+0.7, +1.6] | +0.7 [+0.3, +1.1] |
| all | 0 | +0.9 [+0.4, +1.5] | +0.4 [-0.0, +0.8] |
| all | 2 | +1.1 [+0.7, +1.6] | +0.6 [+0.1, +1.0] |
| refr | 2 | -0.0 [-0.2, +0.2] | -0.2 [-0.4, -0.1] |

- Pooled RS58 folds 0/2, dup: identity running +1.1 [+0.7, +1.5], rate-adjusted full +0.7 [+0.4, +1.0],
  rate-adjusted while running +1.5 [+1.2, +1.8]; lost supported events 15 vs churn 52 (0.24% vs 1.02% of support).
- Fold 2 fitted `all`: d 2.34 ms, tau_r 0.41 ms, s 0.006 / 0.47 / 0.88, a0 0.961 / 0.944 / 0.941, tau_a 6.4 ms,
  pi_dup 0.0077, s_dup 1.00 (fold 0: 2.64, 0.36, 0.007 / 0.48 / 0.79, 0.948 / 0.919 / 0.942, 4.7, 0.0085, 1.01).
- All-shank, pooled folds 0/2 (reported): running over-confidence gap face 0.36 / 2.27 / 3.17, dup 0.35 / 2.24 /
  3.15; own-flat information face 781.3, dup 769.1.
- Not run: SFA03 fold 2 (its fit was started by the runner at 10:48 and stopped by me, since it could not finish
  with its decodes before 11:30) and fold 4 of both sessions.

- **Refractoriness and the burst mark gain (the terms the brief asked for) fail on both sessions.** On RS58 the
  refractoriness depth is fitted at 0.5 to 0.8 for larger components but still costs 0.3 nats/s rate-adjusted;
  on SFA03 the fit sets it to ~0. The burst gain is null on both. Park.
- **The detector double-detection term passes on both sessions at fold 0**, with all three conditions met and
  content changes well inside churn. Per the stop rule, this qualifies it for folds 2/4 (RS58 fold 2 done and passes; the rest pending) and for the EM
  refit proposal (step 5).
- `all` adds nothing over `dup`; `dup` is the simpler model.

## Caveats
- **The duplicate term was added after the stop rule was written**, but before any real-data scoring. It was
  added because the simulation showed refractoriness cannot be fitted without it.
- **Multiplicity.** Five variants were scored. dup and all are nearly the same model on real data.
- **Refractoriness is per component, not per unit.** A unit spans ~2.4 components, so a just-fired unit's other
  components are not suppressed. This may be why refractoriness shows nothing.
- **The duplicate kernel could absorb true two-neuron pairs** that fire within 2 samples with near-identical marks
  on the same shank. It does not drop them: it explains them as position-free. Inferred, not tested: the fitted s_dup
  (1.0 whitened noise units on RS58, 0.7 on SFA03) means only pairs within noise of each other are absorbed.
- **The effect is modest**: 3% (identity) and under 1% (rate-adjusted) on RS58, about 12% of both on SFA03.
- **SFA03 common-events scores exclude sg14/15** (mains pickup; checks2 `SPLIT_EXCLUDE_SG`), the shanks with 16%
  and 5% close pairs. The all-shank decodes include them.
- **Folds complete at hand-back:** RS58 folds 0 and 2, SFA03 fold 0. SFA03 folds 2/4 and RS58 fold 4 remain.
- **The EM refit (step 5) is not implemented.** It needs the package's likelihood to accept a history term.
  Nothing GPU was run.

## Next steps
1. **Finish folds 2/4.** The runner resumes after the reboot with the same command (see STATUS.md); finished
   steps are skipped. Pooled verdicts over folds 0/2/4 are then written by the script.
2. **Step 5, EM refit with the duplicate term (proposed, not run).** The rule allows it. The stored mixtures were
   fitted with duplicates counted as independent spikes, so (inferred, not measured) components near busy
   units may be pulled toward duplicate marks. A refit would weight each spike's contribution to the component update by its non-duplicate
   responsibility (1 - w_dup), which is still a point-process likelihood, not after-the-fact discounting. This
   needs the package's clusterless likelihood to accept a position-free per-spike history term. It touches the
   package, so it needs your go-ahead. GPU: one, after the reboot.
3. **Check that the duplicate kernel does not absorb real two-neuron pairs.** Simulate close pairs from two
   different units with distinct marks at 1 to 2 samples, and confirm pi_dup stays near 0 for them (s_dup is
   0.7 to 1.0 whitened noise units, so only near-identical marks are absorbed). Cheap, CPU.
4. **Look at what the duplicates are.** The rate is 0.9% (RS58) and 1.9% (SFA03) of spikes; on SFA03 the
   mains-pickup shanks sg14/15 have 5% and 16% close pairs. This is a detector property, so it may belong in the
   detection settings as well as in the model.
5. **Refractoriness per unit, not per component** (a unit spans ~2.4 components): parked. The measured effect is
   ~0 and the duplicate term captures what mattered.

## Files
- `STOP_RULE.md`, `DERIVATION.md`, `STATUS.md`
- `scripts/`: htlib.py, htfit.py, prep_fit.py, hdecode.py, httable.py, sim.py, diag_spikes.py, run_all.sh, env.sh
- `out/RESULTS_DRAFT.md`, `out/verdict.json`, `out/fits/`, `out/decodes/`, `out/sim/`, `out/diag/`
- Logs: `logs/run_all.log`, `logs/<step>.log`
