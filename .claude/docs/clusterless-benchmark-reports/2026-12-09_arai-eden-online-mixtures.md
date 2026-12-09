# Arai & Eden: online clusterless mixture decoding — literature/code survey (2026-12-09)

Read-only survey by a research agent. Downloads/extracted texts (scratchpad, wiped on
reboot): `scratchpad/arai_eden/` (`txt/arai2018_p.txt`, `rezaei2021_n.txt`,
`pmc6208891_n.txt`; repos `repo_EnDe/`, `repo_gmmpp/`, `repo_rtd/`, `repo_spyk/`).

## Short answer

One clusterless mixture encoder exists: Arai, Liu, Frank, Eden 2018 bioRxiv
10.1101/438440 ("JOYFULMoGs", v1 only, never in a journal). Per-tetrode mixture of
Gaussians over (1-D position × 4-D amplitude), fit by batch Gibbs (15,000 iterations per
epoch), updated epoch by epoch (posterior → next prior, exponential forgetting). Authors:
"still not real-time for most datasets". Never closed-loop, never compared with KDE for
decoding. Later work reuses these fits (Rezaei 2021, Tao 2018) or puts the mixture on the
posterior. Frank lab real-time code (`realtime_decoder`, `spykshrk_realtime`) is KDE only.

## Works

| Work | Model | Fit / update | Real time | Accuracy | Code |
|---|---|---|---|---|---|
| Arai, Liu, Frank, Eden 2018 bioRxiv | Eq. 2 p. 9: λ(x,m)=Σ_c λ₀,c N(x; f_c, σ_c²) N(m; μ_c, Σ_c); 1-D, one Gaussian field per component; full Σ_c on 4-D amplitudes; "hash" clusters | Gibbs: assignment (Eq. 3), Gamma λ₀ (p. 14), numerical-CDF draws for f, σ² (pp. 15–17), Normal μ (Eq. 14), inverse-Wishart Σ (Eqs. 16–17); 15k it, median. Marginal posteriors ML-fit to conjugate families → next prior (pp. 10–11). Forgetting Eq. 18 p. 20. Heuristic births/deaths (p. 19). Exposure integral via (f, σ²) lookup (p. 13) | Encode while running, decode while still, alternating epochs. No latency numbers. Bottleneck M×N Mahalanobis (pp. 28–29) | Sims: sequential updating beats discard-old; tracks appearing/vanishing/drifting fields. Real W-maze tetrodes: up-to-date beats stale early in exposure. No KDE/sorted comparison | github.com/AraiKensuke/EnDe (Py2+Cython, no license, last push 2018-11-28; mark dim hard-coded 4) |
| Rezaei, Arai, Frank, Eden, Yousefi 2021 J Neurosci Methods 349:109006 (PMC8828672) | Same form; encoding from Arai's fits; 1-D 1 tetrode 35 comps; 2-D 9 tetrodes | Encoding fixed. Posterior is a GMM; per spike multiply by λ_u N(m_o; …) (B.3); no-spike term via 2nd-order Taylor (B.6); drop + moment-matched merge by symmetric KL (Tables 1–2, Eqs. 11–15) | MATLAB, 1 ms steps: 1-D 1.1 ms/step (grid 24.4); 2-D 3.0 ms per 1 ms step (grid 11,961) — still slower than real time | vs exact grid filter only: 1-D RMSE 0.85 vs 0.80; 2-D 0.1675 vs 0.153, HPD coverage 93.3 vs 97.0 | github.com/Eden-Kramer-Lab/GMM_PointProcess (MATLAB, MIT, 2018-12-11; Python stubs) |
| Tao, Weber, Arai, Eden 2018 J Comput Neurosci (PMC6208891) | Same mixture, 4-D amplitude, 40 µV, M=15–40 per tetrode | Gibbs, fixed M | – | Only mixture-vs-kernel comparison found, goodness of fit not decoding: 13/30 tetrodes pass both tests; on 9 tetrodes mixture p-values tend above kernel's (isotropic LOO-CV bandwidth) | none |
| Yousefi … Frank, Eden 2019 IEEE TBME | Sorted cells, KDE fields; GMM particle filter on posterior | – | not real time | n/a | Eden-Kramer-Lab/Multi-Dimensional-Decoder (not inspected) |
| Chu … Eden, Kemere, Frank 2025 eNeuro "RealtimeDecoder" | KDE, isotropic mark kernel σ=20 | Spikes appended only during training | median latency <50 ms with 32+ tetrodes; joint-intensity +~0.5 ms per 10k stored spikes; Threadripper CPU; closed-loop, one pilot rat (read via summary) | n/a | LorenFrankLab/realtime_decoder (no license file) |
| spykshrk_realtime (~2019) | KDE, R*-tree index | every training mark inserted; ±5σ box queries | | | GPL-3.0, 2019-09-03, 4-D hard-coded |

`realtime_decoder/encoder_process.py`: marks added only when speed ≥ vel_thresh, task
state 1, not frozen (:699-706); fixed-size buffer, ~every other new spike overwrites a slot
once full (:142-151); predict = optional box pre-filter, isotropic kernel over all stored
marks, weighted position histogram / occupancy (:184-257). No mixture/compression code.

## What transfers to our probe mixture / mark GLM (agent's inferences, tied to sources)

1. **Accumulate sufficient statistics instead of refitting.** Our M-steps already consume
   only sums: soft counts per position cell (`_soft_cell_counts`,
   `clusterless_probe_mixture.py:2245`, used in `_fit_rate_maps` :2556), per-cell exposure
   and exposure-weighted mean position (`sorted_spikes_glm.py:972-1040`), Σγ, Σγy, Σγyyᵀ in
   whitened space (`_weighted_full_support_moments` :1665). Online step = E-step on new
   spikes only, add statistics, re-solve M-step with warm-started GLM. Cost scales with new
   spikes + K·D² + GLM solve, not history; predict cost stays fixed (KDE's grows).
   Caveat: old spikes keep stale responsibilities (Arai has the same approximation).
2. **Forgetting that keeps means and inflates uncertainty.** Arai's code: pseudo-counts
   a ← a·exp(−ΔT/τ), default half-life 5 min (`gibbsAdptvMxM.py:57-58, 485-491, 528-535`);
   field-centre diffusion (0.05/min)²·ΔT (:61, :149, :421). Ours: multiply all accumulated
   statistics by ρ=exp(−ΔT/τ) before adding a batch (rates, μ, Σ unchanged; effective n
   drops). Mark drift along the shank → growing (possibly anisotropic) prior on μ_k.
3. **Birth/death under a fixed cap.** EnDe keeps 5 empty free components each epoch
   (`gibbsAdptvMxM.py:37, 251-262`), cap M_max=50 (:159); reset when occupancy < 4·K and
   poorly behaved (`gibbsApprMxMutil.py:382`); seeding near unexplained spikes exists but is
   off (`stochasticAssignment.py:72`); initial M from sklearn GMM BIC sweeps. For K=64:
   reserve slots, recycle low decayed-mass components, re-seed broad or at high-surprise
   spikes → constant predict cost.
4. **Merge by adding statistics** (Rezaei's moment-matched merge + symmetric KL, built for
   posterior GMMs): with sufficient statistics the data-side merge is exact (add counts and
   moments, refit rate map).
5. **Fixed per-spike cost.** Rezaei B.3 = our predict structure (K whitened log-densities,
   then logsumexp with log λ_k(x)). Weight-threshold drop ↔ pruning small g_k(m); probe
   mixture already has `candidate_table(max_candidates)` (:395) — predict use unchecked.
6. **When to update.** Learn while running, decode while still (Arai p. 6;
   `encoder_process.py:699-706`). Ours: stream responsibilities for running spikes,
   warm-started M-step in background at run→stop transitions, atomic parameter swap.
7. **Thinning low-amplitude spikes** (Arai p. 22, unweighted → biased background): use
   inverse-probability weights on the statistics for our β·q(m) background.

Does not transfer: 15k-iteration Gibbs; lossy marginal-posterior carry-over; one Gaussian
field per component; tetrode-only (no probe, no measured-noise whitening).

## Confirmed vs inferred

Confirmed by reading sources: model forms, fitting steps, forgetting, birth/death, timings,
code line refs, licenses/dates, absence of KDE/sorted comparison in Arai 2018, Tao 2018 as
the only mixture-vs-kernel comparison (GOF), no mixture code in Frank lab real-time repos.
Via summary only: RealtimeDecoder paper text claims (training-only update confirmed in code).
Inferred: items 1–7 as applied to our code; Rezaei merge for encoding components; Rezaei
"cm" RMSE possibly in linearized units. Not found: any online/stepwise EM, variational or
particle encoding fit by Arai/Eden; Arai's promised 2-D paper; SfN/Cosyne abstracts; Deng
et al. 2016 encoding model (abstract only).
