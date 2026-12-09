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
| Rezaei, Arai, Frank, Eden, Yousefi 2021 J Neurosci Methods 348:109006 (PMC8828672) | Same form; encoding from Arai's fits; 1-D 1 tetrode 35 comps; 2-D 9 tetrodes | Encoding fixed. Posterior is a GMM; per spike multiply by λ_u N(m_o; …) (B.3); no-spike term via 2nd-order Taylor (B.6); drop + moment-matched merge by symmetric KL (Tables 1–2, Eqs. 11–15) | MATLAB, 1 ms steps: 1-D 1.1 ms/step (grid 24.4); 2-D 3.0 ms per 1 ms step (grid 11,961) — still slower than real time | vs exact grid filter only: 1-D RMSE 0.85 vs 0.80; 2-D 0.1675 vs 0.153, HPD coverage 93.3 vs 97.0 | github.com/Eden-Kramer-Lab/GMM_PointProcess (MATLAB, MIT, 2018-12-11; Python stubs) |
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

## Follow-up: associated code (2026-12-09)

Also see `.claude/docs/plans/clusterless-research-roadmap/literature-review.md` (2026-10-20),
which already covered EnDe, sumojam, popTRT and GMM_PointProcess. Clones (nothing run) in
`scratchpad/arai_eden/repo_EnDe_all/`, `repo_ekl_<name>/`, `repo_spyk_all/`, `repo_rtd_all/`.

| Repo | Lang / license / last | What (file:line) | Runnable? |
|---|---|---|---|
| AraiKensuke/EnDe `diag_cov` | Py2+Cython, none, 2018-11-28 | Unpublished 2-D JOYFULMoGs: `gibbsAdptvMxM2d.py` diagonal spatial cov (q2x, q2y), NExtrClstr=3 (:48-49), M_max=9 (:280), free-slot top-up (:397-404), per-axis diffusion (:557-558) and mode-keeping discount (:631-634); reset rules `gibbsApprMxMutil.py:443-490` (1-D), :621-664 (2-D); time-rescaling GoF for KDE and mixture (`GoFfuncs_pyxKDE.pyx`, `GoFfuncs_pyxAd.pyx`) | No (Py2; marks fixed K=4: `stochasticAssignment2d.py:82`, `fastnum.pyx:312,408,567`) |
| Eden-Kramer-Lab/sumojam | Py3+Cython, none, 2020-04-18 | Arai's 2020 repackaging; `gibbs1d.py` NExtrClstr=3 (:37-38), 5-min half-lives + 0.05/min diffusion (:61-64), M_max=50 (:175), discount (:420-446); generic mark dim `fastnum.pyx:13`; `mkdecoder.py:246` decodeMoG with point estimates, :461 decodeKDE; `devscripts/decMoGvarM_noplot.py` mixture-vs-KDE per-epoch harness (no results committed) | No (gibbs2d Py2 prints; missing imports; `jifimogs` not public) |
| Eden-Kramer-Lab/popTRT | Py2+Cython, none, 2018-06-06 | Tao 2018 GoF; `GoF_util_4.pyx:10` integrates a 4-D mark grid | No; grid infeasible at pca16 |
| Eden-Kramer-Lab/Multi-Dimensional-Decoder | MATLAB, none, 2019-01-09 | Sorted cells + KDE fields; posterior GMM: particle EM (`ay_gmm_e.m`), merge-until-worse (`ay_gmm_select.m:2-25`), birth (`ay_gmm_merge.m:7`), between-spike gradient/Hessian update (`ay_gmm_update.m`) | Self-contained MATLAB (not run) |
| Eden-Kramer-Lab/GMM_PointProcess | MATLAB, MIT, 2018-12-11 | Only consumer of Arai's fitted l0, us, Covs, f, sp_cov; fitted .mat not included | Not without fits |
| Eden-Kramer-Lab/replay_identification `develop` | Py3, MIT | Clusterless joint density was sklearn BayesianGaussianMixture(30, max_iter=200) over (mark, position) (`decoders.py@develop:27,81`), λ = rate·p(m,x)/p(x) with KDE occupancy (`multiunit_likelihood.py@develop:307-340`); replaced by NumbaKDE in b9ee906 (2019-08-15), no reason given | Py3 |
| Eden-Kramer-Lab/replay_classification (Deng 2016) | Py, GPL-3.0, 2018-12-13 | Batch KDE (`decoders.py:10,32,175`, `misc.py:29`) | old sklearn |
| LorenFrankLab/realtime_decoder (12 branches), spykshrk_realtime (13) | – | No mixture/forgetting/compression on any branch; `realtime-decoder-2021` `kernel_encoder.py:175-192` growing array | – |

Others checked, nothing relevant: AraiKensuke's other 26 repos, MoG_tools, Tips4FastComputation,
StateSpaceMarkedPointProcess, aliyousefi (5 repos), deng-xinyi fork. No GitHub account found
for Long Tao; Rezaei is Mohammad Reza Rezaei, no confirmed code. Empty: online/stepwise EM
encoder, any probe/high-D version, `jifimogs`.

`diag_cov` reset rules (`gibbsApprMxMutil.py:443-490`): degenerate posterior samples; centre
>5σ off track; centre posterior variance >5× field width; <4,000 stationary iterations with
v1>1 and <K spikes; width <1e-4 with <K spikes; broad (σ²>2) low-peak (λ₀/σ<1.25) with <K
spikes; free component with <K spikes. Comment :445-451: spatial parameters update during
silence (absence of spikes is informative about position), mark parameters do not →
(inferred) asymmetric forgetting: exposure/counts accrue during silence, mark moments only decay.

## Lessons for offline decoding (finding numbers refer to clusterless-model-findings.md bullets)

1. **Per-electrode K split by amplitude class** (Arai: mark-GMM BIC 1–7 non-hash / 1–10 hash,
   then per-cluster 1-D position BIC; `fitutil.py:163-215`). We only tried global K
   (64/128/256); hash takes 43–46 of 64. Untried. Joint-GMM K selection failed before on
   the mark GLM, so variational pruning alone is unlikely to fix it.
2. **Hash defined by spatial coverage** (`sepHash`, `fitutil.py:87-127`: walk down from the
   largest amplitudes until spikes cover ≥80% of well-occupied bins), with separate priors
   for hash vs non-hash (`clstr_hyp_prms.py:2-17`). Tao: mixture fits hash worse. Untried:
   use the boundary to set separate K budgets / prior strength and the support of β·q(m).
3. **Priors / pruning for weak components** (`gibbsApprMxMutil.py:143-213`: Gamma(1.1,B)
   λ₀, InvGamma σ², weak IW Σ centred on global spread). Our noise floor is already
   stronger. Untried: Arai's reset rules as post-fit pruning of broad low-peak components;
   a Gamma prior on component rate.
4. **Parameter uncertainty / overconfidence.** Arai decodes with point medians
   (`sumojam/mkdecoder.py:246`); Rezaei's 1-D 95% HPD covers 80.5%. No source fixes it.
   Ours: Laplace rate-map predictive didn't help, seed ensembles did (+8–9). Untried
   hypothesis: ensembles over mark-parameter draws or perturbed EM restarts.
5. **Within-session non-stationarity** (Arai Fig. 9B). Offline analogue, untried:
   forward-backward smoothing of rate-map sufficient statistics over time blocks
   (time-varying λ_k(x)), mark parameters fixed.
6. **No-spike term** (`noninformative_silence` switch; Rezaei App. B): nothing new.
7. **Fake out-of-maze exposure** (pp. 29–30, `setup_fkpth.py`): our rate cap and ℓ=10 prior
   already handle extrapolation. Low value.
8. **Tao time-rescaling diagnostic**: own-mark rescaling τ_j = Σ_k g_k(m_j) C_k(s_j) +
   β q(m_j) s_j, O(n_spikes·K), with u_j = τ_j / b(m_j) binned by amplitude class — the
   missing piece vs what we've done (ground, per-component, PIT, mark CDFs, count misfit).
   Diagnostic, not a decoding gain.
9. **Non-Gaussian marks**: no source addresses them.
10. **Why KDE wins on an SFA03 fold**: no source explains it; sumojam has an unrun harness.
