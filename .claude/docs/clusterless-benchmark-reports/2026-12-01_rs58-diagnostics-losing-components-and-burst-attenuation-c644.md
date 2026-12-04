# rs58-diagnostics-losing-components-and-burst-attenuation-c644

Agent report recovered from the session transcript (agent `ac6445abd631c3b69`). 1 message(s), 2026-12-01 14:34 to 2026-12-01 14:34 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-01 14:34 UTC)**

## RS58 diagnostics: losing components and burst attenuation

I ran both diagnostics on breeze. The losing components mostly come from rate maps that are too confident, not from small-n covariance, time drift or bursts. Burst attenuation is real and replicates, but probably matters less for the score than the maps do. Everything ran on CPU, ≤30 threads, no GPUs. tmux sessions were `diag2_d1`, `diag2_all` and `diag2_shrink`; all have finished. I changed no library code, pushed nothing, and touched no existing files.

**Models used:** the PR #271 pickles `exp/rs58_f{0..4}_probe_64_nogeom_full_none_100_noise_covariances_measured_emission_knot_spacing_3_5_model.pkl`, loaded with `pkg271/src`. All 5 folds unpickled fine. I did not use the newer gpum/gpum3 fits.

**Census reproduced:** fold 0 gives 690 components, 93.12 nats/s, 273 negative summing to −15.08. Per-component difference from the census is at most 3e-6. One correction to the brief: the 690-component census was fold 0 only, not folds 0–1.

**All 5 folds:** negative sums are −15.1, −6.3, −14.0, −10.6 and −25.1 nats/s. That is 1245 of 3468 component-folds, −71.1 in total.

## Diagnostic 1: why components lose held-out identity information

### Confirmed

**1. The rate maps are uniformly too confident.**
- Every fold has in-sample (training) identity info of 171–188 nats/s against 83–145 held out. Per component, held ≈ 0.85 × in-sample − 0.063 nats/s.
- I ran a no-refit counterfactual: shrink each component's log rate map toward its mean (log λ̂ = c + α(log λ − mean)), keeping its mean rate and the mark model fixed.
- With uniform α = 0.7–0.8 (the optimum is the same in every fold), held-out identity info rises by +11.7, +3.2, +13.6, +5.9 and +17.5 nats/s. The negative mass roughly halves, from −71 to −33.
- Shrinkage also changes the multiunit-rate term, so I counted it too. Identity plus multiunit changes by:
  - α = 0.8: +11.3, −2.9, +15.5, +3.9, +16.4 (mean +8.8)
  - α = 0.9: positive in every fold (mean +6.2)
- Shrinkage that depends on spike count (α_k = n_k/(n_k+n0)) is worse than uniform at every n0. So this is a global overconfidence of the maps, not small-sample noise.
- The rate-map prior is weak and the same for every component: a 2-nat SD per spline coefficient (`GLM_LOG_RATE_PRIOR_STD = 2.0`), 91 coefficients at 3.5 cm knots.
- At the spike level the loss is spread out: spikes below −4 nats add up to only 0.2–3 nats/s per fold.

**2. Two kinds of component carry the negative mass (87% between them; they overlap).**

| Class | Share of negative mass | What it looks like |
|---|---|---|
| Weakly tuned (in-sample info < 0.1 nats/s; 1739 components, 55% negative) | −37.5 (53%) | Many small losses; their held-out info is just in-sample info minus the fixed per-component cost |
| Near-duplicate or heavily shared (max Bhattacharyya coefficient > 0.5, or mean responsibility < 0.5) | −34.6 (49%) | Over-split units with jagged, complementary rate maps |
| Neither | −9.2 (13%) | — |

- The EM's E-step assigns spikes using position as well as marks (responsibilities ∝ λ_k(x)·g_k(m)). For near-identical pairs this splits one unit's spikes by position, so the pair looks informative in-sample but not held out.
- Highly overlapping pairs (coefficient > 0.5) have weakly correlated rate maps (median 0.25, about 30% anticorrelated), against about 0.5 for less-overlapping pairs.
- In fold 4, 79% of these pairs lose information held out (median pair −0.33 nats/s against +0.55 in-sample). Fold 4's negative mass is mostly in overlap groups (−15.8 of −20.4).

**3. The negative mass is not an artifact of how information is attributed to components.**
- Attributing by the position-aware responsibilities makes it worse: −107 instead of −71.
- Summing within overlap groups (coefficient > 0.3), so attribution inside a group cannot matter, still leaves −52.

**4. Rank effect sizes.** AUC = P(variable is higher in a negative component than in the rest); 0.5 means no separation.
- Good separators:
  - in-sample info: 0.25 (fold range 0.20–0.32)
  - held-out map correlation: 0.29
  - Skaggs spatial info: 0.33
  - same-component burst fraction: 0.34
  - far130 (share of the component's covariance excess on contacts >130 µm from its peak): 0.62
  - map sparsity: 0.64
  - spread in time (time entropy): 0.60. Losing components fire uniformly in time; they are not episodic.
- Not separators:
  - n_k: 0.49 pooled, and inconsistent across folds (0.38–0.55)
  - spikes per covariance parameter: 0.50. The median is only 0.8, yet it doesn't matter.
  - number of covariance dimensions above noise, held/train rate ratio, held-out mark drift, time distance of the component
  - same-shank neighbour within 15 ms (burst_any): about 0.46, but uninformative because 91–94% of spikes on these busy shanks have one
- Leave-one-fold-out classification on variables available at fit time reaches AUC 0.75 (logistic or tree), and 0.73 with in-sample info alone. But the top-ranked set holds only 47% of the negative mass. Large, tuned components also contribute: the top quartile by n holds −35 of −71.

**5. Time and drift are mostly behaviour.**
- Per-spike identity info falls with distance from the training data in folds 0, 2 and 4. Fold 0's distant stretch is the session start, 77% immobile, at −0.046 nats/spike.
- While running, the decline is modest: fold 2 goes from 0.18 to 0.14, fold 4 from 0.18 to 0.12.
- A component's immobile fraction doesn't predict negativity (AUC 0.54).
- Most of the negative mass comes from immobile spikes in folds 0, 2 and 3. In fold 4 it comes from running spikes (−35).

### Spot checks (`f0_worst.png`, `f4_worst.png`)
- **Fold 0 e3 k35** (−1.6 nats/s alone, 1522 spikes, 150 µV): a near-duplicate of k3, jagged overfit map, held-out tuning anticorrelated (−0.26). Fold 0's held-out block covers only a few positions, mostly immobile at the wells.
- **Fold 4 e3 k29** (−1.96 nats/s): one sharp field and about 0 Hz elsewhere. Its held-out spikes fall where the map says about 0 Hz. Its waveform has an odd positive lobe and it fires in episodes.
- **Fold 4 e1 pairs k15/k36, k59/k42, k0/k3** (coefficient 0.8–0.9, mean responsibility 0.2–0.25): spiky maps that don't match their mark-only empirical tuning.
- **Large low-tuning clusters** (fold 4 e10 k21, e7 k61, e10 k56; 15–25k spikes, Skaggs < 0.1): fitted maps are jagged around a flat empirical rate.

### What it means for the model
- Main fix: stronger or adaptive regularization of the rate maps. Options are a global temperature or shrinkage on log-rate deviations, a smaller prior SD, or wider knots, chosen by held-out score.
- Second fix: merge or penalize near-duplicate components, and stop position-aware EM responsibilities from partitioning one unit by position. For example, use mark-only responsibilities for duplicate pairs, or tie the maps of components that share most of their spikes.
- Small-n covariance shrinkage, episodic components and bursts are not the dominant cause.

### Suspicions, not yet tested
- That the shrinkage gain carries over to the harness score. Mine is identity plus multiunit log-likelihood without the background term β q(m) and without the HMM. Next step: rescore shrunk maps with `decompose_information` / `frozen_flat` in the harness.
- That the position-aware E-step is what makes duplicate maps complementary. This is consistent with the map correlations and the spot checks, but a refit with mark-only responsibilities would be the real test.

## Diagnostic 2: burst attenuation

**Selection:** "unit-like" components have census peak ≥150 µV, refractory violations <1% at <1.5 ms (among spikes with responsibility >0.8), and ≥300 clean spikes. That gives 91–100 per fold. A clean spike has its most likely component k with responsibility >0.9. The ISI is to the previous spike with the same most-likely label.

**Measures:** gain = projection of the whitened mark onto the component mean direction, divided by |μ|. I adjusted by regression on position group, speed bin and 60 s time block, relative to isolated spikes (previous same-label spike >100 ms earlier).

### Confirmed

**Gain vs ISI** (training blocks, 5 folds pooled; 95% CI from bootstrapping over components):

| ISI (ms) | Spikes | Gain | Held-out gain |
|---|---|---|---|
| <5 | 11,363 | 0.920 [0.903, 0.936] | 0.927 |
| 5–10 | 40,933 | 0.935 [0.924, 0.946] | 0.942 |
| 10–15 | 33,838 | 0.949 | 0.954 |
| 15–30 | 51,950 | 0.962 | 0.965 |
| 30–100 | 85,031 | 0.978 [0.973, 0.981] | 0.978 |

- It replicates on training and held-out blocks in every fold (gain at <5 ms is 0.89–0.96 in all 10 fold × split cells) and on all 11 shanks (0.86–0.93 at <5 ms). Shank e10 is weakest at 0.983.
- 78% of components have gain <0.95 at <5 ms. Burstier components attenuate more (Spearman −0.21).

**Shape changes as well as gain.**
- After adjusting for time block, the mean change orthogonal to the component direction exceeds its null by about 1.5 noise SD at <5 ms. The change along the mean at the same ISI is about 1.7 noise SD (median |μ| = 21.8). The two are comparable, and the held-out blocks show the same.
- In raw µV, distal contacts attenuate more than the peak contact. At <5 ms the amplitude ratio is 0.917 at the peak contact, 0.891 at 40 µm and 0.868 at 80 µm.
- Residual energy per dimension drops slightly (−0.06 at 5–10 ms), so followers are not noisier.

**It is same-source, not collisions.** Spikes isolated from their own component whose previous shank spike is a different component with a peak contact within 80 µm show gain 0.991 at 0–2 ms and 1.00–1.007 at 2–100 ms.

**The estimate is conservative.** After a clean anchor, followers at 2–5 ms that are shape-matched (cosine >0.9) carry a different component label 54% of the time, against 31% at 30–100 ms. Attenuated followers move to sibling components, and the >0.9 confidence rule plus the −100 µV detection threshold both pull the measured gain toward 1.

**How much is at stake:**
- Spikes whose previous same-label spike is 5–15 ms earlier are 13.3–14.1% of spikes but carry 30–32% of held-out identity info.
- At 15–30 ms: 12.5% of spikes, 17–21% of info. At <5 ms: 3.7% of spikes, 4–6% of info.
- Unit-like components carry 43–51% of all identity info.

### What it means for the model
- A history-dependent mark model is justified as a gain (and partly a footprint) shift by time since the same unit's last spike, with recovery over about 100 ms. This explains why a global heavy-tail widening hurt: it widens every component instead of moving burst followers.
- The score-relevant upside is probably small. From model parameters, scaling the mean by the measured gain would raise held-out mark log-likelihood by about 3.3–6.3 nats/s (mark density only). But the score is relative to a frozen-mark flat that shares the mark model, so that mostly cancels. Only the label migration to siblings with different rate maps can move the score.
- This is not measured; a refit test is needed. The Diagnostic 1 fixes look like the larger lever.

**Not tested:** theta-phase confound on amplitude, and the 0–2 ms pile-up (shape-matched followers there have gain 1.43, which looks like superposition or double detection).

## Where things are (all in `/cumulus/edeno/lowocc/pr271/diag2/`)
- **Scripts:** `d1_features.py`, `d1_analyze.py`, `d1_final.py`, `d1_shrink.py`, `d1_mua.py`, `d1_groups.py`, `d1_tails.py`, `d1_timedist.py`, `d1_spotcheck.py`, `d2_burst.py`, `d2_aggregate.py`, `d2_markgain.py`; launchers `run_all.sh`, `run_shrink.sh`.
- **Summaries to open first:** `d1_analyze.txt`, `d1_final.txt`, `d1_shrink.txt`, `d2_summary.txt`.
- **Other summaries:** `d1_mua.txt`, `d1_groups.txt`, `d1_tails.txt`, `d1_timedist.txt`, `d2_markgain.txt`, `f0_worst.txt`, `f4_worst.txt`.
- **Figures:** `f0_worst.png`, `f4_worst.png`.
- **Per-fold data:** `f{0..4}_comps.json`, `f{0..4}_spikes.npz`, `f{0..4}_burst.json`, `f{0..4}_shrink.json`, `f{0..4}_pairs.json`.
- `v1/` holds the first run's outputs, before I added the position-aware attribution.
