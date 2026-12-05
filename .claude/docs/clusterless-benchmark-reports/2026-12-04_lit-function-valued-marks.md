# Function-valued and high-dimensional mark statistics for diagnosing spike dependence

Subagent report, saved 2026-12-04. Text is the agent's own; reading only, nothing was run.

---

## Functional and high-dimensional mark statistics for diagnosing spike dependence (reading only)

**Sources checked.** All four papers exist and I read them:
- Ghorbani, Cronie, Mateu & Yu, *TEST* 30(3):529–568, 2021 (author order and volume confirmed on Crossref; the arXiv v1 lists Cronie first).
- Eckardt, Comas & Mateu, arXiv 2307.05101.
- D'Angelo, Adelfio, Mateu & Cronie, arXiv 2208.09233.
- Eckardt, Myllymäki & Särkkä, arXiv 2609.26727 (Sep 2026).

Comas, Delicado & Mateu, *TEST* 20:503–523 (2011) is confirmed. "Comas 2013" is Comas, Mehtätalo & Miina, *SERRA* 27 (cited in 2307.05101); I did not read it.

### 1. Definitions and estimators
- **Stoyan t-correlation:** k_t(τ) = E₀τ[t(m₀, m_τ)] / E[t(M, M′)], with M, M′ iid from the mark distribution. The **mark variogram** uses t = ½‖m−m′‖² (2609 eqs 5–6). Schlather's E(τ) and V(τ) are the conditional mean and variance of a mark given another point at lag τ.
- **Function-valued versions:** apply the test function pointwise in s and integrate, e.g. γ(r) = ∫ E₀,r[½(f(s)−f′(s))²] ds (2307 §2.1.1). The estimator (eqs 7–8) is a kernel-smoothed pair sum ℓ(t)·K_b(d−r)·e divided by 2πr|W|·λ̂²·ĝ(r)·ĉ_t.
- **Ghorbani et al. Def. 9, eq 20:** a t-weighted reduced moment measure. Each pair is weighted by t / (ρ(x,l,f)·ρ(x′,l′,f′)), where ρ is the full marked intensity, mark density included. The normalised version K̄_t = K_t / K_G (eq 23) is constant under location-dependent independent marking (eq 24). The unbiased estimator is Thm 1, eq 27, with edge corrections in Cor. 1. The practical estimator (eq 28) assumes ρ does not depend on the functional mark.
- **Mark distance correlation:** κ_R(r) = dCor of the paired marks within each distance bin, then LOESS-smoothed (2609 eqs 13, 16–18). The partial version (eq 14) controls for extra marks c(x), c(y).
- **spatstat** (spatstat.explore @c69c8cbd, `R/markcorr.R`):
  - `markcorr` returns Σ f(mᵢ,mⱼ)·eᵢⱼ·K_h(r−dᵢⱼ) / (E_f · Σ eᵢⱼ·K_h(r−dᵢⱼ)) (sewsmod, l.832–853). The kernel is Gaussian via `density.default`, with the same bandwidth for numerator and denominator.
  - E_f is the mean of f over all n² mark pairs, including i=j (l.442).
  - Edge correction is Ripley isotropic (l.591) or translation (l.576).
  - The only hook for inhomogeneity is `weights`, which multiplies each pair by wᵢwⱼ (l.555). There is no inhomogeneous `markcorr`.
  - `markvario` uses f = ½(m₁−m₂)² (l.14) with E_f = var(m) (l.35). `Emark` uses f = m₁ (l.136). `Kmark` uses a constant λ (l.268).
  - Marks are scalar only; data-frame marks are processed column by column.
- **Function-valued software:** only SppFDA (github carlescomas/SppFDA). It uses homogeneous λ, an Epanechnikov kernel with bandwidth 0.15/√λ (`R/FunCrossMark.R:76–80`) and isotropic edge correction. I found no package for inhomogeneous function-valued marks.

### 2. What each statistic can and cannot detect
- Ghorbani §8 separates two questions: (i) interaction between groups of points classified by their marks, and (ii) dependence between marks given the points. Their eqs 13–14 factor the pair correlation as g_Ψ = γ^M · g_G.
- Every paper uses random labelling (permuting marks) as its Monte Carlo null. That null is rejected by any dependence between marks and location. D'Angelo §6.1.1's "dependent" example is just a location-specific mean. 2609 §3.5 warns that exceeding the envelope at all lags may be a first-order trend.
- Schlather's E/V (JRSSB 2004) target dependence between marks and points (density-dependent marks), not dependence between marks.
- The only construction here that would remove covariate-driven similarity is eq 20/27 with the full marked intensity. The authors drop it in practice (eq 28).
- Partial dCor with position as the control is the other candidate. However, pdCor = 0 does not imply conditional independence (Székely & Rizzo 2014 §4.2, with counterexamples). 2609 §3.2 claims it does; that claim is wrong.
- None of these papers handles a mark distribution driven by a time-varying covariate path.

### 3. Proposal for our data (my inference, not from the literature)
- **(a) Statistic.** Use the whitened mark variogram γ̂(τ) = mean of ½‖mᵢ−mⱼ‖² over pairs in log-spaced lag bins from 0.5 ms to 1 s, per electrode group and across groups. The κ_R curve is optional; it is form-agnostic but its magnitude is not an effect size (2609 §3.5).
- **(b) Null.** For each pair, swap mⱼ for a mark j* chosen so that:
  - x(t_j*) is within δ of x(t_j), in the same direction and speed bin;
  - |t_j* − tᵢ| is 5–120 s, local enough to cancel drift.

  Report R(τ) = γ̂(τ) / γ̂₀(τ); values below 1 mean marks are more similar than position explains. A second null simulates mⱼ from the fitted λ(x(t_j), ·), which tests the model and independence together. Eq 27 targets the same quantity, but its 1/λ(m) weights would blow up in 16-D.
- **(c) Inhomogeneous rate.** Weight each pair by 1/(λ_G(tᵢ)·λ_G(tⱼ)) (eq 28; spatstat `weights`), or better, stratify by running vs immobility.
- **(d) Effective number of spikes.** The literature gives no such reading. Campbell–Mecke gives one. Let fᵢ = log λ(x_a, mᵢ) − log λ(x_b, mᵢ) be each spike's evidence for position a over b. Then Var(Σfᵢ) = ∫f²ρ + ∬ f·f′(ρ⁽²⁾ − ρρ); the Poisson model drops the second term. So:
  - VIF(L) = 1 + [Σ_{i≠j, |Δ|≤L} fᵢfⱼ − E_null(the same sum)] / Σfᵢ²
  - n_eff = n / VIF

  This is an unnormalised mark-weighted K with t = f·f′. By Ghorbani's Lemma 1 it includes both burst clustering of the points (K_G) and mark similarity. A normalised mark correlation alone would miss the clustering half. √VIF can be compared directly with the measured over-confidence.

### 4. Pitfalls specific to our data
- **Clip overlap:** at lags shorter than the clip (28 samples, about 0.9 ms) the two marks share voltage samples, and double detections occur. Exclude or flag these lags.
- **Refractoriness and dead time:** same-unit pairs are missing below about 2 ms, so the variogram rises there. That is not "independence".
- **Bursts (2–10 ms):** marks are similar but smaller. Pair the variogram with an Emark-type mean shift. The amplitude decrement also pushes later burst spikes below threshold, which biases selection.
- **Threshold truncation:** shrinks mark variance. Near-threshold hash and joint multi-unit activity during ripples look like shared similarity.
- **Drift:** a null drawn from far-apart times inflates γ̂₀ and creates false similarity at every lag. Keep matched pairs local in time.
- **Missing covariates:** theta phase or speed can masquerade as spike dependence. For the decoder this still counts as a violation, since it assumes independence given x only.

### 5. Likelihood models for dependent marks
- Intensity-marked Cox processes: Ho & Stoyan, *SPL* 2008.
- Conditionally heteroscedastic intensity-dependent marking of log-Gaussian Cox processes: Myllymäki & Penttinen, *Stat. Neerl.* 2009.
- Geostatistical marking with preferential sampling: Diggle, Menezes & Su, *JRSS-C* 2010.
- Growth-interaction processes (Renshaw & Särkkä 2001; Ghorbani App. A), and marked Gibbs processes through Papangelou intensities (Ghorbani App. D.2).
- Mark–covariate tests by random shift: Dvořák et al., arXiv 2005.01019.

None of these models dependence between marks at short time lags given a covariate. The usable component for that is a self-exciting marked model (marked Hawkes/ETAS), which is outside this literature and I did not review it. I found no marked Neyman–Scott model in what I read.

### 6. Verdict
It is worth an afternoon. The literature contributes vocabulary and a warning: its nulls are confounded by position. It does not give a ready tool. The most informative plot is R(τ) against log τ, with permutation bands and lines for run and immobility. Put √VIF(L) on the same lag axis, read against the measured over-confidence.

**Downloads:** papers in `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/lit_funmarks/papers/`; source clones in `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/lit_funmarks/code/`. No downloaded code was executed.

**Sources**
- https://arxiv.org/abs/1911.13142 ; https://doi.org/10.1007/s11749-020-00730-2
- https://arxiv.org/abs/2307.05101
- https://arxiv.org/abs/2208.09233
- https://arxiv.org/abs/2609.26727
- https://arxiv.org/abs/2605.13187 (D'Angelo, Adelfio & Eckardt 2026, local χ² tests; abstract only)
- https://arxiv.org/abs/2005.01019
- https://arxiv.org/abs/1310.2926 (Székely & Rizzo 2014)
- https://doi.org/10.1007/s11749-010-0215-1
- https://ideas.repec.org/a/bla/jorssb/v66y2004i1p79-93.html
- https://github.com/spatstat/spatstat.explore ; https://github.com/spatstat/spatstat.univar ; https://github.com/carlescomas/SppFDA
- Crossref DOIs: 10.1111/j.1467-9574.2009.00433.x ; 10.1016/j.spl.2007.11.013 ; 10.1111/j.1467-9876.2009.00701.x
