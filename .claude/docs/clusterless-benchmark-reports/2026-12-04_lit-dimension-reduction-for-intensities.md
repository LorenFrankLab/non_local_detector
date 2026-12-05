# Sufficient dimension reduction for point-process intensities, adapted to marks

Subagent report, saved 2026-12-04. Text is the agent's own; reading only, nothing was run.

---

## SDR for point-process intensities, adapted to finding position-informative mark directions

**What I could read.** The full spatstat `R/sdr.R` source and its Rd files. The Šedivý, Staněk, Kratochvílová & Beneš (2013, Adv. Appl. Prob.) paper in full (open PDF). Guan & Wang (2010) only through the OUP HTML page, which a fetch tool paraphrased; the equations came through garbled and the PDF was paywalled (403). Guan (2008, JASA) is titled "On consistent nonparametric intensity estimation for inhomogeneous spatial point processes"; I read its abstract only. **arXiv 1704.05046 is not the Staněk paper**: it is Sun et al., counting-process SDR for censored outcomes. The slicing paper is the 2013 one above. I found no source for NNIR or TSE. The classical formulas (Li 1991 SIR; Cook & Weisberg SAVE; the Li & Wang 2007 DR kernel) are from memory and I did not re-check them.

### 1. Setting and theory (as stated in the sources)
- **Observed:** a point pattern N and a p-dimensional covariate field X(s), assumed stationary Gaussian and standardised (G&W §2.1).
- **Order-k central intensity subspace S_k:** the smallest S(B) with λ_k(s₁..s_k) = f_k(B'X(s₁)..B'X(s_k)) (§2.3). The central subspace is the union of the S_k (§2.4). Under the factorisation condition (Poisson, Neyman–Scott, LGCP) it equals S₁ (§2.5).
- **Why inverse regression works:** the point process is treated as a binary field Y(s). The Y=0 slice is trivial, so only moments of X at the points matter. Campbell's theorem makes averages over points converge to intensity-weighted moments (Šedivý Lemma 1, eq. 5–6).
- **Validity conditions:** Gaussianity gives the linearity condition (§3.1) and the constant-variance condition (§3.2).
- **Tests:** d₀=0 is tested by torus-shifting N against X (§4.1). d₀=1 is checked only graphically (§4.2).
- **Šedivý et al.:** they slice the points by their own marks, V̂ = Σ_j p̂_j m̂_j m̂_j' (eq. 23), back-transformed as β = Σ^{-1/2}η (eq. 24).

### 2. The R implementation (`sdr.R`)
- **No slicing at all.** There is one slice, the points, contrasted with the background distribution of the covariates.
- **L40–47:** mean and covariance are taken over all pixels with equal weight, dropping NA pixels. Covariate values at the points come from `safelookup`. Then z = (Y−m)V^{-1/2}. There is no point weighting and no edge correction.
- **SIR (L172–185):** B = V^{-1/2}z̄. Exactly one direction; `Dim` is ignored.
- **SAVE (L152–169):** M = (I − cov(z))², with cov centred at the mean over the points.
- **DR (L102–125):** M = [(z'z/n − I)² + M2 + M3]/3. M2 = (z̄z̄')² and M3 = ‖z̄‖²z̄z̄' are algebraically identical, so M = [(S−I)² + 2‖z̄‖²z̄z̄']/3. This matches Li–Wang DR reduced to a single slice (my derivation).
- **Back-transform:** B = V^{-1/2}U in every method.
- **NNIR (L129–149):** M = [mean of (z_i − z_nn(i))(z_i − z_nn(i))']^{-1}, using spatial nearest neighbours. It targets second-order (clustering) structure.
- **TSE (L188–230):** DR for S₁, then NNIR projected onto the orthogonal complement of S₁.
- **dimhat (L254–273):** picks the k maximising λ_k/λ_{k+1}, after adding a 1e-6 ridge. `maxdim <- max(ncov-1,5)` (L262) looks like it should be `min`. As written it restricts nothing, and gives NA entries when ncov < 6. The Rd states the ratio inverted (λ_k/λ_{k−1}).
- **subspaceDistance (L234–252):** the largest singular value of P₀−P₁, i.e. the sine of the largest principal angle.

### 3. Mapping to our problem (inference)
**(b) Point-process SDR proper (time as space).** The covariates are functions of time, φ(x(t)). The single-slice SIR is then the spike-triggered average and SAVE the spike-triggered covariance. It finds directions in **position-feature space**. With mark slices (Šedivý) it gives mark-sliced place fields. **This is the wrong question**, and slicing a 16–900-D mark is infeasible anyway.

**(a) Per-spike inverse regression, predictor m and response x, is correct.** The reason:
- Spikes sample the joint density π(x)p(m|x), with π ∝ occupancy × rate.
- x ⊥ m | B'm is equivalent to p(m|x) = p(B'm|x)·r(m) with r(m) independent of x.
- r(m) then cancels from the marked-Poisson log-likelihood over x, and the ground term has no m in it.
- So the central subspace is exactly the set of mark directions that suffice for decoding.
- **It does not depend on the weighting π, provided the support is the same.** Weighting changes only estimator efficiency and the marginal on which linearity must hold.

**What the point-process theory adds:** little beyond Campbell's justification. Its useful export is the shift test: circularly shift position against spikes, which respects dependence between spikes, where iid chi-square null distributions do not hold.

**Mixture structure.**
- E[m|x] = Σ_k w_k(x)μ_k. With a shared within-unit covariance, SIR spans the Σ^{-1}(μ_k − μ̄) whose weights vary with position. This needs H−1 ≥ (number of units).
- Covariance changes across position (amplitude variability along templates, different units active) need SAVE or DR.
- The marginal of m is a mixture, so linearity fails. The directions found are still informative but may be neither minimal nor exhaustive.

**Weighting.** Report both spike-weighted p_h and equal 1/H slice weights, so wells do not dominate.

**2-D.** Use occupied cells as slices, merging cells below a minimum count, or a smooth position basis (the CCA form below).

### 4. Recipe (my proposal)
1. **Select training spikes:** running only (speed > ~4 cm/s, to exclude replay), with time blocks interleaved train/test.
2. **Pre-reduce:** y = Q'(m − m̄), with Q the top K = 64–128 training PCs of the noise-whitened marks.
3. **Standardise:** Σ = cov(y), Σ_γ = Σ + γI, z = Σ_γ^{-1/2}y.
4. **Slices h:** 5–10 cm bins per arm, or 2-D cells; n_h ≥ ~50 for SIR and ≥ ~5K for SAVE. Compute μ̃_h and S̃_h in z coordinates.
5. **Kernels:**
   - SIR: M = Σ_h p_h μ̃_h μ̃_h'.
   - SAVE: M = Σ_h p_h (I − S̃_h)².
   - DR: M = 2Σ_h p_h(S̃_h + μ̃_hμ̃_h' − I)² + 2(Σ_h p_hμ̃_hμ̃_h')² + 2(Σ_h p_h‖μ̃_h‖²)(Σ_h p_hμ̃_hμ̃_h').
6. **Eigenproblem:** Mη = λη; B = QΣ_γ^{-1/2}η_{1:d}, which is D×d. Smooth alternative: CCA of y against a spline or eigenmode basis Φ, M = Σ^{-1/2}C_yΦ C_ΦΦ^{-1} C_Φy Σ^{-1/2}.
7. **Choose d:** keep the eigenvalues above the 95th percentile of 99–199 circular shifts (≥30 s). Also report d = 16.
8. **Keep units:** the noise covariance of the projection is B'B; use it for kernel widths.

### 5. Comparing with pca16 without a decoder
- **Principal angles** between orth(B) and V₁₆ in noise-whitened coordinates; also tr(P_pca M)/tr(M).
- **Held-out mean information:** Pillai's trace tr[(B'ΣB)^{-1}B'Σ_between B], computed on test spikes.
- **Held-out second-moment information:** mean log N(B'm; μ_h, S_h) − log N(B'm; μ, Σ), with shrunk slice Gaussians, in nats per spike.
- **Curves:** all of the above for d = 1..32, for SDR and PCA, with the full-K value as ceiling and the shift null as floor.
- **Key point:** a full-covariance mark mixture in 16-D is rotation-invariant. **SDR can only help if information lies outside pca16, or if a much smaller d (3–6) keeps it.** The second case matters for KDE, which collapses above about 4 dims.
- **Pre-check that needs no fitting:** the whitened covariance eigenvalues give the template variance beyond PC16, Σ_{i>16}(λ_i − 1).
- **Decoder test that would settle it:** sdr-d versus pca16 in the mark GLM or tuned KDE, scored by flat-referenced held-out information, plus a sanity check of replay content.

### 6. Risks
- **Behavioural state:** immobility spikes include non-local content.
- **Burst amplitude attenuation:** SAVE may encode rate or burst state rather than place.
- **Artifacts at wells:** they are position-locked. Drop well bins and check whether loadings are common-mode across contacts.
- **Drift confounded with behavioural trends:** centre the marks within time blocks.
- **Overfitting:** the noise floor is roughly (H−1)/N.
- **Amplitude carries real information:** never normalise waveforms per spike. SIR down-weights high-variance directions, which can favour noise directions.

### 7. Alternatives
- **LDA on position bins:** the same eigenvectors as SIR with the same slices.
- **CCA with a position basis:** the same as SIR with soft slices; the best fit for 2-D.
- **Reduced-rank regression of m on φ(x):** mean structure with rank control, but no Σ^{-1} standardisation unless weighted.
- **Contrastive PCA:** between-position covariance minus α × noise covariance. No normalisation, and α must be tuned.
- **Heteroscedastic LDA / QDA:** captures covariance changes, like SAVE.

### 8. Verdict
Worth a cheap try: it is a generalised eigenproblem on the cached arrays. Expect the main payoff to be a low-d subspace for KDE rather than beating pca16 at d = 16.

**Smallest test:** one high-contact shank (for example RS58), running spikes, 1-D bins, alternating 2-min blocks, K = 64. Compute SIR and DR, the principal angles to pca16, and the held-out Pillai and Gaussian information curves against the shift null. Stop if pca16 holds ≥ ~90% of the full-K held-out information (a target, not a hard threshold) and no d ≤ 6 SDR subspace approaches it.

Downloads are in /private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/lit_sdr/ (code/sdr.R, code/*.Rd, papers/sir_marked_sets.pdf and .txt).

**Sources**
- https://raw.githubusercontent.com/spatstat/spatstat.explore/master/R/sdr.R (and man/sdr.Rd, man/dimhat.Rd, man/subspaceDistance.Rd)
- https://academic.oup.com/jrsssb/article/72/3/367/7076434 (Guan & Wang 2010, DOI 10.1111/j.1467-9868.2010.00738.x)
- https://ideas.repec.org/a/bla/jorssb/v72y2010i3p367-387.html
- https://ideas.repec.org/a/bes/jnlasa/v103i483y2008p1238-1247.html (Guan 2008)
- https://www.cambridge.org/core/journals/advances-in-applied-probability/article/sliced-inverse-regression-and-independence-in-random-marked-sets-with-covariates/CF791904D1C6B5E0ED54546728DAEEFD (DOI 10.1239/aap/1377868532)
- https://arxiv.org/abs/1704.05046 (checked: an unrelated paper)
- https://search.r-project.org/CRAN/refmans/spatstat.explore/html/sdr.html
