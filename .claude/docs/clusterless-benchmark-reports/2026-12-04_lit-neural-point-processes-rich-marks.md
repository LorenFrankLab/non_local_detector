# Neural point processes with rich marks: what transfers

Subagent report, saved 2026-12-04. Text is the agent's own; reading only, nothing was run.

---

## Neural STPP and conditional-generator TPP papers: what transfers to clusterless decoding

The papers' parts that need a flow, attention or a generator do not transfer to our setting. The part that does is the idea of history-dependent mixture weights, and only in **additive** form. That form fits our mixture at the same O(K) cost per position bin. Nothing was run; this comes from reading both papers and both code repositories.

**Sources:**
- Both PDFs came from arXiv; neither was found locally.
- Paper texts are in `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/lit_neuraltpp/papers/`.
- Code clones are in `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/lit_neuraltpp/code/`.

### 1. Chen, Amos & Nickel, "Neural Spatio-Temporal Point Processes" (ICLR 2021, confirmed)

**Model.**
- The intensity is split as λ*(t,m) = λ*(t)·p*(m|t) (Eq. 7). Because p* is a normalized flow, the integral over mark space disappears (Eq. 8). The time integral of λ* is solved numerically as part of the ODE state (`models/temporal/neural.py:21-27`).
- In code the ground intensity is `sigmoid(·−2)·50`, so it is capped at 50 events per time unit (neural.py:27). The paper does not mention this cap.
- The hidden state h(t) follows an ODE between events and jumps at each event through a GRUCell whose input is the event's mark (Eqs. 10–12; neural.py:137, 197-213; `tpp_cond` defaults on, `train_stpp.py:459`).
- **Time-varying CNF:** a flow that depends on time but not on history (Eq. 13).
- **Jump CNF:** a CNF whose drift depends on h, plus a jump at each event made of 4 radial flows, with parameters produced by a hypernetwork from (t_j, m_j, h) (Eqs. 15–18; `models/spatial/jumpcnf.py:49, 124-129`; App. D).
- **Attentive CNF:** the CNF drift is a causally masked, Lipschitz multi-head attention over all earlier events' flow trajectories (Eq. 19; `attncnf.py:47-65`). It uses a lower-variance Hutchinson trace estimator (App. E).

**Data and results.**
- Marks are 2-D for most datasets; BOLD5000's mark dimension is not stated.
- Sequence lengths and splits: Pinwheel 4–108 events; Earthquakes 18–543 (950/50/50 sequences); COVID 3–323 (1450/100/100); BOLD5000 6–1741 (1050/150/220); Citibike 9–231 (App. C).
- The metric is held-out log-likelihood per event, on standardized marks, over 3 runs (Table 1; App. D).
- Spatial log-likelihood, in the order conditional KDE / time-varying CNF / Neural Jump SDE (a GMM conditioned on h) / Jump CNF / Attentive CNF:

| Dataset | Cond. KDE | Time-varying CNF | Neural Jump SDE | Jump CNF | Attentive CNF |
|---|---|---|---|---|---|
| Pinwheel | −2.96 | −2.19 | −2.08 | −1.56 | −1.57 |
| Earthquakes | −2.26 | −1.46 | −1.65 | −1.01 | −1.24 |
| COVID | −2.58 | −2.00 | −2.21 | −1.90 | −1.86 |
| BOLD | −3.47 | −1.85 | +0.74 | +1.25 | +1.25 |

- On BOLD, conditioning on history matters more than mark flexibility: a GMM conditioned on history beats the history-free flow by 2.6 nats.
- Training cost: Fig. 8 shows training runs up to about 4×10⁵ s wall-clock. Hardware is not stated.

**How history enters, and cost.**
- The Jump CNF training loop integrates i+1 trajectories at step i (jumpcnf.py:90-133). That is O(n²) trajectory segments and n solver restarts that must run one after another.
- The Attentive CNF uses a single ODE solve, but every drift evaluation runs attention over the full sequence, which is O(n²).
- The conditional-KDE baseline (App. B, Eq. 21; `gmm.py:38-51`) is p(m_i|H) = Σ_j α_j N(m_i; m_j, σ²), where α_j is a softmax of exp(−(t_i−t_j)/τ). It has no background term.
- The Neural Jump SDE GMM is a per-dimension (factorized) 5-component mixture whose parameters come from h through an MLP (`cond_gmm.py:19, 100-105`).

**Failure modes.**
- An MLP jump was unstable on long sequences, so they switched to a GRU.
- The Jump CNF needed regularization to stay numerically stable (App. D).
- Calibration is not discussed.

### 2. Dong, Fan & Zhu, "Conditional Generative Modeling for High-dimensional Marked Temporal Point Processes"

The title is unchanged in v4 (Jan 2025). Neither the paper nor arXiv states a venue; a NeurIPS 2023 virtual-site page lists it, but I did not check whether that is the main track or a workshop.

**Model.**
- A generator g(z, h_{i−1}) outputs (Δt, m), and h comes from an LSTM (Eq. 4; `CDDM_CEG.py:233`).
- No intensity is ever written down, so there is no integral to compute. It is trained with a diffusion ε-prediction loss (Eq. 6), a conditional VAE (ELBO), or a KDE fitted to samples (Eq. 7).
- The code's `log_liklihood` for the diffusion model returns the denoising loss, not a log-likelihood (`CDDM_CEG.py:291-338`).

**Data and results.**
- Datasets: synthetic, 1000 sequences of about 150 events; NCEDC earthquakes, 5,984 events; Atlanta burglaries, 4,644 events with location plus 10-D TF-IDF marks; T-MNIST and T-CIFAR image marks.
- Table 1 reports test log-likelihood. On 3-D earthquakes the diffusion model scores −0.30 against −2.6 to −3.9 for every other method. The method behind that number is described only as "density from generated samples", and I could not find its evaluation code in the repository.
- For high-dimensional marks the paper says log-likelihood is "infeasible" (§3.2) and uses discriminative/predictive scores instead (Table 2).
- Training takes about 0.9–1.5 s per epoch on a Colab T4 (Table 3).
- Small-data and method failures: KDE error grows quickly with dimension; the VAE fails on multimodal marks (§3.1). Calibration is not discussed.

### 3. Code

- **neural_stpp:** https://github.com/facebookresearch/neural_stpp
  - PyTorch with torchdiffeq.
  - Licence CC BY-NC 4.0 (non-commercial).
  - Last commit 2021-12-28.
  - The mark modules are coupled to the ODE hidden state, and runtime grows with sequence length as described above. The only cheap reusable piece is Eq. 21.
- **Conditional_Generative_Point_Processes:** https://github.com/McDaniel7/Conditional_Generative_Point_Processes
  - PyTorch, 16 commits, last commit 2024-12-03.
  - No licence file.
  - Not reusable for decoding, because it gives no density we can evaluate.

### 4. What transfers to our setting (my inference)

**Neither model is a drop-in replacement.**
- Their conditional intensity has no external latent variable. If the mark density depended only on history, it would cancel in the position posterior.
- Conditioning a flow on position would need one flow evaluation per spike per position bin, roughly 10⁵–10⁶ spikes × about 10³ bins. That is not feasible.
- Their integral-avoidance tricks are irrelevant to us: both reduce to "normalize the mark density", which our g_k already are.

**A history term that interacts with position and stays cheap.** Write the intensity as:

λ(x,m|H) = Σ_k [λ_k(x) + e_k(t)] g_k(m) + β q(m),  with  e_k(t) = Σ_{j: t_j<t} α_k κ(t−t_j) ρ_jk.

- ρ_jk are mark-only responsibilities, ∝ π_k g_k(m_j).
- They must not depend on position. Otherwise the history depends on x and the HMM is no longer Markov.
- With an exponential κ, each e_k updates recursively in O(K) per spike.
- The point term splits into Σ_k λ_k(x) g_k(m) plus a scalar per spike that does not depend on position. The per-bin cost stays O(K).
- The compensator adds Σ_k ∫e_k dt, which does not depend on position and cancels.
- This generalizes our existing background term β q(m) to one that varies in time.

**Why the form matters: multiplicative excitation does nothing for over-confidence.**
- With λ_k(x)·(1+a_k(H)), log(1+a) separates out, and a burst of n spikes still contributes n·log λ_k(x).
- The additive form log(λ_k(x)+e_k) flattens in x once e_k ≫ λ_k(x). In Hawkes terms, offspring spikes carry no extra information about position.
- When marks are ambiguous between components, a large e_k also moves responsibility toward the component that just fired. That changes which rate map gets the spike.
- A very short kernel (about 1 ms) with a mark-similarity form e(t,m) = Σ_j α κ(t−t_j) N(m; m_j, Σ_noise) handles duplicate detections without merging spikes. This is the Eq. 21 kernel, but added on top of the model rather than standing in for the whole mark density.
- Cross-unit co-firing would need a K×K excitation matrix: O(K²) to update the history per spike, still O(K) per bin.
- Caveat: e_k is fitted on running data and would also discount bursts during replay. Held-out tests at the tracked position cannot check that regime.

### 5. Verdict

**Proposed extension:** add additive self-excitation per component (e_k above): one α_k per component, plus a shared τ (or two τ values, about 1 ms and about 10 ms). Fit it by EM, using the branching (immigrant vs offspring) latent variable.

**What would falsify it:** any one of these.
- The fitted α_k → 0.
- No gain in held-out log-likelihood per spike over the model refit without the term (score held-out information against the flat-referenced model).
- Training-data over-confidence that is not reduced at a low detection threshold.

The BOLD result above is a hint that history can be worth more than mark flexibility when events cluster. That is an analogy, not evidence for our data.

**Sources:**
- https://arxiv.org/abs/2011.04583
- https://arxiv.org/abs/2305.12569
- https://neurips.cc/virtual/2023/78373
- https://github.com/facebookresearch/neural_stpp
- https://github.com/McDaniel7/Conditional_Generative_Point_Processes
