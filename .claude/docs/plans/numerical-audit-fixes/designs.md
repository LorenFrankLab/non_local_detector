# Designs

[← back to PLAN.md](PLAN.md)

Each section states what must be true and a suggested construction. The requirement is fixed; the construction is a suggestion an executor may replace if they can show the requirement still holds.

- [Viterbi score re-centring](#viterbi-score-re-centring)
- [Viterbi impossible rows](#viterbi-impossible-rows)
- [Junction conductances and bin volumes](#junction-conductances-and-bin-volumes)
- [GMM intensity where occupancy is unresolved](#gmm-intensity-where-occupancy-is-unresolved)
- [Random walk that preserves uniform density](#random-walk-that-preserves-uniform-density)
- [Discrete-time rescaling](#discrete-time-rescaling)

## Viterbi score re-centring

**Why.** `_backward_step` carries `best_next_score`, the best log-probability of everything after time t. Its magnitude grows linearly with the number of time bins. In float32 its spacing reaches 0.03 nats at 200k bins and 0.25 at 1M, which is larger than the differences in log-transition and log-likelihood that choose between neighbouring bins.

**Requirement.** The argmax back-pointers must not depend on the accumulated magnitude. Subtracting any per-step constant from the carried score leaves every argmax unchanged in exact arithmetic.

**Suggested construction.** After `best_next_score = jnp.max(scores, axis=1)`, subtract its maximum:

```python
best_next_score = jnp.max(scores, axis=1)
best_next_score = best_next_score - jnp.max(best_next_score)
```

The final `first_state` argmax at `core.py:1162-1164` is likewise unaffected by the shift. Guard the case where the maximum is `-inf` (see the next section) so the subtraction cannot produce NaN.

## Viterbi impossible rows

**Why.** If every entry of `log_likelihoods[t+1]` is `-inf`, every candidate score at time t is `-inf`, every earlier back-pointer is `argmax` of a constant, and the path sits in bin 0 from the start of the recording up to that row. The filter treats the same row as carrying no evidence and falls back to the predicted distribution.

**Requirement.** One impossible row may make the decoded state *at that row* depend only on its neighbours through the transitions. It must not change the path at rows that are more than a few transition widths away, compared with decoding the same data with that row's log-likelihood set to zero.

**Suggested construction.** Inside `_viterbi_scan`, replace an all-`-inf` row with zeros before the scan, which is exactly "no evidence at this row" and keeps all information from later rows flowing backward:

```python
impossible = jnp.all(jnp.isneginf(log_likelihoods), axis=1, keepdims=True)
log_likelihoods = jnp.where(impossible, 0.0, log_likelihoods)
```

Update `_DEGENERATE_CONSEQUENCE["viterbi"]` (`core.py:350-354`) to say the row was treated as uninformative.

**Open case.** A row that is finite only on bins no path can reach also yields all-`-inf` scores, with no all-`-inf` row to detect. This was derived, not run. Reproduce it first. If it occurs, the re-centring guard is the place to handle it: when the carried maximum is `-inf`, the step carries the previous score through unchanged (that row treated as uninformative) and the occurrence is counted for the existing warning. If handling it needs more than that, stop and report.

## Junction conductances and bin volumes

**Why.** `_neighbor_centers` (`diffusion.py:1100-1125`) links every pair of bin centres that can reach each other without passing another centre, with the path length as `distance`; `build_laplacian` (`diffusion.py:117`) then uses weight `1/distance²`. At a junction where d arms meet this joins all d end bins pairwise at full strength. The heat equation on a metric graph has Kirchhoff conditions at the vertex, and the pairwise coupling it implies is weaker by d/2.

**Requirement.** The operator is the finite-volume discretisation of the 1-D heat equation on the track graph:

- Treat the substrate graph (bin centres, bin edges, junction nodes) as a resistor network with conductance `1/length` on each edge.
- Eliminate every node that is not a bin centre (Kron reduction / Schur complement). This gives conductances `c_ij` between bin centres. For two centres in series at separation h it gives `1/h`. For d end bins each `a` from a junction it gives `1/(d·a)` per pair, which with `a = h/2` is `2/(d·h)`.
- With bin volumes `m_i` (bin widths), mass flows as `dp/dt = -(D - C) M⁻¹ p`, where `C = [c_ij]`, `D = diag(row sums of C)`.
- Keep a symmetric matrix for the eigendecomposition: `L_sym = M^{-1/2} (D - C) M^{-1/2}`, with the similarity transform applied where fields are diffused and where densities are formed.

Consequences that must hold: total mass is conserved; the long-time limit has equal density (mass ∝ `m_i`), not equal mass per bin; for uniform bins on a path this reduces to the present Laplacian exactly.

**Zero-length substrate edges.** Linearised track graphs can contain zero-distance edges between nodes. Merge the endpoints before forming conductances.

**N-D grids.** Face-adjacent bins with spacing h along an axis and cross-section A have conductance `A/h` and volume the bin area, which reduces to the present `1/h²` weights for uniform grids. Uniform grids must be unchanged to float64 rounding. Non-uniform grids (`fit_place_grid_from_edges`) get the same `M^{-1/2}` treatment.

## GMM intensity where occupancy is unresolved

**Why.** `_ground_process_intensity` returns `rate · p_spike(x) / p_occupancy(x)` from two mixtures fitted separately. Outside the visited range both are far tails of different Gaussians, so the log-ratio grows quadratically with distance: +172 nats at 40 cm past the data in the audit case, and `inf` soon after.

**Requirement.** Where the occupancy mixture does not resolve the position, the place intensity is zero, so only the background (mark-reference) rate applies there. This is the rule the diffusion likelihoods already document (`docs/likelihood_mark_background.md:146-151`, `diffusion.py:666-684`). It must apply consistently to all three uses: the fit-time bin intensities (`clusterless_gmm.py:867-872`), the local expected counts, and the per-spike joint terms that share the same log-ratio. A spike at an unresolved position is then scored by the background term alone.

**Suggested construction.** "Resolved" means `log_occupancy >= max(log_occupancy over interior bins) + log(floor)`, with the reference maximum computed at fit and stored with the encoding model so local evaluation at an arbitrary position uses the same threshold. Take the floor from the diffusion constant (`FIELD_RESOLUTION`, 1e-6) unless measurement shows visited bins fall below it; see the phase's hard requirement on visited bins. Adding a key to the encoding-model dict means older stored models lack it: default to "no floor" for those so they decode as they were fitted.

## Random walk that preserves uniform density

**Why.** The block is `K_ij / Z_i` with `K` a symmetric Gaussian kernel restricted to on-track bins and `Z_i` its row sum. That chain is reversible with stationary distribution ∝ `Z_i`, and `Z_i` is small where the kernel is cut off (walls, track ends, holes) and large at junctions. So the movement prior alone moves mass off the walls: 0.675× uniform at a 1-D edge bin, 0.66× at Y-track arm ends, 1.34× at the junction.

**Requirement.** For bin volumes `w_i` (bin widths on a track graph, all equal on a uniform grid):

- Rows sum to one over on-track bins.
- Uniform density is stationary: `Σ_i w_i T_ij = w_j`. With equal volumes this is double stochasticity.
- Far from any boundary the rows equal the present ones.
- One construction serves 1-D, N-D grids with arbitrary interior masks and holes, and track graphs.

**Suggested construction.** Symmetric diagonal scaling. Find a positive vector `d` with

```
T = diag(d) · K · diag(w ∘ d),      rows of T sum to one.
```

Then `w_i T_ij = w_i d_i K_ij w_j d_j` is symmetric, so the chain is reversible with respect to `w` and uniform density is stationary. The fixed-point iteration `d ← sqrt(d / (K (w ∘ d)))` converges; on a 50-bin 1-D track with defaults it reaches 1e-15 in 42 iterations (`repro/transitions/symmetric_scaling_vs_reflection.py`). It needs only products with `K`, so it works for the structured block.

Measured on that 1-D track against exact image reflection: largest entry difference 0.0087; edge-bin self-transition 0.5535 (scaled) vs 0.5591 (reflected) vs 0.4914 (current); mean displacement from the edge bin 1.21 cm vs 1.17 cm vs 1.39 cm. Image reflection is not used because it has no definition at junctions or around arbitrary masks.

**Structured operator.** `GaussianGridBlock` (`transition_operators.py:304`) stores `mask` and `row_normalization` and applies `T = diag(mask/normalization) · K · diag(mask)`. The scaled form is `diag(d) · K · diag(d)` with `d` zero off-track: the right-hand factor is `d`, not the 0/1 mask. Its `forward`, backward and pair-product methods rely on the row scale cancelling; re-derive each for the two-sided scale rather than patching.

**Pickled blocks.** `GaussianGridBlock` instances sit inside pickled structured detectors that Spyglass stores, and those must keep applying the matrix they were fitted with ([overview.md](overview.md#spyglass-stored-artifacts-must-keep-decoding)). So the existing fields and their meaning cannot be repurposed. Two ways that satisfy this: add a column-scale field that is backfilled on unpickle to the old behaviour (the mask) when absent, with `row_normalization` holding `1/d`; or leave `GaussianGridBlock` as the class old pickles restore into and build new fits with a new block type. Either is acceptable; the old-layout decode test is what decides.

**Other blocks.** `RandomWalkDirection1/2` and `EmpiricalMovement` are not symmetric kernels and are out of scope. The `Uniform` block and uniform initial conditions on a track graph should weight by `w_i` so "uniform" means uniform density; with equal bins nothing changes.

## Discrete-time rescaling

**Why.** `rescaled_ISIs` uses the integrated intensity at bin level and places each spike at a bin boundary. With binned data the rescaled intervals are not exponential even when the model is exactly right; the bias grows with rate × bin width. At 2 ms and a 40 Hz peak, data drawn from the model give KS 0.040 against a 95% band of 0.0095.

**Requirement.** For data drawn from the fitted model itself, the KS statistic falls inside the 95% band at the audit's 40 Hz case, and the result is deterministic for a given seed.

**Suggested construction.** Haslinger, Pipa & Brown (2010), "Discrete time rescaling theorem", *Neural Computation* 22(10):2477–2506. With `q_k` the model's integrated intensity over bin k (so the per-bin spike probability is `1 - exp(-q_k)`), and spikes in bins `k_{i-1} < k_i`:

```
ξ_i = Σ_{k = k_{i-1}+1}^{k_i - 1} q_k  +  q_{k_i} · δ_i
δ_i = -log(1 - r_i · (1 - exp(-q_{k_i}))) / q_{k_i},   r_i ~ Uniform(0, 1)
```

`ξ_i` is then exponential with unit mean under the model. This needs an `rng` argument following the package convention (`np.random.default_rng(rng)`). `repro/checking/check_time_rescaling_discrete.py` contains a working version that gave KS 0.0048 on the failing case; verify the formula against the paper before relying on either.

**Bins with more than one spike.** The correction assumes at most one spike per bin. Counts above one are currently collapsed silently. They must either be handled (state how in the docstring) or raise a `DataQualityWarning` once with the fraction of affected bins.
