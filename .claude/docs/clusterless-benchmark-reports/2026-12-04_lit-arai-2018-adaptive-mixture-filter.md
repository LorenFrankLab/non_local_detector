# Arai, Liu, Frank & Eden 2018: adaptive mixture filter (code-first reading)

Subagent report, saved 2026-12-04. Text is the agent's own; reading only, nothing was run.

---

## Arai, Liu, Frank & Eden 2018 (bioRxiv 438440): sources and how much I could read

**I could not read the preprint itself, so this report is code-first.**
- It is not in `~/Zotero/storage` or `~/Library/CloudStorage/Dropbox/Papers`. I searched for "Arai", "marked point", "clusterless" and "adaptive encoding".
- bioRxiv sends automated requests a Cloudflare challenge, which returned 403 for every URL tried, through both curl and WebFetch.
- A Wayback Machine copy of the PDF exists, but the permission system denied that download, so I stopped there.
- **No peer-reviewed version:** the bioRxiv API reports `published: NA`, and OpenAlex and Europe PMC list only the preprint (7 citations).
- Every claim about the paper below is taken from the repo's own earlier review, `.claude/docs/plans/clusterless-research-roadmap/literature-review.md` (item E5, 2026-10-20), which read the full text. I did not re-check those claims. Everything else comes from code I read.
- To finish this properly, the user can save the PDF from a browser to `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/lit_arai/paper/`.

**Code.** Neither repository has a licence or a README. Both are Python with Cython, written as research scripts (hard-coded paths, Python 2 idioms, imports of modules that are not in the repo). Neither is a runnable package, and I ran nothing.
- **sumojam** (`Eden-Kramer-Lab/sumojam`): two commits, 2020-04-03 and 2020-04-18. It is the cleanest copy and has the paper-figure scripts (`devscripts/*4paper*.py`). Clone: `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/lit_arai/repo_sumojam/sumojam`.
- **EnDe** (`AraiKensuke/EnDe`): master was last committed 2017-09-16. The `diag_cov` branch was last committed 2018-11-28, around the preprint, and has the same discounting code (`gibbsAdptvMxM.py:233-239, 496`). Clone: `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/lit_arai/repo_EnDe/EnDe`.
- Dependencies: numpy, scipy, matplotlib and Cython with OpenMP, plus the author's own unshipped modules (`filter`, `utilities`, `stats_util`, `jifimogs`).

## Generative model (code)
- **Components.** Each component m is a rate l0_m times a 1-D Gaussian place field N(x; f_m, q2_m) times a full-covariance mark Gaussian N(m; u_m, Sg_m). It is a product, which amounts to a block-diagonal Gaussian over (x, m). Assignment probabilities use log l0 − ½log(2π·q2) plus the mark normal term (`stochasticAssignment.py:30-38`).
- **Mark dimension is 4, hard-wired.** The Cython kernel unrolls a 4×4 inverse covariance (`fastnum.pyx:76-110`).
- **There is no background or noise component.** The assignment covers only signal clusters, and `finish_epoch2_cgz` notes it "doesn't deal with noise cluster" (`gibbs1d_util.py:560`).
- **Priors:** Gamma on l0, Normal on f, inverse-Gamma on q2, Normal on u, inverse-Wishart on Sg.
- **Fitting:** Gibbs sampling. Spike assignments are sampled, then u and Sg are conjugate draws, f and q2 are sampled by grid inverse-CDF, and l0 is a Gamma draw (`gibbs1d.py:462-593`).
- **The no-spike integral is closed form.** Occupancy is approximated as a sum of Gaussians (`anocc.approx_maze_1D_smthd`, `cdf_smp_1d.l0_spatial:179`).
- **Number of components:**
  - Initialized by BIC-selected GMMs: 1–11 waveform clusters, then 1–4 spatial clusters within each (`tools/fitutil.py:182-238`), plus 3 spare components.
  - Each epoch, the count is adjusted to keep exactly 3 free (unused) components, capped at 50 (`gibbs1d.py:38, 175, 293-301`).
  - Components are reset to the prior by rules: posterior summary is NaN, centre off the maze, too narrow, too low a rate, or a free component with occupancy below K/2 spikes (`gibbs1d_util.py:733-781`).
  - So the model has birth (spare components) and death (reset), but no Dirichlet process and no merging.

## Time variation (code)
- **Epoch structure.** Data are split into epochs, and only samples where the animal is moving are kept (`gibbs1d.py:105-135`). Each epoch's posterior samples are fitted back to conjugate forms by ML (Gamma, inverse-Gamma, inverse-Wishart), and those become the next epoch's prior (`gibbs1d_util.py:589-679`).
- **Before each epoch, the prior is widened ("discounted"),** as follows (`gibbs1d.py:424-440`):
  - The Gamma/inverse-Gamma shape parameter is multiplied by exp(−DT/τ), with the mode or mean held fixed. The default half-life is 5 minutes for both l0 and q2 (`:61-62`).
  - The place-centre prior variance grows by diffusePerMin²·DT, with diffusePerMin = 0.05 (`:64, 165, 431`).
- **The mark hyperparameters are not discounted.** The prior for u and Sg is carried over unchanged; an inflation `_u_Sg*2` is commented out (`:328`).
  - The code comment's reason is that observing no spikes says nothing about the marks (`gibbs1d_util.py:735-741`).
  - Mark priors therefore keep tightening across epochs, so mark drift is resisted rather than tracked.
- **Adaptation needs position labels.** It is a supervised re-encoding from behaviour; there is no adaptation without labels.
- The posterior summary uses samples after a hard-coded burn-in of 13,000 iterations (`gibbs1d_util.py:568`).

## Decoding (code)
- It is a forward point-process filter on a 1-D grid (default Nx = 61) with 1 ms steps (`mkdecoder.py:64, 147`).
- The state transition is a local random walk whose step probability is set from mean speed (`:171`), with special cases for circular and W mazes.
- It uses point estimates from one chosen epoch's fit (`decodeMoG:246`). Parameter uncertainty is not propagated.
- A mark whose intensity is zero at every position is skipped as an outlier (`:332`).
- A KDE decoder is also present.
- Scores, per epoch: 95% HPD coverage, HPD size as a fraction of the track, and mean MAP error (`tools/decode_score.py`).

## Data and results (from the earlier repo review, not re-checked)
- Simulations: stationary and drifting fields. Real data: a rat W-track with 12–15 tetrodes; the paper's text is inconsistent on the number.
- The adaptive model approaches ground truth over epochs and tracks changing fields, while a stale model degrades.
- On real data it helps on the early-exposure day, less on a late day, and the advantage "largely disappears" when 15 tetrodes are combined.
- There is no head-to-head comparison with the KDE and no runtime numbers; the paper calls it "still not real-time for most datasets".
- Code only: every Gibbs iteration is O(spikes × M × K²) plus grid sampling.

## What transfers to our batch-EM mixture (my inference)
1. **Cheapest:** exponential-forgetting sample weights, exp(−(t_ref − t)/τ), in the existing weighted fit. This is the EM analogue of their shape discounting. Choose τ by forward-chaining validation.
2. **Closer to the paper:** block-wise warm-started MAP-EM. Each block's fit becomes a conjugate prior for the next (Normal-inverse-Wishart on mark means and covariances, Gamma on rate-map weights), with its pseudo-count multiplied by exp(−Δt/τ). Our noise floor on covariance carries over unchanged.
   - For our ~8% amplitude drift, the mark-mean prior must be discounted too. Their code does not do this.
   - A slow random walk on u_k, smoothed within EM, is the principled version.
3. **Spare and reset components** for units that appear or go silent: re-seed components whose effective count falls below about K/2 at each block, and keep a few prior-only spares. Our fixed 64/128 count could do this without changing its size.
4. **Does not transfer:** single-Gaussian place fields (we use splines/eigenmodes), Gibbs cost, the 4-D hard-wiring, the lack of a background component, and decoding from point estimates.
5. **Our measured problems:**
   - Too few components: handled only by the 3 spares and the 50-component cap.
   - No background or noise component.
   - Nothing in the code addresses dependence between spikes or over-confident posteriors. Whether the paper does is not known from what I could read.

## Sources
- https://doi.org/10.1101/438440
- https://api.biorxiv.org/details/biorxiv/10.1101/438440
- https://github.com/Eden-Kramer-Lab/sumojam
- https://github.com/AraiKensuke/EnDe (branch `diag_cov`)
