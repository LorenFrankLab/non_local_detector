# Handoff: directions beyond the Ventura form of the mark mixtures (2026-12-14/15)

## Goal
Eric asked what would take the clusterless mark mixtures (`clusterless_mark_glm`, `clusterless_probe_mixture`)
beyond Ventura's model (λ(x, m) = Σ_k λ_k(x) g_k(m) + β q(m)), then asked for more detail on a forward model
for component means. This was discussion only, built from the findings doc, `clusterless-literature.md` and the
reports in `.claude/docs/clusterless-benchmark-reports/` (docs branch `docs/clusterless-benchmark-findings`).

## Current state
- No code, no fits, no jobs, no commits. Nothing left uncommitted by this session.
- The uncommitted `.claude/docs/clusterless-benchmark-reports/2026-12-14_component-projection.md` and the modified
  `.vscode/settings.json` in the Mac checkout predate this session. They are not this session's work.

## What was concluded (all from existing reports; nothing new measured)
Ventura assumptions already relaxed, with results: position-dependent marks (+2.6 on one RS58 fold; separability
violation 0.65–1.05% of mark info), spike dependence (all damp evidence or lose content; duplicate term unsafe),
detection truncation (no effect, `2026-12-14_detection-truncation.md`), non-Gaussian marks or more K (+1 to +3 or
negative), stationarity (interim only, marks and responsibilities frozen).

Directions proposed, ranked:
1. **Non-stationary mixture with responsibilities refit jointly** (eBASCS-style gains plus shape). Shape change is
   present and steady (`2026-12-13_gain-or-shape.md`); the interim time-varying run froze responsibilities, and in
   simulation that recovers a planted change at 0.36×. Recommended as the one that changes what the model can express.
2. **Unit level above components** (shared map and refractory clock over about 2.4 components per unit; enables
   Ventura & Gerkin history-conditioned assignment). Refractoriness per component failed; same-map ambiguity share
   is 44% RS58 / 11% SFA03.
3. **Forward model for component means** (see below).
4. **Observed-information (Louis) rate-map uncertainty in the predictive.** The M-step Hessian understates variance
   1.5–8× in simulation (`clusterless-literature.md`, "Uncertainty from soft labels"). Recommended as the cheapest
   first measurement. Not checked: which Hessian the earlier Laplace-predictive test (+0.6/+0.4) used. Check that first.
5. Ventura's joint-spike components (probably null given collision peeling) and ensemble assignment (needs 2).

Forward model, as described to Eric: M_k[c,t] = s_k (1 + ((z_c − z_k)/h_k)²)^(−g/2) w_k(t − τ_k,c) + b, pushed
through the whitener and pca16; covariance = noise + derivative directions. Support: the decay form explains 0.98 /
0.88 of the means (RS58/SFA03, `2026-12-03_footprint.md`); sorted-unit mean clips are 0.91 rank-1. Against it: the
pure footprint covariance was −0.66 nats/spike and a mean prior +0.015; real probe drift on the panel is 0.3–0.5 µm;
the drift-tangent term recovered ≤4% of the real early-to-late loss (`2026-12-12_drift-term-early-late.md`);
the RS45 cross-epoch loss is in the fields, not the marks. Dead-contact handling does NOT need it: the existing
Gaussians already marginalise a known contact exactly.

## Next steps (only if Eric picks one)
1. For direction 4: find which Hessian the Laplace-predictive study used, then a CPU re-decode with the Louis
   correction on stored RS58/SFA03 fits.
2. For the forward model: (a) clean cost: replace stored component means with forward-model fits and re-decode;
   (b) physical-source simulated drift (not the harness spline operator, which made the earlier test circular),
   one shift per shank per block; (c) a real session with drift of several µm, none known in the panel.
3. Each needs a pre-stated rule (see memory `prestated-rule-reused-checks`).

## Decisions waiting on Eric
- Whether to pursue any of directions 1–4, and which first.
- `component_projection` study is stopped on a rule-wording question; options (a)–(c) are in
  `2026-12-14_component-projection.md` (breeze `/cumulus/edeno/lowocc/benchmark/priors/component_projection/`).

## Gotchas
- Covariates are deferred by Eric; don't propose them.
- Grep the findings doc before calling any direction new (memory `clusterless-findings-doc`).
