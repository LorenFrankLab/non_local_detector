# E: One line search for the GLM and MRF Newton fits

Branch: `refactor/glm-mrf-shared-line-search`

## Goal
The sorted GLM Newton fit (`likelihoods/sorted_spikes_glm.py`) and the sorted MRF Newton fit (`likelihoods/sorted_spikes_mrf.py`) each have their own step-halving line search.

- **#245** changed the GLM's search to judge acceptance row-wise, per neuron.
- **#254** changed the MRF's objective, with a float32 objective difference and a clip-aware objective.

Give them one shared line search, or port the GLM's row-wise rule to the MRF, whichever leaves less duplicated logic. Read both histories first: `git log -p` on the two functions, and PRs #245 and #254.

## Fixed constraints
- Keep each fit's objective, convergence rule (`tol`, including the MRF's 1e-6 float32 floor) and reporting (`converged`, the warnings) as they are. Only the step-acceptance machinery is shared.
- If sharing would change which steps are accepted, the fitted coefficients may change. Stop and report if they move by more than rounding (1e-6 relative in coefficients) on the existing reference problems: the MRF reference-value tests and the GLM recovery tests.

## Validation
- Compare coefficients, place fields and convergence flags with main on:
  - the GLM and MRF test fixtures;
  - a 2-D environment;
  - a track graph;
  - the MRF hard cases from the #254 CHANGELOG entry (tiny-occupancy bins).
- Run `tests/likelihoods/test_sorted_spikes_glm.py`, the `test_glm_*` files, the MRF test files, golden regression and stored-artifact compatibility.
