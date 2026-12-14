# J: Oracle test audit, and an end-to-end detector oracle

Branch: `test/end-to-end-detector-oracle`

## Goal
1. **Audit:** a table of every numerical component, saying whether some test compares it against an *independent* calculation. "Independent" means a float64 NumPy/SciPy computation from the definition, path enumeration, or a closed form, never the package's own kernels.
2. **End-to-end oracle:** a test that compares a whole detector's `predict` against such a calculation. Today the components have oracles, but no test checks how a detector puts them together. Detector-level tests are golden regression (self-comparison), ground-truth recovery (statistical) and checkpointed-against-dense (self-comparison).

## Done when

### Part 1: audit
The table is written to the report path. One row per component:

- HMM filter, smoother, evidence, Viterbi;
- the structured transition operators;
- continuous transitions: random walk, uniform, identity, on 1-D, 2-D and track graphs;
- discrete transitions and their EM estimation, stationary and covariate;
- initial conditions;
- each likelihood algorithm's non-local and Local paths: sorted KDE, GLM, MRF, diffusion; clusterless KDE, GMM, diffusion, mark GLM;
- the No-Spike likelihood and the mark reference / background;
- the EM M-step;
- each detector class's state layout: NonLocal, ContFrag, NoSpikeContFrag, MultiEnvironment, Decoder.

Each row gives:
- the oracle test (file::name), or "none";
- what the oracle is;
- for "none", what an oracle would need.

Mark a row "checked by reading the test" only if you opened it.

### Part 2: end-to-end oracle tests
Add `tests/models/test_detector_end_to_end_oracle.py`. For a tiny problem, compute a detector's posterior, state probabilities and marginal log likelihood independently, and compare with `predict`.

**The tiny problem:**
- a 1-D environment with a few bins (about 5–8);
- 2–3 discrete states;
- a short recording, about 6–10 time bins, small enough to enumerate every state path in float64.

**The independent side:**
- **Likelihood:** a direct float64 evaluation of the algorithm's definition at that size. For example, sorted KDE: Poisson log likelihood with KDE place fields computed in NumPy from the encoding spikes. Clusterless KDE: the marked Poisson intensity from `tests/likelihoods/_kde_reference.py`.
- **Transitions:** a transition matrix built from the detector's documented definitions, not from `state_space_` or the package's transition classes, together with the documented initial conditions.
- **Posterior:** enumerated, or a plain NumPy forward-backward. The enumeration helper in `tests/core/test_conditioning_reference.py` is already an oracle; reuse it.

**Coverage:**
- at least `NonLocalSortedSpikesDetector` and `NonLocalClusterlessDetector` with `clusterless_kde`;
- `ContFragSortedSpikesClassifier` if it fits in the same frame.

Each test should catch these composition mistakes, and you must show it does by temporarily injecting each one and reverting:
- a state's likelihood paired with another state's bins;
- initial conditions applied to the wrong state;
- a transition block transposed;
- the Local state's position-std kernel dropped.

## Fixed constraints
- **Tolerances:** assert against the reference with a tolerance justified in a comment by float32 rounding, at roughly the 1e-5 relative scale for probabilities. Never loosen a tolerance to make a test pass. If the package and the reference disagree beyond rounding, stop and report it as a possible bug, with the numbers.
- **Test-only change:** no changes to `src/`. If a component cannot be reproduced independently without copying package code, say so in the report and skip that component. Copying package code into the test is not an oracle.
- **Speed:** keep each test under about 10 s, and mark the file `integration`.

## Validation
- The new tests pass.
- Each injected mistake makes at least one of them fail; list which in your report.
- ruff, ruff format and mypy are clean.
