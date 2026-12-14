# Module review of non_local_detector (main at 23369aa3, 2026-11-19)

Twelve source units, each read by two reviewers (behaviour: correctness, contracts and failure modes; engineering: performance, tests, docstrings, maintainability) who ran no code. One verifier per unit then tried to refute each finding: with small reproduction scripts for behaviour findings, by reading code for engineering findings. Performance findings are confirmed mechanisms; none was timed.

- 152 findings: 133 confirmed, 18 partly confirmed, 1 refuted.
- Severity after verification: 0 high, 41 medium, 110 low. Reviewers had rated 54 medium; verifiers lowered 12 and refuted 1.
- Four reproduction scripts were re-run after the review and gave the output their headers record: transitions.B1, environment-time.B1, environment-time.B3, models-detectors.B2.
- Each unit report lists every finding with its evidence, the refuted claims, what the reviewers checked and found sound, and further one-line items that no verifier checked. `findings.json` holds all verdicts; `repro/<unit>/<id>.py` holds the scripts.

## Medium findings. Behaviour: correctness and contracts

| id | location | finding | reach | checked by | notes |
|---|---|---|---|---|---|
| [clusterless-kde-diffusion.B1](clusterless-kde-diffusion.md) | [clusterless_kde.py:1702](../../../../src/non_local_detector/likelihoods/clusterless_kde.py#L1702) | Clusterless KDE puts fractional-weight spikes past a mask edge, beyond any weighted occupancy | public detector path | ran repro |  |
| [environment-time.B1](environment-time.md) | [environment.py:2537](../../../../src/non_local_detector/environment.py#L2537) | Track graph with integer node labels other than 0..N-1 builds a corrupted grid | public detector path | ran repro |  |
| [environment-time.B2](environment-time.md) | [environment.py:1025](../../../../src/non_local_detector/environment.py#L1025) | Environment rejects the edge_order type its own docstring and v0.6.9 document | public detector path | ran repro |  |
| [environment-time.B3](environment-time.md) | [environment.py:1294](../../../../src/non_local_detector/environment.py#L1294) | float32 position gives a float32 grid that fit_place_grid_from_edges cannot reproduce | public detector path | ran repro |  |
| [model-checking.B1](model-checking.md) | [highest_posterior_density.py:81](../../../../src/non_local_detector/model_checking/highest_posterior_density.py#L81) | HPD mass threshold can land one ulp above its boundary bin, dropping that bin from the region | public detector path | ran repro |  |
| [models-detectors.B1](models-detectors.md) | [base.py:984](../../../../src/non_local_detector/models/base.py#L984) | EM-updated initial conditions break the multi-bin Local kernel's n_bins compensation | public detector path | ran repro | already recorded |
| [models-detectors.B2](models-detectors.md) | [base.py:506](../../../../src/non_local_detector/models/base.py#L506) | Non-square continuous_transition_types is accepted and dense fit leaves zero blocks | public detector path | ran repro |  |
| [models-detectors.B3](models-detectors.md) | [base.py:2243](../../../../src/non_local_detector/models/base.py#L2243) | Environments of different dimensionality fit and decode, then fail building results | public detector path | ran repro |  |
| [transitions.B1](transitions.md) | [discrete_state_transitions.py:1237](../../../../src/non_local_detector/discrete_state_transitions.py#L1237) | No-intercept transition formula puts the intercept logits on the first covariate column | public detector path | ran repro |  |
| [model-format-storage.B1](model-format-storage.md) | [_detector.py:679](../../../../src/non_local_detector/model_format/_detector.py#L679) | Model fitted on float32 position refuses to decode after save_model/load_model | public detector path | ran repro | same defect as environment-time.B3 |
| [models-support.B1](models-support.md) | [_state_space.py:504](../../../../src/non_local_detector/models/_state_space.py#L504) | Dense fit silently accepts a ragged continuous_transition_types grid and leaves the missing block zero | public detector path | ran repro | same defect as models-detectors.B2 |
| [analysis-viz-sim-misc.B1](analysis-viz-sim-misc.md) | [movie.py:275](../../../../src/non_local_detector/visualization/movie.py#L275) | Movie draws frame 0's posterior on the first frame of every worker chunk | low level api only | ran repro |  |
| [analysis-viz-sim-misc.B2](analysis-viz-sim-misc.md) | [sorted_spikes_simulation.py:602](../../../../src/non_local_detector/simulate/sorted_spikes_simulation.py#L602) | make_simulated_data misplaces replay events for some seeds | low level api only | ran repro |  |
| [analysis-viz-sim-misc.B3](analysis-viz-sim-misc.md) | [movie.py:109](../../../../src/non_local_detector/visualization/movie.py#L109) | Movie fails or shows the wrong firing rate when time_slice starts within 250 rows of the start | low level api only | ran repro |  |
| [hmm-core.B1](hmm-core.md) | [core.py:552](../../../../src/non_local_detector/core.py#L552) | Public filter raises when only the transition or initial distribution is traced | low level api only | ran repro |  |

## Medium findings. Performance (mechanism confirmed, effect unmeasured)

| id | location | finding | reach | checked by | notes |
|---|---|---|---|---|---|
| [clusterless-gmm-glm.E2](clusterless-gmm-glm.md) | [clusterless_gmm.py:1269](../../../../src/non_local_detector/likelihoods/clusterless_gmm.py#L1269) | GMM bin_tile_size path recompiles for each electrode's final spike block | public detector path | ran repro | already recorded |
| [clusterless-kde-diffusion.E2](clusterless-kde-diffusion.md) | [clusterless_kde.py:2287](../../../../src/non_local_detector/likelihoods/clusterless_kde.py#L2287) | Local KDE path compiles one ground-process density kernel per electrode | public detector path | read code |  |
| [clusterless-kde-diffusion.E3](clusterless-kde-diffusion.md) | [clusterless_diffusion.py:635](../../../../src/non_local_detector/likelihoods/clusterless_diffusion.py#L635) | Streamed diffusion kernel is rebuilt for every spike block, half of it by a one-hot matmul | public detector path | read code |  |
| [clusterless-kde-diffusion.E4](clusterless-kde-diffusion.md) | [clusterless_kde.py:2280](../../../../src/non_local_detector/likelihoods/clusterless_kde.py#L2280) | Local KDE work is dominated by recording-length occupancy and ground-process KDEs | public detector path | read code |  |
| [hmm-core.E1](hmm-core.md) | [core.py:3055](../../../../src/non_local_detector/core.py#L3055) | Dense driver keeps the full predictive posterior on the device for decodes that never read it | public detector path | read code | already recorded |
| [likelihoods-common.E1](likelihoods-common.md) | [__init__.py:313](../../../../src/non_local_detector/likelihoods/__init__.py#L313) | Sorted KDE block_size falls from 10,000 to 100 when any algorithm params dict is given | public detector path | ran repro |  |
| [likelihoods-common.E2](likelihoods-common.md) | [kernel_density.py:902](../../../../src/non_local_detector/likelihoods/common/kernel_density.py#L902) | Zero-padded spike rows are flagged for log-space repair of the occupancy density, with a recompile per flagged count | public detector path | ran repro |  |
| [likelihoods-sorted.E1](likelihoods-sorted.md) | [sorted_spikes_glm.py:1626](../../../../src/non_local_detector/likelihoods/sorted_spikes_glm.py#L1626) | Sorted GLM fit builds a dense (n_neurons, n_samples) float64 event-count matrix on every fit | public detector path | read code |  |
| [model-checking.E1](model-checking.md) | [_clusterless_models.py:192](../../../../src/non_local_detector/model_checking/_clusterless_models.py#L192) | IRCM re-evaluates the electrode-independent occupancy KDE along the whole trajectory for every electrode | public detector path | read code |  |
| [model-checking.E2](model-checking.md) | [clusterless.py:541](../../../../src/non_local_detector/model_checking/clusterless.py#L541) | MDCI rebuilds the (n_bins, n_encoding) position kernel and rescans the trajectory in every 512-spike chunk | public detector path | read code |  |
| [models-support.E1](models-support.md) | [_em.py:1330](../../../../src/non_local_detector/models/_em.py#L1330) | Structured EM recomputes an unchanged likelihood on every E-step | public detector path | read code | already recorded |
| [models-detectors.E1](models-detectors.md) | [base.py:2554](../../../../src/non_local_detector/models/base.py#L2554) | Default dense predict keeps the unrequested predictive posterior on the device | public detector path | read code | already recorded; same defect as hmm-core.E1 |
| [analysis-viz-sim-misc.E1](analysis-viz-sim-misc.md) | [figurl_2D.py:258](../../../../src/non_local_detector/visualization/figurl_2D.py#L258) | figurl sparse encoding stacks a full (time x bin) MultiIndex and loops in Python per kept entry | low level api only | read code |  |
| [analysis-viz-sim-misc.E2](analysis-viz-sim-misc.md) | [distance2D.py:315](../../../../src/non_local_detector/analysis/distance2D.py#L315) | 2-D graph distance and direction run Python networkx searches per time point, or all pairs twice per call | low level api only | read code |  |

## Medium findings. Tests

| id | location | finding | reach | checked by | notes |
|---|---|---|---|---|---|
| [analysis-viz-sim-misc.E3](analysis-viz-sim-misc.md) | [test_figurl_1D_states.py:66](../../../../tests/visualization/test_figurl_1D_states.py#L66) | No test checks the figurl sparse encodings; every figurl test replaces the decode view | not applicable | read code |  |
| [analysis-viz-sim-misc.E6](analysis-viz-sim-misc.md) | [test_analysis_distance_1d.py:64](../../../../tests/test_analysis_distance_1d.py#L64) | 1-D trajectory tests run through attributes no Environment has; the real path is checked for shape only | not applicable | read code | partly confirmed |
| [clusterless-gmm-glm.E3](clusterless-gmm-glm.md) | [test_gmm_numerical_hardening.py:130](../../../../tests/likelihoods/test_gmm_numerical_hardening.py#L130) | Full-covariance M-step, the default, is never compared with a reference | not applicable | read code |  |
| [clusterless-gmm-glm.E4](clusterless-gmm-glm.md) | [clusterless_mark_glm.py:193](../../../../src/non_local_detector/likelihoods/clusterless_mark_glm.py#L193) | Mark-mixture responsibilities that drive the rate-map fit are untested where components overlap | not applicable | read code |  |
| [environment-time.E3](environment-time.md) | [environment.py:2268](../../../../src/non_local_detector/environment.py#L2268) | No test checks the interior-inference options or N-D grid construction by value | not applicable | read code |  |
| [likelihoods-sorted.E2](likelihoods-sorted.md) | [sorted_spikes_mrf.py:566](../../../../src/non_local_detector/likelihoods/sorted_spikes_mrf.py#L566) | MRF REML objective and selected penalty are never compared with a reference | not applicable | read code |  |
| [model-checking.E3](model-checking.md) | [test_marked_point_process_gof.py:573](../../../../tests/model_checking/test_marked_point_process_gof.py#L573) | No exact test of IRCM's rescaled intervals from a fitted KDE or diffusion ground intensity | not applicable | read code |  |
| [model-format-storage.E1](model-format-storage.md) | [test_frozen_files.py:26](../../../../tests/model_format/test_frozen_files.py#L26) | Only two KDE models are ever decoded from a stored .nld file | not applicable | read code |  |
| [models-detectors.E2](models-detectors.md) | [base.py:978](../../../../src/non_local_detector/models/base.py#L978) | No test pins the width of the local position kernel or the non-local penalty | not applicable | read code |  |
| [transitions.E2](transitions.md) | [test_continuous_transitions.py:176](../../../../tests/transitions/test_continuous_transitions.py#L176) | No test pins which steps RandomWalk direction allows | not applicable | read code |  |
| [analysis-viz-sim-misc.E4](analysis-viz-sim-misc.md) | [sorted_spikes_simulation.py:601](../../../../src/non_local_detector/simulate/sorted_spikes_simulation.py#L601) | make_simulated_data event layout is untested, and its pause detection is predicted to misfire for about one seed in eight | not applicable | read code | same defect as analysis-viz-sim-misc.B2 |

## Medium findings. Maintainability

| id | location | finding | reach | checked by | notes |
|---|---|---|---|---|---|
| [models-detectors.E3](models-detectors.md) | [cont_frag_model.py:54](../../../../src/non_local_detector/models/cont_frag_model.py#L54) | ContFrag get_posterior recomputes acausal_state_probabilities by unstacking the whole posterior | public detector path | read code |  |

## Counts per unit

| unit | findings | medium | low | partly confirmed | refuted |
|---|---|---|---|---|---|
| [hmm-core](hmm-core.md) | 13 | 2 | 11 | 0 | 0 |
| [transitions](transitions.md) | 13 | 2 | 11 | 2 | 0 |
| [environment-time](environment-time.md) | 16 | 4 | 12 | 4 | 0 |
| [likelihoods-common](likelihoods-common.md) | 9 | 2 | 7 | 1 | 0 |
| [likelihoods-sorted](likelihoods-sorted.md) | 12 | 2 | 10 | 2 | 0 |
| [clusterless-kde-diffusion](clusterless-kde-diffusion.md) | 10 | 4 | 5 | 1 | 1 |
| [clusterless-gmm-glm](clusterless-gmm-glm.md) | 10 | 3 | 7 | 2 | 0 |
| [models-detectors](models-detectors.md) | 15 | 6 | 9 | 0 | 0 |
| [models-support](models-support.md) | 11 | 2 | 9 | 1 | 0 |
| [model-format-storage](model-format-storage.md) | 12 | 2 | 10 | 1 | 0 |
| [model-checking](model-checking.md) | 15 | 4 | 11 | 0 | 0 |
| [analysis-viz-sim-misc](analysis-viz-sim-misc.md) | 16 | 8 | 8 | 4 | 0 |

The report for analysis-viz-sim-misc is the verifier's text saved afterwards: its own write to that path was refused by the agent harness.
