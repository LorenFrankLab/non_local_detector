The sorted KDE had two block-size defaults, depending on how a detector was built. With no `sorted_spikes_algorithm_params`, it used the registry's `default_params={"block_size": 10_000}`. With any params dict that left out `block_size`, or on a direct call to `fit_sorted_spikes_kde_encoding_model`, it fell back to the function's default of 100. That was the slowest CPU setting (module review, likelihoods-common.E1).

## Change

- **New default:** `fit_sorted_spikes_kde_encoding_model` now defaults to `block_size=10_000`. An explicit `block_size`, including one in a stored parameter row, is used as before.
- **Removed:** `LikelihoodAlgorithm.default_params`, whose only entry this was, together with its read-only and pickling hooks.
  - A detector with `*_algorithm_params=None` now passes no algorithm parameters, and every fit uses its own defaults.
  - The detector docstrings are updated to match.

## Why 10,000

An earlier sweep, from before the sorted Local likelihood was reworked, favoured 300 on GPU. I re-timed on current main (b95609c0):

| `block_size` | CPU predict, 180 sim units, 300k bins | A100 predict, j16 182 units, 709k bins | A100 peak memory |
|---|---|---|---|
| 100 | 26.3–26.7 s | 44.7 / 45.7 s | 5.33 GiB |
| 300 | 18.7 s | 43.2 / 43.0 s | 5.33 GiB |
| 1,000 | 15.7–16.7 s | 42.6 / 43.7 s | 5.33 GiB |
| 10,000 | 12.6–14.6 s | 41.5 / 41.6 s | 5.33 GiB |

- **Fit** takes 11–13 s on the A100 at every size.
- **CPU peak RSS** is 2.7–3.3 GB at every size.
- **No size dependence in results:**
  - CPU: bitwise identical from 100 to 10,000.
  - GPU: state probabilities differ from the size-100 run by at most 4.6e-6, against 1.7e-6 between two runs at the same size, and no bin changes its most likely state.

## Tests

- **Updated:**
  - `tests/models/test_algorithm_default_params.py` and `tests/models/test_base_initialization.py` now check that a None params dict resolves to `{}` and reaches each fit as `{}`.
  - The record pickling test no longer checks read-only defaults.
- **Passing:**
  - the targeted files above;
  - the sorted KDE tests;
  - `tests/model_format`;
  - golden regression and stored-artifact compatibility.

  That is 1,053 tests.
- ruff, ruff format and mypy are clean.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
