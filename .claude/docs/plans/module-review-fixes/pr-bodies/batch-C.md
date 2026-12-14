`likelihoods/common/kernel_density.py` had two implementations of the true KDE log density:

- **single-model:** `kde_log_density`, then `true_kde_log_density`, with its own scaled pass, 1-D sample keys and log-space repair;
- **tiled multi-model:** `kde_log_density_rows`, with the same three parts.

The single-model path now goes through the tiled pass, and its own implementation is deleted: `src` +83 / −463.

## Changes

- **Commit 1:** the tiled pass searches the 1-D sample keys and checks the flags itself, instead of in a separate `_bracketing_keys` program. Outputs are bitwise identical to main.
- **Commit 2:** `kde_log_density` and the clusterless occupancy densities use the tiled pass.
  - Custom `KDEModel` subclasses keep their own `predict_log`.
  - Zero total weight still gives `-inf`.
- **Keys padded:** 1-D keys are padded to a few sizes with `inf` keys of no model, so an EM occupancy refit with a new sample count does not recompile.
- **Removed from `likelihoods.common`:** `true_kde_log_density`, `log_space_kde_log_density`, `padded_index` and `padded_occupancy_count`. None had a traced caller, and they are listed in the CHANGELOG.

## Numerics (float32 rounding only, closer to float64)

Compared against main on simulated sorted and clusterless detectors (1-D and 2-D, occupancy-tail rows, 3 chunks) and on direct densities.

| output | max abs | max rel |
|---|---|---|
| direct densities: integer samples, zero weights, far points | ≤ 9.5e-7 | ≤ 2.1e-7 |
| all-zero weights, empty models | 0 (`-inf`) | 0 |
| detector log likelihoods | ≤ 2.1e-5 | ≤ 1.1e-5 |
| detector state probabilities | ≤ 4.1e-6 | ≤ 2.3e-5 |

- No bin's most likely state changed.
- Against a float64 run, the branch is as close to it as main, or closer, in every output.
- **Occupancy at 233k rows (140k samples, 1-D):** main and the branch differ by up to 6.2e-5. That is main's float32 error: main is up to 6.24e-5 from float64, and the branch at most 1.14e-6.
- An independent review reproduced these on its own inputs.

## Speed, compiles, memory (CPU)

**Occupancy at rows,** median of 3 alternating processes:

| call | main | branch |
|---|---|---|
| first | 4.20 s | 3.50 s |
| repeat | 4.08 s | 3.45 s |

**Programs lowered** (fit / 3-chunk decode):

| | main | branch |
|---|---|---|
| sorted 1-D | 34 / 45 | 32 / 43 |
| clusterless 1-D | 16 / 92 | 14 / 88 |
| sorted 2-D | 29 / 29 | 28 / 29 |
| clusterless 2-D | 15 / 43 | 14 / 43 |
| clusterless 1-D decode after an occupancy refit with a different sample count | 2 | 1 |

**Workspace** at occupancy shapes:

| | main | branch |
|---|---|---|
| scaled pass | about 259 MiB | about 155 MiB |
| log-space repair, 1-D | 1,417 MiB | 99 MiB |
| log-space repair, 2-D | 1,417 MiB | 131 MiB |

The old single-model repair needed more than 5 times the 256 MiB kernel budget. The workspace peak doesn't grow at any shape measured.

## Tests

- All KDE test files under `tests/likelihoods/`, golden regression and stored-artifact compatibility: 780 passed. Golden data unchanged.
- **Test changes:**
  - The tiled-workspace test now bounds the pass by the 256 MiB kernel budget, instead of by the deleted single-model pass.
  - The sorted Local and clusterless chunk compile tests account for the occupancy density now sharing the tiled pass. Totals across chunks are equal to main's.
  - `test_unvalidated_true_log_density_keeps_nan_weights_visible` is deleted with the path it tested. NaN weights set after fit still give NaN.
- ruff, ruff format and mypy are clean.

## Test bound fixed after CI

`test_many_neurons_match_native_posterior_and_evidence[True]` failed on the four Linux x86 jobs. The emission is unchanged: its error against float64 is 6.1e-5 on main and on this branch. The posterior errors are the same size too: 3.5e-6 here, against 5.4e-6 on main for the predictive posterior.

The test bounded each probability output by that output's own float32 reference error, which is one sample of the forward-backward noise. On x86 the predictive posterior's sample happened to be 8.3e-7 here, against 1.8e-6 to 1.3e-5 for the other probability outputs; on main it was 4.7e-6. The probability outputs now share the largest of their reference errors as the bound, and the log likelihood keeps its own. Reproduced on an x86 host: main and this branch both pass with the change (72 tests).

🤖 Generated with [Claude Code](https://claude.com/claude-code)
