The sorted-spikes GLM fit built a dense `(n_neurons, n_tracking_samples)` float64 array of spike counts, plus one copy per neuron while it was being stacked. It held that array for the whole fit, only to sum it into position cells. This PR passes `fit_rate_maps` a callable that adds each neuron's spike shares straight into the cells. The clusterless mark GLM already does it this way. Found by the 2026-11-19 module review (likelihoods-sorted.E1).

## Change

- `_spike_cell_counts`:
  - splits each spike between its two bracketing support samples, using `EncodingSupport.event_basis` and the same weights as `event_counts`;
  - returns a function that bincounts the shares into the fit's cells.

  The two bracketing samples always lie inside the support, because a tracking segment's samples are finite, so no bounds check is needed.
- The test helper that recorded the per-sample counts now gets them by calling the function with one cell per sample.

## Results

- **Bitwise identical** on CPU. Coefficients and place fields match for simulated 1-D, 2-D and track-graph fits; with non-uniform weights; with a NaN tracking gap. Each fit includes an empty neuron and spikes outside the support.
- **Speed and memory.** CPU, simulated 300 neurons and 700,000 position samples at 500 Hz. Main and this change alternated, three processes each; times are repeat fits.

  | | before | after |
  |---|---|---|
  | Fit time | 2.9 s | 1.45 s |
  | Peak NumPy memory (tracemalloc) | 3.42 GB | 0.13 GB |

  The old peak grows as 16 bytes per neuron and sample, so a two-hour recording at 500 Hz with 300 neurons would have needed about 17 GB.

## Tests

- **Passing:**
  - `tests/likelihoods/test_sorted_spikes_glm.py` and the `test_glm_*` files;
  - `tests/test_encoding_time.py`;
  - golden regression and stored-artifact compatibility;
  - the model and likelihood tests that fit the sorted GLM.
- ruff, ruff format and mypy are clean.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
