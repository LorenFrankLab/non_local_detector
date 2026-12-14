# F: One outputs set in place of `keep_causal` / `keep_predictive` booleans

Branch: `refactor/predict-outputs-set`

## Goal
`keep_causal` and `keep_predictive` booleans are threaded through four layers:

- `core.py` (about 27 mentions);
- `models/base.py` (10);
- `models/_em.py` (5);
- `checkpointed_inference.py` (3) and `models/_checkpointed.py` (1).

Replace them with one set of requested outputs, as the checkpointed driver already does: see how `checkpointed_inference.py` takes its outputs, and `_normalize_return_outputs` in `models/base.py`.

## Fixed constraints
- **Public API unchanged:** `predict(..., return_outputs=...)` and every other public signature stay the same. This is private plumbing only.
- **`_predict` defaults:** when `_predict` is called without the outputs argument, it must still return every output. An earlier review ruled that `_predict` keeps its `keep_*` defaults as True so direct callers are not silently changed. The equivalent default is "all outputs".
- **Device memory:** posteriors that are not requested must still not be kept on the device. There is a memory test for this from the #233 work.
- **Bitwise identical** results for every combination of requested outputs.

## Validation
- Run the predict, EM and checkpointed tests that use `return_outputs` or `keep_*`: grep for them under `tests/`.
- Run golden regression and stored-artifact compatibility.
