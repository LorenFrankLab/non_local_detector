`keep_causal_posterior` and `keep_predictive_posterior` were threaded through four layers: the chunked drivers, `_predict`, both EM E-steps, and the checkpointed helper `_posteriors_to_keep`. They are replaced by one keyword-only `outputs` set, which names the optional posteriors to return, as the checkpointed driver already does.

- `predict` and the final EM E-step pass `_driver_outputs(requested_outputs, spatial=True)`.
- The default names both posteriors, so `_predict` called without the argument still returns every output.
- `_posteriors_to_keep` is deleted.
- No public signature changes.
- The unreleased CHANGELOG bullet from #233, which described the old keywords, is rewritten.

The compiled filter scan's own `keep_rows`, `keep_increments` and `keep_predictive` flags are unchanged. They are a lower layer: they decide which per-row arrays the scan produces, and the checkpointed driver already builds them from its outputs set.

## Results

- **Bitwise identical** to main in all 78 cases (462 arrays): every `return_outputs` value, stationary and covariate transitions, 1 and 3 chunks, a direct `_predict` with its defaults, and dense EM.
- **Device memory:** the #233 test, which checks that unrequested posteriors stay off the device, passes.

## Tests

- 433 passed in the predict, EM and checkpointed tests; 265 in golden regression and stored-artifact compatibility.
- ruff, ruff format and mypy are clean.

Net −28 lines.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
