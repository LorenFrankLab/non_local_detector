Comments that quoted hardware timings or buffer counts the code no longer matches. Comment and docstring text only; no code changes.

- `models/_em.py`: the `estimate_parameters` docstring said structured EM was "about 9x slower per E-step than dense EM". That has not been true since #278, which reuses a fixed encoding model's likelihood. It now gives the reason without the number.
- `checkpointed_inference.py`, `likelihoods/sorted_spikes_mrf.py`, `likelihoods/common/kernel_density.py`, `likelihoods/clusterless_kde.py`: measurements that named neither the hardware nor the JAX version are dropped, and each comment keeps the reason.

A follow-up question from the same review: one of the two `_refit_encoding_model` definitions might be unreachable. Both are reached, so nothing was removed. The clusterless detector overrides the EM mixin's version to pass `refit_mark_reference=False`, and the sorted detector uses the mixin's version.

## Tests

- Golden regression, stored-artifact compatibility, EM monotonicity and predict-consistency: 295 passed.
- ruff, ruff format and mypy are clean.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
