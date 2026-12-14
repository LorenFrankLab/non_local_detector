# A: Stale hardware-timing comments, and the `_refit_encoding_model` dead-code check

Branch: `chore/stale-comments-refit-check`

## Goal
Comments and docstrings must not state hardware timings that the code no longer matches. Remove any code path that has no caller.

## Done when
1. **Stale timing comments.** Each comment below is either rewritten to state the reason without the stale number, or kept with a one-line justification in your report. Line numbers are from origin/main f8900c55 and may have moved; find them by content.
   - `src/non_local_detector/checkpointed_inference.py` ~213-216
   - `src/non_local_detector/models/_em.py` ~795-798. It says the driver is "9x slower", which has been wrong since #278.
   - `src/non_local_detector/likelihoods/sorted_spikes_mrf.py` ~380
   - `src/non_local_detector/likelihoods/common/kernel_density.py` ~1058-1064
   - `src/non_local_detector/likelihoods/clusterless_kde.py` ~1330-1343

   Rule: a comment may keep a measurement only if it explains a design choice that the measurement still supports, and the comment names the hardware and the JAX version. Otherwise state the reason without the number. Check `git log -S` for the commit that made each number stale.
2. **The two `_refit_encoding_model` definitions.** `_refit_encoding_model` is defined in `models/base.py` (~3039) and in `models/_em.py` (~718). Determine with evidence which one the EM loop (`_em.py` ~1481) reaches, for each detector class. Then:
   - remove what no `src` path reaches, and adjust the tests that monkeypatch it (`tests/models/_helpers.py`, `test_em_monotonicity.py`, `test_em_predict_consistency.py`); or
   - if both are reached, leave them and explain why in your report.

## Validation
- Run the EM tests that touch the refit: `tests/models/test_em_monotonicity.py`, `tests/models/test_em_predict_consistency.py`, and the EM files under `tests/models/` that use `_helpers` refit recording.
- Run golden regression and stored-artifact compatibility.
- Behaviour must be unchanged.
