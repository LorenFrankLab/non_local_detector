## Summary

`make_simulated_data` (sorted spikes) is meant to put five events in the five pauses of its simulated run. It found the pauses on the noisy position, with a tolerance band wider than the noise, so next to a real pause the noise could add a one- or two-sample "pause". The event given that spurious pause overlapped its neighbour or sat where the animal ran, every later event moved one pause earlier, and `event_times` had six rows instead of five. Found in a review of the package on 2026-11-19.

- **Who was affected:** 29 of seeds 0 to 199 at the default arguments, the first being 7, 9, 18, 35, 41 and 44.
- **Example:** with seed 9 the no-spike event sat at 35.52 s, while the animal ran at 134 cm, and zeroed half a second of running spikes.
- **The fix:** pause detection keeps the noisy tolerance band, so the pause edges of unaffected seeds do not move. It drops any run that contains no sample of the noise-free pause.

**Unchanged outputs**, compared by hashing or snapshotting every returned array before and after:
- seeds 0, 1 and 42 at the defaults and at the seven argument combinations the tests use: 543 arrays;
- the golden-regression seeds 12345, 33333, 54321 and 99999 at the arguments the golden input builders pass.

The golden inputs are stored, so the golden tests read the same data either way.

## Tests

- New test in `tests/test_simulator_contract.py`, over seeds 0 to 99: five event rows, each inside its own pause, with no overlap. It failed for 14 seeds before the fix, all with `(6, 2) == (5, 2)`, and runs in about 5 s. Seeds 100 to 199 also pass the same check.
- The review's script counts seeds with six event rows: 29 of 200 before, 0 after.
- All 19 test files that call `make_simulated_data` pass, plus the files that use its fixtures, including `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py` (untouched).

## Checklist

- [x] Tests added or updated for the change
- [ ] `uv run pre-commit run --all-files` passes: not run as one command. `ruff check src/ tests/`, `ruff format --check src/ tests/` and strict `mypy` pass on the branch.
- [x] `CHANGELOG.md` has an entry under `[Unreleased]` for any user-visible change
- [x] Docstrings (numpydoc, with array shapes) and documentation are updated

## Numerical changes

- [x] This change alters numerical outputs (posteriors, likelihoods, fitted parameters, golden regression or snapshot data)

Only the simulated data for the affected seeds, where `event_times`, `is_event` and the spikes zeroed by the no-spike event now sit in the pauses. No golden or compatibility data changes.

## CI note

"Test latest dependencies" fails on every open PR from this review (#234 to #240), with the same four failures in `tests/likelihoods/test_kde_common.py`. The cause is JAX 0.12.1, released since main's last passing scheduled run, which used 0.12.0.1. It is not caused by these changes, and this PR is expected to show the same failure.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
