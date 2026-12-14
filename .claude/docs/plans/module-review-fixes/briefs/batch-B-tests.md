# B: Missing tests found by the 2026-11-28 review

Branch: `test/ic-boundary-artifact-simulator`

## Goal
Add three tests that pin behaviour no current test checks, and make one existing test cheaper.

## Done when
1. **Uniform-Local initial-conditions check.** The detectors check that the initial conditions of a multi-bin Local state are uniform, within a tolerance. Find the check: grep for the uniform-Local initial-conditions validation in `models/`, and for `_is_block_into_multi_bin_local` and the initial-conditions code from #253. Add tests for:
   - the tolerance boundary: a deviation just inside the tolerance is accepted, and one just outside raises;
   - the zero-weight skip, if the check skips zero-weight entries.

   Use the tolerance constant from the code; don't change it.
2. **Old artifact with EM-estimated initial conditions.** A stored artifact from before EM stopped estimating initial conditions (#282 era) should hold an EM-estimated `discrete_initial_conditions_`. Add a load test that it still loads and predicts.
   - First look in `tests/compat_data/` and `tests/models/test_stored_artifact_compatibility.py` for an existing artifact with that attribute, and use it if there is one.
   - If none exists, do not create or regenerate files in `tests/compat_data/`. Report what an artifact would need, and stop on this item.
3. **The 100-seed simulator test.** `tests/test_simulator_contract.py` ~537 loops over 100 seeds. Make it cheaper while it still tests its claim, for example with fewer seeds chosen to cover the cases that matter. Explain the choice in the test's docstring.
   - Also check the subprocess device test mentioned in the review. Mark it `slow` if it takes more than about 10 s.

## Validation
- Each new test must fail when the behaviour it pins is broken. Show this in your report by temporarily mutating the code (for example, the tolerance or the skip), and revert the mutation.
- Report the runtime of the simulator test before and after.
