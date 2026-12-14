# KDE padding rows are not sent to log-space repair

Branch `perf/kde-padding-row-flags`. Create it in your worktree from `main`, not from the branch the previous task left checked out: `git checkout -b perf/kde-padding-row-flags main`. Your diff base is `main`.

Finding `likelihoods-common.E2`, section in `.claude/docs/reviews/2026-11-19-module-review/likelihoods-common.md` of the main checkout; script under `repro/likelihoods-common/` (list the folder).

## Goal

The clusterless KDE pads each block of spike rows with zeros. When the arena does not include the origin, those padded rows look like positions far from all data, so they are flagged for log-space repair of the occupancy density, and each distinct number of flagged rows compiles another kernel. The review measured, through `NonLocalClusterlessDetector.predict` on a 2-D arena moved from [0, 90]^2 to [105, 195]^2: 736 of 2,080 padded rows repaired (all padding, none real) and 164 extra compiled kernels over 20 distinct flagged counts. The origin arena repaired none. Linear tracks are unaffected. The time cost has not been measured.

Wanted: padding rows are never flagged, and a repair does not compile once per flagged count.

## Suggested approach

From the review: pad the spike positions with a row that is not flagged (the last real row, which `_scaled_kde_log_density` already does for its own block padding), or keep padding rows out of the flags; and write repairs back through the padded index so the scatter has few shapes. Choose after reading the code; say why.

## Done when

- Measured before and after on the review's two arenas, same inputs:
  - padded rows repaired (hard: 0 for the shifted arena after your change);
  - compiled kernels (hard: the shifted arena compiles the same number as the origin arena);
  - the log likelihood on real rows: target bit-identical to before for both arenas. Any difference must be explained and at most 1e-6 relative; beyond that, stop and report.
- A test asserts both hard numbers at a small size. Compile-count tests in this repo have been order-dependent before: count the change in the cache size around your own calls, with shapes no other test uses, so the test passes alone and in any order.
- A real row that genuinely needs repair is still repaired: keep or add a test with a real spike far from all occupancy.
- The clusterless KDE and kernel-density test files under `tests/likelihoods` pass, and `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py` pass untouched.

## Constraints specific to this task

- `likelihoods/` is on the `numerical-validation` list in `CLAUDE.md`.
- JAX in CI floats to a newer version than the lockfile (0.12 against about 0.9), where `jnp.asarray` stages a compile per shape. Do not rely on a compile count that only holds on one version; if you cannot tell, say so in the report.
- Wall time, if you report it, is indicative only (small size, minimum of 5 repeats, another agent may be running).
- CHANGELOG entry: a performance fix with the measured counts.

## Out of scope

- `likelihoods-common.E6` (the host re-sort of 1-D sample keys), the one-line item about capping padding at 25%, and the per-electrode compile in the Local path (`clusterless-kde-diffusion.E2`).
