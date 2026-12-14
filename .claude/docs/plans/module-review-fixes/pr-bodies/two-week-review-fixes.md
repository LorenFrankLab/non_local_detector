These are fixes from a review of the last two weeks of changes on main (23369aa3..f8900c55).

- **Structured EM releases its kept rows when it fails.** The `finally` that empties the kept likelihood store wrapped only the final E-step. If any earlier E-step or M-step raised, or a user interrupted the run, the store stayed reachable from the traceback. It holds device rows up to the free memory JAX reports, so later calls in the same session could run out of memory. The `try` now covers the whole EM loop. The test is parametrized over a failure in the second E-step and in the final one; the second-E-step case fails on main.
- **Docstrings that the same window made wrong:**
  - Both detectors' `estimate_parameters` still said they estimate the initial conditions. They say now that they no longer do.
  - The four MRF fit functions documented `tol`'s default of 1e-10 without the 1e-6 float32 floor the code applies.
  - The clusterless KDE `enc_tile_size` (fit and predict) described the old tiling. The default now cuts each electrode's samples into tiles of 256 and reduces up to 2048 at a time.
- **Test:** the `estimate_initial_conditions` deprecation warning on the clusterless detector. It was only tested on the sorted one.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
