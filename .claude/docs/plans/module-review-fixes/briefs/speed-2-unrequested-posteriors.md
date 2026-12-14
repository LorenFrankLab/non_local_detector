# Speed 2: don't build or hold posteriors the caller did not request (issue #233)

## Goal

`detector.predict` (and every other caller of the dense drivers) should not build,
hold, or return the `(n_time, n_state_bins)` predictive posterior, and should release
the causal posterior once the backward pass no longer needs it, whenever the caller
did not request them. Results that were requested must not change.

## Where things stand (main 1b0fdcb3, checked by the orchestrator)

- `core._chunked_filter_smoother` (`src/non_local_detector/core.py`, ~l. 2814) already
  has `keep_predictive_posterior: bool = True`. Only
  `chunked_filter_smoother_covariate_dependent` sets it (`not transition_responses`).
  The public `chunked_filter_smoother` (~l. 3122) does not expose it.
- At the end of the forward loop it concatenates `causal_posterior` and (when kept)
  `predictive_posterior` on the device; after the backward loop it concatenates the
  acausal posterior while `causal_posterior_jax` is still alive, then returns all
  three in `FilterSmootherResult`.
- The detector (`models/base.py`, `_predict` ~l. 2455 and the drivers at ~l. 2555 and
  ~l. 2573) calls both drivers with `host_outputs=False` and later picks outputs with
  `posterior.requested_results(requested_outputs)` (~l. 2254), where
  `requested_outputs = _normalize_return_outputs(return_outputs)` (~l. 2180). So the
  filtering happens after the arrays were built.
- Issue #233 (read it: `gh issue view 233`) describes the user-facing cost: a caller
  that smooths many times per epoch with precomputed log likelihoods runs out of GPU
  memory at two workers per 80 GB card.
- Also find every other caller of the two drivers (EM E-steps in `models/base.py` and
  `models/_em.py` or wherever they live now, the checkpointed path, model checking)
  and decide per caller what it needs. EM may read the causal or predictive posterior
  for its M-step; do not drop anything a caller reads.

## Done when

1. With the default `return_outputs`, `predict` never concatenates the predictive
   posterior, and the causal posterior is released before the acausal posterior is
   concatenated (or wherever the last read of it is), when neither is requested.
2. `return_outputs` values that request them (`'filter'`, `'predictive_posterior'`,
   `'all'`, lists) give exactly the same arrays as main.
3. A test shows the saving and fails on main. There is no GPU locally, so measure
   on CPU with something honest, for instance counting live
   `(n_time, n_state_bins)` buffers with `jax.live_arrays()` at the point of
   highest use. A test that only checks a flag was passed does not count.
4. Requested outputs are bitwise identical to main on CPU for the sorted KDE and a
   clusterless detector, dense and covariate-dependent drivers, and EM results
   (`estimate_parameters`) are bitwise identical on CPU.
5. CHANGELOG entry under the unreleased section (Performance or Changed, following
   the file's existing headings). Public-API docstrings updated for any new argument.

## Fixed constraints (and why)

- Do not change what any `return_outputs` value returns, or the defaults of
  `return_outputs` (users and Spyglass depend on the result schema).
- If you add arguments to the public drivers, make them keyword-only with defaults
  that keep the current behaviour, so direct callers of `chunked_filter_smoother` see
  no change. (The maintainer has said `core`'s single-pass functions need not stay
  public; that cleanup is a separate later item, so don't do it here.)
- Never modify `tests/golden_data/` or `tests/compat_data/`; don't change numerical
  tolerances. If a golden test moves, stop and report.
- Machine limits: no more than one pytest/JAX process at a time, small simulated sizes,
  targeted test selections only (not the ~20-minute full suite). Use `uv run`; in a new
  worktree run `uv sync` first and check `non_local_detector.__file__` points into the
  worktree.

## Validation to run

- Targeted tests: `tests/core/`, `tests/models/` selections that cover predict,
  return_outputs, chunked and checkpointed decoding, EM; `tests/test_golden_regression.py`.
- `uv run --no-sync ruff check src/ tests/`, `uv run --no-sync ruff format --check src/ tests/`,
  `uv run --no-sync mypy`.
- Bitwise CPU comparison of requested outputs vs main (item 4): a small script in the
  scratchpad comparing main and branch on a simulated decode is enough.

The orchestrator will time it on real data on a GPU afterwards; you don't need GPU access.

## Suggested approach (not binding)

Thread the requested outputs from `_predict` into the driver as two keyword flags
(`keep_predictive_posterior`, `keep_causal_posterior`), `del` the causal posterior
right after the backward loop's last read when it is not kept, and return None for
what was not kept. `requested_results` already copes with missing outputs only if it
never reads them — check.

## Branch and commits

Work on branch `perf/skip-unrequested-posteriors` off `origin/main`. Local commits
on that branch are approved; do not push. Small commits (test first, then fix, then
docs).

## Report

Write the full report to
`.claude/docs/plans/module-review-fixes/handoff/speed-2-unrequested-posteriors.md`
in the MAIN checkout (`/Users/edeno/Documents/GitHub/non_local_detector/...`):
what each caller needs and what you changed, the test that fails on main, commands
and their results, the bitwise comparison numbers, and anything you could not verify.
Return only: status, commits, a one-line test summary, and concerns.
