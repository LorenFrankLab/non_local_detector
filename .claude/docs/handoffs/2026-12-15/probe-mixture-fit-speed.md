# Handoff: probe-mixture fit speed (2026-12-15)

## Goal

Make `clusterless_probe_mixture` fits faster, or better at the same cost. Eric picked the items on 2026-12-15:

- one-product E-step scoring (#351);
- Cholesky solves and device counts (#352);
- per-electrode SQUAREM step lengths: "give me a PR";
- device mark M-step on local supports: "try this", since opened as draft PR #354.

Background and the list of ideas that did not pay: memory `mixture-fit-speed-candidates-2026-12-15.md`.

## Branches

| branch | head | on GitHub | state |
|---|---|---|---|
| perf/probe-mixture-local-support-scoring | 247a8773 | yes, PR #351 (open) | CI was green except pending jobs at last check; nothing uncommitted |
| perf/rate-map-fit-device-counts | 9d86cd14 | yes, PR #352 (open) | nothing uncommitted |
| perf/probe-mixture-device-local-m-step | e9659c31 | yes, draft PR #354, base = #351's branch | nothing uncommitted. Retarget to main once #351 merges |
| perf/probe-mixture-per-electrode-squarem | a582b504 | **no**, not pushed: Eric asked to keep pushes with him | nothing uncommitted. The branch is in the bundle `/cumulus/edeno/mixture_speed_eval/handoff/per-electrode-squarem.bundle` (base 9eaf0c42); fetch it with `git fetch <bundle> perf/probe-mixture-per-electrode-squarem:perf/probe-mixture-per-electrode-squarem`. Its source is also unpacked at `/cumulus/edeno/mixture_speed_eval/trees/squarem` |

## Running jobs

None. All breeze runners have finished:

- `devlocal_cmp`: RS58 comparison for #354.
- `sqm_cmp`: RS58 comparison for the SQUAREM branch.
- `devlocal_margin`, `devlocal_gpu1`, `sqm_margins`: short test and margin runs.

Their tmux sessions may linger until the shell exits; nothing in them is running. Outputs on breeze:

- fit results: `/cumulus/edeno/mixture_speed_eval/results/{devlocal,sqm}_*`;
- logs: `/cumulus/edeno/mixture_speed_eval/logs/` (`runner_devlocal.log`, `runner_sqm.log`, `squarem_margins.log`, `margin_gpu.log`);
- tables: `PYTHONPATH=trees/<tree>/src python summarize_compare.py <tag>` with tag `devlocal` or `sqm`.

## Results, already written up

- **#354 (device mark M-step):** RS58 on an A100, fit 261 → 229 s median (paired savings of 31–32 s); without validation 81 → 69 s. Held-out within 2.9e-7 nats per spike. Tests pass on the Mac, on x86 under JAX 0.12.1 and 0.6.2 (181 each), and on the A100. The PR body is `/cumulus/edeno/mixture_speed_eval/handoff/pr_devlocal.md`, already posted.
- **SQUAREM branch:** RS58 with `em_acceleration="squarem"` and the 10 cm prior, against main.
  - Held-out is higher at 33 of 35 cycles and lower at none: +0.0014 nats per spike at the end, up to +0.0076 early.
  - It reaches main's final value at cycle 28 of 34. Wall time and map evaluations are the same.
  - Tests: A100 181 passed, x86 with JAX 0.6.2 181 passed. Under JAX 0.12.1 the new alone-fit test needed looser bounds (approved, committed in a582b504).
  - The CHANGELOG is filled in. The PR body is ready: `/cumulus/edeno/mixture_speed_eval/handoff/pr_squarem.md`.

## Next steps, in order

1. **Push and open the SQUAREM PR (Eric).** `git push -u origin perf/probe-mixture-per-electrode-squarem`, then `gh pr create --base main --title "perf: SQUAREM step lengths per electrode in the probe mixture" --body-file pr_squarem.md`.
2. **Before relying on its CI:** under JAX 0.12.1 on x86, re-run `tests/likelihoods/test_clusterless_probe_mixture.py tests/test_squarem.py` once with the committed bounds. The margins were measured by script (`squarem_alone_margin.py`, log `logs/squarem_margins.log`); the pytest run there used the old bounds.
3. **After #351 merges:** retarget #354 to main (the GitHub stack rule: confirm the base before merging a stacked PR), and wait for an ubuntu CI job (numeric change).
4. **Rebase conflicts:** #352 and the SQUAREM branch both touch `_EMRun` and `sorted_spikes_glm.py`, and the SQUAREM branch is based on main without #351, #352 or #354. Expect small conflicts in `clusterless_probe_mixture.py` (`step`, `parameters` / `set_parameters`) when they land in sequence.

## Decisions waiting on Eric

- Push and open the SQUAREM PR (step 1).
- Whether to delete `/cumulus/edeno/mixture_speed_eval` on breeze: about 30 trees, results and two scratch venvs. Asked earlier, no answer; do not delete.
- Not proposed, possible follow-ups:
  - the one-product scoring in prediction and in the position-free paths;
  - all device M-steps from float64 sums, which would retire `_block_moments` and `_m_step_batch`, but needs a pca16 full-support timing first.

## Gotchas

- **Tree for the main baseline:** `trees/main9eaf` was made with `git archive` and lacked the generated `src/non_local_detector/_version.py`. The fit driver prints `__version__`, so the first warm-up failed; the file is copied in now.
- **No-validation fits** "fail" with rc=1 after finishing: `phase_fit_340.py` has no validation-loop stage to time. Read `fit wall s:` from the log.
- **Mixed local/full-support runs** now take the float32-moment full-support device M-step for the full-support shanks. Hence the approved looser bounds in the mixed-shanks test (4 eps, trace rtol 1e-6).
- **GPU `eigh` signs:** the device M-step flips about half the basis columns relative to the host. Compare covariances, never bases.
