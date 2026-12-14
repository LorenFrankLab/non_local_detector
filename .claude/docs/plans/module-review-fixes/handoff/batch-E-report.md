# Batch E report: shared line search for the GLM and MRF Newton fits

**Status: BLOCKED. I stopped before changing anything, as the dispatch allows.** The two line searches differ in substance. Sharing them would not remove duplicated logic, and neither option in the brief makes the code smaller without changing which steps are accepted.

- Branch: `refactor/glm-mrf-shared-line-search`, reset to `origin/main` at `8f709198` (it includes #289).
- Commits: none. No source file changed; this report is the only new file, and it is not committed.
- Tests: none run, because `src/` was not changed.
- Lines removed / added: 0 / 0.
- Location: the harness refused writes to the shared checkout, so this report is in the worktree at the same relative path.

## What I read

- `fit_poisson_regressions` in `src/non_local_detector/likelihoods/sorted_spikes_glm.py`: the line search is at lines 1393–1420 and the change kernel `_poisson_data_change_sums` at lines 1114–1195. I also read its history (`git log -L`): 3f5e1652 (the batched Newton fit with per-cell Armijo), then 52af7450 and e95a33fd, which together are #245.
- `_newton_fit_jax` in `src/non_local_detector/likelihoods/sorted_spikes_mrf.py`: the line search is at lines 405–438 and the constants at lines 114–121. I read its history from 28327254 (the first version) through #254 (e57ec434, fd85d544, dc133c94, 7a8a03c9) and ebc84b46.
- The descriptions of PRs #245 and #254.

## A premise in the brief does not hold

The brief says to "port the GLM's row-wise rule to the MRF". The MRF already accepts and halves per neuron, and has since it was added in 28327254. Its halving loop is `scale = jnp.where(is_worse, 0.5 * scale, scale)`, with one scale per neuron. The GLM's per-cell acceptance also predates #245; it arrived in 3f5e1652. What #245 changed was the quantity a step is judged on: the loss change is now summed row by row, with each row's change computed from `x @ step` directly. It did not change the per-cell acceptance itself.

## How the two searches differ

| | GLM (`fit_poisson_regressions`) | MRF (`_newton_fit_jax`) |
|---|---|---|
| Acceptance test | Armijo sufficient decrease: `change <= 1e-4 * step * slope` | Non-increase with relative slack: `f_trial <= f + 1e-5 * (1 + abs(f))`. It accepts small increases (mgcv `gam.fit3` style) |
| How the change is measured | Summed per row from `x @ step`, aware of the rate floor (the device kernel `_poisson_data_change_sums`). The penalty change is exact in float64 on the host | Difference of two float32 totals of the clip-aware objective, which holds each bin's log-rate at a flat side (`held_eta`) |
| Starting step | 1 | Per neuron, the clip-overshoot cap `max_scale` (from #254) |
| Rounding | Each candidate is rounded to float32 before it is judged (e95a33fd), so a step that rounds away is rejected | Coefficients are already float32, so no explicit rounding |
| Neuron whose step fails every halving | Leaves the active set for good. This is part of the GLM's stopping rule | Keeps its coefficients (the step is masked, so a NaN step cannot spread) and goes on iterating; the fit reports `converged=False` |
| Where it runs | A host NumPy loop. Each halving is one jitted device pass, the Newton solve is float64, and the loop exits early in Python | Fully inside `jax.jit`: a `lax.while_loop` nested in the Newton `lax.while_loop`. It runs on GPU and is called many times inside REML |

The only logic the two have in common is the halving skeleton: halve the rows that failed, re-test them, and stop when all rows pass or after 30 halvings. That is about 6 lines in each. The 30 appears as two separate constants, `_GLM_MAX_STEP_HALVINGS` and `_MAX_STEP_HALVINGS`.

## Why neither option in the brief removes duplication

1. **One shared line search.** A single helper would have to run both as a host loop and inside jit. That means moving one fit across the host/device boundary:
   - Moving the GLM search into a jitted `lax.while_loop` loses the float64 host penalty change and the float64 solve. That is the precision #245 was written to get.
   - Moving the MRF search to the host breaks the MRF's fully-jitted Newton loop, which is what makes REML fast and lets it run on GPU.

   Either move changes numerics or speed by more than rounding, only to share a 6-line skeleton. Even if both searches lived in the same context, the shared helper would take the acceptance test, starting step, rounding and failure handling as parameters. That would be a callable wrapped around about 6 lines, with no net reduction.
2. **Porting the GLM's rule to the MRF.** This would add code rather than remove it. The MRF would need its own per-row change kernel aware of `held_eta`, because the GLM's kernel handles a rate floor and the MRF's objective holds a two-sided clip. It would also replace the 1e-5 relative-slack test with Armijo. That changes which steps are accepted, and it drops `_DESCENT_TOL`, a tolerance the batch forbids changing. And the MRF does not have the problem #245 fixed: the 1e-5 slack already sits well above float32 rounding, so its halving does not reject steps on noise the way the GLM's strict Armijo test did.

## Numerical comparison

None. No code changed, so the outputs are trivially bitwise identical to `origin/main`.

## Unrelated issues noticed (not fixed)

- In the `mrf_penalized_poisson_fit` docstring (`sorted_spikes_mrf.py`, around line 523), a blank line separates the `validate` entry from `rate_scale` in Parameters. This is cosmetic numpydoc spacing.
- Each MRF halving re-evaluates the full objective for every neuron, including neurons already accepted at an unchanged scale. The result is the same and the cost is inherent to the batched `while_loop`. I mention it only because a shared helper would not change it.

## Suggestion for the batch

Close item E as "no shared logic worth extracting". If a single source for the halving count is wanted, the smallest honest change is one module-level constant used by both files. But the two fits are tuned independently: one follows mgcv, the other is Armijo with float32 rounding. Coupling their halving counts has no clear benefit, so I would leave them as they are.
