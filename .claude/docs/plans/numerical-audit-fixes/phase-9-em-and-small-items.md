# Phase 9 — EM refit weights with coarse tracking; small EM, operator and GPU-precision items

[← back to PLAN.md](PLAN.md) · [overview](overview.md)

None of this phase's findings was re-run when the plan was written. Reproduce each before changing code. Items A–E are independent; commit separately. Item A may become its own PR.

**Inputs to read first:**

- [src/non_local_detector/models/_em.py:1399-1420](../../../../src/non_local_detector/models/_em.py) — the Local posterior on decode bins is interpolated to position sample times; the encoding fit then interpolates those sample weights onto spikes (`EncodingSupport.interpolate` in `encoding_time.py`). The comment at lines 1404-1408 explains why bins are interpolated to samples.
- [src/non_local_detector/models/_em.py:1551](../../../../src/non_local_detector/models/_em.py) — `np.isclose(expanded_discrete_ic, 0.0)` with the default absolute tolerance of 1e-8.
- [src/non_local_detector/models/_em.py:1706](../../../../src/non_local_detector/models/_em.py) — the non-convergence warning divides an `objective_change` that is still its initial `np.inf` when `max_iter=1`.
- [src/non_local_detector/transition_operators.py:1394-1402](../../../../src/non_local_detector/transition_operators.py) — `LazyDenseTransition.__getitem__`: `rows[..., None]` adds one axis whatever `columns.ndim` is.
- [src/non_local_detector/discrete_state_transitions.py:1242-1247](../../../../src/non_local_detector/discrete_state_transitions.py) — `DiscreteNonStationaryDiagonal` docstring.
- [src/non_local_detector/likelihoods/common/kernel_density.py:166-169](../../../../src/non_local_detector/likelihoods/common/kernel_density.py) — `weights @ distance` with no `precision=`; compare `log_kde` in the same file, which requests the highest precision.
- [repro/models/refit_weight_alias_param.py](repro/models/refit_weight_alias_param.py) (argument: position downsampling step, `3` or `50`), [refit_weight_alias.py](repro/models/refit_weight_alias.py), [ic_check.py](repro/models/ic_check.py), [repro/transitions/check_lazy_index_empirical.py](repro/transitions/check_lazy_index_empirical.py), [check_nonstationary_diag.py](repro/transitions/check_nonstationary_diag.py), [repro/kde/kde_precision.py](repro/kde/kde_precision.py).

## Item A — EM encoding refit weights when tracking is coarser than the decode bins

**Goal.** In the encoding M-step each spike carries the Local posterior of the decode bin that contains it, and occupancy is the posterior-weighted time, regardless of the position sampling rate.

**Reproduce.** With position at 30 Hz and 2 ms bins, spikes inside replay events receive a total Local weight of 5.9 against 2.2 exact, and the summed absolute weight error over all spikes is 13.6 of 403. With position at the bin rate the two agree.

**Stop condition.** This needs the encoding fits to accept weights at spike times, or weights on a time grid finer than the position samples. Read how each registered likelihood's fit consumes `weights` and `EncodingSupport` first. If the change cannot be made in one shared place and would widen every algorithm's fit signature, stop and report the options with their cost; do not choose a design.

**Constraints.**
- With position sampled at the bin rate, refit weights and fitted encodings are unchanged to 1e-6 relative. **Hard.**
- Samples outside the decoded edges still get no weight.
- EM with encoding refits is known to be non-monotone on real data; do not treat that as a regression of this change.

## Item B — `continuous_initial_conditions_` after EM

Zero a state's continuous initial conditions only when its discrete initial probability is exactly zero, so states with tiny but non-zero probability keep a distribution. Check the intent against `tests/test_initial_conditions.py:126`, which asserts the exact-zero case, and make `fit()` and `estimate_parameters` consistent about what the attribute holds (the audit saw per-state sums `[1, 1, 1, 1]` after `fit` and `[1, 0, 0, 0]` after EM for the default initial conditions). If the two are intentionally different, document it instead and say so in the PR.

## Item C — non-convergence warning at `max_iter=1`

When no change was computed, the warning says so rather than printing `inf`.

## Item D — `LazyDenseTransition.__getitem__` and a docstring

- A slice row index with a 2-D integer column index returns what NumPy returns for the dense matrix: `lazy[2:4, [[0], [1]]]` has shape `(2, 2, 1)`.
- `DiscreteNonStationaryDiagonal`'s docstring says off-diagonals stay uniform. The M-step fits an unconstrained multinomial (a fitted row was `[0.903, 0.083, 0.014]`). Correct the docstring to describe what is fitted. Do not change the model.

## Item E — `kde()` product precision on GPU

**Status: plausible, not confirmed.** The lowered HLO shows default precision for this product, which on A100s permits TF32 (10-bit mantissa). Emulation gave a log-rate error of 2.4e-4 median and 7.3e-4 maximum. It is reached only through `traced_block_kde`, which feeds the sorted-spikes KDE local likelihood.

- Confirm on a GPU host first (see the project memory for `breeze`/`zephyr`; use a worktree there and check `nvidia-smi` before running): compare `kde()` against `exp(log_kde())` on 1-D samples. If the relative difference is at the 1e-7 level, the product is not dispatched to TF32: record that and make no change.
- If it is at the 1e-4 level, request the highest precision as `log_kde` does and re-measure. Follow the `jax` skill and check GPU peak memory with `memory_analysis()`; an earlier change in this code raised GPU memory 17% without showing on CPU.

## Deliberately not in this phase

- Warm-starting encoding refits.
- Any change to the EM stopping rules or tolerances.

## Validation slice

| Test | Asserts |
| --- | --- |
| A: coarse tracking | Position at 30 Hz, 2 ms bins, one EM iteration with encoding refit: total Local weight on spikes inside simulated replay events within 10% of the exact per-bin value. **Hard.** Fails before (2.7×). |
| A: bin-rate tracking unchanged | Position at the bin rate: weights equal the pre-change weights to 1e-6 relative. **Hard.** |
| B: tiny non-zero probability | Initial conditions `[1 - 3e-12, 1e-12, 1e-12, 1e-12]`: after EM every state's continuous initial conditions sum to one. **Hard.** |
| B: exact zero | The existing exact-zero test passes unchanged. **Hard.** |
| C: warning text | `max_iter=1` warning contains no `inf`. |
| D: indexing | `(slice, 2-D int)`, `(2-D int, slice)`, `(slice, 1-D)`, paired 1-D and `(int, 2-D)` all equal the same index on the dense array, in shape and value. **Hard.** |
| E: GPU precision (manual, GPU only) | Reported measurement before and after; not a CI test. |
| Suites | `uv run pytest tests/models -k "em or initial"` and `tests/core/test_transition_operator_protocol.py` pass. |

## Fixtures

`make_simulated_data(seed=0, n_neurons=15)`, first 25 s, as in the reproduction for item A.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- Item A either meets its constraints or was stopped and reported.
- Item E has a recorded GPU measurement justifying whatever was or was not changed.
- The "Deliberately not in this phase" list is honored.
- Docstrings, test names, and module names don't reference this plan or its milestones.
- CHANGELOG entries are present for A, B and D.
