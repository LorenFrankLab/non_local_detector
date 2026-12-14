# Batch I: tighter private types

Status: DONE. Branch `refactor/private-types` (on 62d1a2ba). Commits: efdd8980, 5d3924df, 8e761a10.

## Changes
1. `_RowBudget.place()` returns `_Placement | None`, `_Placement = Literal["device","host"]` (checkpointed_inference.py); the `kept` list annotations use it. Call sites only compare to "device", so a Literal suffices, not an enum.
2. `_SpikeBlocks` now holds the four required fields; new `_LocalSpikeBlocks` (NamedTuple) adds required `positions`, `log_occupancy`. `_add_local_terms` takes it; its two `cast(jax.Array, ...)` calls are removed (justified: fields are non-optional). The Local caller builds it with `_LocalSpikeBlocks(*blocks, positions=..., log_occupancy=...)`. Test helper in test_clusterless_kde_batched_workspace.py updated.
3. `_sample_tiles` returns `_HostTiles(samples, weights, model)`; `_bucketed_tiles` and `_GroupTiles.on_device` return `_DeviceTiles` with the same fields. `host_tiles[2]` / `[:2]` replaced by names. `*tiles` splats still work (tuple subclasses). One clusterless_kde use reads `.samples`.

## Validation
- ruff check, ruff format --check, mypy: clean.
- Tests: golden regression + stored-artifact compat + batched workspace + sorted KDE local compiles: 287 passed; ten KDE/clusterless density modules: 169 passed; test_checkpointed_inference + test_checkpointed_prediction: 202 passed.
- Bitwise vs detached worktree at 62d1a2ba (PYTHONPATH confirmed to point at it): clusterless KDE predict, non-local (1000x144) and Local (1000x1), float32 and float64, plus sorted-spikes KDE Local (3000x1): all 5 outputs array_equal (max abs diff 0), all finite.
- Diff: about 80 insertions and 40 deletions across 4 files (3 src, 1 test).

## Not done / notes
- `_GroupTiles.device_keys` (4-tuple, splatted into `_bracketing_keys`) is still positional; the brief named only the host triple. Easy follow-up if wanted.
- No CHANGELOG entry (pure refactor).
- No unrelated issues found.
- The report is untracked in the worktree (not committed) because writes to the shared checkout path were refused.
