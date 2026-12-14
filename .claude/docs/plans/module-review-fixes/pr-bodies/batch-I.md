**Stacked on #298**, which is stacked on #294. Merge those first.

Three private types now say what they hold:

- **`_RowBudget.place()`** returns `Literal["device", "host"] | None` instead of `str | None`, and so do the placement tags in the kept-row lists.
- **`_LocalSpikeBlocks`:** a new NamedTuple that carries the Local pass's `positions` and `log_occupancy` as required fields. They are removed from `_SpikeBlocks`, where they were optional, so the Local pass no longer needs two `cast` calls.
- **`_HostTiles` and `_DeviceTiles`:** new NamedTuples for the KDE sample tiles (`samples`, `weights`, `model`). They replace positional triples indexed as `host[2]` and `[:2]`.

`_GroupTiles.device_keys` is still a positional 4-tuple.

## Tests

- Outputs are bitwise identical to the base, for clusterless non-local and Local (float32 and float64) and for the sorted KDE Local.
- Passing: golden regression, stored-artifact compatibility, and the KDE, clusterless and checkpointed-inference tests.
- ruff, ruff format and mypy are clean.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
