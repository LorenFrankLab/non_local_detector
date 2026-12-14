# I: Tighter private types

Branch: `refactor/private-types`

## Goal
Make three private types say what they hold:

1. **`_SpikeBlocks`** (`likelihoods/clusterless_kde.py` ~1395) has optional `positions` and `log_occupancy` fields that only the Local pass sets, so its callers `cast` them.
   - Split it: a separate Local type, or a Local subclass with required fields, so the casts go away.
2. **`_RowBudget.place()`** (`checkpointed_inference.py` ~261-271) returns a `str | None` tag.
   - Use a `Literal` of its actual values, or an enum if the call sites compare against it.
3. **`_GroupTiles`** (`likelihoods/common/kernel_density.py` ~2184) passes positional triples (for example its `host` tuple, indexed `host_tiles[2]`, `[:2]`).
   - Give them names, such as a NamedTuple with named fields.

## Fixed constraints
- **Pure refactor:** outputs bitwise identical, and no runtime cost on hot paths. A NamedTuple and a Literal are free; don't add per-call validation.
- **mypy strict** must stay clean, and every removed `cast` must be justified by the new types.

## Validation
- Run the tests of the three modules (clusterless KDE, checkpointed inference, KDE density).
- Run golden regression.
