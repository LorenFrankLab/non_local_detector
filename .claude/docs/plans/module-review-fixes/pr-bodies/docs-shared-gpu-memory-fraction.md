#278 told shared-GPU users to pass `replay_cache_bytes=0`. That setting keeps no rows anywhere, on the device or in host memory, so every chunk's likelihood is evaluated twice. Two places also called it "the previous footprint". It isn't: before #278 the rows were kept in host memory.

This PR recommends `XLA_PYTHON_CLIENT_MEM_FRACTION` instead. The device budget follows JAX's limit, so a memory fraction hard-caps the job's footprint, and rows that don't fit go to host memory within `replay_cache_bytes`.

Measured on an A100: sorted KDE checkpointed predict, real 2-D recording (23.6 min at 2 cm), repeat call, main f32d8c9e:

| setting | rows on device / host | repeat call | device peak |
|---|---|---|---|
| before #278 | 0 / 9.36 GB | 50.5 s | 1.0 GiB |
| default | 9.36 GB / 0 | 48.4 s | 9.5 GiB |
| `XLA_PYTHON_CLIENT_MEM_FRACTION=0.2` (16 GB) | 9.36 GB / 0 | 48.4 s | 9.5 GiB |
| `XLA_PYTHON_CLIENT_MEM_FRACTION=0.1` (8 GB) | 6.2 GB / 3.2 GB | 49.1 s | 6.8 GiB |
| `replay_cache_bytes=0` | 0 / 0 | 73.6 s | 1.3 GiB |

EM with a memory cap was not measured. The docs say the same placement rule applies, but give no numbers for it.

Changed: `docs/hardware_settings.md`, `docs/performance_prediction.md`, the five `replay_cache_bytes` docstrings, and the #278 CHANGELOG bullet. Docs and docstrings only; no code changes.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
