# A100 smoother drift: float32 division on NVIDIA GPUs is not correctly rounded (2026-12-18)

## Finding
On NVIDIA GPUs, XLA compiles every float32 `/` to the PTX instruction `div.full.f32`. That is an approximate division, off by up to 2 ulp. The jaxlib CUDA plugin hard-codes `-nvptx-prec-divf32=1`.

Measured on an A100 80GB PCIe with JAX 0.9.0, from 10 million random pairs in [0, 1) (`scripts/division_drift/divstats.py`):
- 29.8% of quotients are not correctly rounded, with errors from −2.07 to +1.97 ulp.
- `x / x != 1` for 16.3% of x. For example, `0.499f / 0.499f = 0.99999994`.
- The CPU rounds every case correctly.

I re-checked this independently on GPU 7, with one million pairs: `x/x != 1` 16.4%, not correctly rounded 29.7%.

## How it becomes the smoother drift
The smoother divides the next smoothed row by the next predicted row. For a state that never changes, that ratio is exactly 1 at every step, and on the GPU it comes out 2⁻²⁴ low every time. With constant likelihoods the error repeats each step, so it adds up linearly.

**Smallest reproduction** (`scripts/division_drift/minimal.py`): two one-bin states, an identity transition, prior [0.499, 0.501], zero log likelihoods, then `core.filter` and `core.smoother` in memory.

| time bins | CPU smoothed error | A100 smoothed error | A100 filtered error |
|---|---|---|---|
| 256 | 1.3e-8 | 3.77e-6 | 0 |
| 1,024 | 1.3e-8 | 1.74e-5 | 0 |
| 4,096 | 1.3e-8 | 7.06e-5 | 0 |

**The arithmetic matches.** On the GPU's own rows, the log odds gain 1.16 × 2⁻²⁴ per step. Over 1,024 steps that is 7.1e-5 in log odds. Multiplied by s0·s1 ≈ 0.25, that gives 1.77e-5, the drift observed in the PR #357 test `test_checkpointed_dense_transition_keeps_its_small_terms`. At 4,096 steps the same arithmetic predicts 7.08e-5 against 7.06e-5 observed.

**The decomposition, operation by operation** (`step.py`, then `decomp.py`; the GPU step is fed the CPU's rows):
- The ratio division alone adds +1.000 × 2⁻²⁴ per step.
- The backward product and the row product add nothing.
- Normalizing adds +0.02.
- The CPU step adds about 0 at every stage.
- At bin 0, the CPU's ratio is correctly rounded in 1,023 of 1,023 steps; the GPU's in 0 of 1,023.

**The filter is unaffected.** It divides by a sum close to 1, not by a value equal to its numerator.

**Other properties** (`vary.sh`, which runs `run.py`):
- It needs neither the reviewer's 515 bins nor the 2⁻²⁵ transition entries.
- The in-memory smoother and the checkpointed driver drift the same, with and without transition statistics.
- Float64 is exact to 1e-16.

## Ruled out
- **The HIGHEST-precision matrix product.**
  - On the GPU, XLA rewrites the dense backward `dot_general` into a float32 multiply-and-reduce fusion, with no cuBLAS call and no TF32.
  - On the CPU it stays a `dot` with `operand_precision={highest,highest}`.
  - The backward product contributes no error at any step, and `T @ ones` sums exactly on the GPU.
- **The transition's tiny entries.** They are irrelevant: a 4-bin case drifts the same.
- **XLA rewriting `(row / c) / p` into `row / (c * p)`.** XLA does this for 7 of every 8 unrolled steps, but it does the same on CPU, where nothing drifts.
- **The flag `XLA_FLAGS=--xla_backend_extra_options=-nvptx-prec-divf32=2`, as a fix.** It switches to `div.rn.f32`, and the 4-bin case becomes exact.
  - But the 515-bin case still varied between processes: 4.7e-8 in some, 2.58e-6 in others, each consistent within its process.
  - The likely reason is that two GPU processes compiled the same filter reduction with different emitters (the Triton block-level emitter in one, the native emitter in the other). The emitter difference was seen in the HLO dumps; that it causes this residual is not confirmed.
  - The flag is process-wide, so it isn't a library fix in any case.

## Fix: a correctly rounded division in the smoother's ratio
**The prototype (in `scripts/division_drift/divfix.py`):**
- It computes `q = a / b`, then corrects it once with the exact residual of `q * b`.
- It gets the exact residual from a Dekker/Veltkamp split by 4097, which needs no FMA.
- It falls back to plain `q` when |q| or |b| ≥ 2¹⁰⁰, or when the result is not finite.

**Prototype results:**
- On the GPU, 0 of 10 million quotients are wrong.
- The A100 drift falls to 4.7e-8 in 8 of 8 processes, and to 1.3e-8 in the minimal case at every length.
- The PR #357 drift test passes on the GPU in all three modes.
- The CPU base case is unchanged.

**The production fix is being built on PR #357** (branch `perf/stationary-fused-pairs`), as Eric chose on 2026-12-18. That work covers:
- the overflow, subnormal and NaN guards, including the rescaled-rerun path;
- checking the compiled HLO/PTX that XLA doesn't simplify the correction away or contract it into an FMA;
- tests of the division itself;
- CPU bit-identity on the 463-array comparison set;
- A100 and CPU timings.

**Cost:** about 15 extra float32 operations per bin per step. That is small next to the n_bins² matrix product, but not yet measured; PR #357's description will carry the measurement.

## Impact and open questions
- **Real recordings: probably small.** Coherent drift needs the same ratio to repeat exactly, step after step, which constant likelihoods produce. With changing data, errors of up to 2 ulp should mostly average out. That is an expectation, not a measurement.
- **Every other float32 division on GPU paths has the same property:** normalizations, KDE ratios, rate maps. An exact-equality test that passes on CPU can fail on a GPU for this reason alone. Consider this before blaming TF32 (see the memory `gpu_tf32_tolerance_failures`).
- **Open:** the process-to-process differences in reduction emitter (Triton vs native) for the same HLO.

## Files
- **Scripts** (`scripts/division_drift/`):
  - `minimal.py`: the smallest reproduction.
  - `divstats.py`: division accuracy statistics.
  - `divfix.py`: the candidate corrected divisions.
  - `run.py` + `case.py`: filter and smoother on a chosen case, used by `vary.sh` (the varied cases and the flag).
  - `step.py` → `decomp.py` / `perstep.py`: the per-operation decomposition.
  - Set `NLD_SRC` and `PY` for `vary.sh`.
- **Outputs, HLO/PTX dumps (`dA`, `dB`, `dC`, `dS`, `dump_div`) and the prototype (`srcfix/`):** `/cumulus/edeno/nld-review-2026-12-18/r357gpu/rc/`.
