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

**Final design (2026-12-19): PR #357 head 0805b1e3, not merged; Eric said "keep".**
- **2ef78228 replaced the range guards described below.**
  - Both operands are scaled into [1, 2) by powers of two on their bits; this is exact for subnormals too, and doesn't depend on a CPU flushing them.
  - Their quotient is corrected by `_refine_float32_quotient`: one Newton step plus the exact midpoint test.
  - The exponents are put back on the bits.
- **Why:** with the old guards, denominators near 2^-101 to 2^-120 were still wrong for 29.8% of quotients on an A100.
- **What now uses the plain quotient:** only zero, infinite or NaN operands, and quotients below the smallest normal float32. An overflowing quotient becomes an infinity.
- **Results:**
  - 0 wrong of about 50 million pairs across the float32 range on the A100.
  - On the CPU the program is unchanged and the outputs bit-identical.
  - New tests: subnormal and small operands; an A100 `_divide_rounded` test; a smoother case that drifted 3.0e-5 on main.
- **Measured cost (d990ca8f; A100, alternated with main, 3 processes each):**
  - The in-memory smoother compiles in 5.1–5.4 s against 2.7–2.9 s, about 2.4 s more.
  - It runs at 7.39–7.40 against 7.05–7.07 µs per time bin, about 5% more.
  - The checkpointed driver is within run-to-run spread, and its first call takes 12.6–13.4 s against 9.5–10.5 s.
- **On the whole gio053 session** (`clusterless-mixture-speed.md`): filter+smoother compile is +2.5 to 3.6 s per process for every model; the run is +0.1 to 0.4 s.
- **`_normalize` still divides plainly.** On a GPU each bin can be off by up to 2 ulp, but no drift from it was found.

**The production fix as first written on PR #357** (head 44d20fd4, 2026-12-18; superseded by the design above):
- `core._divide_correctly_rounded_float32`: the GPU quotient, one Newton step, then one ulp toward the true quotient if that crosses the midpoint, decided by the exact sign of the midpoint residual. Products are of 12-bit halves split on the bits, so all are exact and the result does not depend on FMA contraction (XLA contracts on CPU, not on the A100). The A100 PTX keeps every term: 28 `sub.rn`, 10 `add.rn`, 10 `mul.rn`, no FMA.
- Guards: outside 2^-60 ≤ |a| < 2^126, 2^-100 ≤ |b| and 2^-100 ≤ |q| < 2^126 (so NaN, infinities, zeros, subnormals) it returns the plain quotient. A looser first range let subnormal terms through, which CPUs flush, and gave 24,510 wrong results.
- `core._divide_rounded` uses it for float32 on non-CPU platforms (`lax.platform_dependent`); CPU and float64 divide plainly. Only the smoother's ratio uses it (`_divide_safe(..., rounded=True)`); `_normalize` stays plain. Custom JVP: the plain quotient's derivative.
- Results: 0 wrong of 4 million pairs per kind on CPU and A100 through the dispatcher. A100 drift 1.29e-8 (minimal case, all lengths) and 4.67e-8 (515 bins, the filter's own error). CPU: 463 arrays bit-identical to main, optimized CPU HLO unchanged.

**Cost (A100):**
- Run time: within noise (≤ about 3% per bin in the in-memory smoother at 514 bins; the recording's predict 44.8/48.4 s before, 48.1/47.4 s after).
- Compile time: the smoother program takes about 1.3–2.1 s longer to compile (recording `_smoother_impl` 4.2/4.9 → 6.3/6.5 s).
- CPU: none; the compiled program is the same.
- The GPU-only integration test checks the ratio goes through `_divide_rounded`, not bits, because two GPU processes can compile the same smoother with different last bits (seen on 5fb69144 too).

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
