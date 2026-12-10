# Batched probe-mixture EM device calls: final round (2026-12-10)

Branch `perf/probe-em-batched-shanks`, local only. Commits:
- 190208fe: batch device calls across shanks
- a2df8d96: compile once per electrode shape
- 26b7720c: bound compiled shapes
- aab71682: float64 QR re-orthonormalization of the device M-step bases
- 373e33b4: distinct rows in the device count scatter (fixes a 76 ms-per-block GPU slowdown that the CPU checks did not catch)
- c2be08c3, f0b7bad0: CHANGELOG

Results on breeze are in `priors/em_batched/summary5_out.txt`. The gate rule is in `GATE_RULE_round5.md`, written before the extra reference runs.

## Timing
A100, 3 alternating runs per cell, each run on its own GPU. "base" is origin/main.

Current defaults (headline):

| Session | Fit, new vs base | One EM iteration | Compiles (count / s) | Peak GPU | Peak host |
|---|---|---|---|---|---|
| RS58 | 319–327 vs 509–521 s | 0.53–0.56 vs 0.80 s | 55 / 27 vs 72 / 17–18 | 4.26–4.27 vs 4.36–4.43 GB | 12.7–12.9 vs 12.9–13.0 GB |
| SFA03 | 324–340 vs 540–549 s | 0.48–0.50 vs 0.79–0.80 s | 153 / 90–98 vs 370 / 130–135 | 2.68–2.76 vs 2.72–2.75 GB | 6.5–6.6 vs 6.7 GB |

New EM defaults (on hold):
- RS58: 120–125 vs 134–139 s.
- SFA03: 158–161 vs 177–181 s.
- SC104 (one run each): 247 vs 292 s; peak GPU 4.4 vs 5.2 GB.

CPU (RS58, 10 iterations, one run each): 1198 vs 1389 s.

Effect of the QR (one run without it):
- RS58: 319 vs 390 s under the current defaults.
- SFA03: 326 vs 336 s.
- With the QR, every device E-step after iteration 0 uses the full-rank fast path.

## Numerics
- **Unchanged in all 40 comparisons:** stopping iteration, inner-run map evaluations and kept components. Repeated runs are bit-identical.
- **Current defaults:** information moves by +0.00014 nats/s (RS58) and −0.0021 (SFA03), against the 0.01 gate. Rate maps move by a median ~1e-5 and at most 0.023 / 0.32 nats. The QR causes the larger map differences; information is unaffected.
- **New defaults:** gated against the spread of origin/main with initial counts scaled by +1, −1 and +2 float32 ulp.
  - RS58: band 0.243, change −0.0136. Pass.
  - SFA03: band 0.0123, change −0.0094. Pass.

  EM under the new defaults is about 100× more sensitive to rounding than under the current defaults (maps up to 0.84–1.9 nats from one ulp).

Tests: 88 probe-mixture tests pass; ruff check, ruff format and strict mypy are clean. GPU use was about 4 GPU-h for this round.
