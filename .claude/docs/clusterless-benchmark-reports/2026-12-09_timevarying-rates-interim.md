# Time-varying place maps, marks fixed — INTERIM (2026-12-09 ~08:25 PST)

Folder `/cumulus/edeno/lowocc/benchmark/priors/timevarying_rates/` (breeze), tmux `timevarying_rates` (run_all.sh,
07:43 PST; markers/*.done). Outputs when done: out/RESULTS_DRAFT.md, out/verdict.json, out/SIM_RESULTS.md. Est. 2–3
GPU-h, 5–6 h wall. Cores 80-83, one GPU via lock. Waits up to 8 h for the SFA03 fold-4 seed refit.
Resume: `tmux new -d -s timevarying_rates "bash .../run_all.sh > .../logs/run_all.log 2>&1"`.

Built: stored pca16 probe_l10 K=64; per-60 s-block exposure w_cb and soft counts y_kcb from one E-step at stored
params (Σ_b w_cb = stored exposure exactly). Variants as stored coefficients + (time-local − static) so Δ=0 is the
stored fit. gain: per-component random-walk MAP gain (σ ∈ {0.02…0.4}/60 s). map: local-likelihood-in-time GLM refit
(h ∈ {60…960} s, same 10 cm prior). Held-out: edge estimate held constant (folds 0/4), linear interpolation (fold 2).
σ/h by training-only leave-one-block-out. RULE.md 07:31 PST: pooled folds 0/2/4, both deciding scores lower bound >0
and > seed churn, content ≤ churn, both sessions; else parked. All 3 folds run (fold 0 is extrapolation).

Checks: `none` decode bit-identical to count_evidence face; static GoF mean u−0.5 +0.0461 matches rescaling_gof.
Simulation (fold 0, held-out Local vs stored): null → CV picks static for both (no harm); gain drift → σ=0.2 (planted),
gain +0.64 (oracle +3.36), map −0.45; shape drift → map −1.6 (edge-extrapolation bias). Fold-2 sims running.
RS58 fold 0 smoke (one split, descriptive): CV gain σ=0.05 (+5.0 LOBO), map h=480 s (+1.1); held-out Local own-model
gain +9.3, map +8.0 nats/s; deciding vs K64 alt_AB: identity −0.04, rate-adjusted +0.18. GoF drift unchanged on fold 0
(constant deltas; only fold 2 can move it). Prior: oracle constant gain adds only ~+2.9 nats/s (rate_stability),
since constant gains largely cancel in the position posterior.

## How to read the verdict (noted 2026-12-09 before results)
Pooled folds 0/2/4 dilutes any real effect: folds 0/4 are edge extrapolation (constant deltas, which largely cancel
in the position posterior), so ~zero there by construction; only fold 2 interpolates. The pre-stated pooled verdict
stands, but report fold 2 separately on both sessions (intervals and per-fold seed churn) as descriptive. Pooled null
+ clear fold-2 gain on BOTH sessions → "parked, promising", with a follow-up on a pre-stated interleaved short-block
split; fold-2 gain on one session only → weak (one fold per session).
