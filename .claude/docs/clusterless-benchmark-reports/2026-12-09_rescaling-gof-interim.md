# Own-mark time-rescaling GoF (Tao, Weber, Arai, Eden 2018) — INTERIM

Status 2026-12-09 06:04 PST. Run continues on breeze; KDE results, final tables
(out/VERDICT.md, out/EXTRA.md) and AGENT_REPORT.md not yet produced.

Folder: `/cumulus/edeno/lowocc/benchmark/priors/rescaling_gof/` (CPU only, cores 64-67).
tmux `rescaling_gof` (original run_all.sh: RS58 KDE then SFA03 KDE, ~1-2 h);
tmux `rescaling_gof_chain` relaunches `scripts/run_all_v2.sh` (skips .done fits,
writes RESULTS_DRAFT.md, tables.json, VERDICT.md, EXTRA.md) when the first exits.
Resume if both die (idempotent; never copy while the original is still running):
`cp scripts/run_all_v2.sh run_all.sh; tmux new -d -s rescaling_gof "bash .../run_all.sh"`.

## Method
- Exact own-mark rescaling: u_j = ∫_0^{s_j} λ(t,m_j)dt / ∫_dom λ(t,m_j)dt; for a mixture
  u_j = Σ_k w_jk C_k(s_j)/B_k + w_bg T(s_j)/T, w_jk = g_k(m_j)B_k/b_j. Rates = package Local
  count term per 2 ms row at snapped position.
- Same pass: position HPD PIT v (S5); per-spike expected fractions by 20 cm region,
  training-occupancy class (<2/2-5/5-20/≥20 s), boundary/interior, time blocks (S2);
  Campbell soft counts per component (S3); spacing CV (S6).
- Rebuilt terms validated vs package compute_log_likelihood on every fit: Local spike
  terms ≤5.5e-4 abs, NL ≤1e-3 abs, count terms ~2e-7 rel.
- RULE.md pre-stated, unchanged; RULE_ADDENDUM.md (no relaxation): classes must be
  functions of the mark (true-label classes flagged 950/3737 null cells); 10 s block
  bootstrap conservative (null coverage 98-100%, ~±0.05 on mean u, no power for time
  statistics); cluster-robust z withdrawn (biased under null); i.i.d. Poisson z
  descriptive; cells need E ≥ 30; mark-only errors of well-separated units are invisible
  by construction.

## Simulation (RS58 trajectory, 16 components, 4-D marks, 20 null seeds)
- Null flags: S1 0/320, S2 14/3662, S3 1/320, S6 1/320; mean u−0.5 = −0.0006, v 0.499,
  N/Λ 1.0005; bins vs exact u r = 0.999995.
- Planted: global rate scale → S3 flags all 16 (u blind to scale, expected); narrow cov
  on small unit near hash → flagged; narrow cov on far separated unit → not detected
  (mark-only); missing position field → S2 right class/region, O/E 3.63 [2.24, 5.21];
  burst → S3+S6 right component; slow drift → not flagged (bootstrap floor).

## Real data so far (fold 0, 60 µV; 10 s block bootstrap intervals)
RS58, running domain:
- Mean v (0.5 = calibrated): K=64 0.544 [0.531, 0.557], seed refit 0.543, K=128 0.548,
  mark GLM 0.528 [0.512, 0.544], amp probe 0.542 → all overconfident per spike; GLM least.
- N/Λ running ≈ 1.067 [1.01, 1.11]; still 0.735 [0.65, 0.85]. All-domain mean u−0.5 =
  +0.046 (early held-out time over-predicted; still-domain block 1 O/E 0.77).
- M_pos running: K=64 11.3, seed 11.2, K=128 12.6, GLM 10.4, amp 11.1 — differences ≈ churn.
  Kendall τ vs identity ordering −0.33 (F2 fails on RS58 so far).
- Training-occupancy O/E (K=64, running): ≥20 s bins 1.67 [1.09, 2.40]; <2 s bins 0.96.
  Same in every amplitude band (1.6-1.9) and the seed refit. Only F1-credited localisation.
- Campbell O/B running: hash 1.075 [1.02, 1.12], mid 1.05, large 0.99; still ≈0.74 all.
- No boundary effect (interior 1.00, boundary 0.99). v flat across amplitude bands.
- Spacing CV median: hash 1.10, mid 1.17, large 1.32 (flagged 45/61/73% of components).
SFA03 K=64: running v 0.538, N/Λ 1.139; still N/Λ 0.757; M_pos running 56.7 (14/256 flagged).
Pending: SFA03 K=128/GLM/amp tables, both KDEs, SFA03 KDE vs K=64 paired differences.

## Interpretation (provisional)
Misfits are shared by all models; model differences sit near seed-refit churn.
1. Rates depend on running vs rest (+7-14% running, mostly hash; −25% at rest).
2. Well-sampled (mostly still-dwell) places under-predicted ~1.7× while running there.
3. Early held-out time over-predicted (drift).
4. Per-spike position overconfidence v≈0.54, shared; mark GLM least.
5. Super-Poisson clustering, strongest in large units (bursts/history).
No amplitude-band-specific misfit (hash band, large-unit downward tail) seen so far.
The diagnostic ranks calibration (GLM best), not the deciding scores.

Candidate changes (provisional): state-dependent rates (covariates deferred — note
only); encoding fit restricted to/reweighted toward running time; time-varying rate
gains (matches queued direction 4); history/burst term for large units; tempering
per-spike position evidence.

Update 06:17 PST: RS58 KDE fit done and validated (rebuilt NL spike terms vs package ≤5.1e-4 abs, 9.7e-7 rel, 982 rows / 3,736 spikes). SFA03 KDE running (~1-2 h); chained v2 pass then writes the final tables.

## FINAL (run_all_v2 finished 08:14 PST; out/VERDICT.md, out/EXTRA.md, out/RESULTS_DRAFT.md)
Chain had stalled (tmux prefix match: `has-session -t rescaling_gof` matched `rescaling_gof_chain`); v2 launched by
hand 08:09.
- F1 run domain, credited on BOTH sessions in the same direction: only large units (≥400 µV) at well-sampled
  (≥20 s) bins, under-predicted while running (effect +0.69 RS58, +0.43 SFA03; seed refit identical). On RS58 the
  well-sampled-bin under-prediction holds in every amplitude band (+0.62 to +0.89); on SFA03 it is weak (~+0.1, not
  credited) except ≥400 µV. SFA03 shows many region-specific large-unit cells of both signs. Still domain: no general class.
- F2 fails: M_pos does not order models by identity while running (Kendall τ +0.20 RS58, 0.00 SFA03).
- KDE: not better calibrated than the mixtures. Running mean v RS58 KDE 0.547 vs K=64 0.544, mark GLM 0.528;
  M_pos RS58 KDE 19.5 vs 10.4–12.6 mixtures; SFA03 KDE 68.2 vs K=64 56.7. The GoF does not explain why the KDE
  wins on SFA03 fold 0 (identity running KDE 24.6 vs K=64 20.6).
- Verdict: shared misfits (running/rest rates, drift, overconfidence, large-unit clustering and well-sampled-place
  under-prediction); the diagnostic ranks calibration, not the deciding scores.
