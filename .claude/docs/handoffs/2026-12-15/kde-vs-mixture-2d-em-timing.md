# KDE vs probe mixture: 2-D EM timing (Q&A session, 2026-12-15)

## Goal
Eric asked whether any benchmark compares the KDE and probe mixture on a full 2-D decode with EM, and how long it takes.

## Current state
Question answered; no code, branches, commits or jobs from this session. Nothing uncommitted.

## Findings (sources on /cumulus)
- No benchmark runs `estimate_parameters` with encoding refit for KDE vs mixture in 2-D. Default is
  `estimate_encoding_model=False` (transition-only EM; likelihood computed once). Encoding refits collapse
  on real data (issue #31), so transition-only is the relevant case.
- Closest paired run: judging v2 step B, RS58 + SFA03 probes, folds 0/2/4, transition-only EM, A100, JAX 0.7.2,
  dense EM. Per-run table: `/cumulus/edeno/lowocc/benchmark/priors/judging_v2/out/CB_SUMMARY.md`.
  | | RS58 KDE | RS58 K=64 mixture | SFA03 KDE | SFA03 mixture |
  |---|---|---|---|---|
  | likelihood once | 218–238 s | 53–78 s | 388–410 s | 82–132 s |
  | passes per EM iteration | ~17.5 s | ~16.6 s | ~51 s | ~51 s |
  | iterations to converge | 16–21 | 60–81 (2 hit cap 100) | 25–85 | 82–100 |
  | total | ~8–10 min | ~18–28 min | ~30–80 min | ~70–85 min |
  Passes cost the same per iteration for both models; the mixture is slower only because it takes 3–4x more
  iterations. Mixture encoding fit (mark EM) adds ~8–9 min (2026-12-09 round-2 timing, before #343/#351/#352).
- SFA03 pass cost (~37 us/row, 1.37 M rows, 972 bins) matches the launch-bound rate in the 2-D EM speed work
  (`/cumulus/edeno/core_probe_20261213/`, KDE-only; `bench_panel.py` hard-codes `clusterless_kde`).

## Next steps (only if Eric wants them; none approved)
1. Time one paired 2-D run of both models through default `estimate_parameters` on current main (structured
   driver, JAX 0.12) — e.g. add the probe mixture as a second algorithm to `bench_panel.py`. Step B's numbers
   are JAX 0.7.2 + dense path, possibly stale.
2. Why the mixture needs 3–4x more transition-EM iterations than the KDE (not investigated).

## Decisions waiting on Eric
- Whether to run step 1 (one breeze GPU).

## Gotchas
- I first extrapolated ~1.4 h for RS58 KDE by assuming an encoding refit each iteration; wrong, the default
  does not refit. Check `estimate_parameters` defaults before costing EM.
