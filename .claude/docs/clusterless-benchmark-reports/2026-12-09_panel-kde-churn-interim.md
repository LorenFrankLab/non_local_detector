# Panel KDE + seed-refit churn — INTERIM (2026-12-09 06:21 PST)

Folder `/cumulus/edeno/lowocc/benchmark/priors/panel_kde_churn/` (breeze), tmux `panel_kde_churn`,
idempotent `run_all.sh` (state/*.done; `state/run_all.done` = finished). Progress `out/STATUS_TABLE.md`;
results `out/tables.md`, `out/verdict.json`, `out/RESULTS_DRAFT.md` (refreshed every 30 min).
73 jobs, ≤2 GPUs; ~8 GPU-h; expected finish 11:00–13:00 PST. RS58/SFA03 fold-4 seed decodes wait on
content_check_robustness fold-4 seed refits.

RULE.md (05:51 PST, before scoring): K=64 probe "leads" KDE on a session if identity-running and
rate-adjusted full, pooled folds 0/2/4, both have 95% block-bootstrap lower bound > 0 and exceed the
seed-refit difference; KDE LEADS mirror; else MIXED. GENERAL = lead on ≥5/6 sessions and KDE on none;
PARTIAL ≥3; NOT GENERAL ≤2. Content: variant within churn if it loses ≤ seed refit's supported NL events
and share; K=128 / KDE pass on ≥5/6 sessions.

Checks: reproduction gate exact on IM-1871 f0 (s_a/s_id/s_cnt diff 0); GPU decode vs CPU ≤2.2e-4/row;
RS58/SFA03 stored KDE fold-0 GPU decode identical to kde_kernel_shape rows. Deviation: RS58/SFA03 folds
2/4 KDE are new decodes of stored fits (no refit).

First paired numbers (IM-1871 f0 only, not a verdict): K64 − KDE ID +28.1 [+21.0, +34.3], RA +21.3
[+14.5, +27.8]; K128 − K64 +2.5/+2.3. RS58/SFA03 K128−K64 pooled reproduce rescoring (+2.1/+2.0,
+3.1/+3.4). Known: SFA03 f0 KDE beats probe on both scores → GENERAL unlikely.
