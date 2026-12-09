# Panel: probe mixture vs KDE, with seed-refit churn — FINAL (runner done ~09:50 PST, 73/73 jobs, 0 failed)

Folder `/cumulus/edeno/lowocc/benchmark/priors/panel_kde_churn/` (out/RESULTS_DRAFT.md, out/tables.md,
out/verdict.json). RULE.md pre-stated 05:51 PST (see interim report). AGENT_REPORT.md not written (agent exited).

- Question 1, probe K=64 vs benchmark KDE: **GENERAL** — LEAD on 5 of 6 sessions, KDE LEADS on none.
- K=128 vs KDE (context): GENERAL, LEAD on 6 of 6.
- Question 2, content vs seed-refit churn: K=128 within churn on 0 of 6; KDE within churn on 0 of 6.

| session | K64 − KDE ID | K64 − KDE RA | seed − K64 ID / RA | verdict | KDE vs seed churn L | K128 vs seed churn L |
|---|---|---|---|---|---|---|
| SC104 CA1 | +12.9 [+8.1, +17.8] | +5.3 [+0.7, +9.9] | +0.5 / +0.6 | LEAD | 765 vs 92 | 118 vs 92 |
| IM-1871 | +26.9 [+23.7, +30.0] | +20.2 [+16.9, +23.5] | +0.4 / +0.5 | LEAD | 302 vs 93 | 115 vs 93 |
| RS45 | +48.3 [+42.6, +53.6] | +22.0 [+18.0, +26.0] | −1.4 / −1.0 | LEAD | 277 vs 84 | 108 vs 84 |
| IM-1994 | +141.8 [+133.2, +151.0] | +110.0 [+100.7, +119.4] | −0.7 / −0.3 | LEAD | 191 vs 60 | 80 vs 60 |
| RS58 | +117.3 [+107.9, +126.8] | +62.6 [+56.6, +68.0] | −1.1 / −0.4 | LEAD | 316 vs 69 | 97 vs 69 |
| SFA03 CA1 | +1.0 [−1.3, +3.6] | −0.2 [−2.1, +1.8] | −1.0 / −0.2 | MIXED | 597 vs 101 | 148 vs 101 |

ID = identity while running, RA = rate-adjusted full, pooled folds 0/2/4, nats/s. L = supported non-local events of
the K=64 decode lost. SC104 RA is fold-dependent (fold 4 −8.1). SFA03: fold-0 KDE win does not hold pooled — a tie.
Seed churn is small on scores (|≤1.4|) but loses 60–101 supported events; K=128 loses 15–47 more than that on every
session, so K=128 moves replay content beyond refit noise despite its +2–3 score gain.
