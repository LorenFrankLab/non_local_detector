# KDE baseline check (fold 0, RS58 06_r3 and SFA03 CA1, 60 µV) — FINAL

Folder `/cumulus/edeno/lowocc/benchmark/priors/kde_baseline_check/` (RULE.md frozen, AGENT_REPORT.md,
out/RESULTS_DRAFT.md, out/results.json). 1.11 GPU-h. Reproduction gates all pass (A matches panel fold-0 rows to 6e-14;
A = kde_kernel_shape decode; C on RS58 = c3po_pipeline_pca8; B search path at 3 SD reproduces stored inner score).

Arms: A benchmark pca16 KDE, fixed 3 noise SD. B pca16 with searched width (rule). C per-shank PCA-8 of normalised
amplitudes, searched width. D per-shank PCA-8 of whitened pca16-input, searched width. Refs K64 probe, seed churn.

Widths: B chose 0.060 / 0.053 noise SD — BROKEN (see below), not scored. C 18.9 µV RS58 (~1.8× channel noise SD),
33.5 µV SFA03 (~3.0×; top of grid). D 2.41 / 4.31 noise SD (SFA03 top of grid).
Why B broke: inner Local score dips to −4k…−17k at 1/4–1/16 feature SD, then at 1/32–1/64 every held-out spike falls to
the background floor (logaddexp with LOG_EPS): model and flat have the same absolute LL, model − flat = count part only,
mark-blind. Grid top (~1.7–1.9 SD) sits in a trough; sensible optimum 3.5–4.5 SD unreachable. Factor-2 feature-SD grid is
unsafe for whitened pca16.

| pair (nats/s) | RS58 ID | RS58 RA | SFA03 ID | SFA03 RA |
|---|---|---|---|---|
| C − A | +81.2 [+66.6, +95.8] | +29.6 [+19.6, +39.3] | −19.5 [−25.8, −13.7] | −10.1 [−13.5, −7.0] |
| D − A | +66.8 [+55.2, +78.3] | +27.8 [+20.8, +34.7] | −16.1 [−24.5, −9.6] | −11.7 [−15.5, −8.7] |
| D − C | −14.3 | −1.8 | +3.3 | −1.6 |
| C − K64 | −35.9 [−42.6, −28.4] | −18.9 [−24.4, −13.3] | −15.4 [−23.9, −8.0] | −3.6 [−8.0, −0.3] |
| A − K64 | −117.0 [−135.8, −97.1] | −48.5 [−59.2, −37.7] | +4.0 [+0.9, +7.0] | +6.4 [+4.2, +8.7] |
| width 4.5 SD (stored) − A | +16.8 | +6.9 | −5.4 | −4.9 |
| churn seed − K64 | −0.8 | +0.5 | −2.1 | −0.5 |

Content (K64 supported events lost; seed churn 15/610 RS58, 21/557 SFA03): A 132 / 181, C 117 / 190, D 110 / 180 — every
KDE far beyond churn; better features do not close the content gap. vs A's own events: D within churn on RS58 (+1), C not
(+25); SFA03 both lose more.

Reading: "weak baseline" formally PENDING (B unscored); C/D win RS58, lose SFA03 → not shown weak on both. Probe still
leads the best KDE on RS58 (K64 − C +35.9 / +18.9; lead shrinks 117 → 36 ID). SFA03: best KDE is A; KDE ahead on fold 0
(−4.0 / −6.4; pooled panel was a tie). Inferred: ~60–70% of the RS58 probe lead is the KDE's 16-D whitened features +
fixed width, not the mixture. B as pre-stated (mark-blind width) not worth 1–3 GPU-h.
