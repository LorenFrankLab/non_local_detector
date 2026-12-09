# KDE kernel shape: within-unit vs noise-shaped mark kernel

Folder: /cumulus/edeno/lowocc/benchmark/priors/kde_kernel_shape/  (fold 0, 60 uV, RS58 rs58_06_r3 and SFA03 sfa03_0904_08_r4_ca1, features amp and pca16)

## Answers

1. Does a within-unit shape beat the noise shape?  RS58: no. SFA03: SFA03_Q1
2. How much of the gap to the probe mixture does it close?  RS58 pca16: 13 %, all of it from widening the kernel 3 -> 4.5 noise SD (shape adds -1.5 identity-running nats/s). RS58 amp: -15 % (worse). SFA03_Q2
3. Do measured weight fluctuations match the derivation?  Yes: measured/predicted SD of the kernel exponent q is 0.99-1.01 on RS58 (SFA03_Q3). But the within-unit kernel lowers the same-unit weight share (RS58 pca16 0.328 -> 0.289, amp 0.357 -> 0.194) because neighbouring components overlap (d' about 0.2 on pca16): smaller fluctuations do not translate into more weight on the right unit.

## What was built (measured)
- Kernel covariance Sigma_K = s^2 S(alpha), S(alpha) = (1-alpha) Sigma_n + alpha Sigma_w tr(Sigma_n)/tr(Sigma_w), alpha in {0, .25, .5, .75, 1}; trace fixed so s is RMS width in noise-SD units.
- Sigma_w = sum_k N_k Sigma_k / sum_k N_k, pooled over live components of the stored probe_l10 K=64 fit for the same fold (training data only), converted to uV: Sigma_k = W^-1 D^1/2 [(I-QQ^T) + Q diag(v) Q^T] D^1/2 W^-1; N_k = sum over training bins of lambda_k(x_t) dt.
- Shape fed to the unchanged pilot/evaluate2.py via --noise (amp) / --feature-dir (pca16); package KDE unchanged.
- Width chosen by inner validation without fold 0: inner folds 1 and 3, each fit on the other three folds, criterion Local info (model minus its position_std=1e4 refit flat), grid 1.5,2,3,4.5 (+ edge extension, + 2.5/3.5 fine check).

## Checks (measured)
- Simulation (numpy, scripts/sim.py, logs/sim.log): after tuning width, neither pooled Sigma_w nor an oracle per-unit kernel beats the noise kernel, dense (d=8, n=1500) or sparse (d=24, n=150/40). Example d=24 n=150 sep .3: noise 1.411, alpha=1 1.396, oracle 1.382 nats/spike. Exponent-SD formula meas/pred about 1.0.
- Reproduction: alpha=0, s=3 refit reproduces stored KDE exactly: RS58 pca16 own-flat 555.383 / Local 88.829; amp 521.428 / 233.063. Decodes: KDE per-row max diff vs stored CPU decode 1.2e-3; probe <= 1.3e-4; gain-adjusted full vs stored <= 1.2e-4.
- Converted mixture: whitener error and density relative error < 1e-4 (float32 parameters).

## Key table
TABLE

## Caveats
- Width grid is coarse (1.5,2,3,4.5); s*=4.5 sits near the edge on pca16. Fine check at 2.5/3.5: FINE.
- MAP labels for the derivation come from the same Gaussian mixture that defines Sigma_k, so the SD match is partly by construction; the informative part is the weight-share result.
- Inner validation uses Sigma_w and PCA bases fit on all training folds, which include the inner-validation folds (mild optimism for alpha>0, which would favour the shape; it still lost).
- Local criterion prefers wider kernels than own-flat would.

## Options
- Option 3 (per-spike local covariance): not worth building. Oracle per-unit kernels do not beat the noise kernel in simulation, and real neighbouring components overlap (d' about 0.2), so a local covariance estimate would mostly shape along directions that do not separate units.
- Option 2 (per-spike adaptive width): the only lever that moved scores. Width alone 3 -> 4.5 gave +16.8 identity-running / +6.9 rate-adjusted nats/s on RS58 pca16, but the probe gap is about 117 / 49, so even a perfect width rule is unlikely to close more than a modest fraction. Worth a cheap test only if per-region width differences are large.
