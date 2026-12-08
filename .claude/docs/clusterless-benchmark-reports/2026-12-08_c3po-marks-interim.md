# C3PO's learned encoder as clusterless marks: pre-reboot report (setup only, no decoder results yet)

Folder: `/cumulus/edeno/lowocc/benchmark/priors/c3po_marks/` (breeze). Status and launch command: `STATUS.md`.
Decision rule (written 05:58 PST, before any C3PO training beyond a smoke slice and before any fit): `RULE_prestated.txt`.

## What is built

**Model.** C3PO (Sam Bray, `c3po-neuro`, commit `4c06ff88`, unchanged), package config
`clusterless_multishank_default_v0`:
- encoder ε: one MLP per shank, 16 → 128 → 64 → 64 → 16 (`multi_shank_v1`; a spike goes through its own shank's MLP);
- context C: wavenet over (Z, log Δt), dilations 1-16 twice, kernels 8-32, 64 channels, smoothing 10 / decay 0.9
  (receptive field about 1,400 events ≈ 0.5 s at RS58's 2.8 kHz multi-unit rate);
- rate: log H(Z | C) = Z·C (Poisson);
- loss: noise-contrastive, L = −log[(H_i/H′_i) / Σ_j (H_j/H′_j)] over the true next spike and n_neg spikes from other
  times, with the package's fixed reference H′ = exp(−‖Z‖²) (always on in the package's loss).
- Training: package `train_model` defaults (Adam 3e-4; batch 64 → 32; n_neg 8 → 128, doubling when the epoch loss
  improves < 1% over 4 epochs; at most 1000 epochs), windows of 2,000 events with 50% overlap, Δt in ms, seeds fixed.
- Input: the stored pca16 of the same fold (noise-whitened PCA fitted on that fold's training spikes, unit training
  SD per column). Training uses the fold's training spikes only. latent_dim = 16 (matches pca16).

**Deviations from the package wrapper (`train_from_waveform_data`), all recorded per model in `train_report.json`.**
1. Windows are built inside contiguous training spans (cut at held-out spans and silences > 1 s), never across them.
   The wrapper assumes one continuous recording.
2. Spikes with the same timestamp on different shanks (6.2% of RS58 spikes) are kept, moved by k/n of one 33 µs sample.
   The wrapper drops all but the first.
3. A wall-time cap (3 h) stops training between epochs.

**Marks.** Z = ε(pca16) for every spike, train and held-out (the encoder needs no history). Columns are centred and
scaled to unit training SD.

**Noise covariance in Z.** The encoder is nonlinear, so I propagate measured noise through it at the spikes:
Σ_Z = cov[Z(x + n) − Z(x)] over 20k training spikes x, with n a spike-free noise-bank window projected by the exact
pca16 map (recovered from the stored features by least squares; max error ≤ 3.3e-5 against stored pca16; the
bank's covariance matches the stored pca16 noise to 8-16% relative, i.e. sampling error at the smoke's 2-3k draws).
- Reported alongside, not used: a Gaussian version (n ~ N(0, stored pca16 noise)), 9-16% from the bank version on a
  smoke model; and the literal "noise-only clips through the encoder" covariance, 46-53% different, because it
  measures the encoder near the noise cloud, not a spike's measurement noise.
- On simulated data, cov[Z(x + n) − Z(x)] matches the Jacobian average E[J Σ Jᵀ] to 6-8% at 0.1× noise (sampling
  error) and differs by 22-35% at full noise. That is the encoder's curvature at the noise scale, which is why I use
  the finite-noise propagation, not a linearisation.

**Probe mixture.** probe_l10, K=64, the identical queue line as the pca16 / SIR16 fits
(`--no-offset --package pr275`), with `--features cthreepo16 --feature-dir features/<session>`. The name has no
digit because evaluate2.py's parser refuses one.

**Scoring.** Copies of projection_replication's scorers (output paths only changed) and its table script with the
variant swapped (`compare_c3po.py`): common events with the probe_l10 judge, both directions summed, acausal; count
split; non-local content vs churn; C3PO − SIR16 reported.

**Structure.** Per spike: ‖Z‖ in noise units (inside the 95% noise ellipsoid of Z = 0 means "at the origin" given
the noise) and ‖Z‖² < 1. Reported by peak amplitude band and by state of the held-out spike's bin under the pca16 fit:
running, still and non-local (P > 0.8), still and local (P < 0.2).

## Checks on simulated data (`scripts/sim_check.py`; CPU)

Simulation: 3 shanks, 16-D marks, 15 units (template norm 3-6, noise SD 0.5). On each shank there are 3 place units
(σ 20 cm on a 200 cm track, 25 Hz peak) and 2 state-independent units (10 Hz). 2,400 s, 273k spikes.

| check | input scale 1.0 | input scale 0.25 |
|---|---|---|
| Z from my encoder call vs the model's own z | 8e-7 | 4e-7 |
| loss first → last; final P(true next spike) vs chance at n_neg 128 | 27.3 → 4.65; 0.0095 vs 0.0078 | 2.69 → 4.51; 0.0110 vs 0.0078 |
| median ‖Z‖, state-independent vs place units | 1.52 vs 2.02 (each of the 6 below each of the 9) | 0.80 vs 1.23 (each below each) |
| 5-NN unit identity from Z (input = 1.00) | 0.987-0.997 | 0.997-1.000 |

- **Measured:** the pipeline is exact, the model learns to predict the next spike above chance, and the H′ mechanism
  works as described: state-independent units sit closer to the origin. They do not reach it: their median ‖Z‖ is
  about 0.65-0.75 of the place units'.
- With too few gradient steps (900 s simulation, about 1 step per epoch) training stops at a loss above chance and no
  separation appears (`sim/`).
- On RS58 a CPU smoke run (120 s of data, 47 epochs) still had a loss above chance (4.4 at n_neg 16). The GPU run will
  take about 40 steps per epoch.
- Every trained model's report now records whether its final loss is below chance (`below_chance`).

## Reproduction checks

- `compare_c3po.py`, with its variant pointed at the SIR16 files, reproduces the published SIR16 tables exactly on
  every fold and session (`out/repro_compare_as_sir16.md`). Its gate logic fails SIR16 on content, as found before.
- `xe_compare.py`, pointed at the amplitude runs, reproduces cross_epoch's identity-while-running change of
  −36.7 ± 29.8 and its information drop from 303.6 to 270.0.
- Runner smoke tests on CPU with a fake lock root, `smoke/run*`, ran end to end. The fake lock was released.
  - `SMOKE=1`: RS58 fold 4; train, features, a 2-shank fit, structure, tables, results. evaluate2.py accepted the
    file and passed the noise covariances.
  - `SMOKE=2`: RS58 fold 0, all 11 shanks. Encoder trained 2 epochs on 58 s of data; fit with 1 EM iteration (CPU,
    28 min). Then the full scoring chain: common events, both count-split and MAP directions, rowinfo, then
    `compare_c3po.py --gate` and RESULTS_DRAFT.
  - The smoke2 gate evaluated (and failed, as a junk model should): identity while running −18.4 [−24.1, −13.1].
- Bug found and fixed by smoke2. The scorer copies wrote to the real tree even in smoke mode. The real run would then
  have reused the smoke decodes, because `ft_decode_ci.py` skips existing outputs. Their output root now follows
  `C3PO_TREE`, which the runner sets. The leaked files were moved into `smoke/run2/`, and a redone smoke step landed in
  the smoke tree.
- RS45 path (`smoke/rs45/`): encoder on epoch-8 fold-0 amplitudes, Gaussian-noise features and a 2-shank fit with
  `--no-offset` ran. The fit wrote `_spikes.npz`, which `xe_compare.py` needs.

## Caveats known now

- **Package quirk, not fixed.** The negative sampler reuses one random key for the window and the position draws, so
  only 8,000 of the 128,000 (window, position) pairs per batch can be drawn (t ≡ b mod 16, measured). Negatives
  still come from every window. This is part of the default protocol.
- **Shared training context.** The fixed-target score restricts the decoder to shanks A. C3PO's per-shank encoders
  were trained jointly with a context that also saw shank B's training-span spikes, never held-out ones. The shanks'
  marks therefore share training-span information, as joint EM in the probe mixture does.
- **No transfer from RS58 to SFA03.** An RS58-trained encoder cannot be applied to SFA03: there is one MLP per shank,
  on that shank's own fold-specific pca16 basis, and the probes and shank counts differ (11 vs 14). Not done.
- **RS45 uses different inputs.** It uses 100 µV whole-shank amplitudes, zero-padded to 32 per shank (pca16 cannot be
  built for epoch 8), with Gaussian channel noise.

## CPU preview of the real RS58 fold-0 training (running when I handed back)

`smoke/cpu_rs58_f0/epochs.tsv` (3.2 h cap, ends by itself ~10:55 PST; features and structure follow in
`smoke/cpu_rs58_f0_feat/`, `smoke/cpu_rs58_f0_structure.json`, marker `smoke/cpu_rs58_f0_post.done`, ~11:05).
At 08:08 PST, epoch 13 (~2 min per epoch, n_neg 8): loss 30.5, 7.8, 5.4, 4.3, 3.7, ..., 2.93 (ep 8), 2.69 (ep 10),
2.51 (ep 13). Chance at n_neg 8 is log 9 = 2.20: not below chance yet, still falling about 0.05 per epoch.
Unknown: whether it crosses chance, and whether the n_neg doubling (chance rises to log 17 = 2.83) leaves it below.

## Next (after the reboot, automatic)

`run_all.sh`: RS58 fold 0 → gate → (if passed) SFA03 and folds 2/4, then RS45 → `out/RESULTS_DRAFT.md`.
