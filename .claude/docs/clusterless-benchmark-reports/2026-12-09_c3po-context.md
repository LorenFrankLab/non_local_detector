# C3PO used as designed: what the context C_t gives for position decoding and replay

Folder: `/cumulus/edeno/lowocc/benchmark/priors/c3po_context/` on breeze.

**Guide and rule**
- `C3PO_GUIDE.md`: how C3PO works and how the paper used it.
- `RULE.md`: written and frozen before any scoring (read-only; sha256 in `RULE.sha256`).

**Results**
- Main results draft (scripted): `out/RESULTS_DRAFT.md`.
- Exploratory diagnostics (scripted, not part of the verdict): `out/EXPLORATORY.md`.

**Run record** (`STATUS.md`)
- Runners: `scripts/run_all.sh` (tmux `c3po_context`) and `scripts/run_extra.sh` (tmux `c3po_context_extra`).
- GPU: one breeze GPU through the lock protocol. 3.0 GPU-hours to train, plus about 25 GPU-minutes to embed and decode.
- CPU: cores 72–75, nice 19, ionice idle.

**What was not touched:** the c3po clone, the repo, git, GitHub and Spyglass.

## Short answer

**How C3PO is meant to be used**
- Train the full contrastive model on all spikes. Take the causal context C_t (20-d in the paper's hippocampal model, history about 5,700 spikes).
- Smooth C_t over about 5 spikes (acausal).
- Read position out with a separately trained multinomial logistic decoder, the repo's `DiscretizedRegression`.
- C_t is never trained on position. In the paper it is a population-state summary. The paper's replay figures put this decoder next to our clusterless decoder as examples only, with no quantitative comparison.

**What I tested**
- That exact recipe, with the paper's architecture and training settings, on RS58 06_r3 60 µV fold 0.
- The model was trained only on training-fold spikes. The decoder was scored on the same held-out 2 ms bins as our probe decoder.

**Result**
- On this 2-D session, C_t carries almost no position information that a linear decoder can read at the paper's time scale.
- Median MAP error while running is 39 cm [38, 41] for C3PO vs 5.9 cm [5.1, 6.9] for ours.
- Its log score is below a position-free occupancy reference (−0.11 nats/bin).
- The in-sample error is just as bad (39 cm), so this is missing information, not overfitting.
- A hand-made, purely causal 22-d vector of per-shank spike rates decodes better with the same decoder (14.7 cm) than C_t does at any smoothing tried (best 16 cm, at σ = 1000 spikes).

**Verdict under RULE.md**
- Rule 1 fails on RS58 for both pre-declared variants, so SFA03 was not run.
- Rule 2 labels the paper variant "carries replay content", but the effect is small: the posterior is near-flat and only weakly tilted toward our non-local MAP.
- C3PO's C_t adds no value for position decoding here. Parked, not rejected: one session, one fold.

## 1. How C3PO is meant to be used (see C3PO_GUIDE.md)

- The intended route is: train self-supervised, embed causally, smooth a few events, and read out with a supervised decoder.
- In the paper's hippocampal figure:
  - wavenet, 20-d, no input smoothing;
  - `DiscretizedRegression` with soft Gaussian labels (σ = 4 cm), class balancing and 100 Adam steps;
  - smooth_context of 5 events for running, and 11 to fit / 3 to predict for ripple-time decoding.
- The paper also used C_t for population analyses: PCA, theta-phase structure and spectra.
- A bidirectional model exists in the package. It is not used in the paper, and its inference is still forward-only.

## 2. What was built

### Model (paper hippocampal configuration)

- **Architecture:** HuggingFace `Fig4_hpc/args.json`, verbatim (copy in `hf/Fig4_hpc_args.json`).
  - Per-shank encoder (multi_shank_v1, MLP 16-32-64) mapping each mark to Z ∈ R^20.
  - Wavenet context with dilations 1,2,4,8,16 ×2 and kernels 10,20,64,64,128 ×2, expanded 64, no input smoothing, giving C ∈ R^20.
  - Score log H(z | c) = z·c (sharedSpace); Poisson process.
  - Only n_shanks is changed, to our stream count (RS58: 11).
- **Receptive field:** 5670 events (about 2.0 s at RS58's 2.8 kHz multi-unit rate).
- **Loss:** the package contrastive loss, −log H_i + log H'_i + logsumexp_j(log H_j − log H'_j), with log H'(z) = −‖z‖².
- **Training:** the package's `train_model` with the paper's training parameters "wallie_20_dim_v0":
  - Adam, learning rate 3e-4;
  - batch 32 → 4, n_neg 2 → 32, buffer 8, at most 1000 epochs;
  - windows of 5000 events with 75% overlap, delays in ms, init PRNGKey(42).
- **Training data:** the RS58 fold-0 training spikes only (2,691,160 spikes, one contiguous 969 s sequence).
- **Input:** the stored pca16 marks of fold 0 (the same input as our decoder) plus the stream id.

### Embedding

- Every spike of the epoch (all folds, 3.37 M events) is embedded causally with the repo's `C3poAnalysis.embed_data`.
- chunk_padding is set to the receptive field, so every kept output sees its full history. The first 5670 events have no full history and are NaN.

### Decoder (the repo's own)

```
initialize_decoder("discretized_regression", max_iter=100|50|2000, balance_groups=True, multidim=True,
                   predict_method="weighted", environment=<2-D shim>, feature_smooth_std=4)
fit_decoder(xy_grid[train rows], t_grid[train rows], pca=False, interpolate=False, smooth_context=5|11|5)
predict_decoder((t_first, t_last), smooth_context=5|3|5, return_posterior=True)
```

- The decoder is multinomial logistic regression from C_t (Gaussian-smoothed over 5 events, acausal) to 548 interior position bins.
- Training labels are Gaussians with σ = 4 cm over geodesic distance. Classes are weighted by inverse occupancy (balance_groups).
- Each 2 ms bin takes the posterior of the last event at or before its centre (the repo's digitize rule).

### Deviations from the paper and the package (and why)

1. **Training data.** Training-fold spikes only. The paper trained on the whole epoch, including the decoder's test blocks. Held-out spikes are used only for inference.
2. **Input.** pca16 per shank (31 or 30 contacts). The paper used 4 tetrode amplitudes per shank scaled by 1/1000. Our decoder uses the same pca16, which keeps the comparison on equal input.
3. **Tied timestamps.** Kept, moved by k/n of a 33 µs sample. The package wrapper drops them, and this project never drops spikes.
4. **mark_jitter = 1e-4.** Not applied. Its code is in spyglass_c3po, which is not available here. On unit-SD inputs it is negligible.
5. **Embedding.** chunk_padding = 5670 instead of the package's 2000. With 2000, outputs near chunk starts would lose up to 3670 events of history. Event times are the exact float64 spike times, not the package's float32 cumsum of delays (see the drift in the embedding report).
6. **2-D environment.** The repo's GraphDiscretizer supports only 1-D track graphs: it needs a node table and dict distances, and `get_distances_to_interior_bins` reshapes positions to (−1, 1). I used `scripts/shim_env.py`, which exposes the same attributes from the fitted pr275 Environment (the bin rule is checked equal to `Environment.get_bin_ind` on all 605,606 grid positions). It also replaces that one function with a copy whose only change is

   ```
   -    position = np.asarray(position, dtype=float).reshape(-1, 1)
   +    position = np.asarray(position, dtype=float)
   +    position = position.reshape(len(position), -1)
   ```

   `multidim=True` keeps the 2-D targets. The repo files are untouched; the change is a module attribute set at run time.
7. **Fit and test split.** The decoder is fit on the training folds and tested on held fold 0. The paper used 5-fold blocked CV over the whole epoch with the model trained on everything.
8. **Grid.** A 2-D open field on a 3 cm grid. The paper used a 1-D linear track at 0.5 cm.


## 3. Checks

**Simulated contexts, on the real RS58 grid and trajectory, through the same decoder and scoring code** (`out/score_rs58_f0_simdecpos.json`, `out/score_rs58_f0_simdecnull.json`)
- A context made of 20 noisy random Fourier features of the animal's position decodes at 1.4 cm median error. Coverage is 1.0 and the log score is +2.6 nats/bin.
- A context of pure noise gives 51 cm. The posterior is flat (normalised entropy 0.995), and the log score is −0.51 nats/bin vs occupancy.
- So the decoder, the 2-D shim and the scoring all behave.

**Reproduction of our decoder's stored numbers**
- My scoring code gives ours a median MAP error of 5.94 cm and coverage of 0.594 on running bins. This matches the stored fit JSON (5.94 cm, 0.594).
- The shim's bin rule equals `Environment.get_bin_ind` on all 605,606 grid positions (asserted).

**Training** (`models/rs58/f0/train_report.json`, `epochs.tsv`)
- 164 epochs; the annealing schedule finished without hitting the wall cap. 2.94 h on one A100.
- Final contrastive loss 2.864 at n_neg 32, vs log(33) = 3.497. The model learned "which mark comes next" well above chance, more than the earlier c3po_marks model (4.741 vs 4.860 at n_neg 128).
- No NaN.

**Embedding** (`work/rs58/ctx_f0_report.json`)
- 3,367,594 events. Context is NaN only for the first 5,670 events.
- Chunked vs unchunked embedding differ by at most 0.020, against a context SD of 3.8 (float32 convolution differences; the receptive field is fully covered).
- Held-out and training context scales match: mean |C| 12.30 vs 12.28.

**Package finding**
- `embed_data` builds event times as a float32 cumsum of delays. Over this 20-minute epoch, those times drift by up to 3.9 s from the true spike times.
- I used the exact float64 times. Anyone using the package's default `analysis.t` on long epochs would misalign context and position.

## 4. Results (RS58 06_r3, fold 0, 242 s held out; 45,366 running 2 ms bins)

Our decoder: probe pca16 K = 64, p(x | non-local).

| quantity (running) | C3PO P (paper) | C3PO R (ripple-time) | C3PO X (P converged) | ours |
|---|---|---|---|---|
| log score diff C3PO − ours, nats/bin | −0.40 [−0.94, 0.15] | −0.55 [−1.06, −0.03] | −0.41 [−0.93, 0.12] | – |
| log score vs occupancy, nats/bin | −0.11 [−0.27, 0.08] | −0.26 [−0.43, −0.08] | −0.11 [−0.29, 0.08] | +0.29 [−0.36, 0.90] |
| sweep-tolerant diff (4 cm) | −1.64 [−1.94, −1.31] | −1.75 [−2.03, −1.46] | −1.62 [−1.91, −1.30] | – |
| median MAP error (cm) | 39.2 [37.8, 40.9] | 40.8 [39.7, 42.4] | 38.4 [37.0, 40.1] | 5.9 [5.1, 6.9] |
| median posterior-mean error (cm) | 31.5 [26.7, 36.6] | 32.2 [27.0, 36.9] | 30.9 [25.8, 36.2] | – |
| 95% HPD coverage | 0.96 | 0.93 | 0.95 | 0.59 |
| per-event log score diff | −0.58 [−0.97, −0.18] | −0.67 [−1.05, −0.30] | −0.57 [−0.94, −0.20] | – |
| Rule 1 (CI lower bound > 0) | fail | fail | (not in verdict) | |

**Reading the table**
- The log-score interval for variant P touches 0 only because our decoder is overconfident. Its coverage is 0.59, and 2% of running bins put float16-zero probability on the animal's bin. C3PO's posterior is near-uniform, so its coverage is high by default.
- On every other measure C3PO is far worse.
- While still, C3PO P scores above ours (+1.03 [0.04, 2.08]). This is not a position-decoding advantage: in still bins our p(x | non-local) is by design the non-local content, not the animal's location.

**Non-local content (Rule 2, description only; 4,298 content bins, 575 ripple-proxy bins)**

| quantity | P | R | X | null simulation |
|---|---|---|---|---|
| content: mass within 15 cm of our NL MAP − shuffled NL MAP | +0.049 [0.010, 0.082] | +0.019 [0.013, 0.027] | +0.073 [0.033, 0.107] | 0.000 |
| content: mass near our NL MAP / near animal / uniform | 0.18 / 0.17 / 0.08 | 0.11 / 0.12 / 0.08 | 0.21 / 0.15 / 0.08 | 0.10 / 0.12 / 0.08 |
| ripple proxy: near our NL MAP − shuffled | +0.075 [0.057, 0.098] | +0.058 [0.046, 0.073] | +0.095 [0.065, 0.122] | −0.001 |
| ripple proxy: near animal − near our NL MAP | −0.037 [−0.058, −0.007] | −0.036 [−0.060, −0.000] | −0.082 [−0.125, −0.021] | +0.032 |
| median normalised entropy (content) | 0.86 | 0.81 | 0.83 | 0.995 |
| Rule 2 label | carries replay content | mixed | carries replay content | "tracks the animal" (see caveat) |

**What Rule 2 shows**
- During our non-local and ripple-time bins, C3PO's near-flat posterior leans slightly toward the location our decoder reports. It leans more toward that location than toward a shuffled non-local location or the animal's location.
- So C_t is weakly modulated by replay content in the same direction as ours, with about 5–10% extra probability mass.
- It does not track the animal during these periods, and it is not completely flat.
- It is far too diffuse to detect or decode replay on its own.

**Caveat on the rule (found on the null simulation, rule not changed)**
- Rule 2's "tracks the animal" test is met by a pure-noise context: +0.024 mass, CI above 0, from class-balance and occupancy bias.
- Its entropy (0.995) shows it is actually flat. The "flat" label in RULE.md is checked after "tracks the animal", so that bias masks it.
- The real-data labels above do not depend on this, because their near-animal differences are ≤ 0.

## 4b. Exploratory diagnostics (not part of the verdict)

These are event-level medians from the decode logs (`logs/dec2_rs58_*.log`, `logs/decode_rs58_S*.log`, `logs/histdec_rs58_X.log`). In-sample is 50k random running training bins; held is all held-out running events. All rows use the same repo decoder.

| decoder input | in-sample running MAP error (cm) | held-out running MAP error (cm) |
|---|---|---|
| C_t, σ 5 events, 100 iterations (paper P) | 39.0 | 38.7 |
| C_t, σ 5 events, 2000 iterations (X) | 38.4 | 38.1 |
| C_t, σ 50 events (≈18 ms) | 32.6 | 35.1 |
| C_t, σ 250 events (≈90 ms) | 17.2 | 27.9 |
| C_t, σ 1000 events (≈360 ms, acausal) | 10.6 | 16.1 |
| hand-made causal per-shank rates, τ 50 and 250 ms (22-d) | 10.5 | 14.7 |
| ours (probe pca16 K = 64), for reference | – | 5.9 (bin-level) |

**What this shows**
- At the paper's time scale, the decoder neither underfits nor overfits: in-sample and held-out errors match, and 2000 iterations change nothing. The information is simply not in C_t.
- Position appears only when C_t is averaged over hundreds of milliseconds. Even then it does not beat a trivial per-shank-rate summary, which is fully causal.
- The gap between in-sample and held-out error at long smoothing suggests drift between the training folds and the first fifth of the session.

Bin-level scores with intervals for these rows are in `out/EXPLORATORY.md` and `out/score_rs58_f0_{explore,histdec,dec2}.json`. They were written by the runner; see the note on access below.

## 5. What C3PO could add to our pipeline

- **As a position decoder or a source of position evidence: no**, on this evidence. Its context at the paper's time scale is mostly short-range "which mark fires next" structure, as also found by c3po_diagnosis (87% of the contrastive gain is within-shank mark identity).
- **As a population-state signal:**  The runner computed whether C_t predicts ripple-proxy bins, or our non-local state, better than the multi-unit rate does (AUC, blocked CV within the held fold): `out/popstate_rs58_f0.json` and `out/EXPLORATORY.md`. Those numbers had not been read when this report was written (see the note on access). Until they are checked, C3PO's value as a population-state signal is unknown.
- **Step 2b (C_t as a history covariate of our intensity, λ_k(x, m | H) = λ_k(x, m)·exp(a_kᵀC_{t−}))**
  - This is the principled route inside point-process theory: C_t is causal and predictable.
  - **Not run.** C_t holds no position information our likelihood lacks: it decodes worse than per-shank rates. Its remaining content is short-range mark-identity history and population rate.
  - population_modes already showed that a shared population term of this kind fails the content check (supported events lost 63–87 vs churn 19) even when identity improves.
  - Parked, with this trigger to revisit: a C3PO context that beats the per-shank-rate baseline on held-out position.
- **Step 2c (other designed uses):** PCA and theta analyses of C_t are descriptive tools in the paper and were not needed here. A bidirectional model would not change inference, which stays forward-only.

## 6. Caveats

- One session (RS58), one fold, a 2-D open field. The paper decoded a 1-D linear track with tetrodes at 1.15 kHz multi-unit rate. Our input is pca16 of 31-contact shanks at 2.8 kHz.
- The paper's receptive field in spikes covers about 2.0 s here vs 4.9 s there. The paper's trained weights and embedding (HuggingFace) were not downloaded: the download to the server was refused by the permission system. So the paper's own numbers were not reproduced.
- The paper trained C3PO on the whole epoch. I trained on training-fold spikes only, which is stricter.
- `mark_jitter` was not applied: its code is in spyglass_c3po.
- Comparisons use our p(x | non-local), the benchmark convention. Our decoder is itself overconfident while running (coverage 0.59).
- The deciding fixed-target scores of the preamble apply only to models inside our likelihood (Rule 3). No such model was built.

## 7. Next steps (only if wanted)

- If C3PO is to be revisited for position, the cheap test is whether any C3PO variant (larger dims, longer receptive field in seconds, amplitude inputs as in the paper) beats the per-shank-rate baseline on held-out position. Same decoder, about 3 GPU-hours per training.
- Otherwise nothing further is recommended.

## Note on access (2026-12-09)

- The VPN connection to breeze dropped at about 23:45 on 2026-12-08 and stayed down for more than 2.5 hours. By then the exploratory runner had finished its decodes and was in its scoring steps.
- This report was written locally, from numbers read before the drop. Copy it into the study folder.
- Still to read from the server once it is back:
  - `out/EXPLORATORY.md` (bin-level exploratory scores);
  - `out/popstate_rs58_f0.json` (population-state AUCs);
  - the end of `logs/run_extra.log` (should end in "EXTRA DONE").
- No GPU lock is held: both runners released theirs (GPU 1, then GPU 4) before the drop.

## Files

- `C3PO_GUIDE.md`, `RULE.md`, `STATUS.md`, `out/RESULTS_DRAFT.md`, `out/EXPLORATORY.md`.
- Scores: `out/score_rs58_f0_*.json`, `out/popstate_rs58_f0.json`.
- Scripts in `scripts/`:
  - `ctx_common.py`, `train_paper.py`, `embed_ctx.py`, `decode_ctx.py`, `shim_env.py`, `export_env.py`, `score.py`;
  - `sim_ctx.py`, `hist_ctx.py`, `popstate.py`, `make_results.py`, `make_explore.py`;
  - `run_all.sh`, `run_extra.sh`, `gpu_claim.sh`, `gpu_release.sh`.
- Model: `models/rs58/f0/` (params.msgpack, model_args.json, epochs.tsv, train_report.json).
- Context: `work/rs58/ctx_f0.npz`.

## Addendum (read after VPN returned, 2026-12-09 06:00 EST): population-state check

`out/popstate_rs58_f0.json`, RS58 fold 0, 74,281 still bins (held out):

| Target | Positive fraction | AUC, multi-unit rate | AUC, C3PO context | AUC, context + rate |
|---|---|---|---|---|
| Ripple | 0.008 | 0.873 | 0.915 | 0.914 |
| Our non-local state | 0.528 | 0.407 | 0.448 | 0.451 |

C_t predicts ripples a little better than the multi-unit rate (0.915 vs 0.873). Neither
predicts our non-local state while still (both AUC < 0.5). `logs/run_extra.log` ends in
EXTRA DONE.
