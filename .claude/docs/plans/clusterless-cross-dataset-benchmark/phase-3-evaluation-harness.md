# Phase 3 — One harness for the fixed protocol

[← back to PLAN.md](PLAN.md) · [overview](overview.md#fixed-constraints-do-not-change-without-asking-the-user)

**Goal:** one evaluation script plus job runner that fits any panel model × feature set on any panel cache in 2-D, scores it with the fixed protocol, and writes one result json per fit — replacing the per-dataset copies (`detsel_rs58.py`, `wf_probe3.py`, `movie2d/wf_movie.py`) for benchmark use.

**Done when:** on RS58 epoch 6 with the existing (Spyglass) amplitude marks, the new harness reproduces the existing 2-D numbers for the probe mixture K = 64 without prior (folds 0 and 2: 225.55 and 265.72 nats/s in `/cumulus/edeno/lowocc/pr271/geo275/`) and for the mark GLM eigenmodes without prior (194.99 and 225.91) within 0.05 nats/s; and a 3-stream smoke run of every model completes on one panel cache.

**Inputs to read first:**

- `/cumulus/edeno/lowocc/pr271/detsel_rs58.py` — dataset branch (~lines 62–100), folds (178–182), candidate parsing (`build`), frozen-flat scoring, `FLAT_DIAG`.
- `/cumulus/edeno/lowocc/pr271/wfprobe/wf_probe3.py` — feature arms (`WF_ARM`), noise sources (line 154), flow candidate (line 326), `POSITION_2D` (line 110).
- `/cumulus/edeno/lowocc/pr271/movie2d/wf_movie.py` — j16 2-D branch and the `MOVIE_POST` posterior-saving hook (optional output for movies).
- `/cumulus/edeno/lowocc/pr271/wfprobe/sched.sh` — free-GPU queue runner pattern.
- `/cumulus/edeno/lowocc/pr271/movie2d/j16_kde_rescore.sh` — KDE scoring against its refit flat.
- [overview.md](overview.md) — fixed protocol, model × feature panel, package snapshots.

## Tasks

- **Harness** `benchmark/eval/evaluate.py`: args = cache dir, feature set, model candidate, fold, output path. Loads any phase-1 cache; 2-D environment from occupancy (as `POSITION_2D`); blocked folds; frozen-mark flat for mixtures, refit flat for KDE; `FLAT_DIAG` check; writes json with `info_vs_flat_per_s`, `local_info_vs_flat_per_s`, flat type used, fit/predict seconds, peak GPU memory, EM diagnostics, package commit/path, spike counts. Optional `--save-posterior` (the `MOVIE_POST` format) for movies.
- **Model specs** as named candidates mapping to the panel (overview table): KDE, mark GLM (± ℓ = 10), probe mixture (± ℓ = 10), flow; noise model per dataset (measured noise from the cache's noise file; feature-space noise for waveform features as in `wf_probe3.py`).
- **Runner** `benchmark/eval/run_queue.sh`: queue file of (dataset, feature, model, fold); free-GPU check before every launch (both hosts), ≤ 8 concurrent per host, claims to prevent duplicates, progress log; picks the package snapshot per model.
- **Aggregator** `benchmark/eval/aggregate.py`: table per dataset (model × feature × fold), fold-paired differences vs a reference model, catastrophic-fold flags, cross-dataset mean rank / wins / within-noise fractions (overview metrics).
- **README** in `benchmark/eval/`.

## Deliberately not in this phase

- Running the panel (phase 4) beyond the parity check and 3-stream smoke runs.
- Modifying `detsel_rs58.py`, `wf_probe3.py` or any existing harness (they back existing results).
- New model families or hyperparameter sweeps.

## Validation slice

| Test | Asserts |
| --- | --- |
| RS58 2-D parity (slow, GPU) | Probe mixture K = 64 no prior folds 0/2 = 225.55 / 265.72 and mark GLM eigenmodes no prior = 194.99 / 225.91 within 0.05 nats/s. |
| KDE scoring | KDE on RS58 2-D fold 0 reproduces 210.63 (refit flat, `geo/rs58_f0_2d_whitened_kde_3_2.json`) within 0.05. |
| Flat check | `FLAT_DIAG` reports max deviation < 1e-3 for eigenmode fits. |
| Smoke (slow) | Every panel model runs 3 streams on one panel cache without error and writes a complete json. |
| Runner safety | Dry-run on a fake `nvidia-smi` output skips busy GPUs and respects the concurrency cap. |
| Aggregator | On a synthetic set of jsons, paired differences and ranks match hand-computed values. |

## Fixtures

Existing RS58 2-D result jsons on `/cumulus` (parity targets); synthetic jsons and a fake `nvidia-smi` text in the test scripts.

## Review

Dispatch an independent reviewer against the scripts. Confirm:
- Parity numbers reproduced and reported.
- Scoring follows the fixed protocol (correct flat per model; no absolute-likelihood ranking).
- Runner cannot launch on busy GPUs.
- Existing harnesses untouched.
