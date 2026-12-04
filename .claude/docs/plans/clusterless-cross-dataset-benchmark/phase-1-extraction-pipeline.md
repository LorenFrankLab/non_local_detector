# Phase 1 — One read-only extraction pipeline for any session

[← back to PLAN.md](PLAN.md) · [overview](overview.md)

**Goal:** a single script (or small package of scripts) under `/cumulus/edeno/lowocc/benchmark/extract/` that, given a session and epoch, produces a standard cache — detections at 60 and 100 µV, full waveform clips, noise covariances, and the feature sets — without writing to Spyglass.

**Done when:** running it on RS58 epoch 6 reproduces the RS58 re-extraction (`extract2/rs58/`) outputs (same spike sets within ±1 sample, marks and features equal to float32 rounding), and running it on RS45 epoch 6 reproduces the RS45 whole-shank cache's spike times (after its duplicate rule) — i.e. the generalization changed no results.

**Inputs to read first:**

- `/cumulus/edeno/lowocc/extract2/rs58/README.md` and its scripts — the RS58 re-extraction this generalizes (detection rule, clip window 14+14 samples, noise masking, feature definitions, fold handling).
- `/cumulus/edeno/lowocc/rs45/README.md`, `extract_shank.py`, `assemble.py` — the RS45 extraction (reading `all_run_times` recordings, duplicate-row rule, coincident filter, whole-shank vs subset).
- `/cumulus/edeno/lowocc/rs58/rs58_cache.py` — cache keys and the coincident filter.
- [overview.md](overview.md) — fixed constraints (read-only, cache format, folds).

## Tasks

- **Session spec.** A small YAML/JSON per session: nwb file, epoch interval, sort groups (shanks) to include, recording selection (preproc params / interval), position source + merge id, bad channels to drop (DB-flagged plus user-reported), sampling rate. Derive defaults from Spyglass (read-only) and let the spec override.
- **Detection** at 60 and 100 µV on each shank's preprocessed recording, matching the lab's `clusterless_thresholder` rule (sign, spatial exclusion radius, refractory) except one row per (shank, sample); 100 µV is the flagged subset of 60 µV. Record peak contact and peak amplitude per spike. Coincident filter across shanks as in RS58.
- **Clips**: 28 samples (14+14) × all included contacts, float16 µV, memory-mappable per shank.
- **Noise**: channel and 28-sample space-time covariance per shank from samples ≥ 2 ms from any 60 µV detection and outside artifact-removed periods.
- **Features** (fold-aware where fitted: fitted on training spikes of each blocked fold only): amplitudes; the SNR residual directions (k = 8; method as in `pr271/wfprobe/build_wf_snr2.py`); noise-whitened PCA (k = 8, 16); width (peak-contact trough-to-peak and half-width); monopole localization (as `rs58/rs58_localize.py`). Exactly the definitions used in `extract2/rs58/`.
- **Position**: from the spec's source on the epoch; apply the jump filter (speeds above a per-dataset `max_speed`, default 120 cm/s, interpolated over; record the fraction affected).
- **Outputs** per session/epoch in `/cumulus/edeno/lowocc/benchmark/data/<session>_<epoch>/`: cache npz (RS58 keys + `channel_ids_{i}`, `contact_locations_{i}`, `peak_channel_id_{i}`, `is_thr100_{i}`), clips, noise, features, and a `summary.json` with every count.
- **README** in `benchmark/extract/` documenting the spec format, rules, outputs and how to run.

## Deliberately not in this phase

- Running the panel sessions (phase 2) — only RS58 and RS45 here, as parity checks.
- Any fitting beyond a smoke load (phase 3).
- Raw-NWB preprocessing for sessions without Spyglass recordings (non-goal).

## Validation slice

| Test | Asserts |
| --- | --- |
| RS58 parity | Spike sets per shank and threshold match `extract2/rs58/` within ±1 sample (report % matched); marks and features equal within float32 rounding. |
| RS45 parity | Spike times per shank match the RS45 whole-shank cache (same duplicate rule) — report % matched. |
| Clip/mark consistency | Each spike's clip centre sample equals its mark (≤ float16 rounding). |
| Noise sanity | All covariances positive definite; per-contact SD in µV and adjacent-contact correlation reported. |
| Fold hygiene | Feature fits use only training-fold spikes (assert on a toy fold split). |
| Synthetic detection | A synthetic recording with injected spikes at known times/amplitudes: detection recall/precision at both thresholds, one row per sample. |
| Smoke load (slow) | The cache loads in the harness branch logic on 3 streams (CPU). |

## Fixtures

Synthetic recording generated in the test script (a few shanks, known spikes + Gaussian correlated noise). Real-data parity uses the existing RS58/RS45 outputs on `/cumulus`.

## Review

Before handing off, dispatch `code-reviewer` (or an independent reviewer) against the scripts. Confirm:
- Every task in this phase is implemented as specified; parity checks pass with numbers reported.
- No Spyglass writes anywhere (grep for insert/populate/delete).
- The "Deliberately not in this phase" list is honored.
- Tests exercise behavior (not tautologies); shared setup is factored.
- Script docstrings and names don't reference this plan or its phases.
