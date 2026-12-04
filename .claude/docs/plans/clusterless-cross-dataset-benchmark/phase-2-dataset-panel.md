# Phase 2 — Build the dataset panel

[← back to PLAN.md](PLAN.md) · [overview](overview.md#dataset-panel-target-10-sessions-one-run-epoch-each)

**Goal:** a cache for every panel session (one run epoch each) from the phase-1 pipeline, each passing a data-quality gate, with a registry entry.

**Done when:** every session in the overview's panel table either has a cache in `/cumulus/edeno/lowocc/benchmark/data/` that passed the gate below, or is documented as dropped with the reason; `datasets.yaml` has an entry per kept session; a panel summary table exists.

**Inputs to read first:**

- [overview.md](overview.md) — panel, fixed constraints, open questions 2–4.
- `/cumulus/edeno/lowocc/benchmark/extract/README.md` — the phase-1 pipeline.
- `/cumulus/edeno/lowocc/dbsurvey/2026-12-01/SURVEY.md`, `.../pfc/SURVEY_PFC.md` — candidates, owners, position quality, caveats per session.
- `/cumulus/edeno/clusterless_high_d/configs/datasets.yaml` — registry format (see the `RS58_2025_12_03` entry).

## Tasks

- **Resolve panel choices** (overview open questions 2–3): pick the PFC sessions and the second tetrode session from the surveys; if no candidate is clearly usable, stop and ask the user.
- **Write a session spec** per session (phase-1 format) and run the pipeline. Smoke-test one shank first for each new session; measure time / memory / disk and extrapolate before the full run; run in tmux on breeze (CPU only).
- **Quality gate** per session (report every number): position — NaN fraction, % moving > 4 cm/s, p99.9 speed, fraction above `max_speed`, occupancy plot; spikes — per-shank count and rate at both thresholds, median peak amplitude, flag shanks > 2× the median amplitude or > 150 Hz; noise — SD and correlation; artifacts — events > 2 mV. Drop or restrict shanks/sessions that fail, with the reason written down.
- **Session-specific checks** (from the surveys): SFA03 epoch-2 off-maze position samples (choose a clean epoch); RS64-style high-rate shanks (346 Hz in the survey) if any panel session shows one; Jacob DLC jumps.
- **j16**: use the existing cache marks; if Spyglass recordings exist for it, run the pipeline instead so it has clips and waveform features (state which).
- **Registry**: append an entry per session to `datasets.yaml` (provenance comments, cache path, epoch, owners, caveats). Don't commit.
- **Panel summary** `benchmark/data/PANEL.md`: one row per session — category, owner, shanks × contacts, spikes at 60/100 µV, run duration, position quality, kept/dropped.

## Deliberately not in this phase

- Fitting models (phases 3–4).
- Cutting region subsets (CA1 layer) — whole shank only, until owners provide contact lists.
- Sessions without preprocessed Spyglass recordings.

## Validation slice

| Test | Asserts |
| --- | --- |
| Quality gate per session | All gate numbers present in `summary.json`; kept sessions within thresholds or flagged with a written reason. |
| Cache loads (slow) | Each kept cache loads in the phase-3 harness logic and the 2 ms grid contains all spikes. |
| Registry parses | `datasets.yaml` loads with `yaml.safe_load` and every new entry points to an existing cache. |

## Fixtures

None beyond the real caches; quality numbers come from the data.

## Review

Before handing off, dispatch an independent reviewer over `PANEL.md`, the specs and the gate numbers. Confirm:
- Every panel session is either kept with passing gate numbers or dropped with a reason.
- No Spyglass writes; no edits to other datasets' caches.
- Registry entries are accurate (paths exist, owners and caveats stated).
