# Handoff: public probe datasets extraction (DANDI 000053, 000552, CRCNS hc-3)

## Goal

Build clusterless caches (lab layout) from public, non-Frank-lab probe datasets, so probe decoding can be tested
across probe types, including Neuropixels. Pilot chosen by Eric on 2026-12-15: one session each of DANDI 000053
(Giocomo, Neuropixels 1.0, MEC, virtual track), DANDI 000552 (Buzsáki, dual-sided silicon, CA1, figure-8) and CRCNS
hc-3 (Buzsáki, 8-site shanks, CA1 + EC, linear track; clips only, no raw voltage).

## Current state: extraction done and checked; nothing decoded yet

Everything is on breeze under `/cumulus/edeno/lowocc/benchmark/public/`:

- `README.md`: the datasets, downloads, checksums, probe facts (000552 faces, the hc-3 layout).
- `extract/README.md`: the pipeline, the session table and **every check, with its numbers**. Read this first.
- `extract/`: the scripts, specs and tests (7 tests, passing; run them as the README says). The lab pipeline
  (`/cumulus/edeno/lowocc/benchmark/extract/`) is **not modified**. A stand-in `spyglass_io.py` and
  `run_lab_step.py` let the lab steps read preprocessed `.npy` files without opening the Spyglass database.
- `data/`: the outputs.

| folder | state |
|---|---|
| `data/gio053_npI3_20190421_vr` | final: NP1.0 phase shift + NP1.0 geometry + in-brain median, channel 191 dropped, probe-wide coincidence rule; 4,018,453 / 1,490,227 detections at 60 / 100 µV |
| `data/buz552_e16_3m1_210201_fig8_byshank` | final: one stream per shank, coincidence filter off, no loc/amploc features (stored 2-D positions interleave the two faces; not physical); 1,505,703 / 547,165 |
| `data/hc3_ec014_468`, `data/hc3_ec016_269` | final in this converter's own layout (not the lab's): approximate staggered coordinates, probe-wide rule. No measured noise covariance (no voltage between spikes) |
| `data/gio053_npI3_20190421_vr_before_np1` (44 GB) | the old 000053 run, kept only for the before/after comparison; delete once Eric agrees |
| `data/smoke_buz552*` | an old smoke run; deletable |

Key checks (details in `extract/README.md`, Checks):
- 000053 per-unit match: for units of 150 µV and up, 99.9% of sorted spikes have a detection within 0.5 ms and
  100 µm of the unit's own peak channel.
- 000053 phase shift: matches the measured channel sampling delays.
- 000053 geometry: amplitude falls off with distance monotonically under the NP1.0 rule.
- Clocks are checked on all three datasets. 000053 raw time = session time + 15.7655 s.

## Branches

None. Nothing in the git repo was changed by this work. The repo branch `docs/clusterless-benchmark-findings`
has uncommitted `.vscode/settings.json` and `.claude/docs/clusterless-benchmark-reports/2026-12-14_judge-response.md`;
they predate this session and are not this work's.

## Running jobs

None. The tmux sessions `np1rerun`, `hc3geom`, `probewide` and `hc3pw` have finished. The status logs
`data/probe_wide_status.log` and `data/hc3_status.log` say "all done" / "done".

## Decisions made by Eric (2026-12-15)

1. **000552 layout:** one stream per shank (both faces); the per-face folder and spec are deleted.
2. **000053 preprocessing:** Allen/AIND style (band-pass, `apply_fshift_sam` phase shift, median over
   in-brain contacts), plus the NP1.0 geometry rule.
3. **hc-3 geometry:** approximate staggered coordinates (Buzsaki32 template, CRCNS `CorrectChaOrderCA1.m` slot
   corrections on ec016 shanks 3, 4, 9 and 10).
4. **Coincidence filter:** probe-wide events only.
   - Spec key `coincidence_fraction`: 0.75 for 000053 and hc-3; null (off) for 000552.
   - Why: the lab rule (> 33% of streams) removed real spikes. Removal was 10.4% on 000053 and 8.5% on 000552,
     against 3.5–6% when streams are shifted by 2–20 ms. Distant streams show no zero-lag peak.

## Next steps (in order; none started)

1. Ask Eric whether to delete `data/gio053_npI3_20190421_vr_before_np1/` (44 GB) and `data/smoke_buz552*`.
2. Decode the three pilot sessions with the cross-dataset benchmark plan
   (`.claude/docs/plans/clusterless-cross-dataset-benchmark/` on the docs branch). hc-3 caches are not in the
   lab layout (no `work/`, no noise bank, no `features/`), so they need an adapter or the plan's own loader.
3. Other 000053 sessions: measure each session's raw-to-session clock offset (method in the memory note
   `public-probe-datasets-for-clusterless`); it is not documented by the dataset.

## Decisions waiting on Eric

- Deleting the old 000053 run and the smoke run (above).
- Whether to extract more sessions per dataset before decoding.

## Gotchas

- **000552 stored positions:** they interleave the two faces of each shank. Never compute localization features
  from them across faces.
- **000053 file geometry:** its `rel_x` is wrong. Use `geometry: neuropixels_1.0`.
- **000053 position gaps:** position exists only in 5 stretches (the gaps hold the low-contrast trials). The pilot
  window is 0–727.1 s.
- **(0, 0) dropout rule:** the lab jump filter treats (0, 0) as a DeepLabCut dropout, which drops real samples on
  1-D tracks. `origin_is_dropout` defaults to false here.
- **hc-3 site order:** unverified on ec016 shanks 2, 8 and 12. Which end of each shank is the tip is assumed.
- **hc-3 position:** the `.whl` scale is inferred from the 250 cm track (about 1 cm per unit), not documented.
- **`compare_sorted.py`** counts detections before the coincidence filter; `unit_match_by_channel.py` uses the
  final caches.
- **CRCNS credentials** exist only as `CRCNS_USERNAME` / `CRCNS_PASSWORD` environment variables on Eric's Mac. Do
  not copy them to a server.
