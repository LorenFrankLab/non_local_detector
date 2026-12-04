# phase-2-dataset-panel-result-190f

Agent report recovered from the session transcript (agent `a190fe76b01971050`). 1 message(s), 2026-12-02 17:09 to 2026-12-02 17:09 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-02 17:09 UTC)**

## Phase 2 dataset panel: result

Nine sessions are kept. Each has a cache, passed `check_outputs.py` with no failures, has every gate number in `summary.json["gate"]` and `gate.json`, and has a `bench_<session>` entry in datasets.yaml. Four sessions are not in the panel and need a user decision: SC104 PFC, IM-1994, IM-1871 and L14. I made no Spyglass writes, no commits, used no GPUs, and changed no caches belonging to other datasets.

The validation slice passes (`panel/validate_panel.py`, "OK"):
- Gate numbers are present for every kept session.
- datasets.yaml parses with `yaml.safe_load`, and all 9 `bench_` entries point to existing caches.
- Every kept cache loads the harness way, all spikes fall on the 2 ms grid (0 off-grid), and `recording_gaps` is present.

An independent reviewer (opus) confirmed the numbers, cache consistency, registry accuracy, no DB writes and no edits to protected caches. I fixed its documentation findings: the wrong CH105 tetrode count, unsupported IM-1994 numbers (the query output is now saved), the SFA03 sg10 wording, Jacob's artifact range, the James 100 µV fraction, and reversed wording in gate.py.

Main files:
- `/cumulus/edeno/lowocc/benchmark/data/PANEL.md`
- `/cumulus/edeno/lowocc/benchmark/data/<session>/`
- specs in `/cumulus/edeno/lowocc/benchmark/extract/specs/`
- gate and diagnostics scripts plus logs in `/cumulus/edeno/lowocc/benchmark/panel/`
- registry: `/cumulus/edeno/clusterless_high_d/configs/datasets.yaml` (appended, not committed)

## Kept sessions

| session | category | streams | spikes 60 / 100 µV | run (min) | gaps (s) | notes |
|---|---|---|---|---|---|---|
| rs58_06_r3 | CA1 probe | 11 × 26–32 | 3.37M / 1.01M | 20.2 | 0.07 | flags: sg5/8/11 at 151–177 Hz; sg10 large units |
| rs45_06_r3 | CA1 probe | 11 × 28–32 | 2.13M / 0.65M | 19.8 | 87.3 | flag: sg7 156 Hz |
| sfa03_0904_08_r4_ca1 | CA1 probe | 14 × 27–32 | 4.94M / 1.04M | 57.3 | 0 | see below |
| sc104_0628_02_r1_ca1 | CA1 probe | 16 × 31–32 | 9.09M / 2.68M | 57.9 | 0 | sg12/sg13 have 266 s artifact-removed; flags: sg17 near-quiet, sg22 large units |
| jacob_0618_02_r1 | re-extracted probe | 8 × 32 | 0.67M / 0.14M | 20.2 | 0.02 | see below |
| j16_0710_02_r1 | tetrodes | 15 × 4 | 1.11M / 0.37M | 24.4 | 43.8 | see below |
| ch105_0702_01_r1 | tetrodes (second session) | 37 × 3–4 | 8.70M / 2.39M | 78.3 | 0 | see below |
| sfa03_0904_08_r4_pfc | PFC probe | 7 × 32 | 8.35M / 2.25M | 57.3 | 0 | see below |
| james_0914_02_r1_pfc | PFC probe | 8 × 32 | 1.46M / 0.27M | 20.2 | 4.5 | see below |

- **SFA03 CA1:** I dropped two broken electrodes not flagged in the DB:
  - 468 on sg14 and 484 on sg15. Their noise SD was 30–80 µV against about 10 µV, and they produced 5–7M detections. The Spyglass thresholder has the same flood.
  - I left out sg13, where three contacts were noise-dominated in turn (440, then 427, then 428).
  - I left out sg10 as near-silent: only 11 of its 799 raw 100 µV detections survive the coincident filter.
- **Jacob:** now uses all 32 contacts per shank (the old features used 4–6).
  - 12–14% of each shank's window is artifact-removed (141–165 s).
  - Rates are low on left CA1: 0.6–3.8 Hz at 100 µV.
  - DLC position: 1.9% of samples were flagged by the jump filter, and p99.9 speed is 112 cm/s after filtering.
- **j16:** the pipeline was run, so it now has clips and waveform features, but on only 15 of 22 tetrodes.
  - The other 7 v1 recording files are not on disk, and the v0 recording folders are gone.
  - The old 22-tetrode cache stays as the amplitude-only reference.
- **CH105** (David Kastner, Michael Coulter, Rhino Nevers; team AutoTrack): chosen from a DB search of all tetrode sessions with v1 recordings.
  - Why: a different team, task and animal from j16, clean Trodes position, and thresholder sortings on every tetrode.
  - 16 of its 62 recording files are missing.
  - sg43 was left out because its SNR features cannot be fitted.
  - 8 tetrodes near-silent at 100 µV were left out.
- **SFA03 PFC:** sg20 was left out as near-silent (75 spikes at 100 µV).
  - Kept but flagged: sg22 and sg23 run at 305 and 211 Hz at 100 µV. The rates are stable and show no artifact signature.
  - Probe 1 has adjacent-contact noise correlation of about 0.1, against about 0.78 on probe 2.
- **James:** the coincident filter removed 64% of the 60 µV window detections, so the raw detections contain strong common-mode events. After filtering, synchrony is 0.01–0.06 against a chance level of 0.01 or less.

Owners and full caveats are in each registry entry and PANEL.md row.

## Not in the panel (user decision needed)

- **SC104 PFC (dropped for now).** The cache exists on disk (73 GB) but has no feature files.
  - All 8 shanks run at 187–360 Hz at 100 µV and 550–920 Hz at 60 µV, for 20.6M spikes at 60 µV.
  - Only 1–7% of samples are more than 2 ms from a detection, so the noise model rests on very little data.
  - The Spyglass thresholder agrees exactly, and I found no artifact signature: no events above 2 mV, and cross-shank synchrony equals chance.
  - Options: keep it at 100 µV only, or drop it.
  - I first claimed common-mode synchrony here; the chance-corrected measure refuted that, and the logs are corrected.
- **L14 (dropped).** Spyglass only has four 5–6-channel recordings of the 512-contact probe, so a whole-shank re-extraction would need raw-NWB preprocessing (a non-goal).
- **IM-1994 (added at your request; not built).**
  - Size: the Spyglass thresholder alone has 9.17M spikes at 100 µV (`panel/im1994_thresholder_counts.log`). The 60 µV count, extrapolated, is about 27–49M, far above the ~6M budget.
  - Proposal: a contiguous 15–20 min sub-window. That needs a small `window` spec option in resolve.py, which is a pipeline change I have not made.
  - Shank definition: only ProbeA (dorsal hippocampus) has recordings, in 8 sort groups, two per shank. These are depth segments 375–1,095 µm apart, so streams would be sort groups.
  - NAc: ProbeB (NAc) has no recordings, so there is no NAc stream or category.
  - The recording covers 6,000 s of a 6,638 s position window, so expect about 638 s of recording gaps.
  - Owner: Jifu Tong; team "Berke Lab and friends".
- **IM-1871 (added at your request; blocked).**
  - This venv's pynwb cannot open its recordings: NWB 2.9 Device.model remapping raises on the optic-fiber model name `MFC_200/250-...`.
  - The data themselves are readable with h5py. Fixing this needs a pipeline change or a different pynwb version.
  - Each sort group holds the good contacts of one shank (2–12).
  - Owner: Yang-Sun Hwang; team "Berke lab and friends".

## Pipeline changes

- **Kept-channel detection (added, as you asked).** A `detection.kept_channels_only` option, on by default, removes dropped channels before detection:
  - Implemented as `detect_on_channels` in detection.py, wired into extract_shank.py.
  - New synthetic test `test_kept_channels_only_detection`; the extract tests pass (13).
  - Documented in the README under rule 2 and rule 6.
  - The rs58/rs45 specs pin `false`, and their caches are untouched apart from the added `gate` key in `summary.json`, plus new gate.json and gate_occupancy.png files.
- **Unrun thresholder selections (added).** resolve.py now ignores thresholder selections that never ran; SC104 has three.
- **Not deployed: read-once trace cache.** A trace cache for extract_shank.py, tested bit-equal on j16 sg0 (`panel/extract_shank_new.py`), would halve the network reads that dominate run time. The permission classifier blocked overwriting the shared file, so it was not deployed.

## Run times and disk

- SFA03 and SC104 recordings are float64: 26–27 GB per shank, read twice, at about 120 MB/s aggregate from /stelmo.
- Extraction wall time: SFA03 CA1 2 h 53 min, SC104 CA1 3 h, PFC sessions 1 h 18 min to 1 h 28 min, Jacob, James and j16 5–20 min, CH105 41 min.
- Peak memory was 3–7 GB per shank, and 12–14 GB on the high-rate PFC shanks.
- Total disk: 267 GB under benchmark/data (largest: SC104 PFC 73 GB, SFA03 PFC 50 GB).
- Concurrency: at most 2 full sessions and 16 cores (taskset 64–79). Smoke tests and prescreens ran inside slot B's cores (72–74), so at times they overlapped two running sessions.

## What phase 3 must handle (also in PANEL.md)

- **Unobserved time:** mask `recording_gaps` and also the artifact-removed intervals. The latter are not in the caches; take them from `resolved.json` `artifact_valid_times` (per-shank seconds are in `gate.json`). This matters most for Jacob (13%) and SC104 sg12/sg13.
- **NaN speed:** a few position samples keep NaN speed after the jump filter (Jacob 85, j16 28). Recompute speed from xy.
- **Budget:** 60 µV spike counts are large (SC104 CA1 9.1M, CH105 8.7M, SFA03 PFC 8.3M), so recompute the phase-4 budget.
- **Feature failures:** `features.snr_features` raises an IndexError when fewer than 16 noise dimensions are kept, and `build_features.py` also stops on a stream with no 100 µV spikes in a fold. That is why the near-silent streams were left out.
- **Tetrodes:** j16 and CH105 have no loc/amploc features, as expected.

## Confidence

- **Confirmed:** every number in the tables. The reviewer recomputed them for all 10 built sessions.
- **Inferred:** the cause of the low noise correlation on SFA03 PFC probe 1; the nature of SC104 PFC's dense activity (looks like multi-unit activity); and the IM-1994 60 µV count, extrapolated from the 60/100 µV ratios of the built sessions.
