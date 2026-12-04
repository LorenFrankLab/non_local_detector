# phase-1-report-read-only-extraction-pipeline-4052

Agent report recovered from the session transcript (agent `a40521f830cdef19c`). 1 message(s), 2026-12-02 06:48 to 2026-12-02 06:48 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-02 06:48 UTC)**

## Phase 1 report: read-only extraction pipeline

Phase 1's "Done when" is met. On RS58 06_r3 the pipeline reproduces `extract2/rs58` bit for bit. On RS45 06_r3 it reproduces the whole-shank cache's spike times exactly. I did not start phase 2, wrote nothing to Spyglass, used only the CPU on breeze (8 pinned cores per session), and made no commits. I did not modify `extract2/rs58` or `rs45`; the only newer files under `extract2/rs58` are the other agent's `probe2d/` outputs.

### What was built

Everything is in `/cumulus/edeno/lowocc/benchmark/extract/`. `README.md` covers the spec format, rules, outputs, how to run, parity and run records.

**Specs** (YAML, in `specs/`):
- Fields: nwb file, the restriction that selects the recording, sort groups, `drop_channels` (DB-flagged bad channels are added automatically), position merge id or DLC/Trodes source plus epoch, `max_speed` (default 120), optional track graph, and detection thresholds (default 60 and 100 µV).
- Present now: `rs58_06_r3.yaml` and `rs45_06_r3.yaml`.

**Scripts, in run order:**
1. `resolve.py` — fetches only. Gets the recording per sort group, the artifact-removed intervals (from `ArtifactDetectionSelection`, so sort groups without a thresholder sorting also work), the thresholder sorting, channels, brain area, position with the `load_position` jump filter, and the track graph.
2. `extract_shank.py` — per shank: NumPy re-implementation of the locally-exclusive detection, clips, peak-contact traces, noise.
3. `assemble.py` — position window, coincident filter on the 60 µV universe, then the caches, clips, noise files and `summary.json`. No database access.
4. `perspike.py` — width and localization per spike.
5. `build_features.py` — fold-aware feature sets: snr, pca, width, loc, amploc.
6. `check_outputs.py` — consistency checks.

**Supporting files:**
- Driver: `run_session.sh` (tmux, `taskset`).
- Library code: `detection.py`, `features.py`, `wf_features.py`, `spyglass_io.py`. `spyglass_io.py` is the read-only guard: it blocks analysis-file regeneration and makes DataJoint/Spyglass `insert*`, `delete*`, `drop*` and `update1` raise. I checked live that the guard blocks writes.
- Parity scripts: `parity_rs58.py`, `parity_rs45.py`.
- Smoke load: `smoke_harness.sh` plus `harness/wf_probe4_cache.py`. The copy is `wf_probe4.py` with one change: it takes contact positions from the cache.
- Tests: `tests/`, 12 passing — a synthetic recording for detection, fold hygiene for every fitted feature, and the dropped-channel trace column.

**Outputs** are in `/cumulus/edeno/lowocc/benchmark/data/{rs58_06_r3,rs45_06_r3}/`:
- `cache_thr60.npz`, `cache_thr100.npz`, `cache_thr100_indep.npz`. Each has the RS58 keys plus `channel_ids_i`, `contact_locations_i`, `peak_channel_id_i`, `peak_on_dropped_i` and `recording_gaps`. The 60 µV cache adds `is_thr100_i` and the 100 µV cache adds `idx_in_thr60_i`.
- `clips/` holds clips and peak traces at 60 µV only; the 100 µV rows are found through `idx_in_thr60`.
- `noise/` holds `noise60` (primary), `noise100mask` and the noise banks.
- Also `features/`, `summary.json`, `check.json`, `parity_*.json` and `logs/`.

### Parity results (confirmed)

**RS58, final code, `parity_rs58.json`:**
- Spike sets are identical on all 11 shanks: 3,367,595 at 60 µV, 1,009,550 at 100 µV and 1,033,023 in the indep set.
- Every cache array, clip, peak trace, noise covariance, noise bank and per-spike feature is bit-equal.
- All 2,020 arrays in the 50 feature files are bit-equal.
- The harness smoke result JSON matches the old smoke run exactly, apart from timings (vs-flat 30.75).
- One caveat: per-spike features are bit-equal only when run on 16 cores, as the original was. On 8 cores the diagnostic `loc_resid` column differs by at most one float32 ulp in about 0.1% of rows; this comes from the XLA CPU thread count.

**RS45, `parity_rs45.json`:**
- The 100 µV indep set (same rule as the old cache) has 659,189 spikes against the old 659,189: 100% exact both ways on all 11 shanks, marks bit-equal, position identical.
- The paired 100 µV set has 649,691 spikes. Every one of them is in the old cache. The old cache has 9,498 more (1.4% overall; 0.8–1.7% on 9 shanks, 5.8% on sg3, 8.7% on sg1).
- All 9,498 appear in our raw 100 µV detections. The coincident filter, run on the 60 µV universe, removes them, the same effect as the 2.3% on RS58.
- Clips match the old snippets bit for bit.

**Detection matches Spyglass:** our 100 µV detections equal the thresholder's unique samples, 100% exact, on all 22 shanks of the two sessions.

**Synthetic detection test:**

| Threshold | Recall (spikes ≥ thr + 4 SD) | Precision | 70 µV spikes detected | 130 µV spikes detected |
|---|---|---|---|---|
| 60 µV | 1.000 | 0.999 | — | — |
| 100 µV | 1.000 | 1.000 | 0.4% | 100% |

### Run time and disk per session (8 contended cores)

| Session | Extract | Assemble | Perspike | Features (60 + 100 µV) | Total | Disk |
|---|---|---|---|---|---|---|
| RS58 | 10 min (≤ 2.5 GB RAM per shank) | 6.5 min | 4.2 min | 7.7 + 4.2 min | about 33 min | 19 GB |
| RS45 | 13 min (3–4.4 GB per shank, from the `all_run_times` timestamps) | 4 min | 2.7 min | 22.8 + 5.7 min | about 49 min | 13 GB |

The `work/*_clips_all.npy` files (5.1 GB on RS58, 3.1 GB on RS45) can be deleted after assembly. The tmux sessions were `bench_rs58`, `bench_rs45` and their `b`/`c` reruns; all have finished.

### Decisions and why

- **Detection runs on all recording channels, including dropped ones**, as Spyglass does; this is what the RS45 parity needs. Spikes whose peak is on a dropped channel are kept and flagged `peak_on_dropped`. Their 100 µV flag comes from the dropped channel's amplitude.
  - This matters on RS45 sg9 (dead electrode 291): 13,348 of 91,317 rows at 60 µV and 4,291 of 18,317 at 100 µV.
  - **This needs your decision.** Either cut these rows, or recompute the peak on kept channels only.
- **Only 10 s chunks that overlap the position window ±1 s are processed**, so `all_run_times` recordings stay cheap. This keeps RS58's random number stream, so the noise estimates stay bit-identical.
- **RS58 sg7 is left out of the spec.** It has no thresholder sorting, and the coincident filter's fraction depends on the number of streams, so including it would break parity. New sessions default to all shanks.
- **Noise covariances and the whitening are estimated once from the whole window**, the same as the old scripts. They contain no spikes, so this is not leakage, and it is documented.
- **Space-time noise covariances are only positive semi-definite** (smallest eigenvalue about -1e-13, because of the bandpass filter). The check enforces positive-definite channel covariances (smallest eigenvalue 1.9–24 µV²) and PSD space-time covariances; the feature code whitens only above its cutoff.
- **Fixes from the independent code review:**
  - `localize` previously gave silently wrong results with fewer than 8 contacts. It now raises, and the loc/amploc sets are skipped for such sessions (for example tetrodes).
  - The threshold tests were strengthened.
  - The trace-column check is no longer circular.
  - The parity exit code is strict.
  - Database write guards were added.

### Confirmed vs suspected

- **Confirmed — recording gaps on RS45.** The RS45 window has 87.3 s with no recorded samples (7.3%; gaps of 30.8 s, 39.7 s, 9.4 s and others between 120 and 235 s after the window start). The old RS45 cache treated those seconds as "no spikes".
  - Gaps are now stored as `recording_gaps` in every cache. RS58 has only 0.07 s.
- **Suspected — the RS45 smoke run error.** The RS45 smoke run's fold-0 error is large (48.8 cm), and fold 0 contains this gap. I believe the gap causes it but have not tested that.

### What phase 2 needs to know

- **Mask recording gaps.** The harness should treat `recording_gaps` bins as unobserved; it currently does not.
- **2-D smoke on RS45 fails in the frozen flat.** It stops at "spline basis does not span constants (residual 2.2e-4)" in the old `pr271/wfprobe/pkg` snapshot's eigenmode frozen flat. The loader itself works, and the track-graph smoke runs pass (vs-flat 23.7 and 58.2). This is a harness/package problem, not an extraction problem, but phase 3 has to handle it.
- **The old harness can't read other sessions' contacts.** `wf_probe4.py` takes contacts from `rs58_geometry.json` and fails on any other session; use `harness/wf_probe4_cache.py` or the cache's `contact_locations_i`.
- **Decide on dropped-peak rows** (above) before running on probes with dead channels.
- **Tetrodes:** loc/amploc are skipped automatically when a shank has fewer than 8 contacts. Gains other than 1 raise an error. A shank with no artifact detection and no thresholder sorting runs without artifact removal; `resolved.json` records `artifact_interval: null`.
- **Budget:** the 60 µV set has 3.3× the 100 µV spike count on both sessions.
