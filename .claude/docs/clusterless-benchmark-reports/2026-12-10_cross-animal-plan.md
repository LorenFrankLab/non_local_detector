# Cross-animal clusterless study: sized plan (2026-12-10)

Planning only. Nothing was extracted or fitted, and no GPU was used. The Spyglass queries were read-only, on 4 CPU cores at nice 19 / ionice idle. All scripts and query outputs are in `/cumulus/edeno/lowocc/benchmark/priors/cross_animal/plan/`:
- `p01_caches.tsv`: gates of the existing caches.
- `p02_*.json`: per-session recordings, sortings and position.
- `p03_run_costs.tsv`: 1,048 measured run times.
- `p06_costs_v2.py` and `p07_wall.py`: the GPU-hour and wall-clock model, with `rows_all.txt`.

## 1. The 18 animals and the split

The rule is one session per animal. The split is fixed now, before any result. An animal's other sessions stay in that animal's group.

The split is stratified by team and probe, so each family has members in both groups. It keeps judging_v2 Amendment 1 intact:
- RS58 and SFA03 are development.
- SC104, IM-1871, RS45, IM-1994, j16 and Toby0319 are all confirmation.

| animal / session (window) | group | type, team | streams | N60 (M) | moving min | curation for the 3rd judge | notes |
|---|---|---|---|---|---|---|---|
| RS58 06_r3 | dev | 32-ch probe, mcoulter | 11 | 3.37 | 9.3 | automatic (J4 done, 144/183 units per B split) | |
| SFA03 CA1 | dev | MFP probe | 14 | 4.94 | 17.8 | automatic (J4 done, 97/93) | also has a PFC cache |
| **SC101 0707 08_r4 (30 min)** | dev | MFP, content discrimination | 16 CA1 | ~4.7 | ~14 of 25.5 | **manual** FigURL + merges (693 accept, 868 ca1) | the manually curated development session |
| **IM-1947 0404 (30 min)** | dev | Berke 252-ch (IM-1871's probe) | 21 | ~2.5 | ~18 of 43 | automatic (405 units) | development has no other Berke animal |
| Lily1219 03_r2 | dev | hexmaze high-density | 8 | 6.84 | 25.2 | manual v0, 7/8 groups, 186 units, **provisional** | sg2/sg7 single-contact dominated; 07_r4 = within-animal replicate |
| **SC137 0218 02_r1** | dev | sc4712 probe, fork track | 16 hpc (of 24) | ~3.3 | 14.9 | manual FigURL (80 accept, 8 merges; no area labels) | 72 bad channels: the noisy-probe case |
| **BraveLu 0505 01_r1 (30 min)** | dev | tetrodes, ac_em_xs, hexmaze | 30 | ~2.7 | ~11 of 23.4 | automatic v0 only | all 30 v1 recordings on disk |
| SC104 CA1 | conf | MFP | 16 | 9.09 | 28.1 | **manual** FigURL + merges (1165 accept) | PFC cache dropped |
| RS45 06_r3 | conf | 32-ch probe, mcoulter | 11 | 2.13 | 8.5 | automatic (~230–290 ca1) | old epoch-8 cache |
| IM-1871 | conf | Berke 252-ch | 21 | 1.65 | 12.4 | automatic (308) | 61% common mode (speed-linked) |
| IM-1994 | conf | Berke | 8 | 4.61 | 9.4 | none | **recordings deleted: no noise-relative arm** |
| **IM-1478 0725 (30 min)** | conf | Berke 2022, 4–8-ch groups | 24 | ~4.3 | ~17 of 47 | automatic (272) | |
| Toby0319 07_r4 hpc | conf | hexmaze high-density | 8 | 3.88 | 22.9 | manual v0, 123 units | 57% common mode; 0316 = replicate |
| **Caius 0623 02_r1** | conf | Denisse team, fork track | 8 | ~1.7 | 11.2 | manual FigURL (46 accept; no area labels) | James's team; James is PFC only |
| **RS64 0703 01_r1 (30 min)** | conf | MFP, flavour task | 16 | ~4.8 | ~16 of 24 | automatic ("initial sorting", 298 accept) | |
| j16 | conf | tetrodes, Frank | 15 | 1.11 | 14.1 | automatic v0 (manual only sg28–31) | in the 3-session pilot |
| CH105 (30 min) | conf | tetrodes, AutoTrack | 37 | ~3.3 | ~12 of 31.5 | automatic v0 | never fitted |
| **Lewis 0222 01_r1 (30 min)** | conf | tetrodes, hexmaze | ≤39 | ~2.7 | ~12 of 27.7 | **manual** v0 on 43 tetrodes | 25 of 64 recording files missing |

- **Bold** rows are the 8 additions.
- "~" values are estimated:
  - N60 from spikes per stream per minute of a similar cache: probes 0.010, IM-1871-type 0.0039, tetrodes 0.003.
  - Moving minutes in a 30-min window are scaled from the full run epoch.
  - Treat these within ±2×.

**Why these eight**
- They add the teams that are missing: sc4712, Denisse, a 2022 Berke animal and a hexmaze tetrode animal.
- They add a second animal on IM-1871's probe.
- They add two more manual curations (SC101 and Lewis), and give development a manual curation.
- They add a noisy probe (SC137, 72 bad channels).

**Considered and rejected**

| session | reason |
|---|---|
| RS21 1018 | recording files missing |
| SC85 1202 | 17 of 20 run recordings missing |
| Peter 0921 | no v1 recording |
| SC79 | 1 of 81 files exists |
| L10 | only a partial clusterless recording set |
| RS60, RS25, Marcus, Embry | 5–8 moving minutes, small arenas |
| IM-1594 | 54 groups, many with 1–3 channels |

Reserves:
- SC92 0227: MFP, 32 bad channels, manual curation.
- RS53 0910: clean W-track, 11.6 moving min, metric curation.
- SC142 0525: sc4712, 12.2 moving min, metric curation.

**Taint**

| session(s) | status | what it means |
|---|---|---|
| SC104, IM-1871, RS45, IM-1994, j16 | Folds 0/2/4 scored on deciding scores, at fixed settings (pca16, 60 µV, K=64), in mixture-vs-KDE and the EM-defaults panel. No setting was tuned on them. | Valid confirmation for the feature and threshold arms. For model type, the mixture-vs-KDE answer is already known on these five, so only the new confirmation animals and Toby test it fresh. |
| same five | Score on fold 1, which is never scored there. | Same cost; avoids re-reading the same test data. |
| IM-1994 | Its interim60 failure decided the EM defaults. | Tainted for EM settings only. This study does not vary EM; it fixes one EM version. |
| j16 | In the pilot that chose 60 µV, pca16 and probe ℓ=10. | Tainted for amp vs pca16 and for the fixed threshold. It stays in confirmation per Amendment 1; its amp/pca16 result is flagged "seen". |
| RS58, SFA03 | Folds 1/3 were inner validation; fold 0 is used everywhere. | Development anyway. |
| Toby0319, CH105 | Never fitted. Toby has only an in-sample movie fit, which chose nothing. | Clean. |

**Animals with several extracted sessions:** Toby (0319, 0316; hpc and ctx each), Lily (03_r2, 07_r4; hpc and ctx each), SFA03 (CA1 + PFC), SC104 (CA1; PFC dropped), RS45 (06_r3 + old epoch 8) and j16 (15-tetrode + old 22-tetrode v0). Second sessions are optional within-animal replicates (~3–5 GPU-h each). They never count as extra animals.

## 2. Extraction (CPU)

Extraction is limited by network reads of float64 recordings. Each shank is read twice. Measured walls at 8 cores (PANEL.md, `new4/run_all.status`):

| session | wall | throughput | condition |
|---|---|---|---|
| RS58 | 10 min | ≈360 MB/s | |
| RS45 | 13 min | ≈250 MB/s | |
| IM-1871 | 22 min | | |
| j16 | 5 min | | |
| CH105 | 41 min | | |
| SFA03 | 2 h 53 min | ≈70 MB/s | MFP concatenated recordings |
| SC104 | 3 h 0 min | ≈80 MB/s | MFP concatenated recordings |
| Toby0319 | 47 min | | 4 cores, `extract_v0` |
| Lily | 71–74 min | | 4 cores, `extract_v0` |

Post-processing (features, artifacts, units cache) adds 15–75 min per session.

| work | sessions | estimate (8 cores, one session at a time) |
|---|---|---|
| 60 µV caches, new | SC101 ~1.5 h; RS64 ~1–1.5 h; SC137 0.5–1 h; IM-1478, IM-1947 ~0.5 h each; Caius ~0.3 h (James 16 min); BraveLu ~0.3 h; Lewis ~0.3 h + raw rebuild of missing hippocampal tetrodes ~1 h (Toby0316 rebuild took 35 min) | **5–6.5 h + ~6 h post ≈ 11–13 h** |
| noise-relative caches, existing 9 (not IM-1994) | full re-read; same pipeline, new detection rule | **≈6 h with SFA03/SC104 windowed to 30 min (9 h full) + ~5 h post ≈ 11–14 h** |
| noise-relative caches, new 8 | detect once at min(60 µV, 5σ) and split → +~10–20% on the row above | ~1–2 h |
| supervised features (appended) | CPU 2–3 min per session-fold-threshold (feature_space logs: 105–180 s) | ~2 h total |

**How noise-relative detection was done before.**
- It was never built into caches.
- It existed only as simulated detection in the missed-sorted-unit streaming pass (`sorted_reference/missed/missed_shank.py`): RS58 all 11 shanks, j16 13 tetrodes, SFA03 4 shanks and the first 1,200 s.
- That pass used a per-contact noise SD and these operating points:
  - 5 SD: about the same non-unit crossing rate as 60 µV; recovered 12 unit spikes/s on RS58.
  - 4.5 SD: +51 crossings/s.
- It needs a full re-read, because contacts with σ ≈ 6 µV cross below 60 µV.
- **Proposal: 5 SD only.** It is rate-matched, so the comparison is about fairness across contacts, not spike count.

## 3. GPU hours (A100, one fold, one seed)

**Cost model** (`p06_costs_v2.py`). Per-fold probe time is T = 0.56·(33 s·streams + 185 s·N60[M]) + 15 + 12·N60 s. Checked against measured times:

| session | model (s) | measured (s) |
|---|---|---|
| RS58 | 607 | 590–657 |
| SC104 | 1,360 | 1,204–1,306 |
| RS45 | 465 | 476 |
| SFA03 | 844 | 932–1,045 (model 10–20% low) |

Multipliers:

| item | factor | source |
|---|---|---|
| amp | 1.1 (probes), 0.8 (Berke), 0.35 (tetrodes) | measured, e.g. j16 amp 1,199 s on main |
| appended (32-D) | 1.5 | measured ×1.33, rounded up |
| noise-relative | 1.1 | |
| mark GLM | 0.1·T | RS58 54–65 s; SC104 148–169 s |
| tuned per-shank PCA-8 KDE with width search | 0.045 GPU-h per M spikes per arm | kde_baseline_check |
| probe judge (thr100) | 0.55·T, plus 0.05 h for the 6 cm KDE judge | |
| decodes | 2 splits × ~45 s per arm at RS58 size | |

Tetrodes are host-bound and outside the formula:
- j16 pca16 ≈ 3,400 s. This is from the old pca16/amp ratio of 3.2; it is not measured on main.
- CH105, BraveLu and Lewis are scaled by streams and spikes, giving 7,000–10,000 s per fit. **Not measured.**

| scenario | GPU-h | of which tetrodes | wall @8 GPUs | wall @10 GPUs | what it loses |
|---|---|---|---|---|---|
| **S0 full grid** (3 models × 3 features × 2 thresholds, 18 animals, + judges) | **105** | 57 | 13.2 h | 10.5 h | – |
| S0 without Lewis | 91 | 42 | 11.3 | 9.1 | the only manually curated tetrode animal |
| C1 noise-relative only on the probe mixture with pca16 | 67 | 38 | 8.3 | 6.7 | the threshold × model and threshold × feature interactions; mark GLM and KDE at noise-relative |
| C2 appended features only on the probe mixture | 95 | 54 | | | whether supervised features help KDE / mark GLM (KDE reduces them to PCA-8 anyway) |
| C3 batched EM (`perf/probe-em-batched-shanks`, ×0.63 on probes, measured) | 96 | 57 | | | needs the unmerged branch frozen for the whole study; tetrode speed-up unmeasured and may be larger |
| C4 tetrodes without the appended arm | 78 | 30 | | | appended features on tetrodes (tetrode clips have only 112 dims) |
| C1+C2+C3+C4 | **44** | 25 | 5.5 | 4.4 | all of the above |
| optional: second seed of the default arm per animal | +10.5 | | | | gives a per-animal seed-churn check; recommended on development animals only (+3 h) |

- Walls are longest-processing-time packing of 351 per-arm jobs. The longest single job is CH105 appended + noise-relative, 4.6 h.
- Add about 30% for queue gaps, reruns and host contention. Realistic: **S0 ≈ 17 h at 8 GPUs and 14 h at 10; cut set ≈ 7 h / 6 h.**
- **Host cores:** each GPU fit needs about 2 host cores, and the tetrode fits more. 10 GPUs need about 20 cores. A 4-core budget would feed only 2 GPUs.
- The 60 µV arms on the 10 existing caches (~27 GPU-h) can start while the CPU extractions run.

## 4. Judges

| where | judges | sign rule |
|---|---|---|
| All 18 | thr100 probe-mixture judge on B shanks; 6 cm KDE judge on held-out shanks. Both are refit on the scored fold; the RS58/SFA03 fold-0 judges exist already. | must agree across the two |
| Manual curation (SC101, SC104, Toby, Lily [provisional], Lewis, SC137, Caius) | add the curated-unit judge | reported, not deciding |
| Automatic curation (RS58, SFA03, RS45, IM-1871, IM-1478, IM-1947, RS64, j16, CH105, BraveLu) | a curated-unit judge labelled "automatic" | weaker |
| IM-1994 | none (no sorting) | |

- Minimum for a third judge: ≥30 accepted units per B half. Caius (46 in total) probably fails this.
- SC137 and Caius have no area labels, so their units cannot be restricted to CA1 without the user's anatomy.
- A read-only dump of units per session takes ~5 min of CPU each.

## 5. Problem log

**One table** (`cross_animal/problems.tsv`), appended by every runner step.

Columns: time, animal, session, stage (query / extract / gate / features / fit / judge / decode / score), code, severity (info / degrade / exclude), value, action, decided_by.

| code | rule |
|---|---|
| `missing_files` | |
| `removed_from_spyglass` | |
| `no_area_labels` | |
| `gate_fail` | ≥5 Hz at 100 µV |
| `common_mode_frac` | coincident filter, recorded per session |
| `line_noise` | |
| `single_contact_shank` | |
| `low_moving_min` | < 10 |
| `drift` | |
| `em_early_stop` / `em_cap` | |
| `catastrophic_fold` | |
| `collapsed_score` | |
| `judge_disagree` | |
| `curation_provenance` | |
| `host_bound` | |
| `rerun` | |

**Per-animal one-line status** (`STATUS.tsv`) with .done markers. Every exclusion names its rule. No exclusion after scores are read without an amendment, in the judging_v2 style.

**Step timings** (`TIMINGS.tsv`, one row per session × step × attempt; per-session totals in `TIMINGS_summary.tsv`), requested by the user 2026-12-10. `cross_animal/timings.py` rebuilds both from logs the runners already write, with no extra pass over the data: STATUS.tsv (start/end, cores), the step wrapper's `/usr/bin/time -v` files (`extract/timing/`, written by `run_timed.sh`), the pipeline's own per-sub-step `time -v` logs, and resolved.json / summary.json. `source` = `wrapper` (whole step under time -v) or `backfilled` (wall from STATUS.tsv at 1 s resolution; CPU summed and peak RSS maxed over sub-step logs; `status_only` for window, gate and log_gate, which have no sub-step logs). Peak RSS is the largest single process, not the concurrent sum. Extraction input = kernel "File system inputs" × 512 bytes (page-cache hits not counted). GPU fit, decode and judge rows will add GPU index, peak GPU memory and the package SHA (columns already present).

## 6. Risks

1. **Tetrodes dominate cost and are unmeasured.** They are 54% of S0, and CH105, BraveLu and Lewis have never been timed. Smoke-fit one tetrode arm each before launch: about 3 GPU-h; on the batched branch too if C3 is chosen.
2. **Sessions keep disappearing from Spyglass.** IM-1994's recordings and RS21's files are gone, and Jacob, Peter20260920 and Quil were removed. Extract all new sessions first, and the noise-relative caches next.
3. **Region uncertainty.** SC137, Caius and Lewis have no CA1 labels. The wrong region would add PFC-like sessions; findings say not to rank PFC against CA1 on information.
4. **Power.** One fold and one seed means seed churn (about 1–2 nats/s on ID) is inside the animal spread. Effects under about 2 nats/s will not be resolved. State the primary contrasts before launch:
   - noise-relative − 60 µV on probe pca16;
   - appended − pca16 on probe;
   - mixture − tuned KDE on pca16.
5. **Code drift.** Freeze one package SHA and record it. RS58/SFA03 fold-0 pilot fits (pr275 snapshot) are reused only if they reproduce.
6. **Common mode and artifacts** (James 64%, IM-1871 61%, Toby 57%). Log the fraction; analyse with and without the high-common-mode animals.
7. **Disk.** /cumulus is 95% full (61 TB free). About 16 new caches × 2 thresholds fit.

## 7. Decisions recorded (before any score of this study)

- **2026-12-10, user:** extraction of the new sessions at 60 µV approved; grid cuts **C2 + C4** chosen (appended features only on the probe mixture; tetrodes without the appended arm).
- **2026-12-10, user — tetrode stream rule:** a tetrode animal uses every tetrode labelled hippocampal (hippocampal formation) in the database. No ripple-band or activity rule is applied. Only tetrodes labelled corpus callosum or cortex are excluded. BraveLu's extraction (the 23 hippocampal-formation tetrodes) already follows it. Tetrodes without a recording file on disk (j16, CH105, Lewis) are a separate, availability question.
- **2026-12-10, user — probe shanks:** SC137 uses sort groups 8–14 and Caius uses sort groups 0–3. The evidence comes from a 120 s sleep stretch with the global-median reference (`cross_animal/extract/region/*_groups.tsv`):
  - SC137 (database label "hippocampus"): sort groups 9–13 have ripple-band maxima of 49–66 µV RMS (99.5th percentile 194–268 µV) at −572 to −702 µm. Sort groups 8 and 14 reach 36–38 µV. Sort groups 15–23 have no clear maximum.
  - Caius (database label "Left CA1"): sort groups 0, 1 and 3 have maxima of 21–26 µV at −520 to −572 µm. Sort group 2 reaches 12.6 µV. The mPFC sort groups (4–7) read 6–11 µV.
  - Both are queued after the first five sessions (`run_timed.sh`, tmux `xa_timed`, which replaced `run_more.sh` / `xa_extract3` so every step is timed).
  - SC137 records at 19,973 Hz. The pipeline takes the rate from the recording. Clips stay 28 samples long, which spans 1.40 ms at this rate against 0.93 ms at 30 kHz.
- Still open: Lewis. First search read-only for its missing recording files; if they are not found, find a replacement tetrode dataset.
  - **Search (2026-12-10), not found.** The 25 missing analysis files (sort groups 2, 3, 4, 7, 9, 10, 11, 14, 17–20, 22–24, 30, 32, 34, 46, 48, 50, 52, 56, 58, 61) are absent from:
    - `/stelmo/nwb/analysis/Lewis20240222/`, which holds 548 files; the folder was last modified 2026-03-03;
    - flat `/stelmo/nwb/analysis/`, `/stelmo/nwb/tmp` and `/stelmo/nwb/recording`;
    - `/stelmo/nwb`, `/stelmo/xulu`, `/stelmo/backup*`, `/stelmo/temp`, `/stelmo/loren` and `/stelmo/kyu` (depth 4).
    - Broader searches: a name search of all of `/stelmo` timed out after 1 h with no hits (incomplete), and a depth-6 search of `/cumulus` finished at 13:04 with no hits; find exited 1, which is normal when some folders refuse access (`extract/logs/find_lewis.log`).
    - `/stelmo/xulu/raw/Lewis/` holds only raw Trodes .rec/video, which would mean a rebuild (excluded).
  - **Replacement candidates (read-only; none extracted, awaiting the user).** Every one has hippocampus-labelled tetrodes and all v1 recording files on disk ("raw data valid times", franklab_tetrode_hippocampus, team AutoTrack, the same team and task family as CH105). None has a manual curation; there are only v0 auto-curated sortings or none. Moving minutes count speed > 4 cm/s.

    | session | tetrodes | channels | position | recorded | moving (whole) | best 30-min window |
    |---|---|---|---|---|---|---|
    | CH89_20220722 | 61 (55×4, 6×3) | 238 | CommonPos v0, 500 Hz | 104 min | 39.6 min | 11.9 min |
    | CH61_20211205 | 54 (34×4, 14×3, 2×2, 4×1) | 186 | CommonPos v0, 500 Hz | 130 min | 37.9 min | 12.0 min |
    | RN2_20191108 | 21 (19×4, 2×3) | 82 | TrodesPosV1, 31 Hz | 96 min | 24.4 min | 11.2 min |

    - Evidence: `plan/p02_*.json`, `plan/logs/p07_pos_check.log`, `plan/logs/p08_moving.log`.
    - Rejected:
      - mango20211129: v1 recordings cover only "pos 0" (sleep, 1.2 moving min), and only 17 of 31 groups are populated in each of the two NWB files.
      - SC57 0510: v1 recordings cover only the sleep 01_s1.
      - CH8, RN2 1109, ShyLu, eliot, jonny, chimi: files missing.
      - The v0 manual-curation animals (arthur, ginny, molly, pippin, ron, tonks): no v1 recordings and no area labels.
      - The reserves SC92, RS53 and SC142 are probes, not tetrodes.
    - Pipeline caveat: CH61/CH89 position is a v0 CommonPos merge entry whose columns are `head_position_x` / `head_speed`. The extract position step has not been tried on one.
- **2026-12-10, user — Lewis is replaced by CH89_20220722** (confirmation group).
  - All 61 sort groups in the database are labelled "hippocampus", and all are in the recording set with files on disk (238 channels, 29,959 Hz).
  - Position smoke test, passed:
    - `extract/resolve.py` now renames the v0 `head_*` columns to the standard names; the pre-change copy is kept in `cross_animal/extract/superseded/`.
    - Resolve on the full epoch read 3,118,425 samples at 500 Hz in cm (x 32–155, y 26–128), with no NaN, no origin samples and none above 120 cm/s.
    - Speed is `head_speed`. It correlates 0.986 with a smoothed finite difference of the positions, and 38.0% of samples are moving, which matches the 39.6 of 104 min measured before.
  - Queued in `run_timed2.sh` (tmux `xa_timed2`).
- **2026-12-10, user — feature-step technical-failure rule.**
  - A stream whose feature computation fails is dropped and logged with its error. Examples: fewer passing noise dimensions than the 16 features (BraveLu sg0: 12), or a degenerate fold (IM-1478 sg0: 5 spikes at 100 µV, eigh did not converge).
  - The feature count is never reduced per stream.
  - `extract/feature_probe.py` re-runs each stream alone with the unchanged `build_features.py`, for every threshold that failed. It drops the failing groups from the windowed spec, and the runner redoes resolve → assemble → perspike → features, up to 3 rounds.
  - Dropping a stream changes the coincident filter's stream count for the others, as it did for CH105.
  - Every other cached session already has features for all its streams at both thresholds, so the rule drops nothing there.
- **2026-12-10, user — CH105 is replaced.** Agent's choice under the user's preference order: **RN2_20191108**.
  - Why RN2: it is the only qualifying candidate with a different task ("Exploration and rest" vs CH89's "Alternation and rest"). Its team, AutoTrack, is the same.
  - The data: all 21 sort groups are hippocampus-labelled with files on disk (82 channels). Position is TrodesPosV1 (a known format, 31 Hz); the epoch 01_r1 has 24.4 moving minutes, 11.2 in the best 30-min window.
  - What it gives up against CH61 (same task and team as CH89): 21 vs 54 tetrodes, and 11.2 vs 12.0 moving minutes in the best window. Neither has curated units.
  - Queued after CH89. **Blocked (15:50):** in the database, artifact detection exists for only 13 of RN2's 21 sort groups. sg16 was selected but never computed, and sg18, 19, 20, 25, 26, 27 and 28 were never selected. The resolve step stops on sg16. RN2 was not extracted, and the choice goes back to the user:
    - RN2 with no database artifact intervals for any of its tetrodes, so it is uniform but unlike every other session;
    - RN2 with artifact intervals on 13 tetrodes only;
    - CH61, whose artifact detection is complete for all 54 tetrodes, but which has the same team and task as CH89.
- **Results of the technical-failure rule (2026-12-10).** All dropped streams failed only at 100 µV (or at both thresholds), with 0–5 spikes at 100 µV:
  - IM-1478: sg0.
  - BraveLu: sg0 (3 ch, 12 noise dims at 60 µV) and sg7.
  - CH89: sg7, 14, 18, 46, 51 and 60 (55 streams kept).
  - The rule therefore removes tetrodes that are near-silent at 100 µV, even though they work at 60 µV (CH89 sg46 has 4,806 spikes at 60 µV). If the user prefers, they could be dropped from the 100 µV set only.
- **2026-12-10 21:12 EST, user — the rule is narrowed.**
  - A stream that fails only at 100 µV stays in the 60 µV set and is left out of the 100 µV feature set. A stream that fails at 60 µV is still dropped from the session.
  - `extract/features_rule.py` implements it, replacing `feature_probe.py`. It writes `features/streams_thr<T>.json`, and fits at 100 µV must pass those streams through `evaluate.py --streams`. `check_outputs.py` now reads the same file.
  - It was re-applied from resolve to the three sessions dropped earlier (runner `run_timed3.sh`, step suffix `.rule2`):
    - IM-1478: sg0 is back at 60 µV.
    - BraveLu: sg7 is back; sg0 stays dropped because it fails at 60 µV.
    - CH89: sg7, 14, 18, 46, 51 and 60 are back.
- **2026-12-10 21:12 EST, user — RN2 replaces CH105, without database artifact intervals.**
  - The database has artifact detection for only 13 of RN2's 21 sort groups. The spec's `artifact_param_name` matches no parameter set, so no group gets artifact intervals.
  - Extracted 18:39 PST: 21 streams with 82 channels; 2.92 M spikes at 60 µV and 0.79 M at 100 µV; the coincident filter removed 1.9%; 37% moving.
  - sg28 fails only at 100 µV (7 spikes), so the 100 µV set has 20 streams.
- **2026-12-10 21:36 EST, user — SC101, option (a).**
  - A 2-min check found 11 probe-4 contacts not flagged bad in the database: 648, 656, 680, 681, 688, 704, 705, 707, 736, 738 and 739. Their noise SD is 35–141 µV and they cross −60 µV at 356–1,706 Hz, which left no sample 2 ms from a detection. Evidence: `extract/region/sc101_noisy_contacts.log` and `sc101_probe4_shanks.tsv`.
  - These contacts now go in `drop_channels`, treated like database bad channels, so probe 4 keeps 117 of 128 contacts.
  - Before the fix, extract failed on all of probe 4 (sg20–23) with "no noise samples qualified (60 µV mask)". Those shanks detected 4.1–4.7 M spikes at 60 µV in 30 min, against 0.09–0.58 M on sg8–19.
  - SC101 was redone from resolve in `run_timed4.sh` (tmux `xa_timed4`, step suffix `.dropch`) and finished 20:14 PST. No stream failed the feature rule.
  - Probe 4 now extracts, but it does not look like probes 1–3 (sg8–19):

    | | sg20 | sg21 | sg22 | sg23 | sg8–19 |
    |---|---|---|---|---|---|
    | contacts | 30 | 29 | 29 | 28 | — |
    | rate, 60 µV (Hz) | 599 | 497 | 205 | 8.2 | 42–308 |
    | rate, 100 µV (Hz) | 107 | — | — | 0.2 | — |
    | noise-sample fraction, 60 µV | 0.28 (0.77 at 100 µV) | 0.33 | 0.58 | 0.97 | 0.38–0.83 |
    | noise SD (µV) | 12.1 | — | — | — | 9.7–10.8 |
    | adjacent-channel correlation | 0.87 | 0.89 | 0.81 | — | 0.64–0.73 |

    - The noise-sample fraction is the share of samples at least 2 ms from a detection.
    - Gate flags: sg20–22 show line pickup at 120, 300 and 660 Hz in spike timing (peaks 6–13 against ≤1.3 on control shanks). 33% of sg23's spikes coincide with spikes on at least half the other shanks.
    - sg23 is below the B-capable rate (<5 Hz at 100 µV).
  - **Decided (user, 2026-12-11):** primary scoring uses sg8–19 only. sg20–23 stay extracted and are scored separately, as an artifact-robustness test of whether a model absorbs contaminated input as non-local spikes. They are never pooled with the primary result.
- **Final extraction status (2026-12-11).** All runners have finished (`run_all`, `run_timed`, `run_timed2`, `run_timed3`, `run_timed4`), and no `xa_*` tmux session or extraction process remains on breeze.
  - `verify_panel.py`: every session has 0 check failures, every listed feature file is present, and no feature file is stale.

    | session | type | channels | streams 60 µV | streams 100 µV | dropped (reason) | gate flags |
    |---|---|---|---|---|---|---|
    | IM-1947 | probe | 201 | 21 | 21 | — | sg9, sg19 |
    | IM-1478 | probe | 166 | 24 | 23 | sg0, 100 µV only (5 spikes; eigh did not converge) | sg4, sg11 |
    | RS64 | probe | 368 | 12 | 12 | — | sg7; common mode 76.9% |
    | SC101 | probe | 497 | 16 | 16 | — (11 noisy contacts in `drop_channels`) | sg9, sg20–23 |
    | SC137 | probe | 218 | 7 | 7 | — | 75 NaN speed samples |
    | Caius | probe | 128 | 4 | 4 | — | sg3 |
    | BraveLu | tetrode | 88 | 22 | 21 | sg0, whole session (12 noise dims < 16 at 60 µV; 78 spikes); sg7, 100 µV only (eigh) | sg13 |
    | CH89 | tetrode | 238 | 61 | 55 | sg7, 14, 18, 46, 51, 60, 100 µV only (0–1 spikes; eigh) | — |
    | RN2 | tetrode | 82 | 21 | 20 | sg28, 100 µV only (7 spikes; 3 vs 16 dims) | sg5, sg27 (amplitude) |

  - Timings are in `cross_animal/TIMINGS.tsv` and `TIMINGS_summary.tsv`. The table gives wall seconds per recording minute.

    | | probes (6) | tetrodes (3) |
    |---|---|---|
    | including retries and reruns, mean | 91 (51–152) | 100 (46–196) |
    | one clean pass (last successful attempt of each step), mean | 73 (39–135) | 66 (38–115) |
    | one clean pass per 100 channels, mean | 29 (19–40) | 49 (44–56) |

    - Extract reads at about 100 MB/s, so the time grows with the number of channels. Tetrodes cost more per channel because they have more streams, and the time per stream is roughly fixed.
    - The IM-1478 and SC101 clean-pass extracts (155 s and 490 s) re-read recordings already in the page cache, so they understate cold-cache cost.
    - The whole extraction took 24,354 s (6.8 h) of step time.

## 8. Open decisions for the user

1. Accept the 8 additions and the split above, or swap in reserves (SC92, RS53, SC142). In particular: two new tetrode animals (BraveLu + Lewis) or one.
2. Confirm hippocampal channels/tetrodes for SC137, Caius and Lewis; there are no area labels in the database.
3. Grid: full S0 (~105 GPU-h, ~14–17 h wall) or which of cuts C1–C4.
4. EM code: origin/main defaults, or freeze the unmerged batched-EM branch (−9 h on probes). Plus a smoke test of tetrode speed.
5. Host cores for the run: about 20 for 10 GPUs. The study brief's 4-core cap would limit it to about 2 GPUs.
6. Windows: ≤30 min for every session (re-window SFA03, SC104 and Lily too, saving about 8 GPU-h and 3 h of extraction), or full epochs where cached.
7. Noise-relative operating point: 5 SD (rate-matched, proposed) or 4.5 SD.
8. Panel confirmation sessions scored on fold 1 (proposed) or fold 0.
9. Lily's provisional manual curation as a development judge: yes or no.
10. Second seed of the default arm on development animals (+3 GPU-h): yes or no.
11. ~~SC101 probe 4 (sg20–23).~~ **Decided 2026-12-11:** primary scoring uses sg8–19 only; probe 4 is a separate artifact-robustness test (section 7).
