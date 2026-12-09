# Generalisation panel for the clusterless findings (survey, 2026-12-08)

Read-only survey and readiness check: which probe recordings besides RS58 06_r3 and SFA03 0904 08_r4 CA1 should be
used to test the 2026-12-08 clusterless findings? Those findings are: mixtures beat KDE on probes, with the lead
growing with channel count; the shared-gain discount; population modes; robustness from marginalising contacts;
cross-epoch loss in place fields; learned encoders losing to pca16.

Nothing was extracted or fitted. There were no database writes, no GPU use, no git commits and no repo edits. Queries
ran on breeze at nice 19 / ionice idle on cores 60-63, with the pilot venv
`/cumulus/edeno/clusterless_high_d/.venv/bin/python`, as in the 2026-12-01 survey. Every script, log and CSV is in
this folder (`/cumulus/edeno/lowocc/dbsurvey/2026-12-08/`).

Labels:

- **[Q]** was queried today, from the database, cache files or run JSONs.
- **[Q 12-01]** was queried by the 2026-12-01 survey, and today's diff shows the row has not changed.
- **[I]** is inferred and has not been checked directly.

## Headline

1. **There are no new probe sessions in Spyglass since 2026-12-01, for any team or region [Q].**
   - The electrode-group table gained one session, ST1720260908 (32 single electrodes and skull screws, sleep only).
   - Four sessions have been **removed entirely** (Nwbfile, Session, Raw, electrodes, recordings and position all
     return 0 rows): **IM-1994_20261103, Jacob20250618, Peter20260920 and Quil20261129** (`q21_changed_sessions.log`,
     `q22_renamed_and_recent.log`). No renamed copies exist (`LIKE` searches). The sibling days Jacob 0616/0617/0619…
     and Peter 0918/0921/0922 are still present.
   - **Two of the removed sessions are in our panel (IM-1994, Jacob).** Their caches on /cumulus are now the only copy
     we can use. They cannot be re-extracted or have their windows widened until the sessions are re-ingested.
   - No hippocampal probe session changed its waveform features, Trodes/DLC position, linearization or recordings
     (`q13_diff_dec01.log`: empty). The newest v1 spike sorting is from 2026-11-26 (`SpikeSorting.time_of_sort`).
2. **Every extracted probe cache already has everything the deciding protocol reads [Q]:**
   - pca16 feature files at 60 and 100 µV for all 5 folds (`features/thr{60,100}_pca_f*.npz`, 16 dimensions);
   - `noise/noise60.npz` and `noise100mask.npz`;
   - `artifacts.npz`;
   - a registry key `bench_<session>`.

   What is missing everywhere except RS58, SFA03 CA1, SFA03 PFC and James is GPU fits: thr60 K=64, thr60 K=128, and
   the thr100 K=64 judge. A few sessions also need FT split settings (see the readiness table).
3. **Ranked panel (top 4 extracted, plus the next extraction):** SC104 0628 CA1 > IM-1871 0804 > RS45 06_r3 >
   IM-1994 1103; then extract SC101 0707 or IM-1594 0725. Details are in section 3.

## 1. Already-extracted sessions: readiness for the deciding protocol

Requirements for the deciding protocol:

- a place-coding (CA1) probe;
- enough good shanks for decoding half A plus held-out judge half B (about 6 or more), alternating by stream index
  (`checks2/scripts/ftlib.py::alt_splits`);
- good 2-D tracking;
- about 20 min or more of running;
- 60 µV detection.

The judge scores B's 100 µV spikes, so B's 100 µV rate matters.

Notes on the numbers:

- All numbers are from each cache's `gate.json` and run JSONs [Q] (`c02_readiness.py` → `c02_readiness.jsonl`,
  `c05_judge_rates.txt`).
- "moving" is the minutes with speed > 4 cm/s.
- **By that measure only SC104 (28 min) and CH105 (32 min) reach 20 min.** RS58 itself has 9.3 moving minutes in a
  20.2-min epoch, so the "≥ 20 min" rule matches the epoch length, not the moving time.

| session | region / probe | streams × contacts; split (A/B) | spikes 60 / 100 µV; median rate per stream 60 / 100 Hz | epoch / moving (min) | gaps / artifact-removed (s, worst stream) | position | flags [Q] | ready? / missing | GPU h, standard set (A) / (B) |
|---|---|---|---|---|---|---|---|---|---|
| **sc104_0628_02_r1_ca1** | CA1, 6× 128c-4s 15-26 µm (ManyFlexProbes; Donghoon Shin) | 16 × 31-32; 15 with ≥5 Hz at 100 µV; 7/8 after excluding sg17 | 9.09M / 2.68M; 153 / 45 | 57.9 / 28.1 | 0 / **266** (sg12 and sg13 only) | Trodes 23 Hz, NaN 0, p99.9 80; one smooth off-maze excursion | sg17 synchrony (21% within 0.5 ms of half the other shanks; 1 Hz at 100 µV); sg22 large units | **Ready.** Needs `SPLIT_EXCLUDE_SG` for sg17, a choice for sg12/13 (exclude them, or `--mask-artifact-union`, which costs 7.7% of time on every shank), and 9 fits. Folds of about 690 s are decoded over their first 300 s. | **15.9 / 6.1** |
| **im1871_0804_00_r1** | "Hippocampus CA1", Berke 252-ch (21 shanks × 12, 80 µm pitch [Q probe name]); Yang-Sun Hwang | 21 × 2-12 (good contacts only); 11 with ≥5 Hz at 100 µV; 10/11 | 1.65M / 0.46M; 46 / 5 | 20-min window of a 90.7-min run / 12.4 | 0 / 0.002 | Trodes 250 Hz, NaN 0, p99.9 56 | sg10, sg14 large units; sg13 82% of detections on one contact; quiet sg1/2/20 (0.2-0.4 Hz at 100 µV); 61% of detections removed as common mode; **probe motion 8.2 / 18.6 µm** (the only session over the motion threshold, `2026-12-08_probe-motion-results-draft.md`) | **Ready.** Consider excluding sg1/2/20 from B. 9 fits. | 2.9 / 3.0 |
| **rs45_06_r3** | CA1, 4× 128c-4s 15-26 µm (mcoulter; same team, probe and W-track as RS58) | 11 × 28-32; 11 with ≥5 Hz; 5/6 | 2.13M / 0.65M; 123 / 47 | 19.8 / **7.9** | **87.3** / 37.6 | DLC 30 Hz, NaN 0, p99.9 84 | sg7 156 Hz at 100 µV; 13,348 thr60 rows peak on dead electrode 291 (`peak_on_dropped`); built with `kept_channels_only: false` | **Ready.** Needs `--mask-artifact-union` and a decision on the dead-electrode rows. 9 fits. An epoch-8 cache exists only in the older pipeline (`/cumulus/edeno/lowocc/rs45/rs45_ep8_fullshank.npz`, 100 µV); 60 µV pca16 for epoch 8 needs re-extraction [I]. | 3.7 / 2.2 |
| **im1994_1103_00_r1** | "dorsal Hippocampus", Neuropixels 2.0 4-shank (Berke; Jifu Tong) | 8 × 24-72 (4 shanks × 2 depth segments); 4/4 | 4.61M / 1.26M; 488 / 121 | 15-min window of a 100-min run / 9.4 | 0 / 0 | Trodes 250 Hz, NaN 0, p99.9 70 | sg11 358 Hz, sg31 478 Hz at 100 µV (72 contacts each). **Session removed from Spyglass [Q].** | **Ready, with a caveat.** Same-shank segments are ≥ 375 µm apart (735-1,095 µm on three shanks; minimum contact distance from `contact_locations_*` [Q]), so the alternating split puts the two segments of each shank in different halves with no shared spikes [I: footprint about 20% at 65-80 µm]. Deep segments (2.2-3.6 mm) may lie outside CA1 [I]. Only 4 streams per half. 9 fits. | 7.9 / 3.1 |
| jacob_0618_02_r1 | L/R CA1, 2× 128c-4s 20-40 µm (Denisse Morales-Rodriguez team) | 8 × 32; **only 3 with ≥5 Hz at 100 µV** (sg4/5/6) | 0.67M / 0.14M; 29 / 3 | 20.2 / 9.8 | 0.02 / **165** (13% of time) | DLC 30 Hz, NaN 0.0001, p99.9 **112**, jitter near wells | low-rate left CA1 (sg0-3); **session removed from Spyglass [Q]** | Not recommended: the judge has almost no B targets. 9 fits. | 1.1 / 1.2 |
| james_0914_02_r1_pfc | L/R mPFC (not place coding) | 8 × 32; 7/8 ≥5 Hz | 1.46M / 0.27M; 98 / 20 | 20.2 / 12.7 | 4.5 / 20 | DLC, NaN 0, p99.9 58 | 64% of 60 µV detections removed as common mode | **Fitted already** (`pilot/runs_pfc/`, thr60 and thr100 K=64, folds 0/2/4); no FT judges yet. PFC stress test only. | 2.3 / 1.5 |
| sfa03_0904_08_r4_pfc | CgR (same epoch as SFA03 CA1) | 7 × 32 | 8.35M / 2.25M; 171 / 31 | 57.3 / 17.8 | 0 / 0 | as SFA03 CA1 | sg22 305 Hz, sg23 211 Hz; probe 1 (sg16-19) flagged "info without Local" | **Fitted, with FT judges** (`checks2/out/ft/sfa03_0904_08_r4_pfc`). Same animal as SFA03 CA1. | 14.3 / 4.8 |
| j16_0710_02_r1 | hippocampus, 15 tetrodes | 15 × 4 | 1.11M / 0.37M; 37 / 14 | 24.4 / 13.7 | 43.8 / 43.8 | Trodes, NaN 0.007 | sg11/14/19 large units | **Fitted, with FT judges.** The FT score has little power on tetrodes (checks2 README). | tetrode fits fall outside model (B): K=64 thr60 took 309-321 min on 2026-12-03 code; K=128 74 min on 2026-12-05 code |
| ch105_0702_01_r1 | hippocampus, 37 tetrodes | 37 × 3-4; 16 with ≥5 Hz | 8.70M / 2.39M; 16 / 3 | 78.3 / 31.5 | 0 / 0 | Trodes, NaN 0, p99.9 68 | sg5 large units; sg38 and sg19 carry 3.1M spikes | Ready, but tetrodes: low FT power [I from j16] | likely several hours per fit [I] |

### How the GPU cost was estimated (`c01_fit_costs.py` → `c01_fit_costs.tsv`, `c03_cost_model.py` → `c03_cost_model.log`)

The "standard set" is folds 0/2/4 × {thr60 pca16 probe_l10 K=64, thr60 K=128, thr100 pca16 probe_l10 K=64 (the FT
judge)} = 9 fits per session, on one A100 at a time. The columns give total GPU hours.

**(A) Conservative: linear in spikes from RS58.** RS58's thr60 K=64 fits took 47.9 / 46.3 / 44.1 min (2026-12-03 code)
for 3.37M spikes at 60 µV, and the thr100 K=64 fits took 25-27 min for 1.01M. So for any session:

- `t_K64 = 46.1 min × N60 / 3.37M`;
- the judge is `25.9 min × N100 / 1.01M`;
- K=128 is taken as equal to K=64.

On 2026-12-04 code, RS58's K=128 took 28-38 min, below the 2026-12-03 K=64 time, so the equal-time assumption is
conservative.

This rule **under-predicts** SFA03 CA1 (68 min predicted vs 76 / 80 / 107 observed). Treat (A) as about ±30%, and
expect long sessions with many streams to come out higher.

**(B) Current code.** Fits from 2026-12-04 onward are 2-4× faster per spike than the 2026-12-03 ones. Examples:

- SFA03 PFC: 8.3M spikes in 29-34 min;
- James: 1.46M in 10 min;
- RS58 at 50 µV: 5.5M in 21 min on zephyr.

The EM is host-bound, and the speedups landed between the two dates (`2026-12-03_em-cost.md`). Least squares over the
six 2026-12-04+ K=64 fit groups gives:

- `t_K64 ≈ 0.55 min × streams + 3.85 min × training spikes (M)`, with training spikes = 0.8 × session spikes;
  residuals are within ±1.7 min;
- K=128 ≈ 1.87 × K=64, from the 2026-12-04 K=128 fits on RS58 and SFA03 CA1.

This is an extrapolation for sessions with more spikes or streams than the six fits (SC104, CH105).

Other costs:

- **Tetrodes** are host-bound in the GLM Newton solves and fall outside model (B).
- **GPU memory:** K=64 peaks were 2.7-11.4 GB, so even SC104 should fit on an A100 [I].
- **CPU per session** (from the checks2 README): FT judges about 4-7 min per judge per split on 4 cores, and two
  restricted decodes per run of about 2 min each. That is about 1-2 h on 4 cores for 2 runs × 3 folds × 2 directions
  plus judges [I].

## 2. Database refresh since 2026-12-01

The 2026-12-01 scripts were rerun with output paths changed to this folder. The run order is in `run_core.sh`: q01-q06,
q08, q13 (now `q13_diff_dec01.py`, diffing against 2026-12-01) and q14. New scripts:

- `q21_changed_sessions.py` (removed and new sessions, row counts);
- `q22_renamed_and_recent.py` (renamed copies, recent sortings);
- `c04_per_animal.py` (sessions per animal);
- an h5py fallback in `q09_position_quality.py` for Berke analysis files that pynwb cannot open (it uses
  `benchmark/extract/position_h5.py`, read-only).

All queries were small counts or key fetches. No heavy fetches; position reads covered three sessions.

What changed [Q]:

- **Hippocampal probe sessions: 368 → 364.** None are new. Four were removed: IM-1994_20261103, Jacob20250618,
  Peter20260920 and Quil20261129 (all rows gone, from Nwbfile down).
- **All probe sessions, any region:** the electrode-group table lists 1,361 → 1,358 files. The only new file is
  ST1720260908 (single electrodes, sleep). No region relabelling and no group-count change in any remaining session.
- **Processing:** no new v1 waveform features, Trodes or DLC epochs, linearizations or recordings in any hippocampal
  probe session. There are no v1 sortings after 2026-11-26.
- Note: `benchmark/extract_next/` no longer exists. It was merged into `benchmark/extract/` (see
  `extract.pre-merge-2026-12-02.tgz`), so PANEL.md's references to `extract_next` are stale.

### Per-animal view: cross-epoch and cross-day potential

Inclusion rule (`per_animal.csv`, `candidate_sessions.csv`): at least 8 hippocampus-labelled probe shanks, v1
recordings on at least 8 sort groups, and processed position. That gives 131 sessions from 37 animals [Q]. Region
labels are per probe or group, as noted in the 2026-12-01 survey. These animals have not been extracted and are
relevant to the panel:

| animal (team) | probe | sessions with position + recordings | run time / position [Q] | clusterless in DB | notes |
|---|---|---|---|---|---|
| **SC101** (ManyFlexProbes) | 6× 128c-4s, 16 CA1 shanks, 0 bad | 0707, 0708 (plus 0630, labelled hpc only) | 0707: 5 runs, 227 min, Trodes 23-28 Hz, NaN 0, moving 44-53%, p99.9 79-103 [Q 12-01]; linearized `bunny_maze_test4` | none | same team and maze as SC104/SFA03; cross-day 0707↔0708 |
| **SC104** (ManyFlexProbes) | 16 CA1 shanks | 0628 (extracted epoch 02_r1), 0630 | 0628: 4 runs, 58/34/55/49 min [Q 12-01]; 0630: 4 runs, Trodes | thresholder on 8 of 24 sort groups | **cross-epoch within 0628** (3 more runs, same recordings) and cross-day 0630 |
| **RS21** (mcoulter) | 5× 128c-4s **20-40 µm**, 12 CA1 shanks | 1016, 1017, 1018, 1020, 1021 | 1018: 5 runs × ~20 min, DLC, moving 25-46% [Q 12-01]; `rs21_fork` linearization | none | the only wide-pitch polymer candidate with good position; five days |
| **RS53** (mcoulter) | 4× 128c-4s, 12 CA1 shanks, 0 bad | 0910 | 5 runs × 21 min, DLC, moving 40-57% [Q 12-01] | none | W-track like RS58 |
| **IM-1594** (Berke) | 256-ch silicon, 32 groups × 8, 66 µm pitch; 82-99 bad channels | 0725 (+0726/27/28) | 0725: 108 min hex maze, Trodes 15/250/500 Hz, NaN 0, moving 0.56-0.58, p99.9 72-79 [Q] | `amplitude_252ch_4clusterless_1` on 53 sort groups (`default_clusterless_berke_75uV`) | many short groups: high A/B power, different layout |
| **IM-1478** (Berke) | as IM-1594; 85-100 bad | 0725 (+5 days) | 0725: 87 min hex maze, NaN 0, moving 0.54, p99.9 64 [Q] | 20 sort groups (70 µV) | six days |
| **IM-1947** (Berke) | 252-ch, 21 × 12, as IM-1871; 16-57 bad | 9 days (0401-0415) plus an `IM-1947_2` set of 6 files on overlapping dates [Q; relation unknown] | 0404: 79 min hex maze, NaN 0, moving 0.54, p99.9 59 [Q] | none | second animal for IM-1871's probe; many days |
| SC100, SC92 (ManyFlexProbes) | 12 CA1 shanks | 0529/0530/0602; 0227/0228 | Trodes, `bunny_maze_test4` | none (SC100 0519 lost its features in Nov) | fewer shanks than SC101/SC104 |
| RS64, SFA03 0902/0903/0905 | 12 / 16 CA1 shanks | features exist | RS64 0703: only epoch 1 (46 min) has processed position; SFA03 0902/03/05: RawPosition only [Q 12-01] | yes | position would have to be computed from RawPosition by us |

Teams that label probes "hippocampus" or "HF" (SC127/137/142/144/157, Toby, Lily, Vinnie) are counted as 0 CA1 shanks.
They are DLC-only, unextracted and partly high in bad channels; they are not proposed here.

## 3. Ranked generalisation panel

Selection criteria:

- every finding needs at least two sessions besides RS58 and SFA03 CA1;
- diversity across animals, labs/teams, probes (polymer 15-26 µm, Neuropixels, Berke silicon) and mazes (W-track,
  Y-maze, hex maze);
- data quality;
- extracted caches first.

1. **SC104 0628 02_r1 CA1** (extracted).
   - **Why:** a new animal; the most CA1 shanks (16); the most moving time (28 min); clean Trodes; 1,744 / 595
     accepted sorted units as an independent reference [Q 12-01]. It is the only extracted session that meets the
     ≥ 20 moving-minute rule, and it has three more run epochs in the same day for the cross-epoch finding. It shares
     team, probe and maze family with SFA03, so it tests a new animal, not a new lab.
   - **Needs:** sg17 out of both FT groups; a choice for sg12/13 (exclude, or mask 266 s on all shanks); 9 fits,
     about 6 GPU-h (B) to 16 GPU-h (A), the most expensive session. Folds are decoded over their first 300 s.
2. **IM-1871 0804 00_r1** (extracted).
   - **Why:** a different lab (Berke), probe (252-ch, 12-contact shanks), maze (open hex maze) and position system
     (250 Hz). 21 streams give a 10/11 split. It tests the channel-count claim at the low end (2-12 contacts per
     stream) and contact marginalisation on real dead contacts.
   - **Caveats:** low rates (5 Hz median at 100 µV; only 11 streams ≥ 5 Hz); 61% common-mode removal; measurable probe
     motion; only a 20-min window.
   - **Needs:** possibly exclude quiet sg1/2/20 from B; 9 fits, about 3 GPU-h.
3. **RS45 06_r3** (extracted).
   - **Why:** cheapest (2-4 GPU-h). A second mcoulter W-track animal gives a within-lab replication of every RS58
     number, and its epoch 6↔8 pair is where the cross-epoch place-field finding was made.
   - **Caveats:** only 7.9 moving minutes; 87 s of gaps; same lab and probe as RS58, so little lab diversity.
   - **Needs:** `--mask-artifact-union`; a decision on the 13,348 dead-electrode-peak rows; 9 fits. For cross-epoch at
     60 µV pca16, a benchmark-pipeline extraction of epoch 8 (about 7 min CPU per epoch in the older pipeline [Q 12-02
     report]) — but that **is an extraction, so it needs your go-ahead**.
4. **IM-1994 1103 00_r1** (extracted).
   - **Why:** Neuropixels 2.0 with 24-72-contact streams, the strongest test of "the mixture lead grows with channel
     count". High rates (488 Hz per stream at 60 µV).
   - **Caveats:** a 15-min window (9.4 moving minutes); only 4 streams per half; deep segments possibly outside CA1.
     **The session has been removed from Spyglass**, so the cache cannot be rebuilt or widened.
   - **Needs:** 9 fits, about 3-8 GPU-h.
5. **Next extraction, if a fifth session is wanted** (not extracted; only with your go-ahead, since extraction was out
   of scope here):
   - **SC101 0707**, the best quality: 16 CA1 shanks, 0 bad, 227 min Trodes, same family as SC104 so it is low
     diversity. It would be about 3 h of extraction for 16 shanks, going by SC104 CA1, which took 3 h 0 min for 16 shanks (PANEL.md run records) [I].
   - **IM-1594 0725**, for diversity: Berke 256-ch with 32 eight-contact groups, 108 min, clean position. But it has
     82 bad channels, and the probe-mixture/FT tools have never seen 8-contact groups.
   - **RS21 1018**, for a 20-40 µm-pitch polymer probe.

Not recommended for deciding scores:

- Jacob: only 3 B-capable shanks, 13% artifact time, and the session has been removed from Spyglass.
- James and SFA03 PFC: not place coding. They are already fitted, so keep them as stress tests.
- j16 and CH105: tetrodes, where the FT score has little power.

## Open items and unknowns

- Whether the IM-1994 / Jacob20250618 / Peter20260920 / Quil20261129 removals are a re-ingest in progress or permanent
  is unknown. Ask the owners: Jifu Tong; the Denisse Morales-Rodriguez team.
- The (B) cost model rests on six fit groups, all with 7-11 streams and at most 8.3M spikes. SC104 (16 streams,
  9.1M) and CH105 are extrapolations.
- "CA1" is a probe-level label. Which contacts sit in the cell layer is unknown for every session, as in the
  2026-12-01 survey.
- `IM-1947_2_*` files overlap IM-1947 dates; their relation (second probe, or re-ingest) was not checked.
- The IM-1594 sort-group count (54 unique ids for 32 groups) was not resolved; it may come from several recording
  layouts [I].

## Files

| file | content |
|---|---|
| `run_core.sh`, `run_core.out` | runs q01-q06, q08, q13, q14 |
| `q01`-`q06`, `q08`, `q14` `.py`/`.log` | 2026-12-01 scripts with the output path changed; CSVs `wf_entries*.csv`, `electrode_groups.csv`, `hpc_probe_sessions.csv`, `wf_hpc_sortgroups.csv`, `broad_sessions.csv`, `session_detail.csv`, `per_shank.csv`, `clusterless_sortgroups.csv` |
| `q13_diff_dec01.py` / `.log`, `diff_dec01.csv` | diff against 2026-12-01 |
| `q21_changed_sessions.py` / `.log`, `changed_sessions.csv` | removed and new sessions |
| `q22_renamed_and_recent.py` / `.log`, `recent_sortings.csv` | renamed-copy search, sortings since 2026-12-01 (none) |
| `q09_position_quality.py` (h5py fallback added), `run_q09.sh`, `q09_IM-*.log` | position quality for IM-1947 0404, IM-1478 0725, IM-1594 0725 |
| `c01_fit_costs.py` / `.tsv` | fit seconds, spikes and GPU memory of every pca16 probe_l10 pilot fit |
| `c02_readiness.py` / `.jsonl` | per-cache gate numbers, files present, existing fits and judges |
| `c03_cost_model.py` / `.log` | GPU cost estimates (A) and (B) |
| `c04_per_animal.py` / `.log`, `per_animal.csv`, `candidate_sessions.csv` | per-animal view |
| `c05_judge_rates.txt` | per-stream 100 µV rates (judge targets) |
