# i-surveyed-the-pfc-probe-sessions-and-wrote-the-ranked-s-f492

Agent report recovered from the session transcript (agent `af492122f2924b6ed`). 1 message(s), 2026-12-02 04:06 to 2026-12-02 04:06 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-02 04:06 UTC)**

I surveyed the PFC probe sessions and wrote the ranked shortlist to `/cumulus/edeno/lowocc/dbsurvey/2026-12-01/pfc/SURVEY_PFC.md`. The hippocampal survey's files were not modified. Everything was read-only on breeze: no Spyglass writes, no commits or pushes, and no credentials printed.

**PFC region names (electrode-level, probe electrodes), counted as PFC**
- Left mPFC (45 sessions), PFC (41), Cingulate region (CgR) (32), Right mPFC (28), Cingulate cortex (Cg) (6), PFC anterior (3), PFC posterior (3), prefrontal cortex (2), mPFC (1), leftmPFC (1), Mediofrontal cortex (MFC) (1).
- That is 132 sessions with PFC-labelled probe contacts.
- Excluded: Orbitofrontal (OFC/Orb), generic "cortex" / "cerebral cortex (cx)" (200+ sessions, can't be assigned to PFC), retrosplenial, PPC, V1.
- The labelling follows the team. ManyFlexProbes sessions (SC10x, SFA03, RS64) use "Cingulate region (CgR)", the Denisse Morales-Rodriguez team uses "Left/Right mPFC", and the Sharon Chiang SC7x–SC15x sessions use "PFC".

**Ranked shortlist**
All five have 256 good PFC contacts (8 shanks × 32, probe `128c-4s8mm6cm-20um-40um-sl`) plus simultaneous CA1.

| # | Session | Experimenter / team | PFC / CA1 contacts | Position on run epochs | Existing PFC data | PFC units (total / accept) | Usable |
|---|---|---|---|---|---|---|---|
| 1 | **SFA0320260904** | Sieun Jung / ManyFlexProbes | 256 / 512 (507 good) | Trodes, 4 runs, 200 min; NaN ≤0.6%, p99.9 ≤87, none above 100 cm/s; no track graph | Recording on all 8 sort groups; clusterless plus `amplitude_probe` features on all 8; waveform-feature group `PFC_group_amplitude_probe` (8) | 391 / 103 | Now, read-only |
| 2 | **SC10420250628** | Donghoon Shin / ManyFlexProbes | 256 / 512 (0 bad) | Trodes, 4 runs, 195 min; NaN 0, p99.9 ≤88; linearized on `bunny_maze_test4` | Recordings 8/8; features on 4 of 8 sort groups | 1150 / 570 | 4 shanks now; extract the other 4 |
| 3 | SC10120250707 | Donghoon Shin / ManyFlexProbes | 256 / 512 | Trodes, 5 runs, 227 min; NaN 0, p99.9 ≤103 | Recordings 8/8; no features | 678 / 339 | Extract |
| 4 | SC10020250530 (siblings 0529, 0602) | Donghoon Shin / ManyFlexProbes | 256 / 384 | Trodes, 5 runs, 167 min; NaN 0, p99.9 ≤92 | Recordings 8/8; no features | 443 / 173 | Extract |
| 5 | James20260914 (alt Marcus20260801) | Denisse Morales-Rodriguez / same | 256 mPFC / 256 CA1 | DLC fork maze, 5 runs, 99 min; NaN ≤0.1%, p99.9 ≤60 | Recordings 8/8 over raw valid times (restrict to run epochs); no features | 2149 / 125 | Extract |

- **Session 4:** 0529 has 222 min but p99.9 up to 207 cm/s, so it has tracking jumps to filter. 0602 has only 2 runs.
- **Session 5:** Marcus 0801 has 141 min of DLC with NaN up to 7.4%. This pair is a different team, animal and maze, so it tests generalization beyond SC10x.
- **Honourable mentions:**
  - SC10420250630: 121 min of Trodes.
  - SC9220250227: only 4 PFC shanks, 237 min.
  - RS6420260703: only 4 PFC shanks, one 46-min epoch, features on all 4.
  - Peter20260920: DLC fork maze.
- **Not checked:** I did not quality-check position for the Sharon Chiang SC12x–SC15x sessions, which are mostly DLC. Several have 46–154 bad channels.

**Usable now vs needs extraction**
- **Usable now, read-only:** SFA0904 (all 8 PFC sort groups, plus 16 hippocampal ones) and SC104 0628 (4 of 8 PFC sort groups).
- **Needs our own amplitude extraction from existing recordings:** everything else. No ranked session needs raw NWB preprocessing: every PFC sort group has a populated recording row.

**Uncertain**
- **Recording files not opened:** I checked recordings as populated `SpikeSortingRecording` rows, not by opening the files.
- **Features not spot-checked:** I did not check PFC feature rates, NaNs or dimensions (the q19 equivalent). SFA0904's CA1 features were checked in the hippocampal survey, not its PFC ones.
- **Unit counts:** "accept" is a strict lower bound, since curation labels are incomplete in some sessions, and the total is an upper bound. For James and Marcus I quote accept only, because the clean-unit count was inflated by label handling.
- **PFC spatial coding:** I did not measure whether PFC units carry position information. I expect weaker coding than CA1, but that is an inference.
- **Region labels:** they are per probe or group, so I did not verify the contacts sit in cortex.
- **Probe geometry:** the "20um-40um" is the probe-type name only. I did not check the geometry.
- **SC104 0628 DLC rows:** the two extra DLC rows (p99.9 243 cm/s) are ignored in favour of Trodes.
- **Sort-group rule:** a sort group counts as PFC when more than half its channels are PFC-labelled.

The reproduction scripts and logs are in the same `pfc/` directory:
- `q20_pfc_regions.py`
- `q21_pfc_session_detail.py`
- `run_q09_pfc.sh`
- `q22_pfc_sorted_units.py`

The CSVs are `pfc_region_counts.csv`, `pfc_session_detail.csv` (all 132 sessions), `pfc_sortgroups.csv`, `pfc_sorted_units.csv` and `pos_quality_*.csv`.
