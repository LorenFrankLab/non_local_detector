# Appendix — Data, hosts and references

[← back to PLAN.md](PLAN.md)

## GPU hosts

- `ssh breeze` / `ssh zephyr`: each has 10× NVIDIA A100 80 GB PCIe and 96
  cores, and both are shared. Run
  `nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv` and
  pin a free GPU with `CUDA_VISIBLE_DEVICES`. On 2026-10-16, GPUs 0 and 4 were
  about 61 GB in use and 3 and 5 were busy.
- `/cumulus/edeno` is shared between the hosts. The repo checkout at
  `/cumulus/edeno/non_local_detector` has a `.venv` (JAX 0.9.0, CUDA 12
  wheels; uv at `~/.local/bin/uv`). That checkout is on an old branch, so do
  not switch it. Use `git worktree add /tmp/<name> <ref>` from it, as earlier
  GPU runs did.
- Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` for memory measurements, as in
  `docs/performance_artifacts/em/real-track/README.md`.

## Real data

Location on breeze: `/cumulus/edeno/non_local_paper/notebooks/`.

Checked 2026-10-16.

| Session | Files | Notes |
|---|---|---|
| `j1620210710_02_r1` (spatial bandit, 3-patch "spider" maze, 6 ports, 6.5 cm hallways) | `_position_info.pkl` (709,321 rows), `_HPC_spike_times.pkl`, `_track_graph.pkl`, `_linear_edge_order.pkl`, `_linear_edge_spacing.pkl` | Position columns: `head_position_x/y`, `head_orientation`, `head_velocity_x/y`, `head_speed`, `linear_position`, `track_segment_id`, `projected_x/y_position`, `patch_id`. 305 sorted CA1 units (per the EM real-track README). |
| `Jaq_03_16` (W-track) | `_position_info2.pkl` (452,325 rows, index `time`), `_sorted_spike_times.pkl`, `_clusterless_spike_times.pkl`, `_clusterless_spike_waveform_features.pkl`, `_environment.pkl` | DeepLabCut keypoints. Use `forelimb_mid_x/y` as 2-D position and `body_dir` as heading. `linear_position`, `track_segment_id` and `arm_name` are also present. **`_environment.pkl` needs the retired `replay_trajectory_classification` package to unpickle, so fit a fresh `Environment` from position instead.** |

More bandit sessions: `/cumulus/edeno/state-space-playground/cache/sessions/`
holds `j1620210710_{02..14}_r{1..7}_sortedHPC.pkl` and one clusterless
pickle (`02_r1`). These are run epochs only, with no sleep. Each cached
session is a dict whose keys (checked 2026-10-16 on `02_r1_sortedHPC`)
include `position_info`, `spike_times`, `track_graph`, `linear_edge_order`,
`linear_edge_spacing`, `theta_phase`, `theta_power`, `theta_filtered_lfp`,
`ripple_times`, `hse_times`, `multiunit_firing_rate`, `trials`,
`well_visits`, `task_variables` and `spike_waveform_features`. Theta comes
from the playground's `get_theta` (`data_loaders/lfp.py:80`, Spyglass
`theta_5_11` band). **The Jaq pickles have no theta.** Load them through that project:
`uv run --project /cumulus/edeno/state-space-playground ...`, calling
`pick_free_gpu()` first. Its `CLAUDE.md` documents the session dict and notes
the project defaults to float64. Task description: Comrie et al. (2024),
bioRxiv, doi:10.1101/2024.09.23.613567.

Phase 3 exports derived geometry (bin centres, interior masks, paths) to
`/cumulus/edeno/non_local_detector_artifacts/momentum/`. Do not check data
into the repo.

## References

These motivate the scientific questions. Verify each with
`scientific-reference-checker` before citing it in docs or the report.

- Denovellis et al. 2021, eLife, "Hippocampal replay of experience at
  real-world speeds": the base detector model.
- Stella, Baracskay, O'Neill & Csicsvari 2019, Neuron 102:450-461: diffusion
  dynamics in sleep reactivation. Verified 2026-10-16.
- Krause & Drugowitsch, "A large majority of awake hippocampal sharp-wave
  ripples feature spatial trajectories with momentum": bioRxiv
  10.1101/2021.05.13.444067 verified 2026-10-16; the journal version is
  **not verified**.
- Gupta, van der Meer, Touretzky & Redish 2012, Nature Neuroscience
  15:1032-1039, "Segmentation of spatial experience by hippocampal theta
  sequences": theta-sequence paths extend further ahead at higher speed and
  during acceleration. Verified 2026-10-16.
- Kay et al. 2020, Cell 180(3):552-567, "Constant sub-second cycling between
  representations of possible futures in the hippocampus": 8 Hz alternation
  between upcoming paths on a W-track. Verified 2026-10-16.
- Berners-Lee et al. 2022, Neuron: slow-gamma hover-and-jump dynamics within
  replay. Known only from a search summary; the paper was not read.
- Comrie et al. 2024, bioRxiv 10.1101/2024.09.23.613567: the spatial bandit
  task and representations of alternatives (source of the task description).
- Foster & Wilson 2006 (reverse replay); Diba & Buzsáki 2007 (forward and
  reverse); Pfeiffer & Foster 2013 (goal-directed open-field trajectories);
  Pfeiffer & Foster 2015 (discrete steps in replay; citation confirmed,
  content not read); Gupta et al. 2010 (never-experienced trajectories);
  Ambrose et al. 2016 (reward and reverse replay). Not verified in this
  session.
