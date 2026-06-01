# Clusterless KDE — contact-dimensionality investigation

Reproducible harness behind the question: *does the clusterless KDE likelihood
break down as the number of recording contacts grows, and how do we fix it?*

Findings, hypothesis tree, and the dated research log live in
[`docs/research/clusterless_kde_contact_dimensionality.md`](../../docs/research/clusterless_kde_contact_dimensionality.md)
(single source of truth). The underlying simulator is the package code in
`src/non_local_detector/simulate/` (`probe_layouts.py`,
`mearec_placefield_simulation.py`).

## Headline result

The raw-amplitude KDE collapses to the spatial prior once a single electrode's
mark dimensionality grows (D≥16 here). Modeling contacts as small **per-shank /
per-group conditionally-independent** marks (each spike routed to its peak group)
avoids it: a single 128-D pooled mark collapses, while 32 independent 4-D marks
decode at ~3 cm RMSE. Bandwidth tuning rescues only small marks (D≤8); above that
no σ helps — it is a geometry/manifold mismatch. **Confirmed on real MEArec
templates** (raw collapses; PCA and geometry features both recover at adequate
contact counts). See the canonical doc for the full, regime-by-regime picture.

## Scripts (canonical)

| Script | Purpose |
|---|---|
| `shank_mark_sweep.py` | Main experiment. Sweeps contacts-per-shank for the polymer / Neuropixels / tetrode layouts on the package shank-mark simulator; fits feature transforms (raw / pca / whiten / physics) on encoding spikes only; decodes held-out bins; writes JSON with accuracy, calibration, mark-space NN distances, and effective KDE sample size. `--bandwidth-sweep` adds the σ grid. |
| `summarize_shank_mark_sweep.py` | Reduce a sweep JSON to per-condition best-over-bandwidth summaries. |
| `mearec_gen_dense.py` | Generate biophysical per-contact amplitude templates with MEArec on a built-in probe (e.g. Neuropixels-128). **Run in a Python 3.11 env** (NEURON 8.2 has no py3.13 wheel; NEURON 9.0 can't compile MEArec's BBP mods). |
| `mearec_gen_polymer.py` | Generate a real polymer 4-shank template set: biophysical templates on a 32-contact polymer shank, assembled into the 128c/4-shank polymer layout. Saves audit metadata (chosen units, MEArec/NEURON versions, params). **Python 3.11 env.** |

## Reproduce

```bash
# Full shank-independent bandwidth sweep
uv run python research/curse_of_dim/shank_mark_sweep.py \
    --bandwidth-sweep --n-runs 6 --n-units-per-shank 4 --decode-stride 8 \
    --output research/curse_of_dim/_results_shank_mark_sweep_full_bandwidth.json
uv run python research/curse_of_dim/summarize_shank_mark_sweep.py \
    research/curse_of_dim/_results_shank_mark_sweep_full_bandwidth.json

# Biophysical templates (separate Python 3.11 env)
uv run --no-project --python 3.11 \
    --with "NEURON<9" --with MEArec --with LFPy --with MEAutility --with numpy \
    python research/curse_of_dim/mearec_gen_dense.py Neuropixels-128 13 8

# Real polymer 4-shank templates, then a polymer MEArec-template sweep
uv run --no-project --python 3.11 \
    --with "NEURON<9" --with MEArec --with LFPy --with MEAutility --with pyyaml \
    --with numpy python research/curse_of_dim/mearec_gen_polymer.py 6 4
uv run python research/curse_of_dim/shank_mark_sweep.py \
    --template-npz research/curse_of_dim/_cache/templates_polymer_4s.npz \
    --bandwidth-sweep --n-units-per-shank 4 --n-runs 4 --decode-stride 10 \
    --condition polymer_4x8 --condition polymer_4x16 --condition polymer_4x32 \
    --output research/curse_of_dim/_results_mearec_polymer.json
```

## Notes

- `_results_*.json`, `_summary_*.json`, and `_cache/` are **git-ignored**
  (regenerable via the commands above and in the doc).
- The earlier pre-shank "pooled-electrode" harness (`physics_sim.py`,
  `run_sweep.py`, `_grouped_experiment.py`, …) established the mechanism and was
  removed once superseded by the shank-aware path; retrieve it from git history
  (commit `8cea41b`) if needed. Its results are preserved in the doc appendix.
