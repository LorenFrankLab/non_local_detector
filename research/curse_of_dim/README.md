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
no σ helps — it is a geometry/manifold mismatch. **Confirmed on MEArec
biophysical templates** (raw collapses; PCA and geometry features both recover at adequate
contact counts). See the canonical doc for the full, regime-by-regime picture.

## Scripts (canonical)

| Script | Purpose |
|---|---|
| `shank_mark_sweep.py` | Main experiment. Sweeps contacts-per-shank for the polymer / Neuropixels / tetrode layouts; fits feature transforms (raw / pca / whiten / physics) on encoding spikes only; decodes held-out bins; writes JSON with accuracy, calibration, mark-space NN distances, and effective KDE sample size. **`--template-npz` is REQUIRED** (the synthetic point-source model was removed — see below). `--bandwidth-sweep` adds the σ grid. **`--recording-npz <shank npz…>`** instead runs the *same* grid on MEArec recording-derived (simulated) detected marks — the full MEArec recording pipeline rather than the template-reduction path: polymer runs group into 4-shank probes, tetrode/NP runs are single-shank replicates; per-shank marks are restricted to a contiguous block of `--contacts` k. |
| `summarize_shank_mark_sweep.py` | Reduce a sweep JSON to per-condition best-over-bandwidth summaries. |
| `plot_recording_marks.py` | Visualize the MEArec recording-derived (simulated) marks for one or more recording npz: a grid of per-contact mark amplitude vs animal position (one panel per contact, ordered along the shank). Scales tetrode (4c) → polymer (32c); writes `recording_marks_<probe>.png`. Shows place-tuned units as amplitude bumps, and (polymer) that only a few of 32 contacts carry signal. |
| `plot_recording_decode.py` | Decode the `mearec_gen_recording.py` tetrode marks: fits a `ClusterlessDecoder` on held-out time (MAP RMSE ~3.7 cm; trajectory + sampling rate read from the npz), validating that MEArec recording-derived (simulated) marks are decodable. Marks themselves are rendered by `plot_recording_marks.py`. Reproducible: the generator pins MEArec's global-RNG colored-noise draw (see below). |
| `mearec_gen_dense.py` | Generate biophysical per-contact amplitude templates with MEArec on a built-in probe (e.g. Neuropixels-128, tetrode). **Run in a Python 3.11 env** (NEURON 8.2 has no py3.13 wheel; NEURON 9.0 can't compile MEArec's BBP mods). |
| `mearec_gen_polymer.py` | Generate a polymer 4-shank template set: biophysical templates on a 32-contact polymer shank, assembled into the 128c/4-shank polymer layout. Saves audit metadata (chosen units, MEArec/NEURON versions, params). **Python 3.11 env.** |
| `mearec_gen_neuropixels.py` | Generate a **geometry-consistent** Neuropixels-128 template set by registering the harness's 2-column layout as a custom MEAutility probe (the built-in MEArec NP probe is a linear column that does NOT match). **Python 3.11 env.** |
| `mearec_gen_recording.py` | **Full MEArec recording pipeline** (not just templates): biophysical templates → place-cell spike trains for a dense population → `gen_recordings` (distance-correlated + colored noise, bursting) → detect spikes with the real Frank-Lab/spyglass clusterless params (100 µV neg-peak, ±0.5 ms marks). Reproduces realistic clusterless mark structure (near-threshold blob + isolated-unit tail, correlated noise) with no hand-injected nuisances. Reproducible (deterministic per-run seed scan). Args: `<probe> <run>` — probe is `tetrode` (default), `polymer-shank` (32c linear shank), `neuropixels` (128c 2-col harness), or any MEArec built-in; `run` selects an independent replicate population (and, for polymer, an independent shank). Saves per-contact marks + each spike's peak channel. **Python 3.11 env.** |
| `plot_recording_pergroup_decode.py` | **Per-group clusterless decode of MEArec recording-derived (simulated) marks at ACTUAL probe geometries** (no pooling, no contact subsampling). Decodes each probe's actual layout as a list of conditionally-independent groups — tetrode (1×4c), polymer (4 shanks × 32c), Neuropixels (1×128c) — and reports best-over-bandwidth MAP RMSE, mean ± std over replicate populations. Each probe uses its OWN trajectory (session lengths can differ). Confirms the curse on these simulated marks: the small tetrode mark decodes (~3 cm) while the full polymer/NP per-group marks collapse to the prior. |
| `plot_real_marks_sweep.py` | Figure for the `shank_mark_sweep.py --recording-npz` results JSON: best-over-bandwidth MAP RMSE vs contacts-per-shank, one line per transform (raw / zscore / whiten / pca-k / physics). Shows raw cliff at ~10 c/shank and the transform rescue. |
| `compare_kde_gmm_curse.py` | Algorithm coverage: decodes the polymer MEArec recording-derived (simulated) marks per-group across contacts-per-shank with BOTH shipped clusterless likelihoods (`clusterless_kde_log` vs `clusterless_gmm`). The robust result is **both collapse above ~10 c/shank — the curse is algorithm-agnostic.** The below-cliff numbers are **NOT a GMM-vs-KDE verdict** and are superseded by the mechanism plan's Phase-0 rules: (i) selection is **best-over-test** (optimistic, and it favors GMM, which searches more configs than KDE — only partly mitigated by adding `waveform_std=6` to KDE's grid); (ii) these simulated marks are **~Gaussian by construction**, a best case for GMM, so any parity is near-circular. On real (non-Gaussian/heavy-tailed) data, the **prior from operator experience** (not a committed measurement here) is that GMM does not work well at any dimensionality; these simulated experiments cannot confirm or refute that — it is a hypothesis to be checked on real data per the mechanism plan. (This work surfaced + fixed a GMM non-local-decode crash and an un-exposed `reg_covar`; see the doc's "Algorithm coverage" and `docs/research/clusterless_curse_mechanism_plan.md`.) |

> **MEArec-only (2026-06-01).** The synthetic point-source amplitude model was
> removed: `make_mearec_placefield_run_data` and `shank_mark_sweep.py` now
> require a real template source (an `.npz` from the generators, a MEArec `.h5`,
> or an explicit amplitude array). The simulator layers place-field firing and a
> realistic mark-variability model on top of those templates, and the sweep can
> vary it: `--amplitude-nuisance-log-std` (diagonal gain ridge),
> `--unit-overlap` (non-separable units), `--hash-rate` / `--hash-amplitude`
> (near-threshold multiunit blob), `--max-visible-contacts` (sparse footprints).
> Templates must be geometry-consistent with the harness probe layout; the
> polymer set is, the prior Neuropixels set is not (see the doc).

## Reproduce

A real template source is REQUIRED before any sweep (the synthetic point-source
model was removed). Each set is generated in a separate Python 3.11 env, then a
sweep is run in the project env. Templates must be **geometry-consistent** with
the harness probe layout — the polymer and `mearec_gen_neuropixels.py` paths are;
`mearec_gen_dense.py` on the built-in MEArec `Neuropixels-128` is NOT (linear
probe ≠ the harness 2-column layout) and is kept only for the tetrode marks set.

```bash
# Real polymer 4-shank templates, then a polymer MEArec-template sweep
uv run --no-project --python 3.11 \
    --with "NEURON<9" --with MEArec --with LFPy --with MEAutility --with pyyaml \
    --with numpy python research/curse_of_dim/mearec_gen_polymer.py 8 6
uv run python research/curse_of_dim/shank_mark_sweep.py \
    --template-npz research/curse_of_dim/_cache/templates_polymer_4s.npz \
    --bandwidth-sweep --n-units-per-shank 4 --n-runs 4 --decode-stride 10 \
    --condition polymer_4x8 --condition polymer_4x16 --condition polymer_4x32 \
    --output research/curse_of_dim/_results_mearec_polymer.json
uv run python research/curse_of_dim/summarize_shank_mark_sweep.py \
    research/curse_of_dim/_results_mearec_polymer.json

# Realism hypothesis test (3 arms; reproduces the doc's "Realism hypothesis test"
# table). Each arm: D in {8,16,32}, seeds 7-9, best-over-bandwidth.
COND="--condition polymer_4x8 --condition polymer_4x16 --condition polymer_4x32"
BASE="--template-npz research/curse_of_dim/_cache/templates_polymer_4s.npz \
    --bandwidth-sweep --seeds 7,8,9 --n-runs 2 --decode-stride 20 --n-units-per-shank 4"
# (run each line as ONE command with $COND and $BASE expanded literally)
# Arm 1 clean:
uv run python research/curse_of_dim/shank_mark_sweep.py $BASE $COND \
    --output research/curse_of_dim/_results_hyp_clean.json
# Arm 2 gain-ridge only:
uv run python research/curse_of_dim/shank_mark_sweep.py $BASE $COND \
    --amplitude-nuisance-log-std 0.6 \
    --output research/curse_of_dim/_results_hyp_gain.json
# Arm 3 all-realistic:
uv run python research/curse_of_dim/shank_mark_sweep.py $BASE $COND \
    --amplitude-nuisance-log-std 0.6 --unit-overlap 0.5 --hash-rate 30 \
    --hash-amplitude 40 --max-visible-contacts 3 --place-soma-coupling shuffled \
    --output research/curse_of_dim/_results_hyp_realistic.json

# Geometry-consistent Neuropixels templates (Python 3.11 env), then an NP sweep
uv run --no-project --python 3.11 \
    --with "NEURON<9" --with MEArec --with LFPy --with MEAutility --with pyyaml \
    --with numpy python research/curse_of_dim/mearec_gen_neuropixels.py 10
uv run python research/curse_of_dim/shank_mark_sweep.py \
    --template-npz research/curse_of_dim/_cache/templates_neuropixels_harness.npz \
    --bandwidth-sweep --seeds 7,8,9 --n-runs 2 --decode-stride 20 --n-units-per-shank 8 \
    --condition neuropixels_1x8 --condition neuropixels_1x16 --condition neuropixels_1x32 \
    --condition neuropixels_1x64 --condition neuropixels_1x128 \
    --output research/curse_of_dim/_results_np_mearec_clean.json


# Full-recording marks (Python 3.11 env), then plot + decode them.
# _cache/ is git-ignored, so the npz must be regenerated on a clean checkout
# before plot_recording_decode.py can run.
uv run --no-project --python 3.11 \
    --with "NEURON<9" --with MEArec --with LFPy --with MEAutility \
    --with neo --with quantities --with scipy --with numpy \
    python research/curse_of_dim/mearec_gen_recording.py
uv run python research/curse_of_dim/plot_recording_marks.py \
    research/curse_of_dim/_cache/recording_marks_tetrode_r0.npz
uv run python research/curse_of_dim/plot_recording_decode.py

# Per-group decode at ACTUAL probe geometries (no pooling). Generate the
# recording-derived (simulated) marks with independent populations (Python 3.11 env): tetrode runs 0-2
# (replicate probes), polymer runs 0-3 (4 conditionally-independent shanks = one
# probe), NP runs 0-2 (replicate probes). NEURON templates are cached per probe,
# so only run 0 of each probe pays the template cost. Run this generator line
# once per (probe, run), with the flags spelled out literally each time (a shell
# var holding "NEURON<9" mangles the < into a redirect):
uv run --no-project --python 3.11 \
    --with "NEURON<9" --with MEArec --with LFPy --with MEAutility --with pyyaml \
    --with neo --with quantities --with scipy --with numpy \
    python research/curse_of_dim/mearec_gen_recording.py polymer-shank 0
#   ... repeat for: tetrode 0..2, polymer-shank 0..3, neuropixels 0..2
uv run python research/curse_of_dim/plot_recording_pergroup_decode.py \
    research/curse_of_dim/_cache/recording_marks_tetrode_r*.npz \
    research/curse_of_dim/_cache/recording_marks_polymer_shank_r*.npz \
    research/curse_of_dim/_cache/recording_marks_neuropixels_r*.npz

# Comprehensive contacts x bandwidth x transform grid on the MEArec recording-derived (simulated) marks, through
# the canonical shank_mark_sweep harness (raw collapses at ~10 c/shank;
# zscore/whiten/pca/physics rescue; pca-8/physics most robust).
uv run python research/curse_of_dim/shank_mark_sweep.py \
    --recording-npz research/curse_of_dim/_cache/recording_marks_polymer_shank_r0.npz \
        research/curse_of_dim/_cache/recording_marks_polymer_shank_r1.npz \
        research/curse_of_dim/_cache/recording_marks_polymer_shank_r2.npz \
        research/curse_of_dim/_cache/recording_marks_polymer_shank_r3.npz \
    --bandwidth-sweep --contacts 2,4,6,8,10,12,14,16,20,24,28,32 \
    --output research/curse_of_dim/_results_real_marks_polymer.json
uv run python research/curse_of_dim/summarize_shank_mark_sweep.py \
    research/curse_of_dim/_results_real_marks_polymer.json
```

## Notes

- `_results_*.json`, `_summary_*.json`, and `_cache/` are **git-ignored**
  (regenerable via the commands above and in the doc).
- The earlier pre-shank "pooled-electrode" harness (`physics_sim.py`,
  `run_sweep.py`, `_grouped_experiment.py`, …) established the mechanism and was
  removed once superseded by the shank-aware path; retrieve it from git history
  (commit `8cea41b`) if needed. Its results are preserved in the doc appendix.
