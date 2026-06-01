# Clusterless KDE Contact Dimensionality Notes

**Started:** 2026-05-31  
**Status:** shank-independent simulator and first full bandwidth sweep complete  
**Principle:** keep claims tied to measurements or mark them as hypotheses.

## Current Evidence

- Confirmed in the likelihood implementation that mark KDE cost and density
  normalization scale with feature dimension. This supports testing a
  curse-of-dimensionality mechanism, but it does not by itself prove decoding
  degradation.
- A prior `uv` probe reported median effective KDE sample size at 1,000 marks
  falling from about 593 in 2D to 15 in 16D and 4 in 32D. Treat this as
  preliminary evidence until reproduced by a checked-in experiment.
- The first checked-in simulator step is now deterministic and ground-truth
  based: shank IDs, unit IDs, place-field centers, soma positions, template
  amplitudes, clean marks, noisy marks, and true spike positions are retained.
- Comparison with `research/curse_of_dim/_results_physics_sweep.json` supports
  H1/H3 in the idealized single-probe control: raw marks decode well at 4
  contacts, then collapse by 8 contacts and remain poor through 64 contacts;
  PCA-3 remains accurate and improves slightly as contacts increase. The naive
  whitening arm collapses too, so whitening should be treated as bandwidth-
  sensitive rather than automatically curative.
- Full shank-independent bandwidth sweep artifact:
  `research/curse_of_dim/_results_shank_mark_sweep_full_bandwidth.json`,
  summarized in
  `research/curse_of_dim/_summary_shank_mark_sweep_full_bandwidth.json`.
  Command:
  `uv run python research/curse_of_dim/shank_mark_sweep.py --bandwidth-sweep --n-runs 6 --n-units-per-shank 4 --decode-stride 8 --output research/curse_of_dim/_results_shank_mark_sweep_full_bandwidth.json`.
  In this run, raw marks can be rescued at 8 contacts per shank with smaller
  bandwidths, but collapse remains after bandwidth tuning at 16+ contacts for
  both polymer and Neuropixels-style layouts.
- Best-over-bandwidth raw results from the full shank-independent sweep:
  polymer 4x8 has MAP RMSE 3.93 cm at `waveform_std=6`, but polymer 4x16 and
  4x32 both have MAP RMSE 60.84 cm even at their best tested raw bandwidth.
  Neuropixels 1x8 has MAP RMSE 5.11 cm at `waveform_std=6`, while 1x16,
  1x32, 1x64, and 1x128 all remain at 60.84 cm best raw MAP RMSE.
- Low-dimensional transforms remain strong in the same full sweep. Neuropixels
  PCA/physics summaries are near 4 cm MAP RMSE through 128 contacts. Polymer
  PCA-8 is near 4.1 cm at 16 contacts and 4.5 cm at 32 contacts. This supports
  a low-dimensional contact-geometry manifold interpretation.
- Z-scoring and whitening alone are not reliable cures at high contact counts:
  they help at moderate dimensions, but the best zscore/whiten rows still
  collapse for Neuropixels 32+ and for polymer 32 in this seed.
- Seed-replicated stress sweep artifact:
  `research/curse_of_dim/_results_shank_mark_seed_replicates.json`, summarized
  in `research/curse_of_dim/_summary_shank_mark_seed_replicates.json`.
  Command:
  `uv run python research/curse_of_dim/shank_mark_sweep.py --bandwidth-sweep --condition polymer_4x8 --condition polymer_4x16 --condition neuropixels_1x8 --condition neuropixels_1x64 --seeds 7,17,29 --n-runs 4 --n-units-per-shank 4 --decode-stride 12 --output research/curse_of_dim/_results_shank_mark_seed_replicates.json`.
  This replicated the main pattern: raw polymer 4x8 remains accurate after
  bandwidth tuning (3.60 +/- 0.08 cm MAP RMSE), but raw polymer 4x16 collapses
  (64.42 +/- 2.04 cm). Raw Neuropixels 1x8 is accurate after bandwidth tuning
  (3.19 +/- 0.07 cm), while raw Neuropixels 1x64 collapses
  (70.31 +/- 12.10 cm).
- In the seed-replicated stress sweep, PCA and physics features stayed at the
  low-error floor in the high-dimensional conditions. Polymer 4x16 PCA/physics
  were about 3.6 cm MAP RMSE; Neuropixels 1x64 PCA/physics were about
  3.2-3.3 cm MAP RMSE.
- Domain constraint from polymer recordings: spikes usually appear on only
  about 1-3 contacts, with exact spread likely depending on probe type and
  contact spacing. This makes the current point-source simulator optimistic for
  PCA, because it can create smooth low-dimensional amplitude structure across
  many contacts. Real high-contact marks may instead be sparse: a few
  informative contacts plus many near-noise dimensions.
- Quick clean-template visibility diagnostic for current polymer simulator
  (`seed=7`, `n_units_per_shank=4`, `contact_noise_std=5`): at 8 contacts per
  shank, median contacts above 15 amplitude units is 1; at 16 contacts per
  shank, median is 2; at 32 contacts per shank, median is 4. So the simulator
  already produces locality at 8/16 contacts, but it does not enforce a hard
  1-3 visible-contact limit and 32-contact marks have a longer smooth tail.

## Hypothesis Tree

- H1: KDE degradation is mainly a high-dimensional mark-space sampling problem.
  Confidence 0.88. Evidence: effective-sample-size probes, KDE scaling facts,
  default-bandwidth decode collapse, the full shank-independent bandwidth
  sweep, and the three-seed stress sweep where raw 16/64-contact marks still
  collapse after bandwidth tuning. Calibration update: the 8-contact cases
  recover with smaller bandwidths, so the problem is not dimension alone.
- H1a: Bandwidth miscalibration is a major driver of apparent raw-mark failure.
  Confidence 0.78. Evidence: in `polymer_4x8`, raw `waveform_std=24` gives MAP
  RMSE about 81 cm in the quick sweep, while raw `waveform_std=6` gives about
  4.8 cm in the targeted bandwidth sweep, 3.93 cm in the full sweep, and
  3.60 +/- 0.08 cm in the seed-replicated stress sweep. The confidence is not
  higher because bandwidth tuning does not rescue raw 16+ contact marks.
- H2: Treating shanks as conditionally independent streams should scale better
  than pooling all contacts into a single probe-wide mark. Confidence 0.70.
  Evidence is structural/model-based; needs a pooled-contact control.
- H3: PCA should recover performance when added contacts are correlated or
  low-information dimensions. Confidence 0.72. Evidence: the cached idealized
  sweep keeps PCA-3 near 3-4 cm MAP error while raw 8+ contact marks collapse;
  the full shank-independent sweep keeps Neuropixels PCA variants near 4 cm
  through 128 contacts and polymer PCA-8 near 4.5 cm at 32 contacts. The
  seed-replicated stress sweep keeps PCA near 3.2-3.6 cm in the same conditions
  where raw marks are 64-70 cm. Calibration update: empirical polymer spikes
  are usually visible on only 1-3 contacts, and prior experience has not shown
  PCA reliably working. The current simulator may be giving PCA an easier
  correlated-signal regime than real polymer data.
- H3a: PCA fails in practice when the dominant covariance reflects sparse
  active-contact identity, noise floor, amplitude scale, or probe geometry
  rather than position-informative mark structure. Confidence 0.68. Evidence:
  user/domain report that PCA has typically not worked and that polymer spikes
  are localized to 1-3 contacts; needs a sparse-contact simulator ablation.
- H3b: Whitening can recover performance if bandwidth is chosen after
  transformation. Confidence 0.45. Evidence: targeted shank-mark
  `polymer_4x8` whitening performs well near `waveform_std=0.5` and moderate
  dimensions can work, but the full bandwidth sweep still collapses for
  Neuropixels 32+ and polymer 32. The seed-replicated sweep shows whitening can
  rescue polymer 4x16 but not Neuropixels 1x64.
- H4: Contact-position-aware summaries should help because extracellular
  amplitude patterns are geometry constrained. Confidence 0.82. Evidence:
  physics features stay near 4 cm MAP RMSE for Neuropixels 64/128 where raw,
  zscore, and whiten collapse. In the seed-replicated stress sweep, physics
  features stay near 3.2 cm for Neuropixels 1x64 and 3.6 cm for polymer 4x16.

## Implementation Notes

- `probe_layouts.py` defines tetrode, polymer, and Neuropixels-style layouts
  with shank grouping, per-shank subsampling, lazy `probeinterface` export, and
  dependency-light MEAutility dictionary export.
- `mearec_placefield_simulation.py` reuses the existing 1D trajectory and
  Gaussian place-field Poisson spike generation, while generating per-shank
  amplitude marks from a point-source extracellular approximation.
- The simulator returns one `spike_times` and one `spike_waveform_features`
  array per shank. Each mark vector contains all selected contacts on that
  shank, which matches the first dimensionality-sweep design.
- Current amplitude generation uses a smooth point-source decay. Next simulator
  revision should support a locality/noise-floor model where each spike has
  measurable signal on only the nearest 1-3 contacts for polymer-like spacing.
  This should be treated as a required realism check before trusting PCA. The
  current simulator is already near this regime for 8/16 polymer contacts by a
  3-sigma noise threshold, but not for 32 contacts and not after considering
  that all contact amplitudes are still passed to the decoder as continuous
  noisy features.
- MEArec remains optional. Template amplitude loading uses lazy imports so
  ordinary tests can run without MEArec/probeinterface installed. Opt-in runs
  should use `uv run --with MEArec --with probeinterface ...`.
- MEArec template amplitudes can be supplied directly as per-shank arrays, or
  loaded from a MEArec `.h5` recording and split into shank blocks with the
  checked-in helper. Full NEURON/LFPy template generation is intentionally not
  part of normal tests.
- Compared with `research/curse_of_dim`, the production simulator is more
  decoder-contract complete (`edges`, `bin_widths`, fitted `Environment`) and
  implements the planned per-shank independence. The research simulator remains
  useful as a pooled-contact adversarial control.
- Feature transforms are now train-mask-aware so PCA/whitening can be fit on
  encoding spikes only, matching the research harness and avoiding leakage into
  held-out decode intervals.
- RNG streams are split across setup, Poisson spike generation, spike-size
  jitter, and contact noise. This is required for contact-dimensionality sweeps:
  otherwise changing contact count changes how many random noise samples are
  consumed and can accidentally change later spike trains.
- `research/curse_of_dim/shank_mark_sweep.py` now runs the production simulator
  through `ClusterlessDecoder`, writes JSON records, and reports decode error,
  posterior entropy/coverage, true-position log posterior, mark nearest-neighbor
  distance, and effective KDE sample size. Smoke run command:
  `uv run python research/curse_of_dim/shank_mark_sweep.py --quick --n-runs 1 --n-units-per-shank 2 --decode-stride 40 --output /private/tmp/shank_mark_sweep_smoke.json`.
- `shank_mark_sweep.py` supports `--seeds 7,17,29` for explicit random-seed
  replicates. `summarize_shank_mark_sweep.py` aggregates seed replicates before
  selecting the best bandwidth per transform family and reports MAP RMSE
  standard deviations.
- First quick production-simulator artifact:
  `research/curse_of_dim/_results_shank_mark_sweep_quick.json`. Command:
  `uv run python research/curse_of_dim/shank_mark_sweep.py --quick --n-runs 2 --n-units-per-shank 3 --decode-stride 20 --output research/curse_of_dim/_results_shank_mark_sweep_quick.json`.
  Preliminary pattern: raw 8-contact marks collapse in this setup
  (polymer 4x8 and Neuropixels 1x8 MAP RMSE about 81 cm), while zscore,
  whitening, PCA, and physics-summary variants remain near 5-7 cm MAP RMSE.
  Treat this as a smoke-plus-signal result, not a final estimate, because
  `n_runs=2` is still small.
- Targeted bandwidth artifact:
  `research/curse_of_dim/_results_shank_mark_bandwidth_polymer_4x8.json` and
  summary `research/curse_of_dim/_summary_shank_mark_bandwidth_polymer_4x8.json`.
  Command:
  `uv run python research/curse_of_dim/shank_mark_sweep.py --quick --condition polymer_4x8 --bandwidth-sweep --n-runs 2 --n-units-per-shank 3 --decode-stride 20 --output research/curse_of_dim/_results_shank_mark_bandwidth_polymer_4x8.json`.
  Best quick results: raw `waveform_std=6` MAP RMSE about 4.8 cm; whiten
  `waveform_std=0.5` about 4.4 cm; physics `waveform_std=0.25` about 4.7 cm.
  This strongly supports doing bandwidth selection before judging feature
  methods.
- Full shank-independent bandwidth artifact:
  `research/curse_of_dim/_results_shank_mark_sweep_full_bandwidth.json` and
  summary `research/curse_of_dim/_summary_shank_mark_sweep_full_bandwidth.json`.
  This is the first complete planned contact grid with conditionally independent
  shanks. It uses a single simulator seed and six back-and-forth track
  traversals, so it is stronger than the smoke runs but still not a replicated
  uncertainty estimate.
- Seed-replicated stress artifact:
  `research/curse_of_dim/_results_shank_mark_seed_replicates.json` and summary
  `research/curse_of_dim/_summary_shank_mark_seed_replicates.json`. This is not
  the full contact grid, but it directly probes the 8-contact rescue and the
  high-dimensional 16/64-contact failures across seeds.

## Comparison With `research/curse_of_dim`

- `physics_sim.py` provides a pooled-contact idealized control: one decoder
  stream contains all contacts. `mearec_placefield_simulation.py` uses the same
  point-source amplitude idea but returns one stream per shank, which is the
  planned conditionally independent setup.
- `run_sweep.py` has first-pass decoder evidence. In
  `_results_physics_sweep.json`, raw marks have MAP RMSE 3.83 at 4 contacts but
  106.67 at 8/16/32/64 contacts. PCA-3 has MAP RMSE 4.03 at 4 contacts and
  improves to 2.88 by 64 contacts. Naive whitening remains at 106.67 for 8+
  contacts.
- `experiment.py` correctly fits feature transforms on training spikes only.
  The checked-in transform helper now supports the same train-mask discipline.
- `mearec_templates.py` contains exploratory MEArec template-generation and
  cache code with `VERIFY` notes. The production path currently supports
  dependency-light geometry export plus loading/splitting existing MEArec
  templates; full NEURON/LFPy generation should remain opt-in until separately
  validated.
- The smoke scripts document MEArec setup hazards: custom MEAutility probe
  registration failed once, built-in probes avoid that path, and NEURON
  mechanism compilation may require copying model directories rather than using
  symlinks.

## Planned Experiments

- Baselines: existing analytic tetrode simulator, MEArec-style tetrode layout,
  and an oracle sorted-unit decoder based on planted unit IDs.
- Contact sweeps: polymer 4 shanks x 4/8/16/32 contacts and Neuropixels-style
  1 shank x 8/16/32/64/128 contacts, holding unit count and place fields fixed
  where possible.
- Feature methods: raw amplitudes, z-scored amplitudes, PCA to 2/4/8
  dimensions per shank, physics summaries, sparse/top-k contact features, and
  active-contact masks.
- Metrics: median and 90th percentile decode error, posterior entropy, HPD
  coverage, true-position log likelihood, KDE effective sample size, nearest
  neighbor distances in mark space, runtime, and memory.
- Immediate next implementation step: add an encoding-only bandwidth-selection
  rule, then rerun the seed-replicated stress sweep using selected rather than
  oracle best-over-bandwidth values. Candidate criteria: held-out mark
  likelihood on encoding spikes, held-out one-step decode likelihood inside the
  training interval, or nested train/validation splits.
- Immediate realism step: add a sparse polymer-contact simulator mode. Compare
  smooth amplitudes against marks where only the nearest 1, 2, or 3 contacts
  carry signal and the remaining contacts are noise floor. Rerun raw, PCA,
  whitening, physics, and top-k features under the same seed/bandwidth grid.
- Next control experiment: add a pooled-contact foil only as a negative control
  that intentionally violates shank conditional independence. The scientific
  model should remain shank independent.

## Self-Critique

- The current checked-in simulator uses a lightweight point-source amplitude
  approximation by default, not full MEArec waveform generation. That is useful
  for controlled sweeps but must be validated against biophysical templates.
- The current PCA result may be an artifact of the smooth amplitude simulator.
  Because real polymer spikes are often visible on only 1-3 contacts, the
  simulator should not be used to claim PCA will work until sparse-contact
  visibility is explicitly tested.
- PCA/physics features are implemented as mark transforms only; a full
  experiment harness still needs train/test splitting, decoder fitting, and
  metric aggregation.
- Bandwidth selection can dominate conclusions. The `polymer_4x8` targeted
  bandwidth run already changed the interpretation of raw-mark failure, so all
  dimensionality claims must report best-over-bandwidth and default-bandwidth
  results separately.
- The cached research whitening result is negative, not neutral: after
  whitening, the same `waveform_std` is probably mis-scaled. Whitening should be
  rerun with a bandwidth sweep before lowering H3 much.
- The full sweep is still one simulator seed. It is valid as controlled evidence
  because contact sweeps share the same seed and fixed place fields, but it is
  not by itself a confidence interval. The seed-replicated stress sweep reduces
  this concern for the key 8-contact and high-dimensional stress cases, but not
  for every contact count in the full grid.
- Best-over-bandwidth summaries are diagnostic and optimistic. For a realistic
  decoder, bandwidth should be chosen from encoding data only, for example by
  held-out mark likelihood or nested validation on the encoding interval.

## Sources

- MEArec template generation: https://mearec.readthedocs.io/en/latest/generate_templates.html
- MEArec recording generation: https://mearec.readthedocs.io/en/latest/generate_recordings.html
- MEArec paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC7782412/
- Clusterless decoding: https://pmc.ncbi.nlm.nih.gov/articles/PMC3921373/
- Clusterless decoding: https://pmc.ncbi.nlm.nih.gov/articles/PMC4805376/
