# Phase 7 — Sorted-spike goodness of fit is valid for binned data; HPD regions rank by density

[← back to PLAN.md](PLAN.md) · [overview](overview.md) · [designs](designs.md#discrete-time-rescaling)

None of this phase's findings was re-run when the plan was written. Reproduce each before changing code.

**Inputs to read first:**

- [src/non_local_detector/model_checking/sorted_spikes.py:518-539](../../../../src/non_local_detector/model_checking/sorted_spikes.py) — the uniform transform of rescaled ISIs; `_rescaled_ISIs` and `_integrated_conditional_intensity` above it; `ks_statistic` and `plot_ks`.
- [src/non_local_detector/model_checking/sorted_spikes.py:737-741](../../../../src/non_local_detector/model_checking/sorted_spikes.py) — the autocorrelation plot divides an index that counts ISIs by `sampling_frequency`.
- [src/non_local_detector/model_checking/highest_posterior_density.py:59-77](../../../../src/non_local_detector/model_checking/highest_posterior_density.py) — the threshold sorts per-bin mass; the `bin_width` handling further down; `posterior_consistency.py` for the overlap that counts bins.
- [repro/checking/check_time_rescaling_discrete.py](repro/checking/check_time_rescaling_discrete.py), [check_time_rescaling.py](repro/checking/check_time_rescaling.py), [check_hpd_analysis.py](repro/checking/check_hpd_analysis.py).
- `tests/model_checking/`.

**Designs referenced:** [Discrete-time rescaling](designs.md#discrete-time-rescaling).

## Goal

A correctly specified sorted-spike model passes the time-rescaling KS test at decoder bin sizes and realistic rates. The autocorrelation plot's lag axis says what it measures. HPD regions are highest-*density* regions when bin widths differ.

## Tasks

- Reproduce: data drawn from the model at 2 ms bins fail at a 40 Hz peak (KS about 0.040, band 0.0095, mean of the uniform transform 0.515–0.518) and pass at 10 Hz (0.011 vs 0.018).
- Implement the discrete-time correction per the design, with a seeded `rng`. Decide with the reproduction whether it should be the default: it removes a bias that makes correct models fail, so the recommended default is on. State the choice in the PR.
- Bins with more than one spike: handle or warn once, per the design.
- Autocorrelation plot: label the lag axis in ISI count and remove the division by `sampling_frequency`. If the `sampling_frequency` and `lag_max` parameters lose their meaning, change the signature and note it as breaking in the CHANGELOG rather than keeping parameters that do nothing.
- HPD: rank bins by density (mass divided by bin width) when widths are supplied, so the region has the smallest total width for its coverage; the coverage itself is still accumulated in mass. Uniform-width behaviour is unchanged. Apply the same reasoning to the bin-count overlap in `posterior_consistency.py`, or document that it counts bins.
- Docstrings: the time-rescaling docstrings currently say spikes are "approximated at closing edges"; describe the correction and cite Haslinger, Pipa & Brown (2010). Check the citation against the paper (the `scientific-reference-checker` skill applies). CHANGELOG entries.

## Constraints

- The Wiener short-trial adjustment (`adjust_for_short_trials`) keeps working with the correction. Reason: the audit verified it; on short trials it took KS from 0.375 to 0.026.
- Results are deterministic for a fixed seed.
- The clusterless model-checking code is not changed. The background term there is issue #84.
- The HPD threshold logic for ties, NaN rows and zero-mass rows is unchanged for uniform widths.

## Deliberately not in this phase

- Adding the mark-reference background to clusterless model checking.
- New goodness-of-fit statistics.

## Validation slice

| Test | Asserts |
| --- | --- |
| Correct model passes at high rate | Bernoulli data from the model, 2 ms bins, 40 Hz peak, fixed seed, enough spikes that the band is near 0.0095: KS inside the 95% band. **Hard.** Fails before (0.040). |
| Correct model still passes at low rate | 10 Hz peak: KS inside the band. **Hard.** |
| Wrong model still fails | Data from a 40 Hz model tested against a 20 Hz model: KS outside the band. **Hard.** Guards against a correction that makes everything pass. |
| Uniform transform mean | Mean of the transformed intervals within 3 standard errors of 0.5 for the correct model. **Hard.** |
| Short-trial adjustment | The existing short-trial case still lands inside its band with the correction on. **Hard.** |
| Reproducible | Same seed gives identical output; different seeds differ. |
| Multi-spike bins | Counts above one either produce the documented handling or one warning with the affected fraction. **Hard.** |
| HPD with unequal widths | 50 bins of 2 cm at density d and 50 of 1 cm at density 1.5d, 50% coverage: region lies in the high-density arm with total width within one bin of 64 cm. **Hard.** Fails before (100 cm in the low-density arm). |
| HPD uniform widths unchanged | Existing HPD tests pass unchanged. **Hard.** |
| Autocorrelation axis | A sequence with a known lag-3 dependence shows its peak at lag 3 on the returned axis. **Hard.** |

## Fixtures

Seeded simulated spike trains from a known sinusoidal rate, as in the reproduction. No real data.

## Review

Before opening the PR for this phase, dispatch `code-reviewer` (or equivalent independent reviewer) against the diff. Confirm:
- The correction matches the cited paper's formula.
- The "wrong model still fails" test exists and passes.
- The "Deliberately not in this phase" list is honored.
- Docstrings, test names, and module names don't reference this plan or its milestones.
- Docs and CHANGELOG tasks are done.
