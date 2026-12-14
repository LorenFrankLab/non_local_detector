## Summary

In the `clusterless_kde` and `sorted_spikes_kde` fits, the fitted intensity could grow without bound just past a mask edge (`is_training`, encoding groups, environment labels), with no warning. Found in the review of the package on 2026-11-19.

- **Cause.** Occupancy puts each weighted tracking sample's exposure at that sample. A spike between a weighted and an unweighted sample kept part of its weight at its interpolated position, up to one tracking step past the last weighted sample. Past the edge the intensity then grew like `exp(step * distance / position_std**2)`.
- **Example.** On a simulated 0–200 cm run at 100 cm/s, tracked at 30 Hz (3.3 cm steps), with `weights = position < 100` and a 200 Hz position-independent spike train, fitted intensity over the true rate at 151 cm was 6,952.

**The fix**, chosen by the maintainer among the review's candidate rules:
- Where a spike's two bracketing samples differ in weight, its weight is split between them as its time is: `(1 - f) * w_left` and `f * w_right`.
- The spike sits at the mean of the two sample positions weighted by those shares, with their sum as its weight. That sum is the interpolated weight, as before.
- A spike next to an unweighted sample so sits exactly on its weighted sample, where `clusterless_diffusion` already puts it.
- Each spike stays one encoding entry, so EM refits cost what they did.
- One shared helper, `place_encoding_spikes` in `likelihoods/common/position.py`, serves both fits.

**Results** (all simulated)
- **Past the edge:** the 0–200 cm run gives 0.738 at 111 cm (2.59 before), 0.609 at 131 cm (86.8) and 0.569 at 151 cm (6,952). Past the edge it never exceeds the last bin inside. Both fits give the same numbers, within 2.9e-5 of a float64 evaluation of the rule.
- **Unchanged:**
  - fits with no weights or all weights equal are bit-identical to main (240 of 240 arrays);
  - fits with only 0/1 weights are bit-identical to an earlier two-entry version of this fix (227 of 227 arrays: 1-D at 30 and 29.7 Hz, 2-D, track graph, speed mask, both decoders, the non-local detector).
- **Inside the mask:** the last bin inside changes by 5.1%. Bins 3 `position_std` from the edge change by 0.83%; from 5 `position_std` on, by less than 1e-5.
- **Soft weights:** floor weights (1e-3 to 1e-12) past the edge cap at 1.064 of the last bin inside, against up to 11.8 before. Smooth weights change by at most 1.84e-4.
- **Limitation:** where a weight ramps steeply down to a small positive value, the largest error inside the ramp is 7.1%, against 5.7% on main. The CHANGELOG states this.
- **EM refit:** one entry per spike and 119 compiled functions, both as on main. Predict time and peak memory are within 0.04 s and 11 MiB of main. Posteriors move by at most 2.7e-3, and no bin's most probable state changes.

**Affected:** fits whose mask has an edge the animal crosses while moving, with tracking steps that are a sizeable fraction of `position_std` (video-rate tracking at running speed), and EM encoding refits. Pickled and saved detectors decode from the encoding positions and weights they stored, unchanged; refit to get the new placement.

## Tests

- New `tests/likelihoods/test_kde_mask_edge_placement.py` (16 tests, both fits):
  - transition spikes sit at the share-weighted mean of their samples;
  - placement in decoding coordinates on a 2-D field and a track graph;
  - spikes interpolate as before with weights omitted or all equal;
  - the intensity past a mask edge matches a float64 evaluation of the rule, at floors 0, 1e-3, 1e-6 and 1e-12.
- Every KDE-reaching test file passes (2,234 tests), including `tests/test_golden_regression.py` and `tests/models/test_stored_artifact_compatibility.py`, both unchanged.

## Checklist

- [x] Tests added or updated for the change
- [ ] `uv run pre-commit run --all-files` passes: not run as one command. `ruff check src/ tests/`, `ruff format --check src/ tests/` and strict `mypy` pass on the branch.
- [x] `CHANGELOG.md` has an entry under `[Unreleased]` for any user-visible change
- [x] Docstrings (numpydoc, with array shapes) and documentation are updated

## Numerical changes

- [x] This change alters numerical outputs (posteriors, likelihoods, fitted parameters, golden regression or snapshot data)

Fitted KDE intensities near mask edges and under unequal weights, by the amounts above. No golden or compatibility data changes. The evidence is from simulations only.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
