# Failing contacts: flag them, then integrate them out

A contact on a probe or tetrode can fail during a recording. It can go
**dead** (its reading stops following the spikes), **noisy** (its noise
grows), or **hot** (it adds detections of its own noise). A clusterless
encoding model fitted before the failure then scores every spike against a
contact that no longer means what it did in training.

Two pieces handle this at decode time, without refitting:

1. A NaN waveform feature means "this reading is unobserved". The
   `clusterless_mark_glm` and `clusterless_probe_mixture` likelihoods
   integrate an unobserved reading out of each spike's mark density exactly,
   so the spike is scored on its observed features under the fitted model.
   The fitted model is not changed.
2. `non_local_detector.model_checking.flag_contacts` tests each contact of an
   electrode, in windows of time, against the fitted mark model, and
   `mask_flagged_contacts` writes NaN into the flagged readings.

```python
from non_local_detector.model_checking import flag_contacts, mask_flagged_contacts

encoding_model = detector.encoding_model_[("", 0)]
masked = []
for electrode, (times, features) in enumerate(
    zip(spike_times, spike_waveform_features)
):
    flags = flag_contacts(encoding_model, electrode, times, features)
    masked.append(mask_flagged_contacts(times, features, flags))

results = detector.predict(
    spike_times=spike_times,
    spike_waveform_features=masked,
    time_edges=time_edges,
    position_time=position_time,
    position=position,
)
```

`flag_contacts` returns one row per window and contact (`window_start`,
`window_stop`, `contact`, `n_spikes`, `score_scale`, `score_median`, `flagged`); a window owns
`[window_start, window_stop)`. Every spike is kept: masking only hides
readings.

## Marking a contact by hand

When you already know a contact is bad (from the recording notes, or a
contact that was never connected), write the flags yourself and skip the
test:

```python
import pandas as pd

bad = pd.DataFrame(
    {
        "window_start": [1200.0],
        "window_stop": [1800.0],
        "contact": [3],
        "flagged": [True],
    }
)
features = mask_flagged_contacts(times, features, bad)
```

For the whole decode, setting the column to `np.nan` does the same.

## What integrating out means

Each mixture component is Gaussian in the marks. Integrating unobserved
features out of a Gaussian keeps the observed entries of its mean and the
observed block of its covariance, so the marginal density is exact:

- `clusterless_mark_glm`: each component's mean and full covariance.
- `clusterless_probe_mixture`: the component in raw mark units (its local
  low-rank covariance on its contact support plus the measured noise
  covariance), whatever its support; the marginal is re-whitened by the
  observed block of the noise covariance. With `tail_df`
  and components spanning every contact (no `contact_positions`), the heavy
  tail is a Gaussian scale mixture and marginalises to the same scale
  mixture. With `tail_df` on local contact supports each off-support contact
  is scaled separately, which has no closed-form marginal, and a NaN
  feature raises `ValidationError`.
- The No-Spike state's mark reference `q(m)` (a product of per-feature
  Student-t densities) drops the unobserved factors.

Spikes are grouped by which features they have, and each group is scored by
the marginal model, so a decode costs one extra likelihood pass per distinct
pattern of unobserved contacts. A spike with no observed feature at all is
refused; drop it from the input if that is what you mean.

## The flag test

For each spike and contact, the fitted mixture predicts the contact's reading
from the electrode's other readings. The predictive CDF at the actual reading,
mapped through the normal quantile function, is a score `z` that is standard
normal if the contact behaves as it did in training, whatever unit fired the
spike. Added noise spreads `z`; a dead reading shifts it (the other contacts
predict a spike where the contact reads zero); spurious detections do both.
In each window the spread and the centre are estimated robustly
(`median|z| / 0.6745` and `median z`), and the contact is flagged when the
spread lies outside `[1 / scale_tolerance, scale_tolerance]`, or the centre
outside `[-location_tolerance, location_tolerance]`, by more than its
sampling error allows. A contact within both tolerances is flagged with
probability at most `false_flag_rate` per window. The tolerances (defaults
1.5 and 0.25 predictive standard deviations) absorb the model's own misfit on
clean data; a contact whose noise standard deviation doubles spreads the
scores by more than that.

The defaults come from two polymer-probe recordings. The spread tolerance was
set from clean training spikes before testing. The location tolerance was set
afterwards, from the per-window medians of clean held-out spikes on the same
recordings (within about ±0.1 on the denser recording, up to ±0.3 on the
sparser one), so it has not been checked on independent data. Clean
training windows of the sparser recording reached ±0.46 and were not
flagged only because they held few spikes; on denser data a misfit that
size would be flagged. Before relying on the flags for
a new kind of probe or a sparse electrode, run `flag_contacts` on a stretch
you know is clean, look at the spread of `score_scale` and `score_median`
across windows, and widen the tolerances if clean windows come close to
them.

A failing contact also enters every other contact's prediction, so within a
window the worst contact is flagged first and the rest are retested without
it.

The test reads only the mark density (component weights, not position), so a
flag does not depend on the decode. It needs a fitted Gaussian mark mixture:
`clusterless_mark_glm` or `clusterless_probe_mixture`.

## What is not supported

- **Features that mix contacts, such as waveform PCA.** Integrating out a
  contact needs the contact to be a coordinate of the mark space. A PCA
  feature is a weighted sum over every contact's samples: on the 31-contact
  shanks we examined, each contact's block of the PCA projection had full
  rank (16 of 16 features), so no PCA feature is free of any one contact and
  nothing is left to keep. Use per-contact features (amplitudes) on
  recordings where contacts may fail, or recompute the features without the
  contact.
- **`clusterless_kde`, `clusterless_gmm`, `clusterless_diffusion`** refuse NaN
  waveform features (`ValidationError`); marginalisation is not implemented
  for them.
- **Normalizing-flow mark densities** (not part of this package) have no
  closed-form marginal: integrating a flow's density over one feature has no
  exact form, so the same treatment does not carry over.
- **Hot contacts** are only partly repaired. Masking hides the hot reading,
  but the spurious detections it caused are still spikes; they are scored on
  the other contacts, where they look like small spikes.
