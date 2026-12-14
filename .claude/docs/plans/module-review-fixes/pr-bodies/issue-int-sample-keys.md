`_sorted_sample_keys` in `likelihoods/common/kernel_density.py`, which `kde_log_density` uses for 1-D points, does two things:

- maps samples without positive weight to `inf`, so they sort last;
- casts the keys to the samples' dtype: `keys.astype(samples.dtype, copy=False)`.

With integer samples, `inf` has no integer value, so the cast is undefined and NumPy warns:

```
RuntimeWarning: invalid value encountered in cast
```

## Reproduce (main eb8583ec)

```python
import numpy as np
from non_local_detector.likelihoods.common import KDEModel, kde_log_density

points = np.array([[0.0], [2.0], [5.5], [100.0]], dtype=np.float32)
weights = np.array([1.0, 1.0, 0.0, 1.0], dtype=np.float32)
samples = np.array([[1], [2], [3], [10]], dtype=np.int32)  # also int16, int64
kde_log_density(KDEModel(std=1.0).fit(samples, weights), points)  # warns
```

## Effect

In this example, int16, int32 and int64 samples gave the same densities as the float32 samples, to every printed digit.

Results stay correct because an extra key can only raise the per-point scale: it adds a candidate nearest sample and never removes one. The log-space repair then recomputes any point that underflows. So the cost is:

- a spurious warning;
- an undefined key that may send extra points through the log-space repair.

I didn't find wrong densities.

## Fix

Cast to a floating dtype instead of the samples' own, e.g. `np.result_type(samples.dtype, np.float16)`. #270 does this for the batched path, in `_bracketing_keys`. Add a test with integer samples and a zero-weight sample that checks for no warning and for equality with the float path.

Found while addressing the reviews on #270.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
