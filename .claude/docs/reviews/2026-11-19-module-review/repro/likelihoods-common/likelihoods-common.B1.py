"""likelihoods-common.B1 -- KDEModel.fit leaves a half-fitted model when weights are invalid.

Claim
-----
``KDEModel.fit`` (likelihoods/common/kernel_density.py:706-715) assigns
``self.samples_`` before ``validate_weights`` runs. Refitting an already fitted
model with invalid weights raises ``ValidationError`` and leaves the NEW samples
paired with the OLD weights.

Run from the repository root:

    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-common/likelihoods-common.B1.py

Observed (main at 23369aa3, 2026-11-19, macOS arm64 CPU, float32):

    first fit   : predict(3.0) = 0.004432   reference N(3|0,1) = 0.004432
    refit raised: ValidationError
    after failed refit: samples_ = [0.0, 1.0, 2.0, 3.0] (the rejected call's)
                        weights_ = [0.0, 0.0, 0.0, 1.0] (the first fit's)
    predict(3.0) after failure = 0.398942   (first fit gave 0.004432; x90.0)
    different sample count: samples_.shape (6, 1), weights_.shape (4,), predict raises TypeError
    detector path: every encoding fit builds a fresh KDEModel (no refit of an
    existing instance in src), so this is reached only by direct KDEModel users.

Expected after a fix: the failed refit leaves samples_ == [0, 0, 0, 0] and
predict(3.0) == 0.004432 (or the model is left unfitted); the assertions at the
bottom then pass.
"""

import jax.numpy as jnp
import numpy as np
from scipy.stats import norm

import non_local_detector
from non_local_detector.exceptions import ValidationError
from non_local_detector.likelihoods.common import KDEModel

print("non_local_detector.__file__ =", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__

point = jnp.array([[3.0]])
model = KDEModel(std=1.0).fit(np.zeros((4, 1)), weights=np.array([0.0, 0.0, 0.0, 1.0]))
first = float(model.predict(point)[0])
print(f"first fit   : predict(3.0) = {first:.6f}   reference N(3|0,1) = {norm.pdf(3.0):.6f}")

raised = None
try:
    model.fit(np.arange(4.0)[:, None], weights=np.array([1.0, 1.0, 1.0, np.nan]))
except ValidationError as error:
    raised = error
print("refit raised:", type(raised).__name__)

samples_after = np.asarray(model.samples_)[:, 0].tolist()
weights_after = np.asarray(model.weights_).tolist()
after = float(model.predict(point)[0])
print("after failed refit: samples_ =", samples_after, "(the rejected call's)")
print("                    weights_ =", weights_after, "(the first fit's)")
print(
    f"predict(3.0) after failure = {after:.6f}   (first fit gave {first:.6f}; "
    f"x{after / first:.1f})"
)

# A different sample count gives a shape error at predict instead.
other = KDEModel(std=1.0).fit(np.zeros((4, 1)), weights=np.ones(4))
try:
    other.fit(np.arange(6.0)[:, None], weights=np.array([1, 1, 1, 1, 1, np.nan]))
except ValidationError:
    pass
try:
    other.predict(point)
    outcome = "predict returned"
except Exception as error:  # noqa: BLE001 -- report whatever the mismatch raises
    outcome = f"predict raises {type(error).__name__}"
print(
    f"different sample count: samples_.shape {other.samples_.shape}, "
    f"weights_.shape {other.weights_.shape}, {outcome}"
)

# The check a fix has to pass: a rejected refit leaves the earlier fit intact.
assert raised is not None
assert samples_after == [0.0, 0.0, 0.0, 0.0], "failed refit replaced samples_"
assert np.isclose(after, first), "failed refit changed the density"
