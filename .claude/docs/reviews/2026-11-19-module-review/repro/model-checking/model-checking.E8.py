"""model-checking.E8.

Claim: GaussianMixtureConditionalCDF.from_gmm documents its model as
sklearn.mixture.GaussianMixture needing only weights_, means_, covariances_
and covariance_type, but its first statement calls model._check_fitted(),
which only non_local_detector.likelihoods.gmm.GaussianMixtureModel has.

Reference: scipy's normal CDF of the first mark under the fitted mixture
(the first Rosenblatt coordinate is the mixture's marginal CDF).

Observed (main at 23369aa3), ``uv run python <this file>``:

  from_gmm(sklearn GaussianMixture): AttributeError: 'GaussianMixture' object
      has no attribute '_check_fitted'
  constructor with the same sklearn attributes: works; first column equals
      the reference mixture CDF to 1.1e-16
  hasattr(sklearn GaussianMixture, '_check_fitted'): False
  hasattr(package GaussianMixtureModel, '_check_fitted'): True
"""

import numpy as np
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

from non_local_detector.likelihoods.gmm import GaussianMixtureModel
from non_local_detector.model_checking.conditional_marks import (
    GaussianMixtureConditionalCDF,
)

rng = np.random.default_rng(0)
X = np.concatenate((rng.normal(0, 1, (200, 2)), rng.normal(4, 1, (200, 2))))
model = GaussianMixture(2, random_state=0).fit(X)

try:
    GaussianMixtureConditionalCDF.from_gmm(model)
except AttributeError as error:
    print("from_gmm(sklearn GaussianMixture): AttributeError:", error)

cdf = GaussianMixtureConditionalCDF(
    model.weights_, model.means_, model.covariances_, model.covariance_type
)
v = cdf.transform(X[:5])
reference = sum(
    w * norm.cdf(X[:5, 0], m[0], np.sqrt(c[0, 0]))
    for w, m, c in zip(model.weights_, model.means_, model.covariances_, strict=True)
)
print("constructor with sklearn attributes: max abs difference of column 0 from reference", np.abs(v[:, 0] - reference).max())
print("hasattr(sklearn GaussianMixture, '_check_fitted'):", hasattr(model, "_check_fitted"))
print("hasattr(package GaussianMixtureModel, '_check_fitted'):", hasattr(GaussianMixtureModel, "_check_fitted"))
