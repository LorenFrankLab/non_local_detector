"""Realized knot spacing of the tensor (open-field / 1-D no-graph) GLM basis vs request."""

import numpy as np

from non_local_detector.likelihoods.sorted_spikes_glm import _spline_inner_knots

ks = np.sqrt(12.5) * 2  # default emission_knot_spacing, 7.07
for extent in [14.0, 15.0, 21.0, 28.0, 50.0, 100.0, 200.0]:
    edges = np.linspace(0.0, extent, 11)[:, None]
    pos = edges.copy()
    _, (knots,) = _spline_inner_knots(pos, edges, ks)
    full = np.concatenate([[0.0], knots, [extent]])
    spacing = np.diff(full).max()
    print(
        f"extent={extent:6.1f} cm  inner knots={knots.size:3d}  realized spacing={spacing:6.2f} cm"
        f"  (requested {ks:.2f}; ratio {spacing / ks:.2f})"
    )
