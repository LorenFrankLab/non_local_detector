"""Inferred interior with dilate=True: leading vs trailing padding bins."""
import numpy as np
from non_local_detector.environment import Environment
rng = np.random.default_rng(0)
pos = rng.uniform(0, 20, (20000, 2))
for dilate in (False, True):
    env = Environment(place_bin_size=2.0, dilate=dilate).fit_place_grid(pos, infer_track_interior=True)
    m = env.is_track_interior_
    ex = env.edges_[0]
    print(f"dilate={dilate}: x edges {ex[0]}..{ex[-1]} n={m.shape}; interior x-range of bin centers: "
          f"{env.place_bin_centers_[m.ravel(),0].min():.1f}..{env.place_bin_centers_[m.ravel(),0].max():.1f}; "
          f"leading pad row interior={m[0].sum()}, trailing pad row interior={m[-1].sum()}, n interior={m.sum()}")
