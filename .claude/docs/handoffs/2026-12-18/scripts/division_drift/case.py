"""The reviewer's transition, parameterized."""
import numpy as np


def make(n_small=256, small=2.0**-25, stride=2, dtype=np.float32):
    n_bins = 3 + stride * n_small if n_small else 4
    n_bins = max(n_bins, 4 + stride * (n_small - 1) + 1) if n_small else 4
    state = np.ones(n_bins, dtype=int)
    state[0] = 0
    prior = np.zeros(n_bins, dtype)
    prior[:2] = [0.499, 0.501]
    T = np.zeros((n_bins, n_bins), dtype)
    T[0, 0] = T[2, 1] = 1
    T[1, 1] = 1 - n_small * small
    T[1, 4 : 4 + stride * n_small : stride] = small
    T[3:, 2] = 1
    return T, prior, state
