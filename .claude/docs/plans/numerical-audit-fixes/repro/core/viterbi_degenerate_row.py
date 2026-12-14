"""One all -inf likelihood row: Viterbi returns bin 0 for EVERY earlier bin,
while filter/smoother fall back at that row only."""

import logging

import numpy as np

from non_local_detector import core

logging.basicConfig(level=logging.WARNING, format="LOG: %(message)s")

n_bins, n_time, dt = 20, 400, 0.002
x = np.arange(n_bins)
T = np.exp(-0.5 * ((x[:, None] - x[None, :]) / 1.0) ** 2)
T /= T.sum(1, keepdims=True)
true = (10 + 6 * np.sin(np.arange(n_time) / 30)).round().astype(int)
ll = -0.5 * ((x[None, :] - true[:, None]) / 1.0) ** 2 - 5.0
ll[300] = -np.inf  # one impossible row
init = np.full(n_bins, 1 / n_bins)
edges = np.arange(n_time + 1) * dt

path, _ = core.most_likely_sequence(edges, init, T, None, (), log_likelihoods=ll)
res = core.chunked_filter_smoother(edges, np.zeros(n_bins, int), init, T, None, (), log_likelihoods=ll)
map_sm = res.acausal_posterior.argmax(1)
print("Viterbi path rows 0..299 equal to bin 0:", np.mean(path[:300] == 0))
print("Viterbi |path-true| mean rows <300:", np.abs(path[:300] - true[:300]).mean(),
      " rows >300:", np.abs(path[301:] - true[301:]).mean())
print("smoother MAP |err| mean rows <300:", np.abs(map_sm[:300] - true[:300]).mean())
print("path[295:310] =", path[295:310], " true:", true[295:310])
ll2 = ll.copy(); ll2[300] = 0.0
path2, _ = core.most_likely_sequence(edges, init, T, None, (), log_likelihoods=ll2)
print("same row marked neutral instead -> Viterbi |err| rows <300:", np.abs(path2[:300] - true[:300]).mean())
