"""Compare three 1-D random-walk boundary treatments on a 0-100 cm track.

truncate-and-row-normalize (current), exact image reflection, and symmetric
diagonal scaling T = D K D chosen so rows sum to one (doubly stochastic).
"""

import numpy as np

n, width, var = 50, 2.0, 6.0
centers = (np.arange(n) + 0.5) * width
length = n * width


def gauss(d: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * d**2 / var)


K = gauss(centers[:, None] - centers[None, :])
truncated = K / K.sum(axis=1, keepdims=True)

# Image reflection about 0 and `length` (several images each side).
reflected = np.zeros_like(K)
for k in range(-3, 4):
    reflected += gauss(centers[:, None] - (centers[None, :] + 2 * k * length))
    reflected += gauss(centers[:, None] - (-centers[None, :] + 2 * k * length))
reflected /= reflected.sum(axis=1, keepdims=True)

# Symmetric scaling: find d with d * (K @ d) = 1.
d = np.ones(n)
for i in range(500):
    new = np.sqrt(d / (K @ d))
    if np.max(np.abs(new - d)) < 1e-15:
        break
    d = new
scaled = d[:, None] * K * d[None, :]
print("scaling iterations", i, "row-sum err", np.abs(scaled.sum(1) - 1).max())


def stationary(T: np.ndarray) -> np.ndarray:
    p = np.full(n, 1 / n)
    for _ in range(5000):
        p = p @ T
    return p * n


for name, T in [("truncate", truncated), ("reflect", reflected), ("scaled", scaled)]:
    print(
        f"{name:9s} col-sum range {T.sum(0).min():.4f}-{T.sum(0).max():.4f}",
        "stationary/uniform first 3:",
        np.round(stationary(T)[:3], 4),
    )

print("max |scaled - reflect|:", np.abs(scaled - reflected).max())
print("edge row, first 5  reflect:", np.round(reflected[0, :5], 4))
print("edge row, first 5  scaled :", np.round(scaled[0, :5], 4))
print("edge row, first 5  truncate:", np.round(truncated[0, :5], 4))
mean_step = lambda T: (T[0] * (centers - centers[0])).sum()
print(
    "mean displacement from edge bin (cm): reflect %.3f scaled %.3f truncate %.3f"
    % (mean_step(reflected), mean_step(scaled), mean_step(truncated))
)
