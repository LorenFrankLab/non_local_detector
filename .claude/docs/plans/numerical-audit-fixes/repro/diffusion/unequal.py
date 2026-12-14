"""1-D chain with unequal bin widths: code Laplacian (w=1/d^2 on masses) vs exact Gaussian / FV."""
import numpy as np, scipy.linalg, networkx as nx
from scipy.stats import norm
from non_local_detector.likelihoods.diffusion import build_laplacian

h = np.r_[np.full(60, 2.0), np.full(100, 1.05)]
edges = np.r_[0, np.cumsum(h)]; x = (edges[:-1] + edges[1:]) / 2
n = h.size
g = nx.Graph(); g.add_nodes_from(range(n))
for i in range(n - 1):
    g.add_edge(i, i + 1, distance=x[i + 1] - x[i])
L = build_laplacian(g).toarray()
# finite-volume mass operator: dm_i/dt = sum_j (u_j - u_i)/d_ij, u = m/h
C = np.zeros((n, n))
for i in range(n - 1):
    c = 1 / (x[i + 1] - x[i]); C[i, i + 1] = C[i + 1, i] = c
Lfv = (np.diag(C.sum(1)) - C) @ np.diag(1 / h)
sigma = np.sqrt(12.5); t = sigma**2 / 2
K = scipy.linalg.expm(-t * L); Kfv = scipy.linalg.expm(-t * Lfv)
# reflecting-boundary exact Gaussian bin masses (images at both ends far away -> ignore far end)
def exact_col(j):
    a, b = edges[:-1], edges[1:]
    m = norm.cdf((b - x[j]) / sigma) - norm.cdf((a - x[j]) / sigma)
    m += norm.cdf((b + x[j]) / sigma) - norm.cdf((a + x[j]) / sigma)  # image at x=0
    m += norm.cdf((2*edges[-1] - a - x[j]) / sigma) - norm.cdf((2*edges[-1] - b - x[j]) / sigma)
    return m
for j in (55, 59, 60, 64):
    ex = exact_col(j)
    print(f"source bin {j} (x={x[j]:.2f}, h={h[j]}): mass in h=1.05 region code={K[60:, j].sum():.4f} fv={Kfv[60:, j].sum():.4f} exact={ex[60:].sum():.4f}; max|code-exact|={np.abs(K[:, j]-ex).max():.4f} max|fv-exact|={np.abs(Kfv[:, j]-ex).max():.4f}")
# ratio estimator: uniform occupancy density (mass ~ h), rate ramp lambda(x)=x/10 Hz
o = h.copy(); s = (x / 10) * h
for name, KK in (("code", K), ("fv", Kfv)):
    r = (KK @ s) / (KK @ o)
    G = norm.pdf((x[:, None] - x[None, :]) / sigma) + norm.pdf((x[:, None] + x[None, :]) / sigma)
    rg = (G @ s) / (G @ o)
    sel = slice(50, 75)
    print(name, "rate - truth near interface (Hz):", np.round((r - x / 10)[sel], 3))
print("gaussian NW rate - truth          :", np.round((rg - x / 10)[50:75], 3))
# long-time stationary density
for name, KK in (("code", scipy.linalg.expm(-1e5 * L)), ("fv", scipy.linalg.expm(-1e5 * Lfv))):
    m = KK @ np.r_[1.0, np.zeros(n - 1)]
    print(name, "stationary density (m/h) left vs right:", m[:60].mean() / 2.0, m[60:].mean() / 1.05)
