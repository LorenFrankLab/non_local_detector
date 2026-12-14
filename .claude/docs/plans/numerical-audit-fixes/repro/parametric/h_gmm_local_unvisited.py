"""Local likelihood with the animal at x = 160 / 175 cm, outside the encoding range (0-150 cm)."""
import runpy, io, contextlib
import numpy as np
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ns = runpy.run_path(str(__import__("pathlib").Path(__file__).with_name("f_gmm_unvisited_bins.py")))
from non_local_detector.likelihoods.clusterless_gmm import predict_clusterless_gmm_log_likelihood
from non_local_detector.likelihoods.clusterless_kde import fit_clusterless_kde_encoding_model, predict_clusterless_kde_log_likelihood, mark_reference_scale as kde_scale
from non_local_detector.likelihoods.mark_reference import fit_mark_references
from non_local_detector.time_edges import time_edges_from_centers
t, x, st, mk, env, enc, refs = ns["t"], ns["x"], ns["st"], ns["mk"], ns["env"], ns["enc"], ns["refs"]
kde = fit_clusterless_kde_encoding_model(t, x[:, None], [st], [mk], env, disable_progress_bar=True)
kde_refs = fit_mark_references([mk], kde_scale())
dec_t = np.arange(0, 1.0, 0.002)
edges = time_edges_from_centers(dec_t)
for x0 in (100.0, 160.0, 175.0):
    pos = np.full((dec_t.size, 1), x0)
    g = np.asarray(predict_clusterless_gmm_log_likelihood(dec_t, pos, [np.array([])], [np.zeros((0, 4))], environment=env,
        **{k: v for k, v in enc.items() if k != "environment"}, mark_reference=refs, time_edges=edges, is_local=True)).ravel()
    k = np.asarray(predict_clusterless_kde_log_likelihood(dec_t, pos, [np.array([])], [np.zeros((0, 4))], environment=env,
        **{kk: v for kk, v in kde.items() if kk != "environment"}, mark_reference=kde_refs, time_edges=edges, is_local=True)).ravel()
    print(f"animal at {x0:5.1f} cm, no spikes, 2 ms bins: local LL per bin  GMM {g[0]:.4g}   KDE {k[0]:.4g}")
