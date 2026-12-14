"""Same data as f_gmm_unvisited_bins.py: KDE and mark-GLM ground intensity at unvisited bins."""
import runpy, sys, io, contextlib
import numpy as np
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    ns = runpy.run_path(str(__import__("pathlib").Path(__file__).with_name("f_gmm_unvisited_bins.py")))
from non_local_detector.likelihoods.clusterless_kde import fit_clusterless_kde_encoding_model
from non_local_detector.likelihoods.clusterless_mark_glm import fit_clusterless_mark_glm_encoding_model
t, x, st, mk, env, gpi_gmm, centers = ns["t"], ns["x"], ns["st"], ns["mk"], ns["env"], ns["gpi"], ns["centers"]
kde = fit_clusterless_kde_encoding_model(t, x[:, None], [st], [mk], env, disable_progress_bar=True)
mglm = fit_clusterless_mark_glm_encoding_model(t, x[:, None], [st], [mk], env, disable_progress_bar=True)
g_kde = np.asarray(kde["summed_ground_process_intensity"]).ravel()
g_glm = np.asarray(mglm["summed_ground_process_intensity"]).ravel()
print(g_kde.shape, g_glm.shape, gpi_gmm.shape)
for c in [39, 119, 147, 151, 159, 169, 179, 199]:
    j = np.argmin(np.abs(centers - c))
    print(f"x={centers[j]:6.1f}  GMM {gpi_gmm[j]:10.4g} Hz   KDE {g_kde[j]:10.4g} Hz   markGLM {g_glm[j]:10.4g} Hz")
