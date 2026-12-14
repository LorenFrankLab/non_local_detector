import warnings, traceback, numpy as np
warnings.simplefilter("ignore")
from non_local_detector import ClusterlessDecoder, Environment
rng = np.random.default_rng(0); n=3000; ns=600
time = np.arange(n)/100.0
position = (50.0 + 45.0*np.sin(2*np.pi*time/10.0))[:, None]
st = np.sort(rng.uniform(time[0], time[-1], ns)); unit = rng.integers(0,3,ns)
centers = rng.uniform(40.0,120.0,size=(3,4)); marks = centers[unit] + rng.normal(0,8.0,size=(ns,4))
marks[:,3] = marks[:,2]
for params in ({}, {"n_em_iterations": 0, "em_validation_blocks": 0}, {"em_validation_blocks": 0}):
    try:
        ClusterlessDecoder(environments=Environment(place_bin_size=5.0), clusterless_algorithm="clusterless_probe_mixture",
            clusterless_algorithm_params={"disable_progress_bar": True, **params}).fit(time, position, [st], [marks])
        print(params, "fit OK")
    except Exception:
        tb = traceback.extract_tb(__import__("sys").exc_info()[2])
        print(params, "RAISED; frames:", [(f.name, f.lineno) for f in tb if "non_local_detector" in f.filename][-6:])
