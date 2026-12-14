"""Count compiled variants of the clusterless GMM kernels with and without
bin tiling, over several decode chunks with different spike counts."""

import warnings

import numpy as np

from non_local_detector import Environment
from non_local_detector.likelihoods import _CLUSTERLESS_ALGORITHMS
from non_local_detector.likelihoods import clusterless_gmm, gmm
from non_local_detector.likelihoods.mark_reference import fit_mark_references
from non_local_detector.time_edges import time_edges_from_centers

time = np.arange(0.0, 20.0 + 1e-9, 1.0 / 50.0)
position = (5.0 * time)[:, None]
rng = np.random.default_rng(0)
spike_times = [np.sort(rng.uniform(0.0, 20.0, n)) for n in (700, 910, 1230, 1555)]
marks = [rng.normal(size=(len(times), 2)) for times in spike_times]
environment = Environment(place_bin_size=5.0, position_range=((0.0, 100.0),))
environment = environment.fit_place_grid(position)
edges = time_edges_from_centers(time)
record = _CLUSTERLESS_ALGORITHMS["clusterless_gmm"]


def sizes():
    return {
        "estimate_log_prob_resp": gmm.estimate_log_prob_resp._cache_size(),
        "_accumulate_log_likelihood_block": (
            clusterless_gmm._accumulate_log_likelihood_block._cache_size()
        ),
        "_add_electrode_gmm_intensities": (
            clusterless_gmm._add_electrode_gmm_intensities._cache_size()
        ),
    }


with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    model = record.fit(
        time,
        position,
        spike_times,
        marks,
        environment,
        gmm_components_occupancy=4,
        gmm_components_joint=4,
        spike_block_size=256,
        disable_progress_bar=True,
    )
    reference = fit_mark_references(marks, clusterless_gmm.mark_reference_scale())
    for label, tile in (("untiled", None), ("bin_tile_size=8", 8)):
        before = sizes()
        model["bin_tile_size"] = tile
        for chunk in range(4):
            rows = slice(chunk * 250, (chunk + 1) * 250)
            record.predict(
                None,
                None,
                spike_times,
                marks,
                **model,
                mark_reference=reference,
                time_edges=edges,
                row_slice=rows,
            )
        after = sizes()
        print(label, {key: after[key] - before[key] for key in after})
