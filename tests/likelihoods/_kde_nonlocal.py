"""Per-spike terms of the clusterless KDE non-local pass for one electrode.

Tests that compare the non-local reduction with a reference call
``nonlocal_log_terms``: it gives every decoding spike its own output row, so
the result is each spike's term ``logaddexp(log intensity, log background)``
at every bin, as ``predict_clusterless_kde_log_likelihood`` adds it.
"""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike

from non_local_detector.likelihoods import clusterless_kde
from non_local_detector.likelihoods.common import SpikeTimeOrder

# The tiling settings of the non-local pass, each against its default.
TILINGS = {
    "default": {},
    "enc_tile_size": {"enc_tile_size": 256},
    "pos_tile_size": {"pos_tile_size": 7},
    "use_streaming": {"enc_tile_size": 512, "use_streaming": True},
    "streamed_position_tiles": {
        "enc_tile_size": 256,
        "use_streaming": True,
        "pos_tile_size": 7,
    },
}


def nonlocal_log_terms(
    decoding_features: ArrayLike,
    encoding_features: ArrayLike,
    encoding_positions: ArrayLike,
    place_bin_centers: ArrayLike,
    waveform_std: ArrayLike,
    position_std: ArrayLike,
    log_occupancy: ArrayLike,
    mean_rate: float,
    log_background: ArrayLike,
    *,
    encoding_weights: ArrayLike | None = None,
    block_size: int = 10_000,
    enc_tile_size: int | None = None,
    pos_tile_size: int | None = None,
    use_streaming: bool = False,
) -> jax.Array:
    """Each decoding spike's non-local term from the batched pass.

    Parameters
    ----------
    decoding_features : array_like, shape (n_decoding_spikes, n_features)
    encoding_features : array_like, shape (n_encoding_spikes, n_features)
    encoding_positions : array_like, shape (n_encoding_spikes, n_position_dims)
    place_bin_centers : array_like, shape (n_bins, n_position_dims)
    waveform_std : array_like, scalar or shape (n_features,)
    position_std : array_like, shape (n_position_dims,)
    log_occupancy : array_like, shape (n_bins,)
    mean_rate : float
        Mean rate in the units of the background.
    log_background : array_like, shape (n_decoding_spikes,)
    encoding_weights : array_like, shape (n_encoding_spikes,), optional
        Uniform by default.
    block_size, enc_tile_size, pos_tile_size, use_streaming
        As for ``predict_clusterless_kde_log_likelihood``.

    Returns
    -------
    log_terms : jax.Array, shape (n_decoding_spikes, n_bins)
    """
    decoding_features = np.asarray(decoding_features)
    encoding_features = np.asarray(encoding_features)
    place_bin_centers = np.asarray(place_bin_centers)
    n_spikes, n_bins = decoding_features.shape[0], place_bin_centers.shape[0]
    tiles, electrodes, n_tiles = clusterless_kde._encoding_tiles(
        SpikeTimeOrder(),
        [encoding_features],
        [np.asarray(encoding_positions)],
        [None if encoding_weights is None else np.asarray(encoding_weights)],
        waveform_std,
    )
    dtype = jnp.result_type(jnp.float32, decoding_features, place_bin_centers)
    widest_tiles = int(n_tiles.max())
    block_rows, group_blocks, group_tiles = clusterless_kde._nonlocal_sizes(
        [n_spikes],
        [int(n_tiles[0])],
        block_size,
        n_bins,
        jnp.dtype(dtype).itemsize,
        widest_tiles,
        enc_tile_size,
    )
    blocks, _ = clusterless_kde._spike_blocks(
        [(0, decoding_features, np.asarray(log_background), np.arange(n_spikes))],
        n_spikes,
        [encoding_features.shape[1]],
        block_rows,
        pad_with_last=True,
    )
    return clusterless_kde._add_log_mark_intensities(
        jnp.zeros((n_spikes, n_bins), dtype),
        blocks,
        tiles,
        electrodes,
        jnp.asarray([mean_rate]),
        jnp.broadcast_to(jnp.asarray(position_std), place_bin_centers.shape[1:]),
        jnp.asarray(place_bin_centers),
        jnp.asarray(log_occupancy),
        widest_tiles=widest_tiles,
        group_blocks=group_blocks,
        group_tiles=group_tiles,
        pos_tile_size=pos_tile_size,
        stream_positions=use_streaming,
        indices_are_sorted=True,
    )
