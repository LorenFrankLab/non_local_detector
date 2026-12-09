"""Per-electrode accumulation of clusterless spike terms into the log likelihood.

Each clusterless prediction selects every electrode's decoding spikes in the
requested rows, checks their marks, forms their background intensity and adds
the algorithm's per-spike log intensities to the rows. This module holds that
loop; the algorithms supply the per-electrode term.

An algorithm whose mark density has exact marginals also passes
``marginal_model``: NaN features are then unobserved readings, and each
electrode's spikes are scored in groups that share a pattern of observed
features, each group by the model marginalised to its features.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import TypeVar

import jax
import numpy as np
from tqdm.autonotebook import tqdm

from non_local_detector.likelihoods.common import (
    DecodeRows,
    SpikeSelection,
    select_decode_marks,
    select_spikes_in_rows,
    sum_spikes_into_rows,
)
from non_local_detector.likelihoods.mark_marginals import observation_patterns
from non_local_detector.likelihoods.mark_reference import (
    MarkReference,
    background_log_intensity,
)

_Model = TypeVar("_Model")


@dataclass(frozen=True)
class ElectrodeSpikes:
    """One electrode's decoding spikes in the requested rows.

    Attributes
    ----------
    electrode : int
        Electrode index.
    times : np.ndarray or jax.Array, shape (n_electrode_spikes,)
        The electrode's whole decoding spike train, in seconds;
        ``select_spike_rows(times, selection)`` gives the selected times.
    selection : SpikeSelection
        The spikes' rows, from ``select_spikes_in_rows``.
    marks : np.ndarray, shape (n_spikes, n_features)
        Their waveform features, checked finite (or NaN where unobserved, when
        the algorithm integrates unobserved features out), on the host.
    log_background : np.ndarray, shape (n_spikes,)
        Their log background intensity, ``log_background_floor + log q(mark)``.
    """

    electrode: int
    times: np.ndarray | jax.Array
    selection: SpikeSelection
    marks: np.ndarray
    log_background: np.ndarray

    @property
    def n_spikes(self) -> int:
        """Number of selected spikes, at least one."""
        return int(self.selection.bin_ind.shape[0])

    def observed_subset(
        self, rows: np.ndarray, observed: np.ndarray
    ) -> "ElectrodeSpikes":
        """Return the spikes in ``rows`` with only their ``observed`` features.

        Parameters
        ----------
        rows : np.ndarray of bool, shape (n_spikes,)
            Spikes kept, in their original order.
        observed : np.ndarray of bool, shape (n_features,)
            Features kept.

        Returns
        -------
        subset : ElectrodeSpikes
        """
        selected = np.zeros(self.selection.n_spikes, dtype=bool)
        selected[np.arange(self.selection.n_spikes)[self.selection.indexer][rows]] = (
            True
        )
        return ElectrodeSpikes(
            self.electrode,
            self.times,
            replace(
                self.selection,
                indexer=selected,
                bin_ind=self.selection.bin_ind[rows],
            ),
            self.marks[rows][:, observed],
            self.log_background[rows],
        )


def add_background_only(
    log_likelihood: jax.Array, spikes: ElectrodeSpikes
) -> jax.Array:
    """Add the spikes of an electrode explained by the background alone.

    A zero-rate electrode has no encoding spikes, so each observed spike adds
    its background intensity, the same at every position bin.

    Parameters
    ----------
    log_likelihood : jax.Array, shape (n_rows,) or (n_rows, n_bins)
        Running log likelihood to add the background terms to.
    spikes : ElectrodeSpikes
        The electrode's decoding spikes, with their rows and log background.

    Returns
    -------
    log_likelihood : jax.Array, same shape
    """
    contribution = sum_spikes_into_rows(spikes.log_background, spikes.selection)
    return log_likelihood + (
        contribution if log_likelihood.ndim == 1 else contribution[:, None]
    )


def electrode_spikes_in_rows(
    spike_times: Sequence[np.ndarray | jax.Array],
    spike_waveform_features: Sequence[np.ndarray | jax.Array],
    mark_reference: Sequence[MarkReference | None],
    *,
    rows: DecodeRows,
    log_background_floor: float,
    desc: str,
    disable_progress_bar: bool,
    allow_unobserved: bool = False,
) -> Iterator[ElectrodeSpikes]:
    """Yield every electrode's decoding spikes in the requested rows.

    For each electrode in order: select its spikes in ``rows``, select and
    check their marks, skip the electrode if it has no spikes there and form
    the background intensity.

    Parameters
    ----------
    spike_times : sequence of array, each shape (n_spikes,)
        Decoding spike times per electrode, in seconds.
    spike_waveform_features : sequence of array, each shape (n_spikes, n_features)
        Decoding waveform features per electrode, row-paired with the times.
    mark_reference : sequence of MarkReference or None
        Reference mark density per electrode (None: the bare background rate).
    rows : DecodeRows
        The prediction's decode grid, requested rows and spike preparation.
    log_background_floor : float
        Log background rate in the algorithm's intensity units.
    desc : str
        Progress bar label.
    disable_progress_bar : bool
        Whether to hide the progress bar.
    allow_unobserved : bool, optional
        Accept NaN features as unobserved readings (see
        ``select_decode_marks``), by default False.

    Yields
    ------
    spikes : ElectrodeSpikes
        One electrode's spikes, for each electrode with spikes in the rows.
    """
    for electrode, (times, features, reference) in enumerate(
        tqdm(
            zip(spike_times, spike_waveform_features, mark_reference, strict=True),
            desc=desc,
            unit="electrode",
            disable=disable_progress_bar,
            total=len(spike_times),
        )
    ):
        selection = select_spikes_in_rows(
            times,
            rows.start,
            rows.stop,
            time_edges=rows.time_edges,
            _spike_time_order=rows.spike_time_order,
        )
        # Checked even without spikes in the rows: the features must pair
        # with the spike times.
        marks = select_decode_marks(
            features, selection, electrode, allow_unobserved=allow_unobserved
        )
        if marks.shape[0] == 0:
            continue
        yield ElectrodeSpikes(
            electrode,
            times,
            selection,
            marks,
            background_log_intensity(reference, marks, log_background_floor),
        )


def add_electrode_spike_terms(
    log_likelihood: jax.Array,
    spike_times: Sequence[np.ndarray | jax.Array],
    spike_waveform_features: Sequence[np.ndarray | jax.Array],
    mark_reference: Sequence[MarkReference | None],
    electrode_models: Sequence[_Model],
    add_electrode: Callable[[jax.Array, ElectrodeSpikes, _Model], jax.Array],
    *,
    rows: DecodeRows,
    log_background_floor: float,
    desc: str,
    disable_progress_bar: bool,
    marginal_model: Callable[[_Model, np.ndarray], _Model] | None = None,
) -> jax.Array:
    """Add every electrode's spike terms to the log likelihood of the rows.

    For each electrode with spikes in ``rows`` (see
    ``electrode_spikes_in_rows``), in order, call ``add_electrode``.

    With ``marginal_model``, NaN features are unobserved readings. An
    electrode whose spikes are all fully observed is added as without it;
    otherwise its spikes are split by their pattern of observed features and
    ``add_electrode`` is called once per pattern, on those spikes' observed
    features with ``marginal_model(model, observed)`` (the fitted model for
    the fully observed pattern). Spike terms add over spikes, so the sum is
    each spike scored by the model marginalised to its own features.

    Parameters
    ----------
    log_likelihood : jax.Array, shape (n_rows,) or (n_rows, n_bins)
        The starting log likelihood, usually the expected-count term.
    spike_times : sequence of array, each shape (n_spikes,)
        Decoding spike times per electrode, in seconds.
    spike_waveform_features : sequence of array, each shape (n_spikes, n_features)
        Decoding waveform features per electrode, row-paired with the times.
    mark_reference : sequence of MarkReference or None
        Reference mark density per electrode (None: the bare background rate).
    electrode_models : sequence
        The algorithm's fitted terms per electrode, passed to ``add_electrode``.
    add_electrode : callable
        ``add_electrode(log_likelihood, spikes, model)`` returns
        ``log_likelihood`` plus the electrode's spike terms.
    rows : DecodeRows
        The prediction's decode grid, requested rows and spike preparation.
    log_background_floor : float
        Log background rate in the algorithm's intensity units.
    desc : str
        Progress bar label.
    disable_progress_bar : bool
        Whether to hide the progress bar.
    marginal_model : callable, optional
        ``marginal_model(model, observed)`` returns the electrode's model on
        the features where the boolean ``observed`` is True. By default None:
        NaN features are refused.

    Returns
    -------
    log_likelihood : jax.Array, same shape as the input
    """
    for spikes in electrode_spikes_in_rows(
        spike_times,
        spike_waveform_features,
        mark_reference,
        rows=rows,
        log_background_floor=log_background_floor,
        desc=desc,
        disable_progress_bar=disable_progress_bar,
        allow_unobserved=marginal_model is not None,
    ):
        model = electrode_models[spikes.electrode]
        if marginal_model is None or model is None or not np.isnan(spikes.marks).any():
            log_likelihood = add_electrode(log_likelihood, spikes, model)
            continue
        patterns, pattern_of_spike = observation_patterns(spikes.marks)
        for index, observed in enumerate(patterns):
            log_likelihood = add_electrode(
                log_likelihood,
                spikes.observed_subset(pattern_of_spike == index, observed),
                model if observed.all() else marginal_model(model, observed),
            )
    return log_likelihood
