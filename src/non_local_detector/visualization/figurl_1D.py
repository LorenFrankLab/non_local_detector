"""Interactive figurl view for 1D decoding results (requires ``sortingview``)."""

import numpy as np
from numpy.typing import ArrayLike

from non_local_detector.exceptions import ValidationError
from non_local_detector.visualization._optional import sortingview_available

__all__ = [
    "create_1D_decode_view",
    "create_interactive_1D_decoding_figurl",
]


def get_sampling_freq(times: ArrayLike) -> float:
    """Get the sampling frequency from a series of times.

    The times are split into contiguous runs wherever a difference exceeds
    1.5 times the regular sample interval, taken as the 10th percentile of
    the differences (a low percentile, so that it is the one-sample interval
    even when frames are dropped as often as they are kept). The rate is the
    number of intervals inside the runs divided by the time the runs span.
    Gaps and dropped frames are thus left out, and jitter or rounding of the
    time stamps (to the millisecond, or of Unix seconds in float64) only
    moves the runs' end points.

    Parameters
    ----------
    times : array_like, shape (n_time,)
        Sample times in seconds, finite and strictly increasing.

    Returns
    -------
    sampling_rate : float
        Samples per second.

    Raises
    ------
    ValidationError
        If there are fewer than two times, or they are not finite and
        strictly increasing.
    """
    times = np.asarray(times, dtype=float)
    time_differences = np.diff(times)
    if (
        times.ndim != 1
        or times.size < 2
        or not np.all(np.isfinite(times))
        or np.any(time_differences <= 0)
    ):
        msg = "Cannot read a sampling rate from these times"
        raise ValidationError(
            msg,
            expected="finite, strictly increasing times with shape (n_time,), "
            "n_time >= 2",
            got=f"array with shape {times.shape}",
        )
    regular_interval = np.quantile(time_differences, 0.1)
    is_in_run = time_differences < 1.5 * regular_interval
    return float(np.count_nonzero(is_in_run) / np.sum(time_differences[is_in_run]))


if sortingview_available():
    from typing import cast

    import sortingview.views as vv
    import sortingview.views.franklab as vvf
    import xarray as xr

    from non_local_detector.analysis.posterior import _state_probabilities
    from non_local_detector.models._state_space import fitted_states
    from non_local_detector.models.base import _DetectorBase
    from non_local_detector.models.non_local_model import (
        _get_conditional_non_local_posterior,
    )
    from non_local_detector.visualization.static import get_multiunit_firing_rate

    def discretize_and_trim(series: xr.DataArray) -> xr.DataArray:
        """Discretizes and trims a series for visualization.

        Parameters
        ----------
        series : xr.DataArray
            Series with ``time`` and ``position`` dimensions and values in
            [0, 1], such as a posterior.

        Returns
        -------
        xr.DataArray
        """
        discretized = np.multiply(series, 255).astype(np.uint8)
        stacked = discretized.stack(unified_index=["time", "position"])  # type: ignore[union-attr]
        return cast(
            "xr.DataArray", stacked.where(stacked > 0, drop=True).astype(np.uint8)
        )

    def get_observations_per_time(
        trimmed_posterior: xr.DataArray, base_data: xr.DataArray
    ) -> np.ndarray:
        """Get the number of observations per time.

        Parameters
        ----------
        trimmed_posterior : xr.DataArray
            Discretized posterior stacked over (time, position), with a ``time``
            coordinate per retained entry.
        base_data : xr.DataArray
            Full-resolution data whose ``time`` coordinate defines the output
            length.

        Returns
        -------
        observations : np.ndarray
        """
        times, counts = np.unique(trimmed_posterior.time.values, return_counts=True)
        indexed_counts = xr.DataArray(counts, coords={"time": times})
        _, good_counts = xr.align(
            base_data.time, indexed_counts, join="left", fill_value=0
        )

        return good_counts.values.astype(np.uint8)

    def get_trimmed_bin_center_index(
        place_bin_centers: np.ndarray, trimmed_place_bin_centers: np.ndarray
    ) -> np.ndarray:
        """Get the index of the trimmed bin centers in the full bin centers.

        Parameters
        ----------
        place_bin_centers : np.ndarray, shape (n_position_bins, )
            Sorted centers of all position bins.
        trimmed_place_bin_centers : np.ndarray, shape (n_trimmed_position_bins, )
            Bin centers retained after trimming.

        Returns
        -------
        bin_ind : np.ndarray, shape (n_trimmed_position_bins, )
        """
        return np.searchsorted(
            place_bin_centers, trimmed_place_bin_centers, side="left"
        ).astype(np.uint16)

    def create_1D_decode_view(
        posterior: xr.DataArray,
        linear_position: np.ndarray | None = None,
        ref_time_sec: float | None = None,
    ) -> vvf.DecodedLinearPositionData:
        """Create a view of an interactive heatmap of position vs. time.

        Parameters
        ----------
        posterior : xr.DataArray, shape (n_time, n_position_bins)
            Posterior probability with ``time`` and ``position`` coordinates.
        linear_position : np.ndarray, shape (n_time, ), optional
            Observed linear position at each time, shown alongside the posterior.
        ref_time_sec : np.float64, optional
            Reference time for the purpose of offsetting the start time

        Returns
        -------
        view : vvf.DecodedLinearPositionData

        """
        if linear_position is not None:
            linear_position = np.asarray(linear_position).squeeze()

        trimmed_posterior = discretize_and_trim(posterior)
        observations_per_time = get_observations_per_time(trimmed_posterior, posterior)
        sampling_freq = get_sampling_freq(posterior.time)
        start_time_sec = posterior.time.values[0]
        if ref_time_sec is not None:
            start_time_sec = start_time_sec - ref_time_sec

        trimmed_bin_center_index = get_trimmed_bin_center_index(
            posterior.position.values, trimmed_posterior.position.values
        )

        return vvf.DecodedLinearPositionData(
            values=trimmed_posterior.values,
            positions=trimmed_bin_center_index,
            frame_bounds=observations_per_time,
            positions_key=posterior.position.values.astype(np.float32),
            observed_positions=linear_position,
            start_time_sec=start_time_sec,
            sampling_frequency=sampling_freq,
        )

    def create_interactive_1D_decoding_figurl(
        position: np.ndarray,
        speed: np.ndarray,
        spike_times: list[np.ndarray],
        results: xr.Dataset,
        *,
        detector: _DetectorBase,
        view_height: int = 800,
    ) -> str:
        """Interactive figurl of a 1-D decode with state probabilities.

        Parameters
        ----------
        position : np.ndarray, shape (n_time,)
            Linearized position of the animal at ``results.time``.
        speed : np.ndarray, shape (n_time,)
            Speed of the animal at ``results.time``, in cm/s.
        spike_times : list of np.ndarray
            Spike times of each neuron or electrode, in seconds.
        results : xr.Dataset
            Output of ``detector.predict``.
        detector : _DetectorBase
            Keyword-only. The fitted detector that produced ``results``. The
            decode panel shows the posterior over position given the states
            whose observation model is neither Local nor No-Spike.
        view_height : int, optional
            Keyword-only. Height of the view in pixels, by default 800.

        Returns
        -------
        url : str
            The figurl URL.
        """
        # Decode the states that are neither Local nor No-Spike, found from
        # the detector's observation models rather than the state names.
        posterior = _get_conditional_non_local_posterior(
            results, *fitted_states(detector), vars(detector).get("environments_")
        )
        decode_view = create_1D_decode_view(
            posterior=posterior,
            linear_position=position,
        )

        probability_view = vv.TimeseriesGraph()
        COLOR_CYCLE = [
            "#1f77b4",
            "#ff7f0e",
            "#2ca02c",
            "#d62728",
            "#9467bd",
            "#8c564b",
            "#e377c2",
            "#7f7f7f",
            "#bcbd22",
            "#17becf",
        ]
        for (state, probability), color in zip(
            _state_probabilities(results).items(), COLOR_CYCLE, strict=False
        ):
            probability_view.add_line_series(
                name=state,
                t=np.asarray(results.time),
                y=np.asarray(probability, dtype=np.float32),
                color=color,
                width=1,
            )

        speed_view = vv.TimeseriesGraph().add_line_series(
            name="Speed [cm/s]",
            t=np.asarray(results.time),
            y=np.asarray(speed, dtype=np.float32),
            color="black",
            width=1,
        )
        multiunit_firing_rate = get_multiunit_firing_rate(
            spike_times, results.time.values
        )
        multiunit_firing_rate_view = vv.TimeseriesGraph().add_line_series(
            name="Multiunit Rate [spikes/s]",
            t=np.asarray(results.time.values),
            y=np.asarray(multiunit_firing_rate, dtype=np.float32),
            color="black",
            width=1,
        )
        vertical_panel_content = [
            vv.LayoutItem(decode_view, stretch=3, title="Decode"),
            vv.LayoutItem(probability_view, stretch=1, title="Probability of State"),
            vv.LayoutItem(speed_view, stretch=1, title="Speed"),
            vv.LayoutItem(multiunit_firing_rate_view, stretch=1, title="Multiunit"),
        ]

        view = vv.Box(
            direction="horizontal",
            show_titles=True,
            height=view_height,
            items=[
                vv.LayoutItem(
                    vv.Box(
                        direction="vertical",
                        show_titles=True,
                        items=vertical_panel_content,
                    )
                ),
            ],
        )

        return cast("str", view.url(label="1D Decoding"))
