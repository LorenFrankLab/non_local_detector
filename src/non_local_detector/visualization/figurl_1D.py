"""Interactive figurl view for 1D decoding results (requires ``sortingview``)."""

from non_local_detector.visualization._optional import sortingview_available

__all__ = [
    "create_1D_decode_view",
    "create_interactive_1D_decoding_figurl",
]


if sortingview_available():
    from typing import cast

    import numpy as np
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

    def get_sampling_freq(times: np.ndarray) -> float:
        """Get the sampling frequency from a series of times.

        Parameters
        ----------
        times : np.ndarray, shape (n_time,)
            Sample times in seconds.

        Returns
        -------
        sampling_rate : float
        """
        round_times = np.floor(1000 * times)
        median_delta_t_ms = np.median(np.diff(round_times)).item()
        return cast("float", 1000 / median_delta_t_ms)  # from time-delta to Hz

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

        # floor(255 * probability) as uint8; the view keeps the nonzero entries,
        # frame by frame, with each entry's position bin index.
        discretized = (
            (posterior.transpose("time", "position") * 255).to_numpy().astype(np.uint8)
        )
        frame, bin_index = np.nonzero(discretized)
        time = posterior["time"].to_numpy()
        sampling_freq = get_sampling_freq(time)
        start_time_sec = time[0]
        if ref_time_sec is not None:
            start_time_sec = start_time_sec - ref_time_sec

        return vvf.DecodedLinearPositionData(
            values=discretized[frame, bin_index],
            positions=bin_index.astype(np.uint16),
            frame_bounds=np.bincount(frame, minlength=len(discretized)).astype(
                np.uint8
            ),
            positions_key=posterior["position"].to_numpy().astype(np.float32),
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
            results, *fitted_states(detector)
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
