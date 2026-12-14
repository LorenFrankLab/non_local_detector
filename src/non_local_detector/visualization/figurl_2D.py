"""Interactive figurl view for 2D decoding results (requires ``sortingview``)."""

import numpy as np

from non_local_detector.visualization._optional import sortingview_available

__all__ = [
    "create_2D_decode_view",
    "create_interactive_2D_decoding_figurl",
]


_UINT16_MAX = int(np.iinfo(np.uint16).max)


def validate_grid_within_uint16(x_count: int, y_count: int) -> int:
    """Validate that an ``x_count`` x ``y_count`` grid's bin indices fit in uint16.

    ``figurl_2D`` stores linearized 2D position bin indices as ``uint16`` to match
    the downstream sortingview ``DecodedPositionData`` schema. The linearization
    (see ``generate_linearization_function``) maps the grid to indices
    ``0 .. x_count*y_count - 1``, so the largest index that must be stored is
    ``n_position_bins - 1``. The grid is representable iff that maximum index fits
    in ``uint16`` (i.e. ``n_position_bins <= np.iinfo(np.uint16).max + 1``).

    Parameters
    ----------
    x_count, y_count : int
        Number of position bins along each axis.

    Returns
    -------
    n_position_bins : int
        ``x_count * y_count``.

    Raises
    ------
    ValueError
        If the largest linear bin index (``n_position_bins - 1``) would exceed
        ``np.iinfo(np.uint16).max``.
    """
    n_position_bins = x_count * y_count
    max_linear_index = n_position_bins - 1
    if max_linear_index > _UINT16_MAX:
        msg = (
            f"figurl_2D decoded-position rendering currently supports grids whose "
            f"largest linear bin index fits in uint16 (up to {_UINT16_MAX + 1} "
            f"bins); got {n_position_bins} bins "
            f"(x_count={x_count}, y_count={y_count}), whose largest linear index "
            f"{max_linear_index} exceeds {_UINT16_MAX}. The sortingview "
            f"DecodedPositionData schema receives 'locations' as uint16; verify "
            f"the schema before widening the dtype here."
        )
        raise ValueError(msg)
    return n_position_bins


if sortingview_available():
    from collections.abc import Callable
    from typing import Any, cast

    import numpy as np
    import sortingview.views as vv
    import sortingview.views.franklab as vvf
    import xarray as xr

    from non_local_detector.analysis.posterior import (
        _on_environment_grid,
        _state_probabilities,
        get_position_posterior,
    )
    from non_local_detector.environment import Environment, get_grid, get_track_interior
    from non_local_detector.exceptions import ValidationError
    from non_local_detector.visualization.static import get_multiunit_firing_rate

    def create_static_track_animation(
        *,
        track_rect_width: float,
        track_rect_height: float,
        ul_corners: np.ndarray,
        timestamps: np.ndarray,
        positions: np.ndarray,
        compute_real_time_rate: bool = False,
        head_dir: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Create a static track animation object.

        Parameters
        ----------
        track_rect_width : float
            Width of each track bin rectangle.
        track_rect_height : float
            Height of each track bin rectangle.
        ul_corners : np.ndarray, shape (2, n_corners)
            x and y coordinates of the upper left corner of each track bin.
        timestamps : np.ndarray, shape (n_time,)
            Position sample times; shifted in place when the first exceeds 5000.
        positions : np.ndarray, shape (2, n_time)
            x and y position at each timestamp.
        compute_real_time_rate : bool, optional
            If True, store the sampling frequency in Hz estimated from the
            median timestamp difference.
        head_dir : np.ndarray, shape (n_time,), optional
            Head direction at each timestamp.

        Returns
        -------
        static_track_animation : dict
        """
        # float32 gives about 7 digits of decimal precision; we want 3 digits right of the decimal.
        # So need to compress-store the timestamp if the start is greater than say 5000.
        first_timestamp = 0
        if timestamps[0] > 5000:
            first_timestamp = timestamps[0]
            timestamps -= first_timestamp
        data = {
            "type": "TrackAnimation",
            "trackBinWidth": track_rect_width,
            "trackBinHeight": track_rect_height,
            "trackBinULCorners": ul_corners.astype(np.float32),
            "totalRecordingFrameLength": len(timestamps),
            "timestamps": timestamps.astype(np.float32),
            "positions": positions.astype(np.float32),
            "xmin": np.min(ul_corners[0]),
            "xmax": np.max(ul_corners[0]) + track_rect_width,
            "ymin": np.min(ul_corners[1]),
            "ymax": np.max(ul_corners[1]) + track_rect_height,
            # Speed: should this be displayed?
            # TODO: Better approach for accommodating further data streams
        }
        if head_dir is not None:
            # print(f'Loading head direction: {head_dir}')
            data["headDirection"] = head_dir.astype(np.float32)
        if compute_real_time_rate:
            median_delta_t = np.median(np.diff(timestamps))
            sampling_frequency_Hz = 1 / median_delta_t
            data["samplingFrequencyHz"] = sampling_frequency_Hz
        if first_timestamp > 0:
            data["timestampStart"] = first_timestamp

        return data

    def get_base_track_information(
        base_probabilities: xr.DataArray,
    ) -> tuple[int, float, float, int, float, float]:
        """Return the x/y bin counts, minima and widths of the base track.

        The positions are bin centers of a uniform grid, of which rows and
        columns can be absent (a posterior over the bins on the track has
        none where no bin is on it): the width is the smallest spacing, and
        the count spans the positions at that width.
        """
        x_min, x_width, x_count = _uniform_axis(base_probabilities.x_position.values)
        y_min, y_width, y_count = _uniform_axis(base_probabilities.y_position.values)
        return (x_count, x_min, x_width, y_count, y_min, y_width)

    def _uniform_axis(centers: np.ndarray) -> tuple[float, float, int]:
        """Smallest center, spacing and number of bins from it to the largest."""
        lowest, highest = float(np.min(centers)), float(np.max(centers))
        width = round(float(np.min(np.diff(np.sort(centers)))), 6)
        return lowest, width, round((highest - lowest) / width) + 1

    def memo_linearize(
        t: tuple[float, float, float],
        /,
        location_lookup: dict[tuple[float, float], int],
        x_count: int,
        x_min: float,
        x_width: float,
        y_min: float,
        y_width: float,
    ) -> int:
        """Memoized linearization function.

        Parameters
        ----------
        t : tuple[float, float, float]
            Entry of the stacked index; the last two elements are the y and x
            positions.
        location_lookup : dict[tuple[float, float], int]
            Cache from ``(x, y)`` to linear index; updated in place.
        x_count : int
            Number of x positions.
        x_min : float
            Smallest x position.
        x_width : float
            Spacing between x positions.
        y_min : float
            Smallest y position.
        y_width : float
            Spacing between y positions.

        Returns
        -------
        linearize_location : int
        """
        (_, y, x) = t
        my_tuple = (x, y)
        if my_tuple not in location_lookup:
            lin = x_count * round((y - y_min) / y_width) + round((x - x_min) / x_width)
            location_lookup[my_tuple] = lin
        return location_lookup[my_tuple]

    def generate_linearization_function(
        location_lookup: dict[tuple[float, float], int],
        x_count: int,
        x_min: float,
        x_width: float,
        y_min: float,
        y_width: float,
    ) -> Callable[[tuple[float, float, float]], int]:
        """Generate a linearization function.

        Parameters
        ----------
        location_lookup : dict[tuple[float, float], int]
            Cache from ``(x, y)`` to linear index; updated in place.
        x_count : int
            Number of x positions.
        x_min : float
            Smallest x position.
        x_width : float
            Spacing between x positions.
        y_min : float
            Smallest y position.
        y_width : float
            Spacing between y positions.

        Returns
        -------
        linearization_fn : Callable[[tuple[float, float, float]], int]
        """
        args: dict[str, Any] = {
            "location_lookup": location_lookup,
            "x_count": x_count,
            "x_min": x_min,
            "x_width": x_width,
            "y_min": y_min,
            "y_width": y_width,
        }

        def inner(t: tuple[float, float, float]) -> int:
            return memo_linearize(t, **args)

        return inner

    def discretize_and_trim(base_slice: xr.DataArray) -> xr.DataArray:
        """Discretizes and trims a series for visualization.

        Parameters
        ----------
        base_slice : xr.DataArray
            Probabilities with ``time``, ``y_position`` and ``x_position``
            dimensions and values in [0, 1].

        Returns
        -------
        trimmed : xr.DataArray
        """
        i = np.multiply(base_slice, 255).astype(np.uint8)
        i_stack = i.stack(unified_index=["time", "y_position", "x_position"])  # type: ignore[union-attr]

        return cast(
            "xr.DataArray", i_stack.where(i_stack > 0, drop=True).astype(np.uint8)
        )

    def get_positions(
        i_trim: xr.DataArray,
        linearization_fn: Callable[[tuple[float, float, float]], int],
    ) -> np.ndarray:
        """Get the positions.

        Parameters
        ----------
        i_trim : xr.Dataset
            Discretized, trimmed probabilities with a stacked ``unified_index``.
        linearization_fn : Callable[[tuple[float, float, float]], int]
            Maps a ``unified_index`` entry to a linear position index.

        Returns
        -------
        positions : np.ndarray, shape (n_time,)
        """
        linearizer_map = map(linearization_fn, i_trim.unified_index.values)
        return np.array(list(linearizer_map), dtype=np.uint16)

    def get_observations_per_frame(
        i_trim: xr.DataArray, base_slice: xr.DataArray
    ) -> np.ndarray:
        """Get the observations per frame.

        Parameters
        ----------
        i_trim : xr.DataArray
            Discretized, trimmed probabilities with a ``time`` coordinate per
            retained entry.
        base_slice : xr.DataArray
            Full-resolution data whose ``time`` coordinate defines the frames.

        Returns
        -------
        observations_per_frame : np.ndarray, shape (n_time,)
        """
        (times, time_counts_np) = np.unique(i_trim.time.values, return_counts=True)
        time_counts = xr.DataArray(time_counts_np, coords={"time": times})
        raw_times = base_slice.time
        (_, good_counts) = xr.align(raw_times, time_counts, join="left", fill_value=0)
        return good_counts.values.astype(np.uint8)

    def extract_slice_data(
        base_slice: xr.DataArray,
        location_fn: Callable[[tuple[float, float, float]], int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract slice data.

        Parameters
        ----------
        base_slice : xr.DataArray
            Probabilities with ``time``, ``y_position`` and ``x_position``
            dimensions.
        location_fn : Callable[[tuple[float, float, float]], int]
            Maps a stacked index entry to a linear position index.

        Returns
        -------
        i_trim : np.ndarray, shape (n_time,)
        positions : np.ndarray, shape (n_time,)
        observations_per_frame : np.ndarray, shape (n_time,)
        """
        i_trim = discretize_and_trim(base_slice)

        positions = get_positions(i_trim, location_fn)
        observations_per_frame = get_observations_per_frame(i_trim, base_slice)
        return i_trim.values, positions, observations_per_frame

    def process_decoded_data(posterior: xr.DataArray) -> dict[str, Any]:
        """Process decoded data.

        Parameters
        ----------
        posterior : xr.DataArray
            Posterior over ``time``, ``y_position`` and ``x_position``.

        Returns
        -------
        vis_data : dict[str, Any]
        """
        frame_step_size = 100_000
        location_lookup: dict[tuple[float, float], int] = {}

        (
            x_count,
            x_min,
            x_width,
            y_count,
            y_min,
            y_width,
        ) = get_base_track_information(posterior)
        validate_grid_within_uint16(x_count, y_count)
        location_fn = generate_linearization_function(
            location_lookup, x_count, x_min, x_width, y_min, y_width
        )

        total_frame_count = len(posterior.time)
        final_frame_bounds = np.zeros(total_frame_count, dtype=np.uint8)
        # intentionally oversized preallocation--will trim later
        # Note: By definition there can't be more than 255 observations per frame (since we drop any observation
        # lower than 1/255 and the probabilities for any frame sum to 1). However, this preallocation may be way
        # too big for memory for long recordings. We could use a smaller one, but would need to include logic
        # to expand the length of the array if its actual allocated bounds are exceeded.
        final_values = np.zeros(total_frame_count * 255, dtype=np.uint8)
        final_locations = np.zeros(total_frame_count * 255, dtype=np.uint16)

        frames_done = 0
        total_observations = 0
        while frames_done <= total_frame_count:
            base_slice = posterior.isel(
                time=slice(frames_done, frames_done + frame_step_size)
            )
            observations, positions, observations_per_frame = extract_slice_data(
                base_slice, location_fn
            )
            final_frame_bounds[
                frames_done : frames_done + len(observations_per_frame)
            ] = observations_per_frame
            final_values[
                total_observations : total_observations + len(observations)
            ] = observations
            final_locations[
                total_observations : total_observations + len(observations)
            ] = positions
            total_observations += len(observations)
            frames_done += frame_step_size
        # These were intentionally oversized in preallocation; trim to the number of actual values.
        final_values.resize(total_observations)
        final_locations.resize(total_observations)

        return {
            "type": "DecodedPositionData",
            "xmin": x_min,
            "binWidth": x_width,
            "xcount": x_count,
            "ymin": y_min,
            "binHeight": y_width,
            "ycount": y_count,
            "uniqueLocations": np.unique(final_locations),
            "values": final_values,
            "locations": final_locations,
            "frameBounds": final_frame_bounds,
        }

    def create_track_animation_object(
        *, static_track_animation: Any
    ) -> vvf.TrackPositionAnimationV1:
        """Build the track animation object from a static track animation."""
        if "decodedData" in static_track_animation:
            decoded_data = static_track_animation["decodedData"]
            decoded_data_obj = vvf.DecodedPositionData(
                x_min=decoded_data["xmin"],
                x_count=decoded_data["xcount"],
                y_min=decoded_data["ymin"],
                y_count=decoded_data["ycount"],
                bin_width=decoded_data["binWidth"],
                bin_height=decoded_data["binHeight"],
                values=decoded_data["values"].astype(np.int16),
                locations=decoded_data["locations"],
                frame_bounds=decoded_data["frameBounds"].astype(np.int16),
            )
        else:
            decoded_data_obj = None

        timestamp_start = static_track_animation.get("timestampStart", None)
        head_direction = static_track_animation.get("headDirection", None)
        return vvf.TrackPositionAnimationV1(
            track_bin_width=static_track_animation["trackBinWidth"],
            track_bin_height=static_track_animation["trackBinHeight"],
            track_bin_ul_corners=static_track_animation["trackBinULCorners"],
            total_recording_frame_length=static_track_animation[
                "totalRecordingFrameLength"
            ],
            timestamp_start=timestamp_start,
            timestamps=static_track_animation["timestamps"],
            positions=static_track_animation["positions"],
            x_min=static_track_animation["xmin"],
            x_max=static_track_animation["xmax"],
            y_min=static_track_animation["ymin"],
            y_max=static_track_animation["ymax"],
            sampling_frequency_hz=static_track_animation["samplingFrequencyHz"],
            head_direction=head_direction,
            decoded_data=decoded_data_obj,
        )

    def get_ul_corners(width: float, height: float, centers: np.ndarray) -> np.ndarray:
        """Get the upper left corners.

        Parameters
        ----------
        width : float
            Bin width.
        height : float
            Bin height.
        centers : np.ndarray, shape (n_centers, 2)
            x and y coordinates of the bin centers.

        Returns
        -------
        corners : np.ndarray, shape (n_centers, 2)
        """
        ul = np.subtract(centers, (width / 2, -height / 2))

        # Reshape so we have an x array and a y array
        return cast("np.ndarray", ul.T)

    def make_track(
        position: np.ndarray, bin_size: float = 1.0
    ) -> tuple[float, float, np.ndarray]:
        """Make a track.

        Parameters
        ----------
        position : np.ndarray, shape (n_time, 2)
            x and y position samples used to build the grid.
        bin_size : float, optional
            Side length of a grid bin.

        Returns
        -------
        bin_width : float
        bin_height : float
        upper_left_points : np.ndarray, shape (n_track_bins, 2)
        """
        (edges, _, place_bin_centers, _) = get_grid(position, bin_size)
        is_track_interior = get_track_interior(position, edges)

        # bin dimensions are the difference between bin centers in the x and y directions.
        bin_width = np.max(np.diff(place_bin_centers, axis=0)[:, 0])
        bin_height = np.max(np.diff(place_bin_centers, axis=0)[:, 1])

        # so we can represent the track as a collection of rectangles of width bin_width and height bin_height,
        # centered on the values of place_bin_centers where track_interior = true.
        # Note, the original code uses Fortran ordering.
        true_ctrs = place_bin_centers[is_track_interior.ravel()]
        upper_left_points = get_ul_corners(bin_width, bin_height, true_ctrs)

        return bin_width, bin_height, upper_left_points

    def create_2D_decode_view(
        position_time: np.ndarray,
        position: np.ndarray,
        interior_place_bin_centers: np.ndarray,
        place_bin_size: np.ndarray | tuple[float, float],
        posterior: xr.DataArray,
        head_dir: np.ndarray | None = None,
    ) -> vvf.TrackPositionAnimationV1:
        """Create a 2D decoding movie view.

        Parameters
        ----------
        position_time : np.ndarray, shape (n_time,)
            Position sample times.
        position : np.ndarray, shape (n_time, 2)
            x and y position at each time.
        interior_place_bin_centers : np.ndarray, shape (n_track_bins, 2)
            Centers of the bins in the track interior.
        place_bin_size : np.ndarray, shape (2, 1)
            Bin width and height.
        posterior : xr.DataArray, shape (n_time, n_position_bins)
            Posterior over the position bins at each time.
        head_dir : np.ndarray, optional
            Head direction at each time.

        Returns
        -------
        view : vvf.TrackPositionAnimationV1

        """
        if position_time.shape[0] != position.shape[0]:
            msg = "position_time and position must have the same length"
            raise ValidationError(
                msg,
                expected=f"position_time with {position.shape[0]} samples",
                got=f"position_time with {position_time.shape[0]} samples",
                hint="Pass position and its timestamps from the same recording.",
            )
        if posterior.shape[0] != position.shape[0]:
            msg = "posterior and position must have the same length"
            raise ValidationError(
                msg,
                expected=f"posterior with {position.shape[0]} time bins",
                got=f"posterior with {posterior.shape[0]} time bins",
                hint="Pass position sampled at the decoding time bins.",
            )

        position_time = np.squeeze(np.asarray(position_time)).copy()
        position = np.asarray(position)
        if head_dir is not None:
            head_dir = np.squeeze(np.asarray(head_dir))

        track_bin_width, track_bin_height = place_bin_size
        upper_left_points = get_ul_corners(
            track_bin_width, track_bin_height, interior_place_bin_centers
        )

        data = create_static_track_animation(
            ul_corners=upper_left_points,
            track_rect_height=track_bin_height,
            track_rect_width=track_bin_width,
            timestamps=position_time,
            positions=position.T,
            head_dir=head_dir,
            compute_real_time_rate=True,
        )
        data["decodedData"] = process_decoded_data(posterior)

        return create_track_animation_object(static_track_animation=data)

    def create_interactive_2D_decoding_figurl(
        position_time: np.ndarray,
        position: np.ndarray,
        env: Environment,
        results: xr.Dataset,
        posterior: xr.DataArray | None = None,
        spike_times: list[np.ndarray] | None = None,
        head_dir: np.ndarray | None = None,
        speed: np.ndarray | None = None,
        view_height: int = 800,
    ) -> str:
        """Create an interactive 2D decoding figure.

        Parameters
        ----------
        position_time : np.ndarray, shape (n_time_position,)
            Sample times for the position data.
        position : np.ndarray, shape (n_time_position, 2)
            x and y position at each position sample time.
        env : Environment
            Fitted environment the results were decoded in, whose track
            interior defines the displayed bins.
        results : xr.Dataset
            Decoding results; provides the time axis, state probabilities and,
            by default, the posterior.
        posterior : xr.DataArray, optional
            Defaults to the posterior over position summed over the states that
            have a position (Local and No-Spike excluded). Over every place
            bin of ``env`` or over those on the track, labelled by their bin
            centers.
        spike_times : list[np.ndarray], optional
            Spike times for each neuron.
        head_dir : np.ndarray, shape (n_time_position,), optional
            Head direction of animal
        speed : np.ndarray, shape (n_time_position,), optional
            Speed of animal
        view_height : int, optional
            Height of the visualization.

        Returns
        -------
        url : str
        """
        interior_place_bin_centers = env.place_bin_centers_[
            env.is_track_interior_.ravel()
        ]
        if posterior is None:
            posterior = get_position_posterior(results.acausal_posterior)
        posterior = _on_environment_grid(posterior, env)
        place_bin_size = (
            posterior.x_position.values[1] - posterior.x_position.values[0],
            posterior.y_position.values[1] - posterior.y_position.values[0],
        )
        decode_view = create_2D_decode_view(
            position_time=position_time,
            position=position,
            posterior=posterior,
            interior_place_bin_centers=interior_place_bin_centers,
            place_bin_size=place_bin_size,
            head_dir=head_dir,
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
            t=np.asarray(position_time),
            y=np.asarray(speed, dtype=np.float32),
            color="black",
            width=1,
        )

        if spike_times is None:
            msg = "spike_times is required for multiunit firing rate visualization"
            raise ValueError(msg)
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

        vertical_panel1_content = [
            vv.LayoutItem(decode_view, stretch=1, title="Decode"),
        ]

        vertical_panel2_content = [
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
                        items=vertical_panel1_content,
                    )
                ),
                vv.LayoutItem(
                    vv.Box(
                        direction="vertical",
                        show_titles=True,
                        items=vertical_panel2_content,
                    )
                ),
            ],
        )

        return cast("str", view.url(label="2D Decoding"))
