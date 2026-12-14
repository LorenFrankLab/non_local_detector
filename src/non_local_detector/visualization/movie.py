"""Create movies of 2D decoding results."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar  # type: ignore[import-untyped]  # mpl_toolkits ships no stubs

from non_local_detector.analysis.posterior import (
    _on_environment_grid,
    get_position_posterior,
    maximum_a_posteriori_estimate,
)
from non_local_detector.exceptions import ValidationError
from non_local_detector.visualization._parallel_video_writer import (
    VideoConfig,
    create_parallel_video,
)
from non_local_detector.visualization.static import get_multiunit_firing_rate

if TYPE_CHECKING:
    from matplotlib.figure import Figure

    from non_local_detector.environment import Environment
    from non_local_detector.models.base import _DetectorBase

__all__ = [
    "make_single_environment_movie",
]


def make_single_environment_movie(
    time_slice: slice,
    classifier: _DetectorBase,
    results: xr.Dataset,
    position_info: pd.DataFrame,
    spike_times: list[np.ndarray],
    movie_name: str = "video_name.mp4",
    sampling_frequency: float = 500,
    video_slowdown: float = 8,
    position_name: list[str] | None = None,
    direction_name: str = "head_orientation",
    vmax: float = 0.07,
) -> str:
    """Generate a movie of the decoding results for a single environment.

    Parameters
    ----------
    time_slice : slice
        Rows of ``results`` and ``position_info`` to render, one frame per
        row. Any slice works, e.g. ``slice(None, 500)``. The firing-rate panel
        shows the 250 rows on either side of each frame's row, cut at the
        start and end of the recording.
    classifier : _DetectorBase
        Fitted detector/classifier with environment information.
    results : xr.Dataset
        Decoding results from predict() or estimate_parameters().
    position_info : pd.DataFrame
        Position data indexed by time, with columns for position and direction,
        one row per time of ``results``.
    spike_times : list[np.ndarray]
        Spike times per neuron/electrode.
    movie_name : str, optional
        Output file path for the movie, by default "video_name.mp4".
    sampling_frequency : float, optional
        Sampling frequency in Hz, by default 500.
    video_slowdown : float, optional
        Factor to slow down the video relative to real time, by default 8.
    position_name : list[str] | None, optional
        Column names for x and y position in position_info.
        If None, uses ["head_position_x", "head_position_y"].
    direction_name : str, optional
        Column name for head direction in position_info, by default "head_orientation".
    vmax : float, optional
        Maximum value for posterior colormap, by default 0.07.

    Returns
    -------
    str
        Path to the output movie file.

    Raises
    ------
    ValidationError
        If ``position_info`` does not have one row per time of ``results``, or
        ``time_slice`` selects no rows.
    """
    position_name = (
        ["head_position_x", "head_position_y"]
        if position_name is None
        else position_name
    )
    n_rows = len(position_info)
    if results.sizes["time"] != n_rows:
        msg = (
            "make_single_environment_movie needs one position_info row per result time"
        )
        raise ValidationError(
            msg,
            expected=f"position_info with {results.sizes['time']} rows",
            got=f"position_info with {n_rows} rows",
            hint="Interpolate the tracking to the decode bin centers first, "
            "e.g. with non_local_detector.analysis.align_tracking_to_results.",
        )
    frame_rows = np.arange(n_rows)[time_slice]
    if frame_rows.size == 0:
        msg = "make_single_environment_movie: time_slice selects no rows"
        raise ValidationError(
            msg,
            expected=f"a slice selecting at least one of the {n_rows} rows",
            got=f"{time_slice!r}",
            hint="Give the rows to render, e.g. slice(0, 500).",
        )

    multiunit_firing_rate = pd.DataFrame(
        get_multiunit_firing_rate(
            spike_times, position_info.index.to_numpy().squeeze()
        ),
        index=position_info.index,
        columns=["firing_rate"],
    )

    # Prepare data
    posterior = _spatial_posterior_for_movie(
        results, time_slice, classifier.environments_[0]
    )
    # NaN (no dot) for frames with no mass on a position bin.
    map_position = maximum_a_posteriori_estimate(posterior)

    position = np.asarray(position_info.iloc[time_slice][position_name])
    direction = np.asarray(position_info.iloc[time_slice][direction_name])

    # The firing rate within 250 rows of every frame's row, cut at the start
    # and end of the recording, and each frame's row in it.
    window_size = 501
    window_ind = np.arange(window_size) - window_size // 2
    rate_start = max(frame_rows.min() + window_ind[0], 0)
    rate_stop = min(frame_rows.max() + window_ind[-1] + 1, n_rows)
    rate = multiunit_firing_rate.iloc[rate_start:rate_stop]
    x_min = float(position_info[position_name[0]].min()) - 10
    x_max = float(position_info[position_name[0]].max()) + 10
    y_min = float(position_info[position_name[1]].min()) - 10
    y_max = float(position_info[position_name[1]].max()) + 10

    # Pack everything into frame_data (must be pickle-able: dicts, numpy arrays, etc.)
    frame_data = {
        "posterior": posterior,
        "position": position,
        "direction": direction,
        "map_position": map_position,
        "window_ind": window_ind,
        "rate": np.asarray(rate).squeeze(),  # Convert to numpy for pickle
        "rate_center": frame_rows - rate_start,
        "xy_limits": (x_min, x_max, y_min, y_max),
        "sampling_frequency": sampling_frequency,
        "position_info": position_info,
        "position_name": position_name,
        "vmax": vmax,
        "r": 4,  # Direction arrow length
    }

    # Configure video
    fps = sampling_frequency / video_slowdown
    config = VideoConfig(
        fps=fps,
        dpi=200,
        max_workers=4,
        bitrate_kbps=8000,  # High quality for scientific visualization
        overwrite=True,
    )

    # Create video
    n_frames = posterior.shape[0]
    return create_parallel_video(
        n_frames=n_frames,
        output_path=movie_name,
        render_frame_func=_render_single_env_frame,
        setup_figure_func=_setup_single_env_figure,
        frame_data=frame_data,
        config=config,
    )


# Define these at MODULE LEVEL (required for pickle-ability)
def _spatial_posterior_for_movie(
    results: xr.Dataset, time_slice: slice, environment: Environment
) -> xr.DataArray:
    """Posterior over position, summed over the states that have a position.

    Position-less states (Local, No-Spike) are excluded, so the frames show the
    spatial states' probability only.

    Returns
    -------
    xr.DataArray, shape (n_time, n_x_bins, n_y_bins)
        Over every place bin of ``environment``, NaN off the track interior.
    """
    return _on_environment_grid(
        get_position_posterior(results.acausal_posterior.isel(time=time_slice)),
        environment,
    ).where(environment.is_track_interior_)


def _setup_single_env_figure() -> tuple[Figure, dict[str, Any]]:
    """Set up figure for single environment movie."""
    with plt.style.context("dark_background"):
        fig, axes_array = plt.subplots(
            2,
            1,
            figsize=(6, 6),
            gridspec_kw={"height_ratios": [5, 1]},
            constrained_layout=False,
        )

        # Store all artists and axes in a dict
        axes = {"fig": fig, "ax0": axes_array[0], "ax1": axes_array[1]}

        # Setup top axis
        axes["ax0"].tick_params(colors="white", which="both")
        axes["ax0"].spines["bottom"].set_color("white")
        axes["ax0"].spines["left"].set_color("white")
        axes["ax0"].spines["top"].set_color("black")
        axes["ax0"].spines["right"].set_color("black")
        axes["ax0"].axis("off")

        # Setup bottom axis
        axes["ax1"].set_xlabel("Time [s]")
        axes["ax1"].set_ylabel("Multiunit\n[spikes/s]")
        axes["ax1"].set_facecolor("black")
        axes["ax1"].spines["top"].set_color("black")
        axes["ax1"].spines["right"].set_color("black")

        # Create artists (will be updated each frame)
        axes["position_dot"] = axes["ax0"].scatter(
            [], [], s=80, zorder=102, color="magenta", label="actual position"
        )
        (axes["position_line"],) = axes["ax0"].plot(
            [], [], color="magenta", linewidth=5
        )
        axes["map_dot"] = axes["ax0"].scatter(
            [], [], s=80, zorder=102, color="green", label="decoded position"
        )
        (axes["map_line"],) = axes["ax0"].plot([], [], "green", linewidth=3)
        axes["mesh"] = None  # Will be created on first frame
        axes["title"] = axes["ax0"].set_title("")

        # Add scalebar
        fontprops = fm.FontProperties(size=16)
        scalebar = AnchoredSizeBar(
            axes["ax0"].transData,
            20,
            "20 cm",
            "lower right",
            pad=0.1,
            color="white",
            frameon=False,
            size_vertical=1,
            fontproperties=fontprops,
        )
        axes["ax0"].add_artist(scalebar)

        (axes["multiunit_line"],) = axes["ax1"].plot(
            [], [], color="white", linewidth=2, clip_on=False
        )

    return fig, axes


def _render_single_env_frame(
    fig: Figure,  # noqa: ARG001 -- frame-renderer signature
    axes: dict[str, Any],
    frame_idx: int,
    data: dict[str, Any],
) -> None:
    """Render a single frame for single environment movie."""
    # Update position
    axes["position_dot"].set_offsets(data["position"][frame_idx])

    r = data["r"]
    axes["position_line"].set_data(
        [
            data["position"][frame_idx, 0],
            data["position"][frame_idx, 0] + r * np.cos(data["direction"][frame_idx]),
        ],
        [
            data["position"][frame_idx, 1],
            data["position"][frame_idx, 1] + r * np.sin(data["direction"][frame_idx]),
        ],
    )

    # Update decoded position
    start_ind = max(0, frame_idx - 5)
    time_slice = slice(start_ind, frame_idx)

    axes["map_dot"].set_offsets(data["map_position"][frame_idx])
    axes["map_line"].set_data(
        data["map_position"][time_slice, 0], data["map_position"][time_slice, 1]
    )

    # Update posterior mesh
    if axes["mesh"] is None:
        # First frame this worker renders: create the mesh from it and set
        # the axis limits.
        axes["mesh"] = (
            data["posterior"]
            .isel(time=frame_idx)
            .plot(
                x="x_position",
                y="y_position",
                vmin=0.0,
                vmax=data["vmax"],
                ax=axes["ax0"],
                add_colorbar=False,
            )
        )
        axes["ax0"].set_xlabel("")
        axes["ax0"].set_ylabel("")
        x_min, x_max, y_min, y_max = data["xy_limits"]
        axes["ax0"].set_xlim(x_min, x_max)
        axes["ax0"].set_ylim(y_min, y_max)
    else:
        # Update existing mesh
        axes["mesh"].set_array(
            data["posterior"].isel(time=frame_idx).values.ravel(order="F")
        )

    # Update title
    axes["title"].set_text(
        f"time = {data['posterior'].isel(time=frame_idx).time.values:0.2f}"
    )

    # Update multiunit firing rate
    window_ind = data["window_ind"]
    sampling_frequency = data["sampling_frequency"]
    rate = data["rate"]

    # Set the bottom-axis limits once per worker. create_parallel_video
    # renders contiguous frame chunks in separate processes, each of which
    # calls the setup function once and then renders its own (global) frame
    # range, so the limits are set on the first frame each worker renders, as
    # the mesh is.
    if not axes.get("_ax1_init", False):
        axes["ax1"].set_ylim((0.0, rate.max()))
        axes["ax1"].set_xlim(
            (
                window_ind[0] / sampling_frequency,
                window_ind[-1] / sampling_frequency,
            )
        )
        axes["_ax1_init"] = True

    # The window around this frame's row, without the part past the start or
    # end of the recording.
    rate_ind = data["rate_center"][frame_idx] + window_ind
    is_inside = (rate_ind >= 0) & (rate_ind < rate.size)
    axes["multiunit_line"].set_data(
        window_ind[is_inside] / sampling_frequency, rate[rate_ind[is_inside]]
    )
