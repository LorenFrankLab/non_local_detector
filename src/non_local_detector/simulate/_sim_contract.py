"""Simulator contract for decoder-ready outputs.

This module defines the standard output format for clusterless simulation
functions, ensuring compatibility with decoder APIs without intermediate
conversions. It lives in the production ``simulate`` package (not ``tests``) so
production simulators do not depend on the test package. Import it from
``non_local_detector.simulate``.
"""

from dataclasses import dataclass

import numpy as np

from non_local_detector.environment import Environment


@dataclass(frozen=True, eq=False)
class ClusterlessSimOutput:
    """Standard output format for clusterless simulations.

    This dataclass defines the contract between simulator functions and
    decoder APIs. All times are in seconds, and spike data is organized
    per-electrode for direct consumption by likelihood models.

    Attributes
    ----------
    position_time : np.ndarray, shape (n_time_position,)
        Timestamps for position samples in seconds, monotonically increasing.
    position : np.ndarray, shape (n_time_position, n_pos_dims)
        Position coordinates at each position_time.
    edges : np.ndarray, shape (n_time_bins + 1,)
        Decoding time bin edges in seconds, monotonically increasing.
        Defines intervals [edges[i], edges[i+1]) for decoding.
    spike_times : list of np.ndarray, length n_electrodes
        Per-electrode spike times in seconds. Each array has shape (n_spikes_e,)
        and is strictly increasing. Empty electrodes have shape (0,).
    spike_waveform_features : list of np.ndarray, length n_electrodes
        Per-electrode spike waveform features. Each array has shape
        (n_spikes_e, n_features). Empty electrodes have shape (0, n_features).
    environment : Environment
        Environment object defining spatial layout and place fields.
    bin_widths : np.ndarray | None, shape (n_time_bins,), optional
        Bin widths in seconds, computed as np.diff(edges). Provided for
        convenience; can be None if not pre-computed.

    Notes
    -----
    - All times must be finite (no NaN, no inf).
    - Spike times must be strictly increasing within each electrode.
    - Spike waveform features must be finite (no NaN).
    - Electrode indices match between spike_times and spike_waveform_features.
    - For empty electrodes, spike_times[e] has shape (0,) and
      spike_waveform_features[e] has shape (0, n_features).
    """

    position_time: np.ndarray
    position: np.ndarray
    edges: np.ndarray
    spike_times: list[np.ndarray]
    spike_waveform_features: list[np.ndarray]
    environment: Environment
    bin_widths: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Enforce the documented contract at construction time.

        Catches simulator bugs (mismatched per-electrode lists, non-finite or
        non-increasing times, ragged feature arrays) at the boundary instead of
        deep inside a decoder, where the failure mode is opaque.
        """
        if len(self.spike_times) != len(self.spike_waveform_features):
            raise ValueError(
                "spike_times and spike_waveform_features must have one entry per "
                f"electrode; got {len(self.spike_times)} and "
                f"{len(self.spike_waveform_features)}"
            )
        for name in ("position_time", "position", "edges"):
            array = getattr(self, name)
            if not np.all(np.isfinite(array)):
                raise ValueError(f"{name} must be finite (no NaN/inf)")
        if self.position_time.ndim != 1:
            raise ValueError("position_time must be 1-D, shape (n_time_position,)")
        if not np.all(np.diff(self.position_time) > 0):
            raise ValueError("position_time must be strictly increasing")
        if self.position.ndim != 2:
            raise ValueError(
                "position must be 2-D, shape (n_time_position, n_pos_dims)"
            )
        if self.edges.ndim != 1 or self.edges.size < 2:
            raise ValueError("edges must be a 1-D array with at least two entries")
        if not np.all(np.diff(self.edges) > 0):
            raise ValueError("edges must be strictly increasing")
        if len(self.position_time) != len(self.position):
            raise ValueError(
                "position_time and position must have the same length; got "
                f"{len(self.position_time)} and {len(self.position)}"
            )
        for electrode, (times, features) in enumerate(
            zip(self.spike_times, self.spike_waveform_features, strict=True)
        ):
            if times.ndim != 1:
                raise ValueError(
                    f"Electrode {electrode}: spike_times must be 1-D, shape "
                    f"(n_spikes,); got ndim {times.ndim}"
                )
            if features.ndim != 2:
                raise ValueError(
                    f"Electrode {electrode}: spike_waveform_features must be 2-D, "
                    f"shape (n_spikes, n_features); got ndim {features.ndim}"
                )
            if times.shape[0] != features.shape[0]:
                raise ValueError(
                    f"Electrode {electrode}: spike_times has {times.shape[0]} "
                    f"entries but spike_waveform_features has {features.shape[0]}"
                )
            if times.size and not np.all(np.isfinite(times)):
                raise ValueError(f"Electrode {electrode}: spike_times must be finite")
            if times.size > 1 and not np.all(np.diff(times) > 0):
                raise ValueError(
                    f"Electrode {electrode}: spike_times must be strictly increasing"
                )
            if features.size and not np.all(np.isfinite(features)):
                raise ValueError(
                    f"Electrode {electrode}: spike_waveform_features must be finite"
                )
        if self.bin_widths is not None:
            expected = np.diff(self.edges)
            if self.bin_widths.shape != expected.shape or not np.allclose(
                self.bin_widths, expected
            ):
                raise ValueError("bin_widths must equal np.diff(edges)")
