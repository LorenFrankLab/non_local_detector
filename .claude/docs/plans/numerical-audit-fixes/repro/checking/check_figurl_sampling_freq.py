"""Replicate figurl_1D.get_sampling_freq (sortingview is not installed, so the
function body is copied verbatim from src/non_local_detector/visualization/figurl_1D.py:72-86)."""

import numpy as np


def get_sampling_freq(times):
    round_times = np.floor(1000 * times)
    median_delta_t_ms = np.median(np.diff(round_times)).item()
    return 1000 / median_delta_t_ms


for fs in [500, 1000, 250, 400, 1500, 2000, 300, 600]:
    t = np.arange(20_000) / fs
    print(f"true {fs:5d} Hz -> get_sampling_freq = {get_sampling_freq(t):.3f} Hz")
# offset start time typical of real recordings
t = 1_634_567_890.123 + np.arange(20_000) / 500
print("500 Hz with epoch-time offset ->", get_sampling_freq(t))
