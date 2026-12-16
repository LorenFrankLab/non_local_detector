# Benchmark record: latest

Commit 9eaf0c42d8e4ceb5195c2faffb5718625ad0c63e (main: main), dated 2026-12-15T12:50:51-05:00.
Previous main point: adaf60a. Reference: none. Cases at this point: 26.

## Open flags

| case | point | measurement | direction | against | this point | baseline |
| --- | --- | --- | --- | --- | --- | --- |
| 2d/clusterless_kde | 9eaf0c4 | fit_first_s | better | previous adaf60a | 12.22 to 13.32 | 30.47 to 31.44 |
| 2d/clusterless_kde | 9eaf0c4 | predict_first_s | better | previous adaf60a | 96.84 to 102.12 | 161.10 to 161.98 |
| 2d/clusterless_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 51065 to 51093 | 52430 to 52477 |
| 2d/clusterless_kde | 9eaf0c4 | fit_device_peak_bytes (MiB) | better | previous adaf60a | 37 | 196 |
| 2d/clusterless_kde | 9eaf0c4 | predict_device_peak_bytes (MiB) | better | previous adaf60a | 16341 | 26130 |
| 2d/clusterless_kde | 9eaf0c4 | heldout_log_likelihood_per_s | worse | previous adaf60a | -4517 | -4517 |
| chunked/clusterless_kde | 9eaf0c4 | fit_first_s | better | previous adaf60a | 5.62 to 7.52 | 13.40 to 13.89 |
| chunked/clusterless_kde | 9eaf0c4 | predict_first_s | better | previous adaf60a | 91.78 to 107.06 | 206.20 to 210.69 |
| chunked/clusterless_kde | 9eaf0c4 | fit_host_peak_bytes (MiB) | better | previous adaf60a | 1256 to 1267 | 1352 to 1356 |
| chunked/clusterless_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 4301 to 4317 | 5149 to 5162 |
| chunked/clusterless_kde | 9eaf0c4 | fit_device_peak_bytes (MiB) | better | previous adaf60a | 14 | 165 |
| chunked/clusterless_kde | 9eaf0c4 | predict_device_peak_bytes (MiB) | worse | previous adaf60a | 3571 | 3297 |
| chunked/clusterless_kde | 9eaf0c4 | heldout_log_likelihood_per_s | worse | previous adaf60a | -4529 | -4529 |
| chunked/sorted_spikes_kde | 9eaf0c4 | fit_first_s | better | previous adaf60a | 10.96 to 12.82 | 48.66 to 49.62 |
| chunked/sorted_spikes_kde | 9eaf0c4 | predict_first_s | better | previous adaf60a | 53.73 to 55.96 | 113.43 to 115.20 |
| chunked/sorted_spikes_kde | 9eaf0c4 | fit_host_peak_bytes (MiB) | better | previous adaf60a | 1282 to 1288 | 1662 to 1668 |
| chunked/sorted_spikes_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 4665 to 4685 | 6299 to 6333 |
| chunked/sorted_spikes_kde | 9eaf0c4 | fit_device_peak_bytes (MiB) | better | previous adaf60a | 48 | 182 |
| chunked/sorted_spikes_kde | 9eaf0c4 | predict_device_peak_bytes (MiB) | better | previous adaf60a | 4673 | 9090 to 9093 |
| chunked/sorted_spikes_kde | 9eaf0c4 | heldout_log_likelihood_per_s | better | previous adaf60a | -2572 | -2572 |
| compact/clusterless_kde | 9eaf0c4 | fit_first_s | better | previous adaf60a | 5.61 to 6.18 | 13.42 to 13.87 |
| compact/clusterless_kde | 9eaf0c4 | predict_first_s | better | previous adaf60a | 101.10 to 102.99 | 142.49 to 145.80 |
| compact/clusterless_kde | 9eaf0c4 | fit_host_peak_bytes (MiB) | better | previous adaf60a | 1252 to 1264 | 1349 to 1355 |
| compact/clusterless_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 2042 to 2051 | 3669 to 3691 |
| compact/clusterless_kde | 9eaf0c4 | fit_device_peak_bytes (MiB) | better | previous adaf60a | 14 | 165 |
| compact/clusterless_kde | 9eaf0c4 | predict_device_peak_bytes (MiB) | worse | previous adaf60a | 1685 | 1047 |
| compact/sorted_spikes_kde | 9eaf0c4 | fit_first_s | better | previous adaf60a | 10.69 to 10.88 | 48.85 to 50.92 |
| compact/sorted_spikes_kde | 9eaf0c4 | predict_first_s | better | previous adaf60a | 77.95 to 81.52 | 145.25 to 147.66 |
| compact/sorted_spikes_kde | 9eaf0c4 | fit_host_peak_bytes (MiB) | better | previous adaf60a | 1285 to 1286 | 1646 to 1662 |
| compact/sorted_spikes_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 1864 to 1875 | 5225 to 5366 |
| compact/sorted_spikes_kde | 9eaf0c4 | fit_device_peak_bytes (MiB) | better | previous adaf60a | 48 | 182 |
| compact/sorted_spikes_kde | 9eaf0c4 | predict_device_peak_bytes (MiB) | better | previous adaf60a | 2058 | 9273 |
| compact/sorted_spikes_kde | 9eaf0c4 | heldout_log_likelihood_per_s | better | previous adaf60a | -2572 | -2572 |
| cpu/clusterless_kde | 9eaf0c4 | fit_first_s | better | previous adaf60a | 4.25 to 4.81 | 6.60 to 7.20 |
| cpu/clusterless_kde | 9eaf0c4 | predict_first_s | better | previous adaf60a | 32.30 to 34.95 | 39.56 to 42.09 |
| cpu/clusterless_kde | 9eaf0c4 | fit_host_peak_bytes (MiB) | better | previous adaf60a | 959 to 984 | 1100 to 1103 |
| cpu/clusterless_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 1814 to 1869 | 2586 to 2594 |
| cpu/clusterless_kde | 9eaf0c4 | heldout_log_likelihood_per_s | worse | previous adaf60a | -4547 | -4547 |
| cpu/sorted_spikes_kde | 9eaf0c4 | fit_first_s | better | previous adaf60a | 8.07 to 9.28 | 21.68 to 22.18 |
| cpu/sorted_spikes_kde | 9eaf0c4 | predict_first_s | better | previous adaf60a | 28.57 to 29.58 | 41.08 to 43.77 |
| cpu/sorted_spikes_kde | 9eaf0c4 | fit_host_peak_bytes (MiB) | better | previous adaf60a | 966 to 988 | 1118 to 1123 |
| cpu/sorted_spikes_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 1779 to 1802 | 28314 to 28343 |
| cpu/sorted_spikes_kde | 9eaf0c4 | heldout_log_likelihood_per_s | worse | previous adaf60a | -2974 | -2974 |
| decoder/clusterless_kde | 9eaf0c4 | fit_first_s | better | previous adaf60a | 5.40 to 6.20 | 12.95 to 13.79 |
| decoder/clusterless_kde | 9eaf0c4 | predict_first_s | better | previous adaf60a | 29.70 to 30.43 | 51.66 to 55.11 |
| decoder/clusterless_kde | 9eaf0c4 | fit_host_peak_bytes (MiB) | better | previous adaf60a | 1255 to 1258 | 1346 to 1352 |
| decoder/clusterless_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 2601 to 2613 | 2887 to 2904 |
| decoder/clusterless_kde | 9eaf0c4 | fit_device_peak_bytes (MiB) | better | previous adaf60a | 14 | 165 |
| decoder/clusterless_kde | 9eaf0c4 | predict_device_peak_bytes (MiB) | better | previous adaf60a | 1163 | 2654 |
| decoder/sorted_spikes_kde | 9eaf0c4 | fit_first_s | better | previous adaf60a | 10.05 to 12.72 | 47.76 to 49.79 |
| decoder/sorted_spikes_kde | 9eaf0c4 | predict_first_s | worse | previous adaf60a | 30.23 to 31.07 | 29.28 to 29.61 |
| decoder/sorted_spikes_kde | 9eaf0c4 | fit_host_peak_bytes (MiB) | better | previous adaf60a | 1285 to 1286 | 1659 to 1663 |
| decoder/sorted_spikes_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 2969 to 2983 | 3429 to 3449 |
| decoder/sorted_spikes_kde | 9eaf0c4 | fit_device_peak_bytes (MiB) | better | previous adaf60a | 48 | 182 |
| decoder/sorted_spikes_kde | 9eaf0c4 | predict_device_peak_bytes (MiB) | better | previous adaf60a | 2093 | 3371 |
| decoder/sorted_spikes_kde | 9eaf0c4 | heldout_log_likelihood_per_s | better | previous adaf60a | -2638 | -2638 |
| decoder_float64/clusterless_kde | 9eaf0c4 | fit_first_s | better | previous adaf60a | 7.05 to 7.44 | 16.38 to 16.91 |
| decoder_float64/clusterless_kde | 9eaf0c4 | predict_first_s | better | previous adaf60a | 30.84 to 31.48 | 57.67 to 57.84 |
| decoder_float64/clusterless_kde | 9eaf0c4 | fit_host_peak_bytes (MiB) | better | previous adaf60a | 1261 to 1264 | 1376 to 1381 |
| decoder_float64/clusterless_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 2655 to 2670 | 2917 to 2924 |
| decoder_float64/clusterless_kde | 9eaf0c4 | predict_device_peak_bytes (MiB) | better | previous adaf60a | 2152 | 2661 |
| decoder_float64/clusterless_kde | 9eaf0c4 | heldout_log_likelihood_per_s | better | previous adaf60a | -4560 | -4560 |
| decoder_float64/sorted_spikes_kde | 9eaf0c4 | fit_first_s | better | previous adaf60a | 11.93 to 13.42 | 63.23 to 68.09 |
| decoder_float64/sorted_spikes_kde | 9eaf0c4 | predict_first_s | worse | previous adaf60a | 29.58 to 31.48 | 29.23 to 29.49 |
| decoder_float64/sorted_spikes_kde | 9eaf0c4 | fit_host_peak_bytes (MiB) | better | previous adaf60a | 1302 | 1760 to 1798 |
| decoder_float64/sorted_spikes_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 3093 to 3110 | 3525 to 3561 |
| em/clusterless_kde | 9eaf0c4 | em_first_s | better | previous adaf60a | 98.30 to 102.60 | 157.29 to 167.49 |
| em/clusterless_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 4166 to 4174 | 4825 to 4842 |
| em/clusterless_kde | 9eaf0c4 | em_host_peak_bytes (MiB) | better | previous adaf60a | 4137 to 4140 | 4823 to 4839 |
| em/clusterless_kde | 9eaf0c4 | predict_device_peak_bytes (MiB) | better | previous adaf60a | 5558 | 7474 |
| em/clusterless_kde | 9eaf0c4 | em_device_peak_bytes (MiB) | better | previous adaf60a | 5558 | 7474 |
| em/clusterless_kde | 9eaf0c4 | heldout_log_likelihood_per_s | worse | previous adaf60a | -4526 | -4526 |
| em/sorted_spikes_kde | 9eaf0c4 | em_first_s | better | previous adaf60a | 114.63 to 117.31 | 230.81 to 236.26 |
| em/sorted_spikes_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 4659 to 4684 | 6632 to 6989 |
| em/sorted_spikes_kde | 9eaf0c4 | em_host_peak_bytes (MiB) | better | previous adaf60a | 4649 to 4662 | 6631 to 6987 |
| em/sorted_spikes_kde | 9eaf0c4 | predict_device_peak_bytes (MiB) | better | previous adaf60a | 6765 | 9489 to 9542 |
| em/sorted_spikes_kde | 9eaf0c4 | em_device_peak_bytes (MiB) | better | previous adaf60a | 6765 | 9489 to 9542 |
| em/sorted_spikes_kde | 9eaf0c4 | heldout_log_likelihood_per_s | better | previous adaf60a | -2567 | -2567 |
| float64/clusterless_kde | 9eaf0c4 | fit_first_s | better | previous adaf60a | 6.89 to 7.70 | 16.26 to 17.07 |
| float64/clusterless_kde | 9eaf0c4 | predict_first_s | better | previous adaf60a | 49.71 to 53.31 | 119.09 to 124.22 |
| float64/clusterless_kde | 9eaf0c4 | fit_host_peak_bytes (MiB) | better | previous adaf60a | 1262 to 1264 | 1375 to 1380 |
| float64/clusterless_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 4186 to 4197 | 4955 to 4992 |
| float64/clusterless_kde | 9eaf0c4 | heldout_log_likelihood_per_s | better | previous adaf60a | -4529 | -4529 |
| float64/sorted_spikes_kde | 9eaf0c4 | fit_first_s | better | previous adaf60a | 11.40 to 12.37 | 61.49 to 67.01 |
| float64/sorted_spikes_kde | 9eaf0c4 | predict_first_s | better | previous adaf60a | 49.14 to 49.47 | 276.72 to 287.00 |
| float64/sorted_spikes_kde | 9eaf0c4 | fit_host_peak_bytes (MiB) | better | previous adaf60a | 1302 to 1303 | 1778 to 1810 |
| float64/sorted_spikes_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 4678 to 4681 | 5797 to 5820 |
| spine/clusterless_diffusion | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 4337 to 4344 | 4560 to 4573 |
| spine/clusterless_diffusion | 9eaf0c4 | fit_device_peak_bytes (MiB) | better | previous adaf60a | 35 | 320 |
| spine/clusterless_diffusion | 9eaf0c4 | predict_device_peak_bytes (MiB) | better | previous adaf60a | 2668 | 4281 |
| spine/clusterless_diffusion | 9eaf0c4 | heldout_log_likelihood_per_s | worse | previous adaf60a | -4529 | -4529 |
| spine/clusterless_gmm | 9eaf0c4 | fit_first_s | better | previous adaf60a | 27.97 to 28.45 | 28.91 to 29.18 |
| spine/clusterless_gmm | 9eaf0c4 | fit_host_peak_bytes (MiB) | better | previous adaf60a | 1640 to 1649 | 1650 to 1663 |
| spine/clusterless_gmm | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 4411 to 4419 | 4673 to 4676 |
| spine/clusterless_gmm | 9eaf0c4 | predict_device_peak_bytes (MiB) | better | previous adaf60a | 2664 | 4275 |
| spine/clusterless_gmm | 9eaf0c4 | heldout_log_likelihood_per_s | better | previous adaf60a | -4147 | -4147 |
| spine/clusterless_kde | 9eaf0c4 | fit_first_s | better | previous adaf60a | 6.27 to 8.18 | 13.26 to 13.46 |
| spine/clusterless_kde | 9eaf0c4 | predict_first_s | better | previous adaf60a | 49.51 to 54.60 | 98.02 to 105.87 |
| spine/clusterless_kde | 9eaf0c4 | fit_host_peak_bytes (MiB) | better | previous adaf60a | 1247 to 1268 | 1348 to 1356 |
| spine/clusterless_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 4091 to 4100 | 4794 to 4803 |
| spine/clusterless_kde | 9eaf0c4 | fit_device_peak_bytes (MiB) | better | previous adaf60a | 14 | 165 |
| spine/clusterless_kde | 9eaf0c4 | predict_device_peak_bytes (MiB) | better | previous adaf60a | 2700 | 4293 |
| spine/clusterless_kde | 9eaf0c4 | heldout_log_likelihood_per_s | worse | previous adaf60a | -4529 | -4529 |
| spine/clusterless_mark_glm | 9eaf0c4 | fit_first_s | better | previous adaf60a | 14.62 to 16.66 | 38.12 to 39.51 |
| spine/clusterless_mark_glm | 9eaf0c4 | fit_host_peak_bytes (MiB) | worse | previous adaf60a | 1657 to 1696 | 1369 to 1372 |
| spine/clusterless_mark_glm | 9eaf0c4 | predict_device_peak_bytes (MiB) | better | previous adaf60a | 2661 | 4273 |
| spine/clusterless_mark_glm | 9eaf0c4 | heldout_log_likelihood_per_s | better | previous adaf60a | -4126 | -4126 |
| spine/sorted_spikes_diffusion | 9eaf0c4 | fit_first_s | better | previous adaf60a | 4.37 to 4.46 | 4.72 to 5.47 |
| spine/sorted_spikes_diffusion | 9eaf0c4 | predict_first_s | better | previous adaf60a | 39.39 to 39.96 | 42.63 to 44.37 |
| spine/sorted_spikes_diffusion | 9eaf0c4 | predict_host_peak_bytes (MiB) | worse | previous adaf60a | 5276 to 5283 | 5241 to 5246 |
| spine/sorted_spikes_diffusion | 9eaf0c4 | predict_device_peak_bytes (MiB) | better | previous adaf60a | 3381 | 5450 |
| spine/sorted_spikes_glm | 9eaf0c4 | fit_host_peak_bytes (MiB) | better | previous adaf60a | 1421 to 1428 | 2926 to 2956 |
| spine/sorted_spikes_glm | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 4842 to 4851 | 4985 to 5000 |
| spine/sorted_spikes_glm | 9eaf0c4 | predict_device_peak_bytes (MiB) | better | previous adaf60a | 3407 | 5450 |
| spine/sorted_spikes_glm | 9eaf0c4 | heldout_log_likelihood_per_s | better | previous adaf60a | -2568 | -2568 |
| spine/sorted_spikes_kde | 9eaf0c4 | fit_first_s | better | previous adaf60a | 10.92 to 11.74 | 47.43 to 52.56 |
| spine/sorted_spikes_kde | 9eaf0c4 | predict_first_s | better | previous adaf60a | 44.71 to 46.63 | 145.88 to 146.86 |
| spine/sorted_spikes_kde | 9eaf0c4 | fit_host_peak_bytes (MiB) | better | previous adaf60a | 1287 to 1288 | 1641 to 1667 |
| spine/sorted_spikes_kde | 9eaf0c4 | predict_host_peak_bytes (MiB) | better | previous adaf60a | 4613 to 4618 | 6723 to 6920 |
| spine/sorted_spikes_kde | 9eaf0c4 | fit_device_peak_bytes (MiB) | better | previous adaf60a | 48 | 182 |
| spine/sorted_spikes_kde | 9eaf0c4 | predict_device_peak_bytes (MiB) | better | previous adaf60a | 3417 | 9025 to 9026 |
| spine/sorted_spikes_kde | 9eaf0c4 | heldout_log_likelihood_per_s | better | previous adaf60a | -2572 | -2572 |
| spine/sorted_spikes_mrf | 9eaf0c4 | predict_host_peak_bytes (MiB) | worse | previous adaf60a | 5374 to 5379 | 5345 to 5364 |
| spine/sorted_spikes_mrf | 9eaf0c4 | predict_device_peak_bytes (MiB) | better | previous adaf60a | 3406 | 5450 |

## Not compared

- 2d/sorted_spikes_kde (previous): new: no earlier main point has an ok run of this case
- em/clusterless_probe_mixture (previous): new: no earlier main point has an ok run of this case
- spine/clusterless_probe_mixture: 0 ok repetition(s) at 9eaf0c4; two are needed
- spine/clusterless_probe_mixture: run not used, repetition 0 (instrumented) was error: DataError: Irregular position_time requires explicit continuous tracking intervals (data: position_time)
- spine/clusterless_probe_mixture: run not used, repetition 0 (plain) was error: DataError: Irregular position_time requires explicit continuous tracking intervals (data: position_time)
- spine/clusterless_probe_mixture: run not used, repetition 1 (plain) was error: DataError: Irregular position_time requires explicit continuous tracking intervals (data: position_time)
- spine/clusterless_probe_mixture: run not used, repetition 2 (plain) was error: DataError: Irregular position_time requires explicit continuous tracking intervals (data: position_time)

## 2d

Median [range] over the ok plain repetitions of the case's latest main point.

| case | point | fit first (s) | predict first (s) | EM first (s) | fit host peak (MiB) | predict host peak (MiB) | EM host peak (MiB) | fit device peak (MiB) | predict device peak (MiB) | EM device peak (MiB) | held-out log-lik per s | position error (cm) | position error excluded bins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2d/clusterless_kde | 9eaf0c4 | 13.20 [12.22 to 13.32] | 98.95 [96.84 to 102.12] | - | 5804 [5790 to 5806] | 51083 [51065 to 51093] | - | 37 | 16341 | - | -4517 | 11.29 | 0 |
| 2d/sorted_spikes_kde | 9eaf0c4 | 18.38 [17.73 to 19.53] | 123.59 [123.08 to 123.63] | - | 7105 [7103 to 7123] | 70945 [70925 to 70952] | - | 56 | 22378 [22378 to 22379] | - | -2546 | 9.17 | 0 |

## chunked

Median [range] over the ok plain repetitions of the case's latest main point.

| case | point | fit first (s) | predict first (s) | EM first (s) | fit host peak (MiB) | predict host peak (MiB) | EM host peak (MiB) | fit device peak (MiB) | predict device peak (MiB) | EM device peak (MiB) | held-out log-lik per s | position error (cm) | position error excluded bins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chunked/clusterless_kde | 9eaf0c4 | 6.97 [5.62 to 7.52] | 95.21 [91.78 to 107.06] | - | 1259 [1256 to 1267] | 4314 [4301 to 4317] | - | 14 | 3571 | - | -4529 | 8.00 | 0 |
| chunked/sorted_spikes_kde | 9eaf0c4 | 11.33 [10.96 to 12.82] | 55.27 [53.73 to 55.96] | - | 1284 [1282 to 1288] | 4679 [4665 to 4685] | - | 48 | 4673 | - | -2572 | 5.94 | 0 |

## compact

Median [range] over the ok plain repetitions of the case's latest main point.

| case | point | fit first (s) | predict first (s) | EM first (s) | fit host peak (MiB) | predict host peak (MiB) | EM host peak (MiB) | fit device peak (MiB) | predict device peak (MiB) | EM device peak (MiB) | held-out log-lik per s | position error (cm) | position error excluded bins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| compact/clusterless_kde | 9eaf0c4 | 6.02 [5.61 to 6.18] | 101.68 [101.10 to 102.99] | - | 1257 [1252 to 1264] | 2048 [2042 to 2051] | - | 14 | 1685 | - | -4529 | - | - |
| compact/sorted_spikes_kde | 9eaf0c4 | 10.75 [10.69 to 10.88] | 78.82 [77.95 to 81.52] | - | 1286 [1285 to 1286] | 1869 [1864 to 1875] | - | 48 | 2058 | - | -2572 | - | - |

## cpu

Median [range] over the ok plain repetitions of the case's latest main point.

| case | point | fit first (s) | predict first (s) | EM first (s) | fit host peak (MiB) | predict host peak (MiB) | EM host peak (MiB) | fit device peak (MiB) | predict device peak (MiB) | EM device peak (MiB) | held-out log-lik per s | position error (cm) | position error excluded bins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cpu/clusterless_kde | 9eaf0c4 | 4.67 [4.25 to 4.81] | 34.03 [32.30 to 34.95] | - | 977 [959 to 984] | 1854 [1814 to 1869] | - | - | - | - | -4547 | 9.70 | 0 |
| cpu/sorted_spikes_kde | 9eaf0c4 | 8.75 [8.07 to 9.28] | 28.78 [28.57 to 29.58] | - | 977 [966 to 988] | 1797 [1779 to 1802] | - | - | - | - | -2974 | 9.90 | 0 |

## decoder

Median [range] over the ok plain repetitions of the case's latest main point.

| case | point | fit first (s) | predict first (s) | EM first (s) | fit host peak (MiB) | predict host peak (MiB) | EM host peak (MiB) | fit device peak (MiB) | predict device peak (MiB) | EM device peak (MiB) | held-out log-lik per s | position error (cm) | position error excluded bins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decoder/clusterless_kde | 9eaf0c4 | 5.90 [5.40 to 6.20] | 30.41 [29.70 to 30.43] | - | 1258 [1255 to 1258] | 2607 [2601 to 2613] | - | 14 | 1163 | - | -4560 | 3.88 | 0 |
| decoder/sorted_spikes_kde | 9eaf0c4 | 12.23 [10.05 to 12.72] | 30.46 [30.23 to 31.07] | - | 1285 [1285 to 1286] | 2975 [2969 to 2983] | - | 48 | 2093 | - | -2638 | 1.99 | 0 |

## decoder_float64

Median [range] over the ok plain repetitions of the case's latest main point.

| case | point | fit first (s) | predict first (s) | EM first (s) | fit host peak (MiB) | predict host peak (MiB) | EM host peak (MiB) | fit device peak (MiB) | predict device peak (MiB) | EM device peak (MiB) | held-out log-lik per s | position error (cm) | position error excluded bins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| decoder_float64/clusterless_kde | 9eaf0c4 | 7.23 [7.05 to 7.44] | 31.43 [30.84 to 31.48] | - | 1263 [1261 to 1264] | 2667 [2655 to 2670] | - | 43 | 2152 | - | -4560 | 3.88 | 0 |
| decoder_float64/sorted_spikes_kde | 9eaf0c4 | 12.68 [11.93 to 13.42] | 31.34 [29.58 to 31.48] | - | 1302 | 3099 [3093 to 3110] | - | 63 | 4187 | - | -2638 | 1.99 | 0 |

## em

Median [range] over the ok plain repetitions of the case's latest main point.

| case | point | fit first (s) | predict first (s) | EM first (s) | fit host peak (MiB) | predict host peak (MiB) | EM host peak (MiB) | fit device peak (MiB) | predict device peak (MiB) | EM device peak (MiB) | held-out log-lik per s | position error (cm) | position error excluded bins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| em/clusterless_kde | 9eaf0c4 | - | - | 100.94 [98.30 to 102.60] | - | 4170 [4166 to 4174] | 4138 [4137 to 4140] | - | 5558 | 5558 | -4526 | 9.95 | 0 |
| em/clusterless_probe_mixture | 9eaf0c4 | - | - | 349.39 [339.93 to 357.68] | - | 7275 [7246 to 7288] | 7126 [7105 to 7150] | - | 4319 | 4319 | -9.398e+04 | 3.91 | 0 |
| em/sorted_spikes_kde | 9eaf0c4 | - | - | 117.27 [114.63 to 117.31] | - | 4671 [4659 to 4684] | 4659 [4649 to 4662] | - | 6765 | 6765 | -2567 | 5.94 | 0 |

## float64

Median [range] over the ok plain repetitions of the case's latest main point.

| case | point | fit first (s) | predict first (s) | EM first (s) | fit host peak (MiB) | predict host peak (MiB) | EM host peak (MiB) | fit device peak (MiB) | predict device peak (MiB) | EM device peak (MiB) | held-out log-lik per s | position error (cm) | position error excluded bins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| float64/clusterless_kde | 9eaf0c4 | 7.06 [6.89 to 7.70] | 50.22 [49.71 to 53.31] | - | 1264 [1262 to 1264] | 4196 [4186 to 4197] | - | 43 | 4285 | - | -4529 | 8.00 | 0 |
| float64/sorted_spikes_kde | 9eaf0c4 | 12.13 [11.40 to 12.37] | 49.19 [49.14 to 49.47] | - | 1302 [1302 to 1303] | 4679 [4678 to 4681] | - | 63 | 5463 | - | -2572 | 5.94 | 0 |

## spine

Median [range] over the ok plain repetitions of the case's latest main point.

| case | point | fit first (s) | predict first (s) | EM first (s) | fit host peak (MiB) | predict host peak (MiB) | EM host peak (MiB) | fit device peak (MiB) | predict device peak (MiB) | EM device peak (MiB) | held-out log-lik per s | position error (cm) | position error excluded bins |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| spine/clusterless_diffusion | 9eaf0c4 | 5.64 [5.56 to 6.38] | 110.31 [104.11 to 118.91] | - | 3196 [3158 to 3205] | 4339 [4337 to 4344] | - | 35 | 2668 | - | -4529 | 8.00 | 0 |
| spine/clusterless_gmm | 9eaf0c4 | 28.31 [27.97 to 28.45] | 44.36 [44.23 to 45.61] | - | 1648 [1640 to 1649] | 4411 [4411 to 4419] | - | 208 | 2664 | - | -4147 | 9.69 | 0 |
| spine/clusterless_kde | 9eaf0c4 | 7.54 [6.27 to 8.18] | 49.96 [49.51 to 54.60] | - | 1248 [1247 to 1268] | 4093 [4091 to 4100] | - | 14 | 2700 | - | -4529 | 8.00 | 0 |
| spine/clusterless_mark_glm | 9eaf0c4 | 14.75 [14.62 to 16.66] | 44.30 [43.58 to 53.15] | - | 1668 [1657 to 1696] | 4676 [4646 to 4689] | - | 208 | 2661 | - | -4126 | 7.96 | 0 |
| spine/clusterless_probe_mixture | 9eaf0c4 | - | - | - | - | - | - | - | - | - | - | - | - |
| spine/sorted_spikes_diffusion | 9eaf0c4 | 4.38 [4.37 to 4.46] | 39.48 [39.39 to 39.96] | - | 1459 [1441 to 1460] | 5276 [5276 to 5283] | - | 32 | 3381 | - | -2573 | 5.94 | 0 |
| spine/sorted_spikes_glm | 9eaf0c4 | 8.22 [7.93 to 8.29] | 36.36 [36.26 to 36.38] | - | 1422 [1421 to 1428] | 4850 [4842 to 4851] | - | 134 | 3407 | - | -2568 | 7.81 | 0 |
| spine/sorted_spikes_kde | 9eaf0c4 | 11.06 [10.92 to 11.74] | 44.94 [44.71 to 46.63] | - | 1287 [1287 to 1288] | 4618 [4613 to 4618] | - | 48 | 3417 | - | -2572 | 5.94 | 0 |
| spine/sorted_spikes_mrf | 9eaf0c4 | 8.95 [8.45 to 11.35] | 39.69 [39.03 to 48.87] | - | 1451 [1430 to 1482] | 5375 [5374 to 5379] | - | 258 | 3406 | - | -2570 | 7.78 | 0 |
