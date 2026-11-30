"""Bounded long-encoding comparison against independent float64 linear KDEs.

The tiled log-space paths (row-blocked KDE log densities, the Local pass's
spike terms, and the streamed encoding x position tiled joint mark
intensity) are compared with float64 oracles and with the untiled log-space
evaluation, in float32 and float64.
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import scipy
from scipy.stats import norm

import non_local_detector
from non_local_detector.likelihoods.clusterless_kde import (
    _add_local_terms,
    _add_log_mark_intensities,
    _encoding_tiles,
    _local_sizes,
    _nonlocal_sizes,
    _spike_blocks,
)
from non_local_detector.likelihoods.common import (
    LOG_EPS,
    KDEModel,
    SpikeTimeOrder,
    kde_log_density,
    log_kde,
)
from non_local_detector.likelihoods.mark_reference import (
    background_log_intensity,
    fit_mark_reference,
)

ENCODING_TILE = 1024
POSITION_TILE = 2
DECODING_TILE = 3
DENSITY_ROWS = 2


def sha(array):
    array = np.ascontiguousarray(array)
    return hashlib.sha256(array.tobytes()).hexdigest()


def inputs():
    rng = np.random.default_rng(7431)
    track_time = np.linspace(0.0, 3600.0, 108_001)
    position = np.column_stack(
        (
            90 + 60 * np.sin(track_time / 31.0),
            90 + 60 * np.cos(track_time / 47.0),
        )
    )
    encoding_time = np.sort(rng.uniform(0.0, 3600.0, 72_000))
    encoding_position = np.column_stack(
        [np.interp(encoding_time, track_time, position[:, dim]) for dim in range(2)]
    )
    marks = rng.normal(80.0, 20.0, (72_000, 4))
    decoded_marks = rng.normal(80.0, 20.0, (7, 4))
    tracking_weights = rng.uniform(0.2, 1.7, len(track_time))
    tracking_weights[::19] = 0.0
    encoding_weights = rng.uniform(0.3, 1.9, len(encoding_time))
    encoding_weights[::13] = 0.0
    centers = np.array([[90.0, 90.0], [135.0, 100.0], [20.0, 20.0]])
    local_time = np.array([21.0, 227.0, 512.0, 1075.0, 1741.0, 2429.0, 3553.0])
    local_position = np.column_stack(
        [np.interp(local_time, track_time, position[:, dim]) for dim in range(2)]
    )
    return {
        "tracking_time": track_time,
        "tracking_position": position,
        "encoding_time": encoding_time,
        "encoding_position": encoding_position,
        "encoding_marks": marks,
        "decoded_marks": decoded_marks,
        "tracking_weights": tracking_weights,
        "encoding_weights": encoding_weights,
        "centers": centers,
        "local_time": local_time,
        "local_position": local_position,
        "position_std": np.array([6.0, 6.0]),
        "waveform_std": np.full(4, 24.0),
    }


def oracle_kernel(points, samples, std):
    """One E×query matrix; never construct an E×query×dimension tensor."""
    points, samples, std = [np.asarray(x, np.float64) for x in (points, samples, std)]
    kernel = np.ones((len(samples), len(points)), np.float64)
    for dim in range(samples.shape[1]):
        kernel *= norm.pdf(
            points[None, :, dim], loc=samples[:, None, dim], scale=std[dim]
        )
    return kernel


def oracle_density(points, samples, std, weights):
    weights = np.asarray(weights, np.float64)
    return weights @ oracle_kernel(points, samples, std) / weights.sum()


def oracle_log_density(points, samples, std, weights):
    return np.log(oracle_density(points, samples, std, weights))


def oracle_log_background(marks, encoding_marks, waveform_std):
    """Background rate times the mark reference a detector fits to these marks."""
    reference = fit_mark_reference(
        encoding_marks, np.ones(len(encoding_marks)), waveform_std
    )
    return background_log_intensity(reference, np.asarray(marks, np.float64), LOG_EPS)


def tiled_log_density(points, samples, std, weights):
    """Compute the true log density in row blocks within the shared kernel budget."""
    model = KDEModel(std=jnp.asarray(std), block_size=DENSITY_ROWS).fit(
        jnp.asarray(samples), jnp.asarray(weights)
    )
    return kde_log_density(model, jnp.asarray(points))


def untiled_log_density(points, samples, std, weights):
    return log_kde(
        jnp.asarray(points),
        jnp.asarray(samples),
        jnp.asarray(std),
        jnp.asarray(weights),
    )


def local_log_intensity(
    positions,
    marks,
    encoding_positions,
    encoding_marks,
    position_std,
    waveform_std,
    log_occupancy,
    weights,
    scale,
    log_background,
):
    """Each spike's Local term ``logaddexp(log intensity, log background)``.

    One electrode through the Local pass, each spike in a row of its own and
    in blocks of at most ``DENSITY_ROWS`` spikes.
    """
    tiles, electrodes, n_tiles = _encoding_tiles(
        SpikeTimeOrder(),
        [encoding_marks],
        [encoding_positions],
        [weights],
        waveform_std,
    )
    n_spikes = marks.shape[0]
    block_rows, group_blocks, group_tiles = _local_sizes(
        [n_spikes], [int(n_tiles[0])], DENSITY_ROWS, int(n_tiles[0])
    )
    blocks, (block_positions, block_log_occupancy) = _spike_blocks(
        [(0, marks, np.asarray(log_background), np.arange(n_spikes))],
        n_spikes,
        [marks.shape[1]],
        block_rows,
        pad_with_last=False,
        per_spike=([positions], [np.asarray(log_occupancy)]),
    )
    return _add_local_terms(
        jnp.zeros(n_spikes, jnp.result_type(float)),
        blocks._replace(
            positions=jnp.asarray(block_positions),
            log_occupancy=jnp.asarray(block_log_occupancy),
        ),
        tiles,
        electrodes,
        jnp.asarray([scale]),
        jnp.asarray(position_std),
        group_blocks=group_blocks,
        group_tiles=group_tiles,
        indices_are_sorted=True,
    )


def nonlocal_log_intensity(
    marks,
    encoding_positions,
    encoding_marks,
    centers,
    position_std,
    waveform_std,
    log_occupancy,
    weights,
    scale,
    log_background,
    *,
    tiled,
):
    """Each spike's non-local term ``logaddexp(log intensity, log background)``.

    One electrode through the non-local pass, each spike in a row of its own.
    Tiled, it streams the position kernels in groups of at most
    ``ENCODING_TILE`` samples and ``POSITION_TILE`` bins, with blocks of at
    most ``DECODING_TILE`` spikes; untiled, it holds the electrode's position
    factors and reduces every spike in one block.
    """
    tiles, electrodes, n_tiles = _encoding_tiles(
        SpikeTimeOrder(),
        [encoding_marks],
        [encoding_positions],
        [weights],
        waveform_std,
    )
    n_spikes, n_bins = marks.shape[0], centers.shape[0]
    dtype = jnp.result_type(jnp.float32, marks, centers)
    block_rows, group_blocks, group_tiles = _nonlocal_sizes(
        [n_spikes],
        [int(n_tiles[0])],
        DECODING_TILE if tiled else 10_000,
        n_bins,
        jnp.dtype(dtype).itemsize,
        int(n_tiles[0]),
        ENCODING_TILE if tiled else None,
    )
    blocks, _ = _spike_blocks(
        [(0, marks, np.asarray(log_background), np.arange(n_spikes))],
        n_spikes,
        [marks.shape[1]],
        block_rows,
        pad_with_last=True,
    )
    return _add_log_mark_intensities(
        jnp.zeros((n_spikes, n_bins), dtype),
        blocks,
        tiles,
        electrodes,
        jnp.asarray([scale]),
        jnp.asarray(position_std),
        jnp.asarray(centers),
        jnp.asarray(log_occupancy),
        widest_tiles=int(n_tiles[0]),
        group_blocks=group_blocks,
        group_tiles=group_tiles,
        pos_tile_size=POSITION_TILE if tiled else None,
        stream_positions=tiled,
        indices_are_sorted=True,
    )


def comparison(actual, reference, baseline):
    actual = np.asarray(actual)
    np.testing.assert_allclose(actual, reference, rtol=1e-6, atol=1e-5)
    nonzero = reference != 0
    relative = np.abs(actual[nonzero] - reference[nonzero]) / np.abs(reference[nonzero])
    # Density values can be much smaller than the absolute likelihood tolerance.
    # Also compare their ratio using the same controls to make that check useful.
    diagnostic_pass = bool(
        np.allclose(actual[nonzero] / reference[nonzero], 1.0, rtol=1e-6, atol=1e-5)
    )
    baseline = np.asarray(baseline)
    np.testing.assert_allclose(actual, baseline, rtol=1e-6, atol=1e-5)
    return {
        "shape": list(actual.shape),
        "dtype": str(actual.dtype),
        "max_absolute_error": float(np.max(abs(actual - reference))),
        "max_relative_error": float(relative.max(initial=0)),
        "reference_min": float(reference.min()),
        "reference_max": float(reference.max()),
        "actual_sha256": sha(actual),
        "reference_sha256": sha(reference),
        "applicable_controls": {"rtol": 1e-6, "atol": 1e-5},
        "ratio_diagnostic_same_controls_pass": diagnostic_pass,
        "baseline_max_absolute_error": float(np.max(abs(baseline - reference))),
        "tiled_vs_baseline_max_absolute_error": float(np.max(abs(actual - baseline))),
        "baseline_sha256": sha(baseline),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--platform", choices=["cpu", "gpu"], default="cpu")
    args = parser.parse_args()
    expected_backend = "gpu" if args.platform == "gpu" else "cpu"
    if jax.default_backend() != expected_backend:
        msg = f"Expected {expected_backend}, got {jax.default_backend()}"
        raise RuntimeError(msg)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = inputs()
    np.savez(args.output_dir / "inputs.npz", **data)
    package = Path(non_local_detector.__file__).parent
    sources = {
        str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(package.rglob("*.py"))
        if "tests" not in path.relative_to(package).parts
    }
    report = {
        "runtime": {
            "python": platform.python_version(),
            "jax": jax.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "backend": jax.default_backend(),
            "devices": [str(d) for d in jax.devices()],
            "matmul_precision": jax.config.jax_default_matmul_precision,
        },
        "source_root": str(package),
        "source_sha256": sources,
        "runtime_aggregate_sha256": hashlib.sha256(
            json.dumps(sources, sort_keys=True).encode()
        ).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": {name: sha(array) for name, array in data.items()},
        "input_artifact_sha256": hashlib.sha256(
            (args.output_dir / "inputs.npz").read_bytes()
        ).hexdigest(),
        "dimensions": {
            "tracking_samples": 108_001,
            "encoding_events": 72_000,
            "position_dims": 2,
            "mark_dims": 4,
            "centers": 3,
            "decoded_marks": 7,
        },
        "tiles": {
            "encoding": ENCODING_TILE,
            "position": POSITION_TILE,
            "decoding": DECODING_TILE,
            "density_rows": DENSITY_ROWS,
        },
        "encoding_tile_counts": {"events": -(-72_000 // ENCODING_TILE)},
        "largest_oracle_matrix_bytes": 108_001 * 7 * 8,
        "modes": {},
    }
    previous_x64 = jax.config.x64_enabled
    try:
        for enabled, dtype in [(False, np.float32), (True, np.float64)]:
            jax.config.update("jax_enable_x64", enabled)
            values = {name: array.astype(dtype) for name, array in data.items()}
            mode = {
                "global_x64": enabled,
                "input_dtype": str(np.dtype(dtype)),
                "typed_input_sha256": {
                    name: sha(array) for name, array in values.items()
                },
            }
            density_args = {
                "occupancy": (
                    values["centers"],
                    values["tracking_position"],
                    values["position_std"],
                    values["tracking_weights"],
                ),
                "encoding_position": (
                    values["centers"],
                    values["encoding_position"],
                    values["position_std"],
                    values["encoding_weights"],
                ),
                "local_combined": (
                    np.concatenate(
                        (values["local_position"], values["decoded_marks"]), axis=1
                    ),
                    np.concatenate(
                        (values["encoding_position"], values["encoding_marks"]), axis=1
                    ),
                    np.concatenate((values["position_std"], values["waveform_std"])),
                    values["encoding_weights"],
                ),
                "local_occupancy": (
                    values["local_position"],
                    values["tracking_position"],
                    values["position_std"],
                    values["tracking_weights"],
                ),
            }
            outputs = {}
            # Densities are compared linearly, as plain KDE values.
            for name in ["occupancy", "encoding_position", "local_combined"]:
                arguments = density_args[name]
                reference = oracle_density(*arguments)
                actual = np.exp(tiled_log_density(*arguments))
                baseline = np.exp(untiled_log_density(*arguments))
                mode[f"{name}_density"] = comparison(actual, reference, baseline)
                outputs[name] = actual
                outputs[f"{name}_reference"] = reference
                outputs[f"{name}_baseline"] = baseline

            scale = np.asarray(0.04, dtype=dtype)
            log_background64 = oracle_log_background(
                values["decoded_marks"],
                values["encoding_marks"],
                values["waveform_std"],
            )
            log_background = jnp.asarray(log_background64.astype(dtype))

            # Local: the joint KDE over the occupancy at the animal's position.
            local_log_reference = np.logaddexp(
                np.log(scale.item())
                + oracle_log_density(*density_args["local_combined"])
                - oracle_log_density(*density_args["local_occupancy"]),
                log_background64,
            )
            local_log = local_log_intensity(
                values["local_position"],
                values["decoded_marks"],
                values["encoding_position"],
                values["encoding_marks"],
                values["position_std"],
                values["waveform_std"],
                tiled_log_density(*density_args["local_occupancy"]),
                values["encoding_weights"],
                scale,
                log_background,
            )
            local_log_baseline = jnp.logaddexp(
                jnp.log(scale)
                + untiled_log_density(*density_args["local_combined"])
                - untiled_log_density(*density_args["local_occupancy"]),
                log_background,
            )
            mode["finished_local_log_intensity"] = comparison(
                local_log, local_log_reference, local_log_baseline
            )

            # Use the same rounded occupancy inputs for both implementations;
            # the zero column independently exercises the background floor.
            intensity_occupancy = np.exp(
                oracle_log_density(*density_args["occupancy"])
            ).astype(dtype)
            intensity_occupancy[1] = 0.0
            position_kernel = oracle_kernel(
                values["centers"], values["encoding_position"], values["position_std"]
            )
            mark_kernel = oracle_kernel(
                values["decoded_marks"],
                values["encoding_marks"],
                values["waveform_std"],
            )
            weights64 = values["encoding_weights"].astype(np.float64)
            density = (
                mark_kernel.T @ (weights64[:, None] * position_kernel) / weights64.sum()
            )
            intensity = np.zeros_like(density)
            np.divide(
                density,
                intensity_occupancy,
                out=intensity,
                where=intensity_occupancy > 0,
            )
            intensity *= scale.item()
            with np.errstate(divide="ignore"):
                joint_reference = np.logaddexp(
                    np.log(intensity), log_background64[:, None]
                )
            with np.errstate(divide="ignore"):
                log_intensity_occupancy = np.log(intensity_occupancy)
            joint, joint_baseline = (
                nonlocal_log_intensity(
                    values["decoded_marks"],
                    values["encoding_position"],
                    values["encoding_marks"],
                    values["centers"],
                    values["position_std"],
                    values["waveform_std"],
                    log_intensity_occupancy,
                    values["encoding_weights"],
                    scale,
                    log_background,
                    tiled=tiled,
                )
                for tiled in (True, False)
            )
            mode["finished_joint_log_intensity"] = comparison(
                joint, joint_reference, joint_baseline
            )
            np.savez(
                args.output_dir / f"outputs-{np.dtype(dtype)}.npz",
                **outputs,
                local_log=np.asarray(local_log),
                local_log_reference=local_log_reference,
                local_log_baseline=np.asarray(local_log_baseline),
                joint=np.asarray(joint),
                joint_reference=joint_reference,
                joint_baseline=np.asarray(joint_baseline),
            )
            report["modes"][str(np.dtype(dtype))] = mode
    finally:
        jax.config.update("jax_enable_x64", previous_x64)
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "runtime_aggregate_sha256": report["runtime_aggregate_sha256"],
                "runtime": report["runtime"],
                "modes": {
                    dtype: {
                        name: result
                        for name, result in mode.items()
                        if isinstance(result, dict) and "max_absolute_error" in result
                    }
                    for dtype, mode in report["modes"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
