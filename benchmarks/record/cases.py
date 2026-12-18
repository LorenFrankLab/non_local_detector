"""The cases the benchmark record measures, one entry per case.

A case is everything that defines one measurement apart from the commit: the
model class and likelihood algorithm, the recording, the environment, the
device, the decode window, the prediction mode and whether EM runs. Every
other setting is the package default.

``case_key`` hashes the fields a case sets away from their defaults, so
editing a case gives it a new key and starts its history afresh, while adding
a field with a default leaves every existing key alone. Adding a case is one
more entry in ``CASES``.

The list is a spine (every likelihood algorithm once, as a non-local detector
on a GPU, 1-D track, dense prediction, no EM) and variations of one
sorted-spikes and one clusterless algorithm along one axis at a time, plus
float64 twins of those two algorithms as detectors and as decoders, and EM
with the probe mixture. Two
small simulated cases run on a laptop CPU for testing the runner; they are
not part of the record (``in_record=False``).
"""

import dataclasses
import hashlib
import json
from dataclasses import dataclass

J16_SORTED = "/cumulus/edeno/pr_realdata/data/j1620210710_02_r1_sorted182.npz"
WILBUR_TETRODES = (
    "/cumulus/edeno/nld-version-compare/wilbur20210403_10_r5_HPC_inputs.pkl"
)
# RS58 epoch 6 (06_r3) amplitude marks of every sort group, DLC position and
# the W-track graph, from /cumulus/edeno/lowocc/rs58/rs58_cache.py.
RS58_PROBE = "/cumulus/edeno/lowocc/rs58/rs58_ep6.npz"


@dataclass(frozen=True)
class Case:
    """One measurement: a model on a recording, run one way.

    Attributes
    ----------
    name : str
        Unique name, ``<group>/<algorithm>``.
    model_class : str
        A detector or decoder class exported by ``non_local_detector``.
    algorithm : str
        The likelihood algorithm, a registry key.
    recording : str
        A loader name in ``recordings.LOADERS`` or ``recordings.SIMULATED``.
    recording_path : str or None
        The recording file; None for a simulated recording.
    environment : {"track", "2d"}
        The linearized track graph, or a 2-D grid of the head position.
    place_bin_size : float or None
        Position bin size in cm; None uses the recording's own (only
        recordings whose file defines one have it).
    device : {"gpu", "cpu"}
        The JAX platform the case must run on.
    cpu_cores : int or None
        The CPU cores the process must be pinned to (checked where the
        operating system reports affinity), or None.
    decode_rows : int or None
        Decode bins measured for speed and memory and scored, the first
        ``decode_rows`` of the recording; None decodes the whole recording.
    n_chunks : int
        ``predict(n_chunks=...)``; more than 1 is chunked prediction.
    inference : {"dense", "checkpointed_compact"}
        Dense prediction, or ``inference_mode="checkpointed"`` with
        ``output_mode="compact"`` after a fit with
        ``transition_representation="auto"`` (structured blocks where the
        transitions have them; a track's random walk has none).
    em_iterations : int or None
        Run ``estimate_parameters`` with this ``max_iter`` and its other
        options at their defaults, the held-out bins missing, before
        predicting; None runs no EM.
    x64 : bool
        Run with JAX's 64-bit types (``JAX_ENABLE_X64``); False runs in
        JAX's default 32-bit types.
    revision : int
        Raised by hand when what this case measures changes and no other field
        says so; the case then gets a new key. A change to what every case
        measures is a ``METHOD_VERSION`` bump in ``run_case.py`` instead.
    in_record : bool
        False for cases that test the runner and never enter the record.
    """

    name: str
    model_class: str
    algorithm: str
    recording: str
    recording_path: str | None
    environment: str = "track"
    place_bin_size: float | None = None
    device: str = "gpu"
    cpu_cores: int | None = None
    decode_rows: int | None = None
    n_chunks: int = 1
    inference: str = "dense"
    em_iterations: int | None = None
    x64: bool = False
    revision: int = 1
    in_record: bool = True


def case_key(case: Case) -> str:
    """First 12 hex characters of a SHA-256 over the non-default fields of ``case``.

    A field enters the hash, by name and value, when it has no default or its
    value differs from the default. A new field with a default therefore
    leaves every existing key alone. Changing a field's default changes what
    every case left at that default runs without changing its key, so such a
    change needs a ``METHOD_VERSION`` bump in ``run_case.py``.

    Parameters
    ----------
    case : Case
        The case.

    Returns
    -------
    key : str
    """
    fields = {
        field.name: getattr(case, field.name)
        for field in dataclasses.fields(case)
        if field.default is dataclasses.MISSING
        or getattr(case, field.name) != field.default
    }
    text = json.dumps(fields, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


# EM cases, revision 2: EM no longer sees the held-out fold's observations.
_EM = {"em_iterations": 3, "revision": 2}


def _detector(algorithm: str) -> str:
    return (
        "NonLocalSortedSpikesDetector"
        if algorithm.startswith("sorted_spikes")
        else "NonLocalClusterlessDetector"
    )


def _spine(
    algorithm: str, recording: str, path: str, place_bin_size: float | None
) -> Case:
    return Case(
        name=f"spine/{algorithm}",
        model_class=_detector(algorithm),
        algorithm=algorithm,
        recording=recording,
        recording_path=path,
        place_bin_size=place_bin_size,
    )


def _variations(base: Case, decoder: str) -> list[Case]:
    """Vary ``base`` along one axis at a time."""
    algorithm = base.algorithm
    return [
        dataclasses.replace(
            base,
            name=f"cpu/{algorithm}",
            device="cpu",
            cpu_cores=8,
            decode_rows=100_000,
        ),
        dataclasses.replace(base, name=f"2d/{algorithm}", environment="2d"),
        dataclasses.replace(base, name=f"chunked/{algorithm}", n_chunks=32),
        dataclasses.replace(
            base, name=f"compact/{algorithm}", inference="checkpointed_compact"
        ),
        dataclasses.replace(base, name=f"em/{algorithm}", **_EM),
        dataclasses.replace(base, name=f"decoder/{algorithm}", model_class=decoder),
    ]


_SPINE = [
    *(
        _spine(algorithm, "j16_sorted", J16_SORTED, 2.0)
        for algorithm in (
            "sorted_spikes_glm",
            "sorted_spikes_kde",
            "sorted_spikes_diffusion",
            "sorted_spikes_mrf",
        )
    ),
    *(
        # The pickle holds the bin size of the decode it was exported from.
        _spine(algorithm, "wilbur_tetrodes", WILBUR_TETRODES, None)
        for algorithm in (
            "clusterless_kde",
            "clusterless_gmm",
            "clusterless_diffusion",
            "clusterless_mark_glm",
        )
    ),
    _spine("clusterless_probe_mixture", "rs58_probe", RS58_PROBE, 2.0),
]
_BY_NAME = {case.name: case for case in _SPINE}
_VARIED = [
    *_variations(_BY_NAME["spine/sorted_spikes_kde"], "SortedSpikesDecoder"),
    *_variations(_BY_NAME["spine/clusterless_kde"], "ClusterlessDecoder"),
]
_BY_NAME.update((case.name, case) for case in _VARIED)

CASES: tuple[Case, ...] = (
    *_SPINE,
    *_VARIED,
    *(
        dataclasses.replace(
            _BY_NAME[f"{group}/{algorithm}"], name=f"{twin}/{algorithm}", x64=True
        )
        for group, twin in (("spine", "float64"), ("decoder", "decoder_float64"))
        for algorithm in ("sorted_spikes_kde", "clusterless_kde")
    ),
    dataclasses.replace(
        _BY_NAME["spine/clusterless_probe_mixture"],
        name="em/clusterless_probe_mixture",
        **_EM,
    ),
    Case(
        name="simulated/sorted_spikes_kde",
        model_class="NonLocalSortedSpikesDetector",
        algorithm="sorted_spikes_kde",
        recording="simulated_sorted",
        recording_path=None,
        device="cpu",
        in_record=False,
    ),
    Case(
        name="simulated/clusterless_kde",
        model_class="NonLocalClusterlessDetector",
        algorithm="clusterless_kde",
        recording="simulated_clusterless",
        recording_path=None,
        device="cpu",
        in_record=False,
    ),
)


def find(name: str) -> Case:
    """Return the case called ``name``.

    Parameters
    ----------
    name : str
        A case name.

    Returns
    -------
    case : Case

    Raises
    ------
    KeyError
        If no case has that name.
    """
    for case in CASES:
        if case.name == name:
            return case
    msg = f"no case {name!r}; --list shows the cases"
    raise KeyError(msg)
