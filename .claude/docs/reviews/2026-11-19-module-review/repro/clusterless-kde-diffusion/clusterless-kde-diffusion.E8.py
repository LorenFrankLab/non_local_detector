"""clusterless-kde-diffusion.E8: a test named for a logsumexp branch it does not reach.

Claim
-----
tests/likelihoods/test_clusterless_kde_padding.py::
test_high_dimensional_marks_use_the_logsumexp_path says kernels above eight
waveform dimensions take a logsumexp branch. The source has no feature-count
branch; the exact logsumexp repair runs per spike when a kernel-free bound
exceeds that spike's background floor, which this test's 9-10 feature marks do
not approach, so the test passes without the repair ever running.

What this script does
---------------------
Wraps ``clusterless_kde._repair_flagged_in_groups`` (the only entry to the
exact logsumexp repair of the non-local KDE reduction) so every execution
reports how many spikes it was asked to repair, then runs that one test by
node id in this process.

Observed (2026-11-19, main at 23369aa3, macOS arm64, JAX 0.9.0)
---------------------------------------------------------------
pytest: 1 passed.
repair entry executed for 22 spike blocks of 16 spikes (the compiled default
kernel and the test's per-electrode reference, which reaches the same entry);
spikes flagged for the exact logsumexp repair: 0 of 352.
``grep -n n_features src/non_local_detector/likelihoods/clusterless_kde.py``
shows one use outside docstrings (line 644, the mark kernel's peak): there is
no branch on the feature count.

So the test compares the padded kernels with the per-electrode formulation on
9- and 10-feature marks through the linear (scaled GEMM) reduction only.

Not established here: that no other test flags a spike inside the compiled
default kernel (``_add_electrode_log_mark_intensities``). Running this wrapper
over tests/likelihoods (not done: the review does not run the suite) would
settle it.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E8.py
"""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import non_local_detector
from non_local_detector.likelihoods import clusterless_kde

print("non_local_detector loaded from:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in (
    non_local_detector.__file__
)

executions: list[tuple[int, int]] = []
original = clusterless_kde._repair_flagged_in_groups


def record(n_flagged: np.ndarray, n: np.ndarray) -> None:
    executions.append((int(n_flagged), int(n)))


def reporting_repair(values, needs_exact, exact_rows, group_size):
    jax.debug.callback(
        record, jnp.sum(needs_exact), jnp.asarray(needs_exact.shape[0])
    )
    return original(values, needs_exact, exact_rows, group_size)


clusterless_kde._repair_flagged_in_groups = reporting_repair
jax.clear_caches()

status = pytest.main(
    [
        "tests/likelihoods/test_clusterless_kde_padding.py::"
        "test_high_dimensional_marks_use_the_logsumexp_path",
        "-q",
        "-p",
        "no:cacheprovider",
        "-o",
        "addopts=",
    ]
)
jax.effects_barrier()
print("pytest exit status:", int(status))
print(
    "repair entry executed for",
    len(executions),
    "spike blocks; block sizes",
    sorted({n for _, n in executions}),
    "| spikes flagged for the exact logsumexp repair:",
    sum(flagged for flagged, _ in executions),
    "of",
    sum(n for _, n in executions),
)
sys.exit(int(status))
