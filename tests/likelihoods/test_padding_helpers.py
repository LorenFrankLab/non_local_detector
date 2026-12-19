"""Padded spike and sample counts and the spike-row helpers that let the
compiled clusterless kernels share compilations."""

import numpy as np
import pytest

from non_local_detector.likelihoods.common import (
    SpikeSelection,
    SpikeTimeOrder,
    padded_sample_count,
    padded_spike_count,
    shared_block_rows,
    shared_sample_count,
    spike_row_ids,
)


def test_padded_spike_counts_are_few_and_cover_each_count():
    sizes = {padded_spike_count(n, 100) for n in range(5001)}
    for n in range(5001):
        size = padded_spike_count(n, 100)
        assert size >= max(n, 16)
        assert size <= 100 or size % 100 == 0
        if n > 100:
            # At most a quarter more whole blocks than the request needs.
            assert size // 100 <= 1.25 * -(-n // 100)
    # Few compilations: 22 sizes now; padding to the next whole block would
    # give 53.
    assert len(sizes) <= 30


@pytest.mark.parametrize("integer", [int, np.int32, np.int64])
def test_shared_block_rows_accept_numpy_integers(integer):
    """The settings' validation accepts NumPy integers as block sizes."""
    rows = shared_block_rows([10, 3000], [1, 1], integer(1000), integer(1000))
    assert rows == shared_block_rows([10, 3000], [1, 1], 1000, 1000) == 256
    assert type(rows) is int


def test_a_block_cost_favors_fewer_larger_blocks():
    """A fixed cost per block moves many electrodes of a few hundred spikes
    from several small blocks each to one block each."""
    n_spikes, costs = [440] * 64, [1] * 64
    assert shared_block_rows(n_spikes, costs, 1000, 1000) == 256
    assert shared_block_rows(n_spikes, costs, 1000, 1000, block_cost=1024) == 1000


def test_block_rows_are_the_largest_within_a_quarter_of_the_least_cost():
    """Five spikes per electrode cost 64 * (5 + 256) at best: 16 and 64 rows
    are within a quarter of it, 256 rows are not."""
    assert shared_block_rows([5] * 64, [1] * 64, 1000, 1000, block_cost=256) == 64


def test_padded_sample_counts_add_at_most_a_quarter():
    for n in range(17, 20000):
        size = padded_sample_count(n)
        assert n <= size <= 1.25 * n
    assert padded_sample_count(0) == padded_sample_count(16) == 16
    assert len({padded_sample_count(n) for n in range(1025, 2049)}) == 4


@pytest.mark.parametrize(
    ("backend", "counts", "expected"),
    [
        # On an accelerator, the largest count at or under the cap.
        ("gpu", [5, 300, 90], 300),
        ("gpu", [5, 301, 90], 90),
        # A NumPy integer count, as from an array of counts.
        ("gpu", np.array([5, 90]), 90),
        # No count at or under the cap, or no count: no shared size.
        ("gpu", [301, 800], 0),
        ("gpu", [], 0),
        # On the CPU each fit keeps its own size.
        ("cpu", [5, 300, 90], 0),
    ],
)
def test_shared_sample_count(use_backend, backend, counts, expected):
    use_backend(backend)
    assert shared_sample_count(counts, max_rows=300) == expected


def test_spike_row_ids_normalize_invalid_rows_and_pad_with_dropped_row():
    selection = SpikeSelection(
        indexer=slice(0, 4),
        bin_ind=np.array([-3, 0, 2, 9], dtype=np.int64),
        indices_are_sorted=True,
        n_spikes=4,
        n_rows=5,
    )
    np.testing.assert_array_equal(spike_row_ids(selection), [-1, 0, 2, 5])
    np.testing.assert_array_equal(spike_row_ids(selection, 7), [-1, 0, 2, 5, 5, 5, 5])


def test_spike_time_order_memo_reuses_builds_per_source_identity():
    order = SpikeTimeOrder()
    first, second = np.zeros(3), np.zeros(3)
    calls = []

    def build():
        calls.append(1)
        return object()

    value = order.memo("padded", (first,), build)
    assert order.memo("padded", (first,), build) is value
    assert order.memo("padded", (second,), build) is not value
    assert order.memo("other", (first,), build) is not value
    assert len(calls) == 3
