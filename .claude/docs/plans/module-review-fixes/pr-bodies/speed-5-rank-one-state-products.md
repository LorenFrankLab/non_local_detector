Structured EM and `predict(inference_mode="checkpointed")` step through the recording with `FusedBlockTransition`. Its rank-one blocks (uniform blocks, one-bin identity blocks, and their restrictions) were each a full-length column of one matrix and a row of another, so every filter and smoother step multiplied by an (n_bins, n_blocks) matrix twice. But those factors repeat: a block's source is its source state's mask times a normalization, and its destination is its target state's mask. This PR applies the rank-one part as `M_src · C · M_dst`:

- **Per-state sums:** one reduction over the states' bins, zero-padded to the largest state.
- **A small (states × states) product** with the blocks' normalizations and discrete weights (per step for covariate transitions), written as a sum of scaled rows. As a `matmul`, XLA on GPU fused the bin sums into the 4×4 product and summed each state's bins again for every entry; that made the smoother step slower than main in a first version.
- **One broadcast per state.**
- **Masks that aren't constant on their state** (an operator not restricted to the track interior) are stored once per state, however many blocks share them, and multiplied as before.

The old `sources` / `destinations` / `weight_index` form is removed.

## Real data

j1620210710 epoch 02_r1, 709,321 bins, 2-D at 2 cm, on an A100. States of 1, 1, 1,648 and 1,648 bins; 35 chunks of 20,348 rows. Encoding model fixed, `max_iter=3`. Main f32d8c9e and this branch ran in alternating processes; the CPU load average had a median of 12.

| EM (3 processes each) | main | this PR |
|---|---|---|
| sorted KDE | 250.9, 250.9, 251.8 s | 219.4, 217.0, 216.3 s |
| clusterless KDE | 302.7, 302.7, 303.9 s | 268.4, 269.6, 269.2 s |
| E-steps, instrumented sorted run | 80.1, 43.4, 43.3, 57.6 s | 69.6, 35.9, 35.9, 50.2 s |
| peak device memory | 18.25 GiB | 18.25 GiB |

| checkpointed 2-D predict (2 processes each) | main | this PR |
|---|---|---|
| first call | 75.4, 74.8 s | 65.2, 64.7 s |
| second call | 48.3, 48.4 s | 42.2, 41.9 s |

- **Speed:** EM medians are 13.5% lower (sorted) and 11% lower (clusterless); the predict repeat call is 13% lower.
- **Chunk kernels** (one captured chunk, µs per step, main → this PR): filter 28.0 → 25.0; smoother without transition statistics (predict, final E-step) 30.2 → 24.5; with them (EM E-steps) 33.4 → 25.4. First calls (trace + compile + run) are also shorter.
- **Accuracy:** state probabilities differ from main by at most 2.9e-6 (sorted EM), 2.5e-6 (clusterless EM) and 3.4e-6 (predict). Main against itself differs by up to 1.3e-5. No bin changes its most likely state.

## CPU

Simulated 2-D structured EM (states of 1, 1, 484 and 484 bins, 20,000 rows in chunks of 4,000), main and this branch alternating, three processes each: 0.744 → 0.681 s per steady E-step (8.5%). Covariate EM: 0.734 → 0.624 s (one process each). The padded per-state sums cost some of the CPU gain an unpadded first version had (21%); the GPU gain is the one that matters at real sizes.

## Accuracy on simulated data

Float32 rounding only. Stationary EM state probabilities moved by at most 3.6e-7, marginal log likelihoods by 6.6e-5 (1.1e-9 relative) and fitted discrete transitions by 2.0e-9. Covariate EM ("responses"): 7.2e-7, 4.0e-5 and 7.5e-9. Checkpointed predict: 5.4e-7. No most-likely-state changes. Golden regression and stored-artifact compatibility tests pass unchanged; no tolerance changed.

## Tests

The new tests compare `forward`, `backward`, `pair_products` and `backward_and_pairs` against the dense matrix in float32 and float64 for every case the rank-one factors accept:

- masks that are 0 on some bins;
- restricted blocks;
- scalar identity blocks;
- several targets sharing a source mask with different normalizations;
- equal-size states with identical masks;
- per-step discrete weights;
- states with no rank-one blocks;
- a constant non-unit mask.

They also cover the NaN rule.

## Behaviour change (development API)

`FusedBlockTransition`'s fields change (`rank_one`, `source_masks`, `destination_masks`, `masked_source_states`, `masked_destination_states`). A NaN in `pair_products`' inputs now reaches only the state pairs whose bins it touches, as in `BlockTransitionOperator` (plus the pairs of any masked vector's state); before, it reached every rank-one pair. `forward` and `backward` still return all NaN for any NaN input.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
