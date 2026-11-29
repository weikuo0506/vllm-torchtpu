# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-maximum top-k: ties, masked keys, short rows, forced and published blocks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.kernels.deepseek_v41.index_selection.block_topk import (
    block_topk,
    is_supported,
)

K, BLOCK, PUBLISH = 512, 8, 2048
# Empty, at most k, fewer than the scanned blocks' keys (4224), and full rows.
LENGTHS = [0, 1, 7, 511, 512, 513, 4223, 4224, 4225, 5001, 8191, 20000, 49407, 49408]
CASES = [(32, 49408, d) for d in ("random", "relu", "signed_zero", "masked")]
# 1M-token contexts (ratio 2 and 1): rows stream from HBM; the widest is
# unsupported and must fall back.
CASES += [(32, 524288, "random"), (32, 1048576, "masked")]
# A streamed width that 8,192-key reads do not divide: the last read overlaps.
CASES += [(96, 148224, "random")]


def _scores(distribution, rows, width, rng):
    scores = rng.normal(size=(rows, width)).astype(np.float32)
    if distribution == "relu":
        scores = np.maximum(scores - 1, 0)  # Most keys tie at zero.
    elif distribution == "signed_zero":
        scores[:] = 0
        scores[:, ::3] = np.float32(-0.0)
    elif distribution == "masked":
        scores[:, (np.arange(width) // 256) % 3 == 1] = -np.inf
    return scores


@pytest.mark.parametrize("publish", [0, PUBLISH])
@pytest.mark.parametrize("rows,width,distribution", [*CASES, (2048, 8192, "random")])
def test_block_topk(rows, width, distribution, publish):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore top-k requires TPU")
    if publish and width // BLOCK < publish:
        pytest.skip("Publication needs more blocks than it publishes")
    if not is_supported(rows, width, K, BLOCK):
        pytest.skip("Block maxima of this width do not fit SparseCore VMEM")
    rng = np.random.default_rng(23)
    scores = _scores(distribution, rows, width, rng)
    fixed = rows == 32 and width == LENGTHS[-1]
    lengths = np.resize(LENGTHS, rows) if fixed else rng.integers(0, width + 1, rows)
    lengths = lengths.astype(np.int32)
    scores[np.arange(width)[None, :] >= lengths[:, None]] = -np.inf
    result = block_topk(
        jnp.asarray(scores),
        jnp.asarray(lengths),
        k=K,
        block_size=BLOCK,
        publish=publish,
    )
    selected = np.asarray(result[0] if publish else result)
    for row, length in enumerate(lengths):
        ids, visible = selected[row][selected[row] >= 0], scores[row, :length]
        rest = visible > -np.inf
        assert np.unique(ids).size == ids.size == min(K, rest.sum())
        assert (visible[ids] > -np.inf).all()
        rest[ids] = False
        if ids.size and rest.any():
            assert visible[ids].min() >= visible[rest].max()
        if publish:
            # The highest block maxima in radix order (+0 above -0), the newest
            # visible block forced first, lowest IDs on ties, ascending.
            blocks = scores[row].reshape(-1, BLOCK)
            maxima = blocks.max(-1)
            positive_zero = ((blocks == 0) & ~np.signbit(blocks)).any(-1)
            maxima[(maxima == 0) & positive_zero] = np.float32(0.0)
            maxima[(length - 1) // BLOCK] = np.inf
            blocks = np.flatnonzero(maxima[: -(-length // BLOCK)] > -np.inf)
            values = maxima[blocks]
            order = np.lexsort((blocks, np.signbit(values), -values))[:publish]
            expected = np.full(publish, -1, np.int32)
            expected[: order.size] = np.sort(blocks[order])
            np.testing.assert_array_equal(np.asarray(result[1])[row], expected)


@pytest.mark.parametrize(
    "rows,width,distribution",
    [
        (32, 49152, "random"),
        (32, 98304, "relu"),
        (32, 98304, "signed_zero"),
        (32, 98304, "masked"),
        (64, 148224, "random"),
        (32, 524288, "random"),
    ],
)
def test_block_topk_candidate_blocks(rows, width, distribution):
    """Candidate-restricted SparseCore block_topk: duplicates, -1 padding, streamed."""
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore top-k requires TPU")
    if not is_supported(rows, width, K, BLOCK, candidate_blocks=PUBLISH):
        pytest.skip("Candidate block_topk shape does not fit SparseCore VMEM")
    rng = np.random.default_rng(123)
    scores = _scores(distribution, rows, width, rng)
    lengths = rng.integers(0, width + 1, rows).astype(np.int32)
    lengths[:6] = [0, 1, 511, 512, 513, width]
    scores[np.arange(width)[None, :] >= lengths[:, None]] = -np.inf
    max_blk = width // BLOCK
    cands = rng.integers(-10, max_blk + 10, size=(rows, PUBLISH)).astype(np.int32)
    cands[:, 1] = cands[:, 0]  # Deliberate duplicate IDs + all-invalid row.
    cands[6, :] = -1
    lim = np.iinfo(np.int32).max
    cands = np.sort(np.where(cands >= 0, cands, lim), axis=-1)
    cands = np.where(cands == lim, -1, cands)

    with_records = width <= 98304
    page = 256
    cols = -(-width // page)
    table = rng.integers(0, 1024, size=(4, cols)).astype(np.int32)
    row_reqs = (np.arange(rows) % 4).astype(np.int32)
    records = (
        (
            jnp.asarray(table),
            jnp.asarray(row_reqs),
            jnp.asarray([0], jnp.int32),
            page,
        )
        if with_records
        else None
    )
    out = block_topk(
        jnp.asarray(scores),
        jnp.asarray(lengths),
        k=K,
        block_size=BLOCK,
        candidate_blocks=jnp.asarray(cands),
        records=records,
    )
    if with_records:
        selected, physical, counts = (np.asarray(x) for x in out)
    else:
        selected = np.asarray(out)
    for row, length in enumerate(lengths):
        uniq_blks = np.unique(
            cands[row][(cands[row] >= 0) & (cands[row] * BLOCK < length)]
        )
        allowed = np.zeros(width, dtype=bool)
        for b in uniq_blks:
            allowed[b * BLOCK : min((b + 1) * BLOCK, int(length))] = True
        allowed &= scores[row] > -np.inf
        ids = selected[row][selected[row] >= 0]
        assert np.unique(ids).size == ids.size == min(K, int(allowed.sum()))
        if ids.size:
            assert allowed[ids].all()
            rest = allowed.copy()
            rest[ids] = False
            if rest.any():
                assert scores[row, ids].min() >= scores[row, rest].max()
        if with_records:
            assert int(counts[row, 0]) == ids.size
            phys_valid = physical[row][selected[row] >= 0]
            expected_phys = table[row_reqs[row], ids // page] * page + (ids % page)
            np.testing.assert_array_equal(phys_valid, expected_phys)
            assert (physical[row][selected[row] < 0] == -1).all()
