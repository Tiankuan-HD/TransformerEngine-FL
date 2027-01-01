# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.


"""Ascend Triton kernels for the TE permutation plugin."""

import triton
import triton.language as tl

from transformer_engine.common.triton.permutation import _permutation_autotune_configs


# The launcher caps the physical grid. Each program processes every remaining
# logical tile at its grid stride.
@triton.autotune(configs=_permutation_autotune_configs(), key=["hidden_size"])
@triton.jit(do_not_specialize=["npu_token_count"])
def _permute_kernel_npu(
    # input pointers
    input_ptr,
    row_id_map_ptr,
    probs_ptr,
    scale_ptr,
    permuted_scale_ptr,
    pad_offsets_ptr,
    # Pre-allocated output buffers for JAX input_output_aliases.
    # These are aliased to output_ptr/permuted_probs_ptr in JAX, so they point to the same memory.
    # In PyTorch, pass the same tensors as output_ptr/permuted_probs_ptr.
    output_buf_ptr,  # pylint: disable=unused-argument
    permuted_probs_buf_ptr,  # pylint: disable=unused-argument
    # sizes
    scale_hidden_dim,
    num_tokens,  # pylint: disable=unused-argument
    num_out_tokens,  # pylint: disable=unused-argument
    # strides
    stride_row_id_map_token,
    stride_row_id_map_expert,
    stride_input_token,
    stride_input_hidden,
    stride_output_token,
    stride_output_hidden,
    stride_probs_token,
    stride_probs_expert,
    stride_scale_token,
    stride_scale_hidden,
    stride_permuted_probs_token,
    stride_permuted_scale_token,
    stride_permuted_scale_hidden,
    # output pointers
    output_ptr,
    permuted_probs_ptr,
    # metas
    num_experts: tl.constexpr,
    hidden_size: tl.constexpr,
    PERMUTE_PROBS: tl.constexpr,
    PERMUTE_SCALE: tl.constexpr,
    FUSION_PAD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    npu_token_count,
):
    # Note: When FUSION_PAD=True, output buffers should be pre-zeroed by the caller
    # to ensure padding positions contain zeros.
    # PyTorch: Use torch.zeros() for output buffer allocation
    # JAX: Pre-zeroed buffers should be passed (when input_output_aliases works)

    hidden_tiles = tl.cdiv(hidden_size, BLOCK_SIZE)
    task_count = npu_token_count * hidden_tiles
    for task in range(tl.program_id(0), task_count, tl.num_programs(0)):
        pid_t = (task % npu_token_count).to(tl.int64)
        pid_h = task // npu_token_count
        expert_idx = 0
        cur_off = (pid_h * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int64)
        mask = cur_off < hidden_size

        input_off = pid_t * stride_input_token + cur_off * stride_input_hidden
        inp = tl.load(input_ptr + input_off, mask=mask)
        if PERMUTE_SCALE:
            mask_scale = cur_off < scale_hidden_dim
            scale_off = pid_t * stride_scale_token + cur_off * stride_scale_hidden
            scale = tl.load(scale_ptr + scale_off, mask=mask_scale)
        n_routed = tl.load(
            row_id_map_ptr
            + pid_t * stride_row_id_map_token
            + num_experts * 2 * stride_row_id_map_expert
        )
        for idx in tl.range(n_routed):
            dst_row = tl.load(
                row_id_map_ptr + pid_t * stride_row_id_map_token + idx * stride_row_id_map_expert
            ).to(tl.int64)
            if FUSION_PAD or PERMUTE_PROBS:
                expert_idx = tl.load(
                    row_id_map_ptr
                    + pid_t * stride_row_id_map_token
                    + (num_experts + idx) * stride_row_id_map_expert
                )
            if FUSION_PAD:
                pad_off = tl.load(pad_offsets_ptr + expert_idx)
                dst_row = dst_row + pad_off
            output_off = dst_row * stride_output_token + cur_off * stride_output_hidden
            if PERMUTE_SCALE:
                permuted_scale_off = (
                    dst_row * stride_permuted_scale_token + cur_off * stride_permuted_scale_hidden
                )
                tl.store(permuted_scale_ptr + permuted_scale_off, scale, mask=mask_scale)
            if PERMUTE_PROBS:
                prob_off = pid_t * stride_probs_token + expert_idx.to(tl.int64) * stride_probs_expert
                prob = tl.load(probs_ptr + prob_off)
                if pid_h == 0:
                    permuted_prob_off = dst_row * stride_permuted_probs_token
                    tl.store(permuted_probs_ptr + permuted_prob_off, prob)
                if prob == 0.0:
                    # for routing_map padding
                    # dst_row != -1 and prob == 0.0 means that this slot is padded
                    tl.store(output_ptr + output_off, 0.0, mask=mask)
                else:
                    tl.store(output_ptr + output_off, inp, mask=mask)
            else:
                tl.store(output_ptr + output_off, inp, mask=mask)


@triton.autotune(configs=_permutation_autotune_configs(), key=["hidden_size"])
@triton.jit(do_not_specialize=["npu_token_count"])
def _unpermute_kernel_npu(
    # input pointers
    input_ptr,
    row_id_map_ptr,
    merging_probs_ptr,
    permuted_probs_ptr,
    pad_offsets_ptr,
    # Dummy parameters for JAX input_output_aliases compatibility (matches _permute_kernel signature pattern)
    # These are unused in the unpermute kernel but maintain consistency with the permute kernel.
    output_buf_ptr,  # pylint: disable=unused-argument
    unpermuted_probs_buf_ptr,  # pylint: disable=unused-argument
    # strides
    stride_row_id_map_token,
    stride_row_id_map_expert,
    stride_input_token,
    stride_input_hidden,
    stride_output_token,
    stride_output_hidden,
    stride_merging_probs_token,
    stride_merging_probs_expert,
    stride_permuted_probs_token,
    stride_unpermuted_probs_token,
    stride_unpermuted_probs_expert,
    # output pointers
    output_ptr,
    unpermuted_probs_ptr,
    # metas
    num_experts: tl.constexpr,
    hidden_size: tl.constexpr,
    PROBS_LOAD_WIDTH: tl.constexpr,
    WITH_MERGING_PROBS: tl.constexpr,
    PERMUTE_PROBS: tl.constexpr,
    FUSION_UNPAD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    npu_token_count,
    ASCENDING_EXPERTS: tl.constexpr = False,
):
    data_type = input_ptr.dtype.element_ty
    compute_type = tl.float32

    hidden_tiles = tl.cdiv(hidden_size, BLOCK_SIZE)
    task_count = npu_token_count * hidden_tiles
    for task in range(tl.program_id(0), task_count, tl.num_programs(0)):
        pid_t = (task % npu_token_count).to(tl.int64)
        pid_h = task // npu_token_count
        expert_idx = 0
        current_offset = (pid_h * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int64)
        mask = current_offset < hidden_size
        if PERMUTE_PROBS:
            # write 0.0 to probs_grad that are not routed
            if pid_h == 0:
                # Bound the zero-fill tile even when a sparse mask spans many experts.
                prob_row = unpermuted_probs_ptr + pid_t * stride_unpermuted_probs_token
                for start in range(0, num_experts, PROBS_LOAD_WIDTH):
                    col = start + tl.arange(0, PROBS_LOAD_WIDTH)
                    tl.store(prob_row + col * stride_unpermuted_probs_expert, 0.0, col < num_experts)
        accumulator = tl.zeros((BLOCK_SIZE,), dtype=compute_type)
        n_routed = tl.load(
            row_id_map_ptr
            + pid_t * stride_row_id_map_token
            + num_experts * 2 * stride_row_id_map_expert
        )
        for visit in tl.range(n_routed):
            idx = n_routed - 1 - visit if ASCENDING_EXPERTS else visit
            src_row = tl.load(
                row_id_map_ptr + pid_t * stride_row_id_map_token + idx * stride_row_id_map_expert
            ).to(tl.int64)
            if FUSION_UNPAD or WITH_MERGING_PROBS:
                expert_idx = tl.load(
                    row_id_map_ptr
                    + pid_t * stride_row_id_map_token
                    + (num_experts + idx) * stride_row_id_map_expert
                )
            if FUSION_UNPAD:
                pad_off = tl.load(pad_offsets_ptr + expert_idx)
                src_row = src_row + pad_off
            input_off = src_row * stride_input_token + current_offset * stride_input_hidden
            inp = tl.load(input_ptr + input_off, mask=mask)
            inp = inp.to(compute_type)
            if WITH_MERGING_PROBS:
                merging_prob_off = (
                    pid_t * stride_merging_probs_token
                    + expert_idx.to(tl.int64) * stride_merging_probs_expert
                )
                merging_prob = tl.load(merging_probs_ptr + merging_prob_off).to(compute_type)
                inp *= merging_prob
            accumulator += inp
            if PERMUTE_PROBS:
                if pid_h == 0:
                    expert_idx = tl.load(
                        row_id_map_ptr
                        + pid_t * stride_row_id_map_token
                        + (num_experts + idx) * stride_row_id_map_expert
                    )
                    unpermuted_prob_off = (
                        pid_t * stride_unpermuted_probs_token
                        + expert_idx.to(tl.int64) * stride_unpermuted_probs_expert
                    )
                    permuted_prob_off = src_row * stride_permuted_probs_token
                    prob = tl.load(permuted_probs_ptr + permuted_prob_off)
                    tl.store(unpermuted_probs_ptr + unpermuted_prob_off, prob)
        accumulator = accumulator.to(data_type)
        output_off = pid_t * stride_output_token + current_offset * stride_output_hidden
        tl.store(output_ptr + output_off, accumulator, mask=mask)


@triton.jit
def _chunk_sort_offsets(
    split_sizes, sorted_indices, ends, output_starts, NUM_SPLITS: tl.constexpr, WIDTH: tl.constexpr
):
    # Scan both source and destination order with bounded gather scratch.
    before = 0
    after = 0
    for start in range(0, NUM_SPLITS, WIDTH):
        slots = start + tl.arange(0, WIDTH)
        valid = slots < NUM_SPLITS
        sizes = tl.load(split_sizes + slots, mask=valid, other=0).to(tl.int32)
        chunks = tl.load(sorted_indices + slots, mask=valid, other=0).to(tl.int32)
        ordered = tl.load(split_sizes + chunks, mask=valid, other=0).to(tl.int32)
        tl.store(ends + slots, before + tl.cumsum(sizes), mask=valid)
        tl.store(output_starts + chunks, after + tl.cumsum(ordered) - ordered, mask=valid)
        before += tl.sum(sizes, axis=0)
        after += tl.sum(ordered, axis=0)


@triton.jit(do_not_specialize=["num_tokens"])
def _chunk_sort_expand(
    ends,
    output_starts,
    mapping,
    num_tokens,
    NUM_SPLITS: tl.constexpr,
    SEARCH_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    total = tl.load(ends + NUM_SPLITS - 1)
    offsets = tl.arange(0, BLOCK)
    for tile in range(tl.program_id(0), tl.cdiv(num_tokens, BLOCK), tl.num_programs(0)):
        rows = tile * BLOCK + offsets
        valid = (rows < total) & (rows < num_tokens)
        lo = tl.full((BLOCK,), 0, tl.int32)
        hi = tl.full((BLOCK,), NUM_SPLITS, tl.int32)
        # Upper bound on the inclusive ends skips all empty chunks.
        for _ in tl.range(0, SEARCH_STEPS):
            mid = (lo + hi) // 2
            # A masked gather can still materialize each address on Ascend.
            probe = tl.minimum(mid, NUM_SPLITS - 1)
            advance = (
                tl.load(ends + probe, mask=valid & (mid < NUM_SPLITS), other=2147483647) <= rows
            )
            lo = tl.where(advance, mid + 1, lo)
            hi = tl.where(advance, hi, mid)
        found = valid & (lo < NUM_SPLITS)
        previous = tl.maximum(lo - 1, 0)
        input_start = tl.load(ends + previous, mask=found & (lo > 0), other=0)
        output_start = tl.load(output_starts + tl.minimum(lo, NUM_SPLITS - 1), mask=found, other=0)
        dst_rows = rows - input_start + output_start
        tl.store(mapping + rows, dst_rows, mask=rows < num_tokens)


@triton.autotune(configs=_permutation_autotune_configs(), key=["hidden_size"])
@triton.jit(do_not_specialize=["npu_token_count"])
def _sort_chunks_by_map_kernel_npu(
    # input pointers
    input_ptr,
    row_id_map_ptr,
    probs_ptr,
    # Pre-allocated output buffer for JAX input_output_aliases.
    # Aliased to output_ptr in JAX so they point to the same memory.
    # In PyTorch, pass the same tensor as output_ptr.
    output_buf_ptr,  # pylint: disable=unused-argument
    # strides
    stride_input_token,
    stride_input_hidden,
    stride_output_token,
    stride_output_hidden,
    stride_probs_token,
    stride_permuted_probs_token,
    # output pointers
    output_ptr,
    permuted_probs_ptr,
    # metas
    hidden_size: tl.constexpr,
    PERMUTE_PROBS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    FORWARD: tl.constexpr,
    npu_token_count,
):
    hidden_tiles = tl.cdiv(hidden_size, BLOCK_SIZE)
    task_count = npu_token_count * hidden_tiles
    for task in range(tl.program_id(0), task_count, tl.num_programs(0)):
        pid_t = task % npu_token_count
        pid_h = task // npu_token_count
        if FORWARD:
            src_row = pid_t.to(tl.int64)
            dst_row = tl.load(row_id_map_ptr + pid_t).to(tl.int64)
        else:
            src_row = tl.load(row_id_map_ptr + pid_t).to(tl.int64)
            dst_row = pid_t.to(tl.int64)
        current_offset = (pid_h * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int64)
        mask = current_offset < hidden_size
        input_offsets = src_row * stride_input_token + current_offset * stride_input_hidden
        output_offsets = dst_row * stride_output_token + current_offset * stride_output_hidden
        inp = tl.load(input_ptr + input_offsets, mask=mask)
        tl.store(output_ptr + output_offsets, inp, mask=mask)
        if PERMUTE_PROBS:
            if pid_h == 0:
                prob_off = src_row * stride_probs_token
                prob = tl.load(probs_ptr + prob_off)
                permuted_prob_off = dst_row * stride_permuted_probs_token
                tl.store(permuted_probs_ptr + permuted_prob_off, prob)


@triton.jit(do_not_specialize=["num_tokens", "num_out_tokens"])
def _pack_mask_map_routes(
    row_map,
    source_rows,
    expert_rows,
    num_tokens,
    num_out_tokens,
    stride_token,
    stride_expert,
    EXPERTS: tl.constexpr,
    WITH_PROBS: tl.constexpr,
    TOKENS: tl.constexpr,
):
    lanes = tl.arange(0, TOKENS)
    for tile in range(tl.program_id(0), tl.cdiv(num_tokens, TOKENS), tl.num_programs(0)):
        rows = tile * TOKENS + lanes
        row_base = row_map + rows.to(tl.int64) * stride_token
        counts = tl.load(row_base + 2 * EXPERTS * stride_expert, rows < num_tokens, other=0)
        for route in tl.range(tl.max(counts, 0)):
            valid = (rows < num_tokens) & (route < counts)
            dst = tl.load(row_base + route * stride_expert, valid, other=-1)
            valid = valid & (dst >= 0) & (dst < num_out_tokens)
            tl.store(source_rows + dst, rows, valid)
            if WITH_PROBS:
                expert = tl.load(row_base + (EXPERTS + route) * stride_expert, valid, other=0)
                tl.store(expert_rows + dst, expert, valid)


@triton.jit(do_not_specialize=["num_rows"])
def _invert_chunk_row_map(row_map, inverse, num_rows, ROWS: tl.constexpr):
    lanes = tl.arange(0, ROWS)
    for tile in range(tl.program_id(0), tl.cdiv(num_rows, ROWS), tl.num_programs(0)):
        rows = tile * ROWS + lanes
        valid = rows < num_rows
        dst = tl.load(row_map + rows, valid, other=0)
        tl.store(inverse + dst, rows, valid)


@triton.jit(do_not_specialize=["num_rows"])
def _gather_permutation_rows(
    inp,
    source_rows,
    expert_rows,
    probs,
    output,
    output_probs,
    num_rows,
    stride_input_row,
    stride_input_hidden,
    stride_output_row,
    stride_output_hidden,
    stride_probs_row,
    stride_probs_expert,
    stride_output_probs,
    HIDDEN: tl.constexpr,
    WITH_PROBS: tl.constexpr,
    MASK_MAP: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    hidden_tiles: tl.constexpr = tl.cdiv(HIDDEN, COLS)
    tasks = tl.cdiv(num_rows, ROWS) * hidden_tiles
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        rows = (task // hidden_tiles) * ROWS + tl.arange(0, ROWS)
        hidden = (task % hidden_tiles) * COLS + tl.arange(0, COLS)
        valid = rows < num_rows
        src = tl.load(source_rows + rows, valid, other=0).to(tl.int64)
        if MASK_MAP:
            valid = valid & (src >= 0)
            # Keep masked addresses in bounds for NPU vectorized loads.
            src = tl.where(valid, src, 0)
        mask = valid[:, None] & (hidden[None, :] < HIDDEN)
        values = tl.load(
            inp + src[:, None] * stride_input_row + hidden[None, :] * stride_input_hidden,
            mask,
            other=0,
        )
        if WITH_PROBS:
            if MASK_MAP:
                expert = tl.load(expert_rows + rows, valid, other=0)
                prob = tl.load(
                    probs + src * stride_probs_row + expert.to(tl.int64) * stride_probs_expert,
                    valid,
                    other=0,
                )
                zero = tl.full((ROWS, COLS), 0, values.dtype)
                values = tl.where((prob == 0)[:, None], zero, values)
            if task % hidden_tiles == 0:
                if not MASK_MAP:
                    prob = tl.load(probs + src * stride_probs_row, valid, other=0)
                tl.store(output_probs + rows * stride_output_probs, prob, valid)
        tl.store(
            output
            + rows.to(tl.int64)[:, None] * stride_output_row
            + hidden[None, :] * stride_output_hidden,
            values,
            mask,
        )


@triton.jit(do_not_specialize=["num_tokens"])
def _combine_mc2_rows(
    inp,
    row_map,
    output,
    num_tokens,
    TOP_K: tl.constexpr,
    HIDDEN: tl.constexpr,
    COLS: tl.constexpr,
):
    # Preflight guarantees K distinct routes, including zero-weight ones.
    # Keep the original mask permutation's FP32 sum in descending expert order.
    tiles: tl.constexpr = tl.cdiv(HIDDEN, COLS)
    for task in range(tl.program_id(0), num_tokens * tiles, tl.num_programs(0)):
        token = (task // tiles).to(tl.int64)
        cols = (task % tiles) * COLS + tl.arange(0, COLS)
        acc = tl.full((COLS,), 0.0, tl.float32)
        for slot in tl.range(TOP_K):
            idx = tl.load(row_map + token * TOP_K + slot).to(tl.int64)
            values = tl.load(inp + idx * HIDDEN + cols, cols < HIDDEN, 0.0)
            acc += values.to(tl.float32)
        tl.store(output + token * HIDDEN + cols, acc, cols < HIDDEN)


@triton.jit(do_not_specialize=["num_tokens"])
def _combine_mask_map_rows(
    inp,
    row_map,
    weights,
    output,
    num_tokens,
    stride_map_token,
    stride_map_expert,
    stride_input_row,
    stride_input_hidden,
    stride_output_row,
    stride_output_hidden,
    stride_weight_token,
    stride_weight_expert,
    EXPERTS: tl.constexpr,
    HIDDEN: tl.constexpr,
    WITH_WEIGHTS: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    ASCENDING_EXPERTS: tl.constexpr = False,
):
    hidden_tiles: tl.constexpr = tl.cdiv(HIDDEN, COLS)
    tasks = tl.cdiv(num_tokens, ROWS) * hidden_tiles
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        rows = (task // hidden_tiles) * ROWS + tl.arange(0, ROWS)
        hidden = (task % hidden_tiles) * COLS + tl.arange(0, COLS)
        valid = rows < num_tokens
        row_base = row_map + rows.to(tl.int64) * stride_map_token
        counts = tl.load(row_base + 2 * EXPERTS * stride_map_expert, valid, other=0)
        hidden_mask = hidden[None, :] < HIDDEN
        acc = tl.full((ROWS, COLS), 0, tl.float32)
        for route in tl.range(tl.max(counts, 0)):
            active = valid & (route < counts)
            slot = tl.where(active, counts - route - 1, 0) if ASCENDING_EXPERTS else route
            src = tl.load(row_base + slot * stride_map_expert, active, other=0).to(tl.int64)
            values = tl.load(
                inp + src[:, None] * stride_input_row + hidden[None, :] * stride_input_hidden,
                active[:, None] & hidden_mask,
                other=0,
            ).to(tl.float32)
            if WITH_WEIGHTS:
                expert = tl.load(row_base + (EXPERTS + slot) * stride_map_expert, active, other=0)
                weight = tl.load(
                    weights
                    + rows.to(tl.int64) * stride_weight_token
                    + expert.to(tl.int64) * stride_weight_expert,
                    active,
                    other=0,
                ).to(tl.float32)
                values = values * weight[:, None]
            # Preserve route order and leave lanes with fewer routes unchanged.
            acc = tl.where(active[:, None], acc + values, acc)
        tl.store(
            output
            + rows.to(tl.int64)[:, None] * stride_output_row
            + hidden[None, :] * stride_output_hidden,
            acc.to(inp.dtype.element_ty),
            valid[:, None] & hidden_mask,
        )


@triton.jit(do_not_specialize=["num_tokens"])
def _row_map_scan_blocks(
    routing_map,
    local_prefix,
    block_counts,
    num_tokens,
    stride_token,
    stride_expert,
    EXPERTS: tl.constexpr,
    TOKENS: tl.constexpr,
    COLUMNS: tl.constexpr,
):
    """Scan disjoint token blocks, retaining their per-expert totals."""
    expert_tiles: tl.constexpr = tl.cdiv(EXPERTS, COLUMNS)
    blocks = (num_tokens - 1) // TOKENS + 1
    for task in range(tl.program_id(0), blocks * expert_tiles, tl.num_programs(0)):
        token_block = task // expert_tiles
        expert = (task % expert_tiles) * COLUMNS + tl.arange(0, COLUMNS)
        token = token_block * TOKENS + tl.arange(0, TOKENS)
        valid = (token[:, None] < num_tokens) & (expert[None, :] < EXPERTS)
        routes = tl.load(
            routing_map
            + token.to(tl.int64)[:, None] * stride_token
            + expert.to(tl.int64)[None, :] * stride_expert,
            valid,
            other=0,
        ).to(tl.int32)
        prefix = tl.cumsum(routes, axis=0)
        tl.store(
            local_prefix + token.to(tl.int64)[:, None] * EXPERTS + expert[None, :],
            prefix,
            valid,
        )
        tl.store(
            block_counts + token_block * EXPERTS + expert,
            tl.sum(routes, axis=0),
            expert < EXPERTS,
        )


@triton.jit
def _row_map_block_offsets(
    block_counts,
    block_offsets,
    expert_counts,
    BLOCKS: tl.constexpr,
    EXPERTS: tl.constexpr,
    WIDTH: tl.constexpr,
):
    """Scan block totals independently for each expert."""
    for expert in range(tl.program_id(0), EXPERTS, tl.num_programs(0)):
        # Bound the strided load even when the number of blocks is very large.
        carry = 0
        for start in range(0, BLOCKS, WIDTH):
            block = start + tl.arange(0, WIDTH)
            index = block * EXPERTS + expert
            counts = tl.load(block_counts + index, block < BLOCKS, other=0)
            prefix = tl.cumsum(counts, axis=0)
            tl.store(block_offsets + index, carry + prefix - counts, block < BLOCKS)
            carry += tl.sum(counts, axis=0)
        tl.store(expert_counts + expert, carry)


@triton.jit(do_not_specialize=["num_tokens"])
def _row_map_write_tiled(
    routing_map,
    local_prefix,
    block_offsets,
    expert_counts,
    row_map,
    num_tokens,
    stride_token,
    stride_expert,
    EXPERTS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    """One token per program for expert vectors larger than a single UB tile."""
    tiles: tl.constexpr = tl.cdiv(EXPERTS, WIDTH)
    lanes = tl.arange(0, WIDTH)
    # Global output positions increase with the expert ID, but public slots
    # list the experts in descending order. Carry both prefixes across tiles.
    total = 0
    for start in range(0, EXPERTS, WIDTH):
        expert = start + lanes
        total += tl.sum(tl.load(expert_counts + expert, expert < EXPERTS, other=0), axis=0)
    for token in range(tl.program_id(0), num_tokens, tl.num_programs(0)):
        row = row_map + token.to(tl.int64) * (2 * EXPERTS + 1)
        remaining = total
        used = 0
        for step in range(tiles):
            expert = (tiles - 1 - step) * WIDTH + lanes
            valid = expert < EXPERTS
            counts = tl.load(expert_counts + expert, valid, other=0)
            remaining -= tl.sum(counts, axis=0)
            bases = remaining + tl.cumsum(counts, axis=0) - counts
            mask = routing_map + token.to(tl.int64) * stride_token
            routes = tl.load(mask + expert.to(tl.int64) * stride_expert, valid, other=0).to(tl.int32)
            used += tl.sum(routes, axis=0)
            slot = used - tl.cumsum(routes, axis=0)
            local = tl.load(local_prefix + token.to(tl.int64) * EXPERTS + expert, valid, other=0)
            offsets = block_offsets + (token // BLOCK_TOKENS) * EXPERTS
            offset = tl.load(offsets + expert, valid, other=0)
            tl.store(row + slot, bases + offset + local - 1, routes != 0)
            tl.store(row + EXPERTS + slot, expert, routes != 0)
        tl.store(row + 2 * EXPERTS, used)


@triton.jit(do_not_specialize=["num_tokens"])
def _row_map_write(
    routing_map,
    local_prefix,
    block_offsets,
    expert_counts,
    row_map,
    num_tokens,
    stride_token,
    stride_expert,
    EXPERTS: tl.constexpr,
    WIDTH: tl.constexpr,
    TOKENS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    """Combine prefixes and compact valid routes in descending expert order."""
    expert = tl.arange(0, WIDTH)
    expert_valid = expert < EXPERTS
    counts = tl.load(expert_counts + expert, expert_valid, other=0)
    expert_start = tl.cumsum(counts, axis=0) - counts
    for tile in range(tl.program_id(0), tl.cdiv(num_tokens, TOKENS), tl.num_programs(0)):
        token = tile * TOKENS + tl.arange(0, TOKENS)
        valid = (token[:, None] < num_tokens) & expert_valid[None, :]
        routes = tl.load(
            routing_map
            + token.to(tl.int64)[:, None] * stride_token
            + expert.to(tl.int64)[None, :] * stride_expert,
            valid,
            other=0,
        ).to(tl.int32)
        route_counts = tl.sum(routes, axis=1)
        slot = route_counts[:, None] - tl.cumsum(routes, axis=1)
        local = tl.load(
            local_prefix + token.to(tl.int64)[:, None] * EXPERTS + expert[None, :],
            valid,
            other=0,
        )
        offset = tl.load(
            block_offsets + (token // BLOCK_TOKENS)[:, None] * EXPERTS + expert[None, :],
            valid,
            other=0,
        )
        position = expert_start[None, :] + offset + local - 1
        row_base = row_map + token.to(tl.int64)[:, None] * (2 * EXPERTS + 1)
        active = valid & (routes != 0)
        tl.store(row_base + slot, position, active)
        tl.store(
            row_base + EXPERTS + slot, tl.broadcast_to(expert[None, :], (TOKENS, WIDTH)), active
        )
        tl.store(
            row_map + token.to(tl.int64) * (2 * EXPERTS + 1) + 2 * EXPERTS,
            route_counts,
            token < num_tokens,
        )


@triton.jit(do_not_specialize=["num_tokens", "num_out_tokens"])
def _scatter_mask_map_rows(
    inp,
    row_map,
    probs,
    output,
    output_probs,
    num_tokens,
    num_out_tokens,
    stride_input_row,
    stride_probs_token,
    stride_probs_expert,
    stride_map_token,
    stride_map_slot,
    EXPERTS: tl.constexpr,
    HIDDEN: tl.constexpr,
    PACKED: tl.constexpr,
    EXPERT_BITS: tl.constexpr,
    WITH_PROBS: tl.constexpr,
):
    # A scalar destination keeps each store contiguous across the hidden axis.
    cols = tl.arange(0, HIDDEN)
    for token in range(tl.program_id(0), num_tokens, tl.num_programs(0)):
        if PACKED:
            start = tl.load(row_map + token)
            end = tl.load(row_map + token + 1)
        else:
            token_map = row_map + token.to(tl.int64) * stride_map_token
            start = 0
            end = tl.load(token_map + 2 * EXPERTS * stride_map_slot)
        if start < end:
            input_row = inp + token.to(tl.int64) * stride_input_row
            values = tl.load(input_row + cols)
            for route in range(start, end):
                if PACKED:
                    item = tl.load(row_map + num_tokens + 1 + route)
                    destination = item >> EXPERT_BITS
                else:
                    destination = tl.load(token_map + route * stride_map_slot)
                if (destination >= 0) & (destination < num_out_tokens):
                    if WITH_PROBS:
                        if PACKED:
                            expert = item & ((1 << EXPERT_BITS) - 1)
                        else:
                            expert = tl.load(token_map + (EXPERTS + route) * stride_map_slot)
                        prob = tl.load(
                            probs
                            + token.to(tl.int64) * stride_probs_token
                            + expert.to(tl.int64) * stride_probs_expert
                        )
                        out_values = tl.where(prob == 0, 0, values)
                        tl.store(output_probs + destination, prob)
                    else:
                        out_values = values
                    tl.store(output + destination.to(tl.int64) * HIDDEN + cols, out_values)


@triton.jit(do_not_specialize=["num_tokens"])
def _row_map_write_compact(
    routing_map,
    local_prefix,
    block_offsets,
    expert_counts,
    row_map,
    num_tokens,
    EXPERTS: tl.constexpr,
    EXPERT_BITS: tl.constexpr,
    WIDTH: tl.constexpr,
    TOKENS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
):
    """Reuse one vector of absolute expert bases across an entire scan block."""
    expert = tl.arange(0, WIDTH)
    in_range = expert < EXPERTS
    totals = tl.load(expert_counts + expert, in_range, other=0)
    expert_start = tl.cumsum(totals, axis=0) - totals
    blocks = (num_tokens - 1) // BLOCK_TOKENS + 1
    for block in range(tl.program_id(0), blocks, tl.num_programs(0)):
        offsets = tl.load(block_offsets + block * EXPERTS + expert, in_range, other=0)
        bases = expert_start + offsets
        start = block * BLOCK_TOKENS
        for delta in range(0, tl.minimum(BLOCK_TOKENS, num_tokens - start), TOKENS):
            first = start + delta
            # Keep both input loads contiguous, including on a short final tile.
            # Shift only its origin, ignoring any rows from the preceding block.
            token = tl.minimum(first, num_tokens - TOKENS) + tl.arange(0, TOKENS)
            valid = token >= first
            index = token[:, None] * EXPERTS + expert[None, :]
            routes = tl.load(routing_map + index, in_range[None, :], other=0).to(tl.int32)
            prefix = tl.load(local_prefix + index, in_range[None, :], other=0)
            counts = tl.where(valid, tl.sum(routes, axis=1), 0)
            row = row_map + token.to(tl.int64) * (2 * EXPERTS + 1)
            tl.store(row + 2 * EXPERTS, counts, valid)

            # Expert-major positions strictly increase with expert ID. Only the
            # temporary uses packed keys. The public map retains zero-filled holes.
            position = bases[None, :] + prefix - 1
            keys = tl.where(routes != 0, (position << EXPERT_BITS) | expert[None, :], -1)
            for slot in tl.range(tl.max(counts, 0)):
                best = tl.max(keys, axis=1)
                live = valid & (slot < counts)
                tl.store(row + slot, best >> EXPERT_BITS, live)
                tl.store(row + EXPERTS + slot, best & ((1 << EXPERT_BITS) - 1), live)
                keys = tl.where(keys == best[:, None], -1, keys)


@triton.jit(do_not_specialize=["num_tokens"])
def _combine_mask_map_rows_compact(
    inp,
    row_map,
    output,
    num_tokens,
    EXPERTS: tl.constexpr,
    HIDDEN: tl.constexpr,
    ASCENDING_EXPERTS: tl.constexpr,
):
    """One contiguous BF16 row per task. Keep the FP32 addition chain serial."""
    cols = tl.arange(0, HIDDEN)
    for token in range(tl.program_id(0), num_tokens, tl.num_programs(0)):
        row = row_map + token.to(tl.int64) * (2 * EXPERTS + 1)
        count = tl.load(row + 2 * EXPERTS)
        acc = tl.full((HIDDEN,), 0.0, tl.float32)
        for visit in tl.range(count):
            slot = count - 1 - visit if ASCENDING_EXPERTS else visit
            src = tl.load(row + slot).to(tl.int64)
            acc += tl.load(inp + src * HIDDEN + cols).to(tl.float32)
        tl.store(output + token.to(tl.int64) * HIDDEN + cols, acc.to(inp.dtype.element_ty))
