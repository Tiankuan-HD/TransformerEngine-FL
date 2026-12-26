# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Eager BF16/FP16 expert-parallel GEMMs on Ascend."""

from __future__ import annotations

import torch
import torch.distributed as dist

from . import npu
from .moe_capabilities import Mc2Limits, count_rejection


def _matches(tensor, shape, dtype, device):
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.shape == shape
        and tensor.dtype == dtype
        and tensor.device == device
        and tensor.is_contiguous()
    )


def _check(name, tensor, shape, dtype, device):
    if not _matches(tensor, shape, dtype, device):
        raise ValueError(f"{name} must be contiguous {dtype} {shape} on {device}")


def _inverse(order):
    inverse = torch.empty_like(order)
    return inverse.scatter_(0, order, torch.arange(order.numel(), device=order.device))


def _starts(counts):
    return counts.cumsum(0) - counts


class _Route:
    """One dispatch and its inverse. MC2 always sees compact expert rows."""

    def __init__(self, counts, rank, topk_idx, alignment, slot_order=None):
        self.num_tokens, self.top_k = topk_idx.shape
        device = topk_idx.device
        peers = counts.shape[0]
        counts = counts.view(peers, peers, -1)
        send, recv = counts[rank], counts[:, rank].contiguous()
        self.send, self.recv = send.flatten().tolist(), recv.flatten().tolist()
        self.send_splits, self.recv_splits = send.sum(1).tolist(), recv.sum(1).tolist()

        # Source order is expert, then token, then top-k slot. Keep the slot
        # even when its probability is zero so that it receives a gradient.
        # Every expert ID (0..255) is exact in FP32. Sorting integers on
        # Ascend falls back to AiCPU, including the duplicate check below.
        self.send_order = torch.argsort(topk_idx.flatten().float(), stable=True)
        self.send_tokens = self.send_order // self.top_k
        self.send_inverse = _inverse(self.send_order)

        # Match TE's mask permutation: add rows in descending expert order in
        # FP32. This compact row map also avoids gathering a [T,K,H] tensor.
        if slot_order is None:
            slot_order = topk_idx.float().argsort(dim=1, descending=True)
        rows = self.send_inverse.view_as(topk_idx).gather(1, slot_order)
        lengths = rows.new_full((self.num_tokens, 1), self.top_k)
        self.combine_map = torch.cat((rows, slot_order, lengths), dim=1).int()

        # Scalar AlltoAllV receives blocks in (source, expert) order. MC2
        # concatenates blocks in (expert, source) order. Move whole blocks
        # without changing the order of rows within any block.
        lengths = recv.t().flatten()
        starts = _starts(recv.flatten()).view_as(recv).t().flatten()
        compact = torch.arange(sum(self.recv), device="cpu")
        order = compact + (starts - _starts(lengths)).repeat_interleave(lengths)
        self.recv_order = order.to(device)
        self.recv_inverse = _inverse(order).to(device)

        sizes = recv.sum(0)
        self.empty_experts = (sizes == 0).nonzero(as_tuple=True)[0].tolist()
        aligned = (sizes + alignment - 1) // alignment * alignment
        self.rows = int(aligned.sum())
        # A single cat writes complete expert blocks on Ascend. Keep the
        # lengths on the host so no device synchronization is needed later.
        self._blocks = tuple(
            (length, padding)
            for length, padding in zip(sizes.tolist(), (aligned - sizes).tolist())
            if length
        )
        self._max_padding = max((pad for _, pad in self._blocks), default=0)
        self.sizes = sizes.to(device)
        self.aligned = aligned.to(device)
        self.offsets = _starts(aligned).to(device)
        # Shift each compact expert block by its own preceding padding.
        self.valid_rows = (compact + _starts(aligned - sizes).repeat_interleave(sizes)).to(device)

    def write_padded(self, output, compact):
        if self._max_padding == 0:
            output.copy_(compact)
            return
        if compact.device.type == "npu" and compact.ndim == 2 and compact.dtype == torch.bfloat16:
            # Matrix index_copy_ on Ascend scales poorly with the row width.
            # The input is already expert-major. Reuse a small zero tail for
            # all experts and concatenate directly into the caller's buffer.
            zeros = compact.new_zeros((self._max_padding, compact.size(1)))
            parts = []
            start = 0
            for length, padding in self._blocks:
                parts.append(compact[start : start + length])
                start += length
                if padding:
                    parts.append(zeros[:padding])
            torch.cat(parts, dim=0, out=output)
            return
        output.zero_()
        output.index_copy_(0, self.valid_rows, compact)

    def pad(self, compact):
        padded = compact.new_empty(self.rows, *compact.shape[1:])
        self.write_padded(padded, compact)
        return padded

    def compact(self, padded):
        return padded.index_select(0, self.valid_rows)

    def reduce(self, returned):
        if returned.device.type == "npu":
            from .triton_permutation import unpermute_with_mask_map

            return unpermute_with_mask_map(
                returned,
                self.combine_map,
                None,
                None,
                None,
                self.num_tokens,
                self.top_k,
                returned.size(1),
            )[0]
        # Reference path for CPU tests. The caller already applied the scales.
        output = returned.new_zeros((self.num_tokens, returned.size(1)), dtype=torch.float32)
        for slot in range(self.top_k):
            output.add_(returned.index_select(0, self.combine_map[:, slot].long()))
        return output.to(returned.dtype)


def _count_routes(topk_idx, experts, valid, device):
    # The device scatter uses int32. Bound it before the first increment.
    # Cast to int64 on the host before summing across peers or aligning.
    record = torch.zeros(experts + 3, dtype=torch.int32, device=device)
    slot_order = None
    if valid and 0 < topk_idx.numel() <= torch.iinfo(torch.int32).max:
        legal = (topk_idx >= 0) & (topk_idx < experts)
        safe = topk_idx.clamp(0, experts - 1).int()
        sorted_ids, slot_order = safe.float().sort(dim=1, descending=True)
        unique = (sorted_ids[:, 1:] != sorted_ids[:, :-1]).all()
        record[-3] = topk_idx.numel()
        record[-1] = legal.all() & unique
        ids = safe.flatten()
        record[:-3].scatter_add_(0, ids.long(), torch.ones_like(ids))
    return record, slot_order


def ep_prepare(
    handle_mem,
    topk_idx,
    tokens_per_expert,
    top_k,
    dispatch_output_per_expert_alignment,
    total_recv_tokens,
    expert_offsets=None,
):
    """Exchange real counts and agree on eligibility before either payload."""
    from transformer_engine.pytorch.ep import MoeOverlapUnsupported, _get_moe_overlap_state

    state = _get_moe_overlap_state(handle_mem)
    config, device = state.config, state.device
    group, local = config.ep_group, config.num_local_experts
    peers = group.size()
    if state.payload_started or hasattr(state, "route"):
        raise RuntimeError("An EP handle cannot prepare another dispatch")
    # A communicator lookup can be collective. Enter it once, after the common
    # preflight. An explicit refusal joins the counts vote. Transport errors abort.
    comm = npu._communicator(group, device)
    comm_ok = npu._valid_moe_comm_name(comm)
    valid = (
        not config.full_output
        and state.payload_dtype in (torch.bfloat16, torch.float16)
        and state.eager
        and state.recv_capacity_per_rank is None
        and state.top_k == top_k
        and state.alignment == dispatch_output_per_expert_alignment
        and state.topk_idx_dtype in (torch.int32, torch.int64)
        and isinstance(topk_idx, torch.Tensor)
        and topk_idx.ndim == 2
        and _matches(topk_idx, (topk_idx.shape[0], top_k), state.topk_idx_dtype, device)
        and _matches(tokens_per_expert, (local,), torch.int64, device)
        and _matches(total_recv_tokens, (1,), torch.int64, torch.device("cpu"))
        and (expert_offsets is None or _matches(expert_offsets, (local,), torch.int64, device))
    )
    record, slot_order = _count_routes(topk_idx, peers * local, valid, device)
    record[-2] = int(comm_ok)
    gathered = record.new_empty(peers * record.numel())
    dist.all_gather_into_tensor(gathered, record, group=group)
    # MC2 takes host count lists. Finish D2H on this stream before reading
    # the lists or publishing the host receive size to the caller.
    records = gathered.view(peers, -1).cpu()
    counts = records[:, :-3].long()
    if not records[:, -1].all() or not torch.equal(counts.sum(1), records[:, -3].long()):
        raise MoeOverlapUnsupported("invalid_route_or_layout", stage="prepare", collective=True)
    if not records[:, -2].all():
        raise MoeOverlapUnsupported("invalid_communicator", stage="prepare", collective=True)
    reason = count_rejection(counts, config.hidden_dim, 2, state.limits or Mc2Limits())
    if reason:
        raise MoeOverlapUnsupported(reason, stage="prepare", collective=True)

    route = _Route(counts, group.rank(), topk_idx, state.alignment, slot_order)
    tokens_per_expert.copy_(route.aligned)
    total_recv_tokens.fill_(route.rows)
    if expert_offsets is not None:
        expert_offsets.copy_(route.offsets)
    state.comm, state.route = comm, route


def _prepared(handle_mem, top_k, alignment, index_dtype, offsets, chunk_hidden):
    from transformer_engine.pytorch.ep import _get_moe_overlap_state

    state = _get_moe_overlap_state(handle_mem)
    if not hasattr(state, "route"):
        raise RuntimeError("Call ep_prepare before using the EP handle")
    if (
        top_k != state.top_k
        or alignment != state.alignment
        or index_dtype != state.topk_idx_dtype
        or chunk_hidden != 0
    ):
        raise ValueError("EP configuration must match the prepared unchunked dispatch")
    _check(
        "expert_token_offsets",
        offsets,
        (state.config.num_local_experts + 1,),
        torch.int64,
        state.device,
    )
    return state


def _activation(x, scales, limit, grad=None):
    """Use the tiled DSv4 activation for compact low-precision rows on Ascend."""
    if x.device.type == "npu" and limit is not None:
        from .triton_moe_activation import clamped_swiglu

        return clamped_swiglu(x, scales, limit, grad)
    from transformer_engine.pytorch.ops._common import scaled_swiglu_backward, scaled_swiglu_forward

    if grad is None:
        return scaled_swiglu_forward(x, scales, limit)
    return scaled_swiglu_backward(grad, x, scales, limit)


def _exchange(state, x, reverse=False):
    """Exchange only FP32 probabilities or their gradients on the original EP group."""
    if x.dtype != torch.float32:
        raise ValueError("MoE routing weights and gradients must use FP32")
    route = state.route
    if reverse:
        x = x.index_select(0, route.recv_inverse)
        send, recv = route.recv_splits, route.send_splits
    else:
        x = x.flatten().index_select(0, route.send_order)
        send, recv = route.send_splits, route.recv_splits
    result = x.new_empty(sum(recv))
    dist.all_to_all_single(result, x, recv, send, group=state.config.ep_group)
    if reverse:
        return result
    return result.index_select(0, route.recv_order)


def _dispatch_gemm(state, x, weight, transpose):
    route = state.route
    return npu._dispatch_matmul(
        x.index_select(0, route.send_tokens),
        weight,
        state.comm,
        state.config.ep_group.size(),
        route.send,
        route.recv,
        transpose=transpose,
    )


def _return_gemm(state, x, weight, transpose):
    route, group = state.route, state.config.ep_group
    returned = npu._return_matmul(
        x, weight, state.comm, group.size(), route.send, route.recv, transpose=transpose
    )
    _check(
        "combine_gemm",
        returned,
        (sum(route.send_splits), state.config.hidden_dim),
        state.payload_dtype,
        state.device,
    )
    return route.reduce(returned)


@torch.no_grad()
def ep_dispatch_gemm_fwd(
    handle_mem,
    topk_idx,
    tokens,
    topk_weights,
    weight,
    tokens_per_expert,
    expert_token_offsets,
    top_k,
    dispatch_output_per_expert_alignment,
    total_recv_tokens,
    recv_rows=None,
    recv_quantizer=None,
    act_quantizer=None,
    symm_input=False,
    glu_gate_then_up=False,
    transport_quantizer=None,
    transport_out=None,
    counts_ready=None,
    combine_chunk_hidden=0,
):
    """Exchange probabilities and run dispatch, FC1 and weighted SwiGLU."""
    state = _prepared(
        handle_mem,
        top_k,
        dispatch_output_per_expert_alignment,
        topk_idx.dtype,
        expert_token_offsets,
        combine_chunk_hidden,
    )
    config, route, device = state.config, state.route, state.device
    if (
        recv_rows is not None
        or recv_quantizer is not None
        or act_quantizer is not None
        or symm_input
        or not glu_gate_then_up
        or transport_quantizer is not None
        or transport_out is not None
        or not config.preserve_fp32_scales
    ):
        raise ValueError("NPU EP requires eager BF16/FP16 gate-then-up SwiGLU with FP32 scales")
    local, hidden, num_tokens = config.num_local_experts, config.hidden_dim, route.num_tokens
    _check("topk_idx", topk_idx, (num_tokens, top_k), state.topk_idx_dtype, device)
    _check("tokens", tokens, (num_tokens, hidden), state.payload_dtype, device)
    _check("topk_weights", topk_weights, (num_tokens, top_k), torch.float32, device)
    _check("tokens_per_expert", tokens_per_expert, (local,), torch.int64, device)
    _check("total_recv_tokens", total_recv_tokens, (1,), torch.int64, torch.device("cpu"))
    if weight.ndim != 3 or weight.size(1) == 0 or weight.size(1) % 2:
        raise ValueError("FC1 weight must have shape [local_experts, 2 * ffn_dim, hidden_dim]")
    _check("weight", weight, (local, weight.size(1), hidden), state.payload_dtype, device)
    state.ffn_dim = weight.size(1) // 2
    if config.ffn_dim and config.ffn_dim != state.ffn_dim:
        raise ValueError("FC1 width does not match the prepared EP configuration")
    if counts_ready is not None:
        counts_ready.synchronize()
    if total_recv_tokens.item() != route.rows:
        raise ValueError("total_recv_tokens does not match ep_prepare")
    expert_token_offsets[:-1].copy_(route.offsets)
    expert_token_offsets[-1] = route.rows

    state.payload_started = True
    scales = _exchange(state, topk_weights)
    gemm, received = _dispatch_gemm(state, tokens, weight, transpose=True)
    recv_tokens = route.pad(received)
    del received
    act_out = route.pad(_activation(gemm, scales, config.clamp_value))
    return recv_tokens, route.pad(scales), route.pad(gemm), act_out


@torch.no_grad()
def ep_combine_gemm_fwd(
    handle_mem,
    gemm_in,
    expert_token_offsets,
    weight,
    expert_out,
    result,
    top_k,
    dispatch_output_per_expert_alignment,
    topk_idx_dtype,
    recv_topk_weights=None,
    combine_chunk_hidden=0,
):
    """Apply FC2 to compact weighted activations and sum returned slots."""
    state = _prepared(
        handle_mem,
        top_k,
        dispatch_output_per_expert_alignment,
        topk_idx_dtype,
        expert_token_offsets,
        combine_chunk_hidden,
    )
    if recv_topk_weights is not None:
        raise ValueError("Dispatch already applied routing weights")
    config, route, device = state.config, state.route, state.device
    hidden, ffn = config.hidden_dim, state.ffn_dim
    _check("gemm_in", gemm_in, (route.rows, ffn), state.payload_dtype, device)
    _check("weight", weight, (config.num_local_experts, hidden, ffn), state.payload_dtype, device)
    _check("result", result, (route.num_tokens, hidden), state.payload_dtype, device)
    if expert_out is not None:
        raise ValueError("MC2 does not materialize expert_out")
    result.copy_(_return_gemm(state, route.compact(gemm_in), weight, transpose=True))


def _check_wgrad(state, weight, x, dw, accumulate, *other_buffers):
    if dw is None:
        if x is not None or accumulate:
            raise ValueError("wgrad_input and accumulation require a weight_grad buffer")
        return
    _check("wgrad_input", x, (state.route.rows, weight.size(2)), state.payload_dtype, state.device)
    if dw.dtype not in (state.payload_dtype, torch.float32):
        raise TypeError(f"weight_grad must be {state.payload_dtype} or FP32")
    _check("weight_grad", dw, weight.shape, dw.dtype, state.device)
    # Reject overlapping contiguous views, including views at a nonzero offset.
    # Disjoint parameter shards may share one flat backing allocation.
    begin, end = dw.data_ptr(), dw.data_ptr() + dw.numel() * dw.element_size()
    for tensor in (x, weight, *other_buffers):
        if tensor is not None and tensor.numel():
            start = tensor.data_ptr()
            if begin < start + tensor.numel() * tensor.element_size() and start < end:
                raise ValueError("weight_grad must not alias a saved tensor or output buffer")


def _weight_grad(route, grad, x, dw, accumulate):
    if dw is None:
        return
    compact = route.compact(x)
    product = npu._weight_gradient(grad, compact, route.sizes, route.empty_experts)
    _check("weight_gradient_product", product, dw.shape, grad.dtype, grad.device)
    if accumulate:
        dw.add_(product)
    else:
        dw.copy_(product)


@torch.no_grad()
def ep_combine_gemm_bwd(
    handle_mem,
    grad_result,
    gemm_out,
    recv_topk_weights,
    expert_token_offsets,
    weight,
    grad_expert_out,
    grad_gemm_out,
    grad_recv_topk_weights,
    top_k,
    dispatch_output_per_expert_alignment,
    topk_idx_dtype,
    act_out=None,
    wgrad_input=None,
    weight_grad=None,
    accumulate_weight_grad=False,
    symm_input=False,
    glu_gate_then_up=False,
    transport_quantizer=None,
    transport_out=None,
    combine_chunk_hidden=0,
):
    """Dispatch dY, compute FC2 gradients and add the routing gradient."""
    state = _prepared(
        handle_mem,
        top_k,
        dispatch_output_per_expert_alignment,
        topk_idx_dtype,
        expert_token_offsets,
        combine_chunk_hidden,
    )
    if (
        act_out is not None
        or symm_input
        or not glu_gate_then_up
        or transport_quantizer is not None
        or transport_out is not None
    ):
        raise ValueError("NPU EP requires BF16/FP16 gate-then-up SwiGLU without quantization")
    config, route, device = state.config, state.route, state.device
    hidden, ffn, rows = config.hidden_dim, state.ffn_dim, route.rows
    _check("weight", weight, (config.num_local_experts, hidden, ffn), state.payload_dtype, device)
    _check("grad_result", grad_result, (route.num_tokens, hidden), state.payload_dtype, device)
    _check("gemm_out", gemm_out, (rows, 2 * ffn), state.payload_dtype, device)
    _check("recv_topk_weights", recv_topk_weights, (rows,), torch.float32, device)
    _check("grad_expert_out", grad_expert_out, (rows, hidden), state.payload_dtype, device)
    _check("grad_gemm_out", grad_gemm_out, (rows, 2 * ffn), state.payload_dtype, device)
    _check("grad_recv_topk_weights", grad_recv_topk_weights, (rows,), torch.float32, device)
    _check_wgrad(
        state,
        weight,
        wgrad_input,
        weight_grad,
        accumulate_weight_grad,
        grad_result,
        gemm_out,
        recv_topk_weights,
        expert_token_offsets,
        grad_expert_out,
        grad_gemm_out,
        grad_recv_topk_weights,
    )

    grad_act, grad_y = _dispatch_gemm(state, grad_result, weight, transpose=False)
    route.write_padded(grad_expert_out, grad_y)
    _weight_grad(route, grad_y, wgrad_input, weight_grad, accumulate_weight_grad)
    del grad_y
    grad_z, grad_scales = _activation(
        route.compact(gemm_out), route.compact(recv_topk_weights), config.clamp_value, grad_act
    )
    route.write_padded(grad_gemm_out, grad_z)
    # The fuser owns this buffer and may already have accumulated contributions
    # from other consumers. Each slot is unique, including zero-weight routes.
    grad_scales.add_(route.compact(grad_recv_topk_weights))
    grad_recv_topk_weights.index_copy_(0, route.valid_rows, grad_scales)


@torch.no_grad()
def ep_dispatch_gemm_bwd(
    handle_mem,
    grad_gemm_out,
    grad_recv_topk_weights,
    expert_token_offsets,
    weight,
    grad_recv_tokens,
    grad_tokens,
    grad_topk_weights,
    top_k,
    dispatch_output_per_expert_alignment,
    topk_idx_dtype,
    wgrad_input=None,
    weight_grad=None,
    accumulate_weight_grad=False,
    combine_chunk_hidden=0,
):
    """Compute FC1 gradients, return dX and restore each probability slot."""
    state = _prepared(
        handle_mem,
        top_k,
        dispatch_output_per_expert_alignment,
        topk_idx_dtype,
        expert_token_offsets,
        combine_chunk_hidden,
    )
    config, route, device = state.config, state.route, state.device
    hidden, ffn, rows = config.hidden_dim, state.ffn_dim, route.rows
    _check(
        "weight", weight, (config.num_local_experts, 2 * ffn, hidden), state.payload_dtype, device
    )
    _check("grad_gemm_out", grad_gemm_out, (rows, 2 * ffn), state.payload_dtype, device)
    _check("grad_recv_topk_weights", grad_recv_topk_weights, (rows,), torch.float32, device)
    _check("grad_tokens", grad_tokens, (route.num_tokens, hidden), state.payload_dtype, device)
    _check("grad_topk_weights", grad_topk_weights, (route.num_tokens, top_k), torch.float32, device)
    if grad_recv_tokens is not None:
        raise ValueError("MC2 does not materialize grad_recv_tokens")
    _check_wgrad(
        state,
        weight,
        wgrad_input,
        weight_grad,
        accumulate_weight_grad,
        grad_gemm_out,
        grad_recv_topk_weights,
        expert_token_offsets,
        grad_recv_tokens,
        grad_tokens,
        grad_topk_weights,
    )

    grad_z = route.compact(grad_gemm_out)
    _weight_grad(route, grad_z, wgrad_input, weight_grad, accumulate_weight_grad)
    grad_tokens.copy_(_return_gemm(state, grad_z, weight, transpose=False))
    # Every rank participates, including ranks whose local Router is frozen.
    returned = _exchange(state, route.compact(grad_recv_topk_weights), reverse=True)
    grad_topk_weights.copy_(returned.index_select(0, route.send_inverse).view_as(grad_topk_weights))
