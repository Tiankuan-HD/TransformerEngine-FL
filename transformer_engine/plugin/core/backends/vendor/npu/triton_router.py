# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""TE-FL Ascend Triton kernels for the FP32 sqrtsoftplus MoE router."""

from contextlib import contextmanager

import torch
import triton
import triton.language as tl
from triton.backends.ascend.driver import NPUDriver

from .patches import _TRITON_DRIVER_LOCK


@contextmanager
def _npu_device(device):
    from transformer_engine import te_platform

    with te_platform().device(device), _TRITON_DRIVER_LOCK:
        driver = triton.runtime.driver
        try:
            active_driver = driver.active
        except RuntimeError as exc:
            if (
                "active drivers" not in str(exc)
                or str(exc).startswith("0 active drivers")
                or not NPUDriver.is_active()
            ):
                raise
            # Discovery was ambiguous, so there was no explicit active driver.
            # In FlagTree 3.5 reset_active() resolves the same ambiguous default.
            driver.set_active(NPUDriver())
            try:
                yield
            finally:
                driver.set_active(None)
            return
        if not isinstance(active_driver, NPUDriver):
            raise RuntimeError("The TE-FL NPU router requires Triton's Ascend driver")
        yield


@triton.jit
def _score(x):
    # Evaluate the negative tail without subtractive cancellation or FP32
    # underflow in softplus before its square root.
    exponent = tl.exp(-tl.abs(x))
    small = exponent * (1.0 + exponent * (-0.5 + exponent * (1.0 / 3.0 - 0.25 * exponent)))
    log_term = tl.where(exponent < 0.015625, small, tl.log(1.0 + exponent))
    central = tl.sqrt(tl.maximum(x, 0.0) + log_term)
    return tl.where(x < -15.0, tl.exp(0.5 * x), central)


@triton.jit
def _score_derivative(x, score):
    sigmoid = 1.0 / (1.0 + tl.exp(-x))
    central = 0.5 * sigmoid / tl.where(score > 0.0, score, 1.0)
    return tl.where(x < -15.0, 0.5 * score, central)


@triton.jit
def _route_fwd(
    X, Bias, Prob, Map, T: tl.constexpr, E: tl.constexpr, XS: tl.constexpr,
    K: tl.constexpr, SCALE: tl.constexpr, BIASED: tl.constexpr,
    AUX: tl.constexpr, R: tl.constexpr, C: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, C)
    mask = (row[:, None] < T) & (col[None, :] < E)
    x = tl.load(X + row[:, None] * XS + col[None, :], mask, other=0.0)
    score = _score(x)
    ranking = score
    if BIASED:
        bias = tl.load(Bias + col, col < E, other=0.0)
        ranking = score + bias[None, :]
    selected = tl.full((R, C), False, tl.int1)
    for _ in tl.static_range(K):
        eligible = (col[None, :] < E) & ~selected
        maximum = tl.max(tl.where(eligible, ranking, float("-inf")), axis=1)
        # Tie-break on expert ID, independently of the order of the reductions.
        winner = tl.min(
            tl.where(eligible & (ranking == maximum[:, None]), col[None, :], C), axis=1
        )
        selected = selected | (col[None, :] == winner[:, None])

    if AUX:
        values = tl.where(col[None, :] < E, score, 0.0)
        probs = values / (tl.sum(values, axis=1)[:, None] + 1.0e-20)
    else:
        values = tl.where(selected, score, 0.0)
        if K > 1:
            values = values / (tl.sum(values, axis=1)[:, None] + 1.0e-20)
        probs = SCALE * values
    offset = row[:, None] * E + col[None, :]
    tl.store(Prob + offset, probs, mask)
    tl.store(Map + offset, selected, mask)


@triton.jit
def _route_bwd(
    X, Map, Grad, Out, T: tl.constexpr, E: tl.constexpr, XS: tl.constexpr,
    K: tl.constexpr, SCALE: tl.constexpr, AUX: tl.constexpr,
    R: tl.constexpr, C: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, C)
    offset = row[:, None] * E + col[None, :]
    mask = (row[:, None] < T) & (col[None, :] < E)
    x = tl.load(X + row[:, None] * XS + col[None, :], mask, other=0.0)
    g = tl.load(Grad + offset, mask, other=0.0)
    selected = mask
    if not AUX:
        selected = tl.load(Map + offset, mask, other=False).to(tl.int1)
    score = _score(x)
    if AUX or K > 1:
        values = tl.where(selected, score, 0.0)
        denominator = tl.sum(values, axis=1)[:, None] + 1.0e-20
        mean_grad = tl.sum(tl.where(selected, g * (values / denominator), 0.0), axis=1)
        g = (g - mean_grad[:, None]) / denominator
    dx = tl.where(selected, SCALE * g * _score_derivative(x, score), 0.0)
    tl.store(Out + offset, dx, mask)


@triton.jit
def _aux_partial(
    P, Count, Partial, T: tl.constexpr, E: tl.constexpr, PS: tl.constexpr,
    R: tl.constexpr, C: tl.constexpr, GRID: tl.constexpr,
):
    pid = tl.program_id(0)
    columns = tl.cdiv(E, C)
    row_lane = tl.arange(0, R)
    col_lane = tl.arange(0, C)
    acc = tl.full((C,), 0.0, tl.float32)
    for tile in range(pid, tl.cdiv(T, R) * columns, GRID):
        row = (tile // columns) * R + row_lane
        col = (tile % columns) * C + col_lane
        mask = (row[:, None] < T) & (col[None, :] < E)
        probs = tl.load(P + row[:, None] * PS + col[None, :], mask, other=0.0)
        count = tl.load(Count + col, col < E, other=0).to(tl.float32)
        acc += tl.sum(probs, axis=0) * count
    tl.store(Partial + pid, tl.sum(acc, axis=0))


@triton.jit
def _aux_finish(Partial, Out, Factor, N: tl.constexpr, V: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.arange(0, BLOCK)
    partial = tl.load(Partial + index, index < N, other=0.0)
    tl.store(Out, tl.sum(partial, axis=0) * V)
    tl.store(Factor, V)


@triton.jit
def _aux_bwd(
    Factor, Count, Grad, Out, T: tl.constexpr, E: tl.constexpr,
    R: tl.constexpr, C: tl.constexpr, GRID: tl.constexpr,
):
    multiplier = tl.load(Factor) * tl.load(Grad)
    columns = tl.cdiv(E, C)
    row_lane = tl.arange(0, R)
    col_lane = tl.arange(0, C)
    for tile in range(tl.program_id(0), tl.cdiv(T, R) * columns, GRID):
        row = (tile // columns) * R + row_lane
        col = (tile % columns) * C + col_lane
        mask = (row[:, None] < T) & (col[None, :] < E)
        count = tl.load(Count + col, col < E, other=0).to(tl.float32)
        tl.store(Out + row[:, None] * E + col[None, :], multiplier * count[None, :], mask)


def _row_matrix(x):
    if x.device.type != "npu" or x.dtype != torch.float32:
        raise NotImplementedError("Ascend fused MoE router requires FP32 NPU tensors")
    if x.ndim != 2 or x.stride(1) != 1:
        raise NotImplementedError("Ascend fused MoE router requires 2D rows with unit column stride")
    return x.shape


def _router_config(logits, topk, score_function, routing_map_format=0):
    tokens, experts = _row_matrix(logits)
    if score_function != "sqrtsoftplus" or routing_map_format != 0:
        raise NotImplementedError("Ascend fused MoE router supports sqrtsoftplus and BYTEMAP")
    if not 1 <= topk <= min(16, experts) or experts > 512:
        raise NotImplementedError("Ascend fused MoE router supports 1 <= topk <= 16 and at most 512 experts")
    columns = max(16, triton.next_power_of_2(experts))
    rows = min(16, 2048 // columns)
    if triton.cdiv(tokens, rows) > 65535:
        raise NotImplementedError("Ascend fused MoE router grid exceeds 65535 programs")
    return tokens, experts, rows, columns


def _score_forward(logits, topk, score_function, routing_map_format, bias, scale, aux):
    tokens, experts, rows, columns = _router_config(logits, topk, score_function, routing_map_format)
    if bias is not None and (
        bias.shape != (experts,) or bias.device != logits.device
        or bias.dtype != torch.float32 or not bias.is_contiguous()
    ):
        raise NotImplementedError("Expert bias must be contiguous FP32 on the logits device")
    probs = torch.empty(logits.shape, dtype=logits.dtype, device=logits.device)
    routing_map = torch.empty(logits.shape, dtype=torch.bool, device=logits.device)
    if tokens:
        with _npu_device(logits.device):
            _route_fwd[(triton.cdiv(tokens, rows),)](
                logits, bias if bias is not None else logits, probs, routing_map,
                tokens, experts, logits.stride(0), topk, scale, bias is not None, aux, rows, columns,
            )
    # Backward recomputes scores from the original logits instead of allocating
    # a full intermediate result in forward.
    return probs, routing_map, logits


def _score_backward(logits, routing_map, grad, output, topk, score_function, scale, aux):
    tokens, experts, rows, columns = _router_config(logits, topk, score_function)
    if not aux and (
        not isinstance(routing_map, torch.Tensor)
        or routing_map.shape != logits.shape
        or routing_map.device != logits.device
        or routing_map.dtype != torch.bool
        or not routing_map.is_contiguous()
    ):
        raise ValueError("Expected a contiguous bool routing map matching the logits shape and device")
    if grad.shape != logits.shape or output.shape != logits.shape:
        raise ValueError("Router gradient shape must match logits")
    if any(t.device != logits.device or t.dtype != logits.dtype for t in (grad, output)):
        raise ValueError("Router gradients must have the logits dtype and device")
    if not grad.is_contiguous() or not output.is_contiguous():
        raise NotImplementedError("Ascend fused router gradients must be contiguous")
    if tokens:
        with _npu_device(logits.device):
            _route_bwd[(triton.cdiv(tokens, rows),)](
                logits, routing_map if routing_map is not None else logits, grad, output,
                tokens, experts, logits.stride(0), topk, scale, aux, rows, columns,
            )


def fused_topk_with_score_function_fwd(
    logits, topk, use_pre_softmax, num_groups, group_topk,
    scaling_factor, score_function, expert_bias, routing_map_format=0,
):
    if num_groups is not None or group_topk is not None:
        raise NotImplementedError("Grouped Top-K is not supported by the Ascend fused router")
    return _score_forward(
        logits, topk, score_function, routing_map_format,
        expert_bias, 1.0 if scaling_factor is None else scaling_factor, False,
    )


def fused_topk_with_score_function_bwd(
    routing_map, intermediate_output, grad_probs, grad_logits, topk,
    use_pre_softmax, scaling_factor, score_function, routing_map_format=0,
):
    if routing_map_format != 0:
        raise NotImplementedError("Ascend fused MoE router requires BYTEMAP")
    _score_backward(
        intermediate_output, routing_map, grad_probs, grad_logits,
        topk, score_function, 1.0 if scaling_factor is None else scaling_factor, False,
    )


def fused_score_for_moe_aux_loss_fwd(logits, topk, score_function, routing_map_format=0):
    return _score_forward(logits, topk, score_function, routing_map_format, None, 1.0, True)


def fused_score_for_moe_aux_loss_bwd(intermediate_output, grad_scores, grad_logits, topk, score_function):
    _score_backward(intermediate_output, None, grad_scores, grad_logits, topk, score_function, 1.0, True)


def _check_counts(counts, experts, device):
    if counts.shape != (experts,) or counts.device != device:
        raise ValueError("Expected one token count per score column on the score device")
    if not counts.is_contiguous() or counts.dtype not in (torch.int32, torch.int64, torch.float32):
        raise NotImplementedError("Expected contiguous int32, int64, or FP32 token counts")


def _aux_tiles(num_rows, num_cols):
    columns = min(256, max(16, triton.next_power_of_2(num_cols)))
    rows = 4096 // columns
    tiles = triton.cdiv(num_rows, rows) * triton.cdiv(num_cols, columns)
    return rows, columns, max(1, min(1024, tiles))


def fused_moe_aux_loss_fwd(
    probs, tokens_per_expert, total_num_tokens, num_experts, num_rows, num_cols, topk, coeff,
):
    if _row_matrix(probs) != (num_rows, num_cols):
        raise ValueError("Invalid auxiliary loss score shape")
    if min(total_num_tokens, num_experts, num_cols, topk) <= 0:
        raise ValueError("Auxiliary loss requires positive token, expert, column, and top-k counts")
    _check_counts(tokens_per_expert, num_cols, probs.device)
    rows, columns, grid = _aux_tiles(num_rows, num_cols)
    partial = torch.empty((grid,), dtype=torch.float32, device=probs.device)
    out = torch.empty((), dtype=torch.float32, device=probs.device)
    factor = torch.empty((), dtype=torch.float32, device=probs.device)
    value = num_experts * coeff / (topk * total_num_tokens * total_num_tokens)
    with _npu_device(probs.device):
        _aux_partial[(grid,)](
            probs, tokens_per_expert, partial, num_rows, num_cols, probs.stride(0),
            rows, columns, grid,
        )
        _aux_finish[(1,)](partial, out, factor, grid, value, triton.next_power_of_2(grid))
    return out, factor


def fused_moe_aux_loss_bwd(Const_buf, tokens_per_expert, num_rows, num_cols, grad_aux_loss):
    if num_rows < 0 or num_cols <= 0:
        raise ValueError("Invalid auxiliary loss gradient shape")
    if (
        grad_aux_loss.device.type != "npu"
        or Const_buf.device != grad_aux_loss.device
        or any(t.numel() != 1 or t.dtype != torch.float32 for t in (Const_buf, grad_aux_loss))
    ):
        raise ValueError("Expected FP32 auxiliary loss scalars on the same NPU device")
    _check_counts(tokens_per_expert, num_cols, grad_aux_loss.device)
    grad = torch.empty((num_rows, num_cols), dtype=grad_aux_loss.dtype, device=grad_aux_loss.device)
    if num_rows:
        rows, columns, grid = _aux_tiles(num_rows, num_cols)
        with _npu_device(grad_aux_loss.device):
            _aux_bwd[(grid,)](
                Const_buf, tokens_per_expert, grad_aux_loss, grad, num_rows, num_cols,
                rows, columns, grid,
            )
    return grad
