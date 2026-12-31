# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Tiled BF16/FP16 expert activation with FP32 gate, scale and derivative arithmetic."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows"])
def _scaled_swiglu(
    x,
    scales,
    grad,
    out,
    grad_scales,
    rows,
    F: tl.constexpr,
    LIMIT: tl.constexpr,
    BACKWARD: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_F: tl.constexpr,
    PAYLOAD_TYPE: tl.constexpr,
    NATIVE_CLAMP: tl.constexpr,
):
    for start in range(tl.program_id(0) * BLOCK_R, rows, tl.num_programs(0) * BLOCK_R):
        r = start.to(tl.int64) + tl.arange(0, BLOCK_R)
        valid = r < rows
        p = tl.load(scales + r, valid, 0.0)
        if BACKWARD:
            dp = tl.full((BLOCK_R,), 0.0, tl.float32)
        for column in range(0, F, BLOCK_F):
            c = column + tl.arange(0, BLOCK_F)
            mask = valid[:, None] & (c[None, :] < F)
            idx = r[:, None] * (2 * F) + c[None, :]
            offset = r[:, None] * F + c[None, :]
            raw_gate = tl.load(x + idx, mask, 0.0).to(tl.float32)
            raw_up = tl.load(x + idx + F, mask, 0.0).to(tl.float32)
            if NATIVE_CLAMP:
                gate = tl.minimum(raw_gate, LIMIT, propagate_nan=tl.PropagateNan.ALL)
                up = tl.clamp(raw_up, -LIMIT, LIMIT, propagate_nan=tl.PropagateNan.ALL)
            else:
                gate = tl.where(raw_gate > LIMIT, LIMIT, raw_gate)
                up = tl.where(raw_up < -LIMIT, -LIMIT, tl.where(raw_up > LIMIT, LIMIT, raw_up))
            sigmoid = 1.0 / (1.0 + tl.exp(-gate))
            silu = gate * sigmoid
            act = (silu * up).to(PAYLOAD_TYPE).to(tl.float32)
            if BACKWARD:
                dy = tl.load(grad + offset, mask, 0.0).to(tl.float32)
                dp += tl.sum(act * dy, axis=1)
                da = dy * p[:, None]
                dg = da * sigmoid * (1.0 + gate * (1.0 - sigmoid)) * up
                du = da * silu
                if NATIVE_CLAMP:
                    # Values on the clamp boundary keep their derivatives.
                    # Multiply by the mask to retain the sign of a zero gradient.
                    dg *= (raw_gate == gate).to(tl.float32)
                    du *= (raw_up == up).to(tl.float32)
                else:
                    dg *= (raw_gate <= LIMIT).to(tl.float32)
                    du *= ((raw_up >= -LIMIT) & (raw_up <= LIMIT)).to(tl.float32)
                tl.store(out + idx, dg, mask)
                tl.store(out + idx + F, du, mask)
            else:
                tl.store(out + offset, act * p[:, None], mask)
        if BACKWARD:
            tl.store(grad_scales + r, dp, valid)


@lru_cache(maxsize=None)
def _vector_cores(index):
    return int(triton.runtime.driver.active.utils.get_device_properties(index)["num_vectorcore"])


def _supports_native_clamp(platform, device, language):
    get_name = getattr(platform, "get_device_name", None)
    return (
        callable(get_name)
        and get_name(device) == "Ascend910_9382"
        and hasattr(getattr(language, "PropagateNan", None), "ALL")
        and callable(getattr(language, "minimum", None))
        and callable(getattr(language, "clamp", None))
    )


def _overlaps(a, b):
    """Check the original view's byte span before any contiguous copies.

    b is contiguous. Reject ambiguous holes within a strided input's span.
    """
    begin_a, begin_b = a.data_ptr(), b.data_ptr()
    if a.is_contiguous():
        span = a.nbytes
    else:
        last = sum((n - 1) * stride for n, stride in zip(a.shape, a.stride()))
        span = (last + 1) * a.element_size()
    return begin_a < begin_b + b.nbytes and begin_b < begin_a + span


def clamped_swiglu(x, scales, limit, grad=None, *, grad_out=None):
    """Consume compact expert rows with FP32 math and main-dtype rounding."""
    if x.ndim != 2:
        raise ValueError("Expected a matrix of packed gate and up projections")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"clamped SwiGLU expects BF16 or FP16 input, got {x.dtype}")
    if scales.dtype != torch.float32 or (grad is not None and grad.dtype != x.dtype):
        raise TypeError("Expected FP32 scales and matching activation and gradient dtypes")
    rows, width = x.size(0), x.size(1) // 2
    backward = grad is not None
    if (
        x.size(1) != 2 * width
        or width == 0
        or scales.numel() != rows
        or scales.device != x.device
        or (backward and (grad.shape != (rows, width) or grad.device != x.device))
    ):
        raise ValueError("Expected input [rows, 2 * width], one scale per row and matching gradient")
    if grad_out is not None:
        if (
            not backward
            or grad_out.shape != x.shape
            or grad_out.dtype != x.dtype
            or grad_out.device != x.device
            or not grad_out.is_contiguous()
        ):
            raise ValueError("Expected a contiguous SwiGLU input-gradient buffer matching x")
        if rows and any(_overlaps(x_in, grad_out) for x_in in (x, grad, scales)):
            raise ValueError("SwiGLU input-gradient buffer overlaps an input")
    x = x.contiguous()
    scales = scales.contiguous()
    if backward:
        grad = grad.contiguous()
        out = grad_out if grad_out is not None else torch.empty_like(x)
    else:
        out = x.new_empty(rows, width)
    dp = torch.empty_like(scales) if backward else None
    if not rows:
        return (out, dp) if backward else out

    from transformer_engine import te_platform

    platform = te_platform()
    with platform.device(x.device):
        cols = min(triton.next_power_of_2(width), 512)
        limit = float(limit)
        wide_tile = (
            x.dtype == torch.bfloat16
            and x.size(1) == 4096
            and limit == 10.0
            and not torch.compiler.is_compiling()
            and not platform.is_current_stream_capturing()
            and _supports_native_clamp(platform, x.device.index, tl)
        )
        # Batch independent rows and keep the four 512-column reductions in order.
        tile = 8 if wide_tile else 4
        grid = (min(_vector_cores(x.device.index), triton.cdiv(rows, tile)),)
        # Avoid double buffering the larger backward tile on 910C.
        options = {"num_stages": 1} if wide_tile and backward else {}
        _scaled_swiglu[grid](
            x,
            scales,
            grad,
            out,
            dp,
            rows,
            width,
            limit,
            backward,
            tile,
            cols,
            tl.float16 if x.dtype == torch.float16 else tl.bfloat16,
            wide_tile,
            num_warps=4,
            enable_fp_fusion=False,
            **options,
        )
    return (out, dp) if backward else out
