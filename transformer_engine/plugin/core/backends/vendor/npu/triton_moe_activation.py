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


def clamped_swiglu(x, scales, limit, grad=None, *, grad_out=None):
    """Consume compact expert rows with FP32 math and main-dtype rounding."""
    # MC2 returns contiguous rows. Keep the launch contract explicit in
    # case an alternate backend later supplies a strided gradient.
    x = x.contiguous()
    scales = scales.contiguous()
    if grad is not None:
        grad = grad.contiguous()
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"clamped SwiGLU expects BF16 or FP16 input, got {x.dtype}")
    if scales.dtype != torch.float32 or (grad is not None and grad.dtype != x.dtype):
        raise TypeError("Expected FP32 scales and matching activation and gradient dtypes")
    rows, width = x.size(0), x.size(1) // 2
    backward = grad is not None
    if grad_out is not None:
        if (
            not backward
            or grad_out.shape != x.shape
            or grad_out.dtype != x.dtype
            or grad_out.device != x.device
            or not grad_out.is_contiguous()
        ):
            raise ValueError("Expected a contiguous SwiGLU input-gradient buffer matching x")
        out = grad_out
    else:
        out = torch.empty_like(x) if backward else x.new_empty(rows, width)
    dp = torch.empty_like(scales) if backward else None
    if rows:
        cols = min(triton.next_power_of_2(width), 512)
        # Four independent rows amortize loop overhead. Keep the column
        # tile fixed to preserve the FP32 reduction order for each scale.
        tile = 4
        grid = (min(_vector_cores(x.device.index), triton.cdiv(rows, tile)),)
        _scaled_swiglu[grid](
            x,
            scales,
            grad,
            out,
            dp,
            rows,
            width,
            float(limit),
            backward,
            tile,
            cols,
            tl.float16 if x.dtype == torch.float16 else tl.bfloat16,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return (out, dp) if backward else out
