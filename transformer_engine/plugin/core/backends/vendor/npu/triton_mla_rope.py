# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Ascend implementation of TE's interleaved MLA RoPE."""

import torch


_TRITON_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _rotate(x, cos, sin, backward):
    import triton

    from .triton_mla_rope_kernels import _mla_rope_kernel

    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    if x.numel() == 0:
        return out

    seq, heads, dim = x.shape[-3:]
    width = cos.size(-1)
    rows = x.numel() // dim
    block = max(1, min(64, 4096 // triton.next_power_of_2(dim)))
    grid = (min(triton.cdiv(rows, block), 65535),)
    with torch.npu.device(x.device):
        _mla_rope_kernel[grid](
            x,
            cos,
            sin,
            out,
            rows,
            seq,
            x.stride(0) if x.ndim == 4 else 0,
            x.stride(-3),
            x.stride(-2),
            x.stride(-1),
            HEADS=heads,
            DIM=dim,
            WIDTH=width,
            PREFIX_BLOCK=triton.next_power_of_2(max(1, dim - width)),
            BLOCK=block,
            BACKWARD=backward,
        )
    return out


class _MLARoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _rotate(x, cos, sin, False)

    @staticmethod
    def backward(ctx, grad_output):
        cos, sin = ctx.saved_tensors
        return _rotate(grad_output, cos, sin, True), None, None


def mla_interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply interleaved RoPE without mutating the input or its gradient."""
    width = cos.size(-1) if cos.ndim else 0
    if (
        x.device.type != "npu"
        or x.ndim not in (3, 4)
        or x.device != cos.device
        or x.device != sin.device
        or x.dtype not in _TRITON_DTYPES
        or cos.dtype not in _TRITON_DTYPES
        or sin.dtype not in _TRITON_DTYPES
        or cos.requires_grad
        or sin.requires_grad
        or width < 4
        or width & (width - 1)
        or width > x.size(-1)
        or cos.shape != sin.shape
        or cos.shape != ((x.size(0), 1, width) if x.ndim == 3 else (1, x.size(1), 1, width))
    ):
        from transformer_engine.pytorch.triton.mla_rope import _rotate_eager

        return _rotate_eager(x, cos, sin)

    return _MLARoPE.apply(x, cos.contiguous(), sin.contiguous())
