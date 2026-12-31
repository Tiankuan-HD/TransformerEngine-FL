# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Ascend implementation of TE's interleaved MLA RoPE."""

import torch

_TRITON_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _heads_per_tile(heads, dim, width):
    """Keep each tile in one token and bound the FP32 and copy working sets."""
    # All factors are powers of two. The low bit is the largest tile dividing heads.
    max_copy = 1 << max(0, (dim - width).bit_length() - 1)
    return min(heads & -heads, 64, 4096 // width, 16384 // max_copy)


def _row_block(dim, width, stride_d):
    """Bound the larger temporary buffers needed by strided loads on Ascend."""
    block = min(64, 4096 // (1 << (dim - 1).bit_length()))
    if stride_d != 1:
        block = min(block, 1024 // width)
    return max(1, block)


def _supports_full_heads(platform, device, language):
    """The dense tail update requires the CANN Triton slicing extensions."""
    get_name = getattr(platform, "get_device_name", None)
    return (
        callable(get_name)
        and get_name(device) == "Ascend910_9382"
        and all(
            callable(getattr(language, op, None)) for op in ("extract_slice", "insert_slice", "gather")
        )
    )


def _rotate(x, cos, sin, backward):
    import triton

    from transformer_engine import te_platform

    from .triton_mla_rope_kernels import _mla_rope_kernel

    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    if x.numel() == 0:
        return out

    seq, heads, dim = x.shape[-3:]
    width = cos.size(-1)
    rows = x.numel() // dim
    platform = te_platform()
    with platform.device(x.device):
        tile = 0
        if (
            x.dtype == torch.bfloat16
            and x.is_contiguous()
            and not torch.compiler.is_compiling()
            and not platform.is_current_stream_capturing()
        ):
            tile = _heads_per_tile(heads, dim, width)
        if (
            tile == heads == width == 64
            and dim in (128, 512)
            and rows // heads >= 4096
            and _supports_full_heads(platform, x.device.index, triton.language)
        ):
            from .triton_mla_rope_kernels import _mla_rope_full_heads_kernel

            # Bound the local tile to 16K BF16 elements. Reuse each program across tokens.
            tokens = rows // heads
            grid = (min(tokens, 192),)  # Four waves on 48 vector cores.
            _mla_rope_full_heads_kernel[grid](
                x,
                cos,
                sin,
                out,
                tokens,
                seq,
                DIM=dim,
                BLOCK=32 if dim == 512 else 64,
                BACKWARD=backward,
            )
            return out
        share = tile > 1
        block = tile if share else _row_block(dim, width, x.stride(-1))
        grid = (min(triton.cdiv(rows, block), 65535),)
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
            SHARE_FREQ=share,
            PREFIX_BITS=(dim - width).bit_length(),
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
