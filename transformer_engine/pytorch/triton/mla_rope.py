# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Interleaved MLA RoPE on position-aligned frequency tables."""

import torch


def _rotate_eager(x, cos, sin):
    width = cos.shape[-1]
    tail = x[..., -width:].float()
    pair = torch.stack((-tail[..., 1::2], tail[..., 0::2]), dim=-1).flatten(-2)
    rotated = (tail * cos + pair * sin).to(x.dtype)
    return torch.cat((x[..., :-width], rotated), dim=-1)


def mla_interleaved_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the last D channels of BSHD or THD input using adjacent pairs.

    The fast path takes fixed, position-aligned tables [1, S, 1, D] or [T, 1, D].
    Broadcast tables and differentiable frequencies retain PyTorch autograd semantics.
    Both the activation and the incoming gradient must remain unmodified.
    """
    return _rotate_eager(x, cos, sin)
