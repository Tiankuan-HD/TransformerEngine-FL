# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Expert-parallel combine for an operation-fused MoE."""

from __future__ import annotations

from .dispatch import _MoeEndpoint


class MoeCombine(_MoeEndpoint):
    """Combine expert outputs into token order with the paired dispatch indices.

    Pass the same buffer and indices to both endpoints of the MoE sequence.
    The scaled activation has already applied the routing weights.
    """

    num_extra_inputs = 1

    def op_forward(self, *args, **kwargs):
        raise RuntimeError("MoeCombine requires a paired MoeDispatch in a fused MoE sequence")

    def op_backward(self, *args, **kwargs):
        raise RuntimeError("MoeCombine backward requires a fused MoE sequence")
