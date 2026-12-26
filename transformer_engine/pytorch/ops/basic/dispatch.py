# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Expert-parallel dispatch for an operation-fused MoE."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..op import BasicOperation

if TYPE_CHECKING:
    from ...ep import EpConfig, _OverlapBuffer


class _MoeEndpoint(BasicOperation):
    """Both unpaired endpoints must join the same vote as a matched peer."""

    def __init__(self, config: EpConfig, buffer: _OverlapBuffer):
        super().__init__()
        self.config = config
        self.buffer = buffer

    def fuser_preflight(self, input_, **kwargs):
        # A peer may already have matched FusedMoE. Enter its first collective
        # so that all ranks can safely return to the caller's ordinary MoE.
        from ...ep import _agree_moe_overlap

        _agree_moe_overlap(
            self.config,
            getattr(input_, "device", None),
            matched=False,
            ffn_dim=self.config.ffn_dim,
        )

    # A bad channel or argument count on one member also needs to reach
    # the vote before another member can start the counts exchange.
    def reject_fuser_setup(self, input_):
        """Participate even when there is no valid local operation graph."""
        from ...ep import reject_moe_preflight

        reject_moe_preflight(self.config, getattr(input_, "device", None))


class MoeDispatch(_MoeEndpoint):
    """Dispatch tokens using expert indices and FP32 routing weights.

    Extra outputs are aligned per-expert counts and expert-ordered weights.
    Bind these to both grouped linears and the scaled activation, respectively.
    An unsupported sequence declines collectively before any payload exchange.
    """

    num_extra_inputs = 2
    num_extra_outputs = 2

    def op_forward(self, *args, **kwargs):
        raise RuntimeError("MoeDispatch requires a fused MoE sequence")

    def op_backward(self, *args, **kwargs):
        raise RuntimeError("MoeDispatch backward requires a fused MoE sequence")
