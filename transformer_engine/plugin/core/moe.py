# Copyright (c) 2026, BAAI. All rights reserved.
# See LICENSE for license information.

"""Select an entire EP implementation before a group starts communicating."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

from .policy import SelectionPolicy, get_policy

OVERLAP_OPS = (
    "ep_prepare",
    "ep_dispatch_gemm_fwd",
    "ep_combine_gemm_fwd",
    "ep_combine_gemm_bwd",
    "ep_dispatch_gemm_bwd",
)


@dataclass(frozen=True)
class MoeBackend:
    """Local capability checks shared by the five operations of one EP backend."""

    device_type: str
    enabled: Callable
    supports_group: Callable
    local_capabilities: Callable
    # The backend can consume dY internally and return fresh grouped GEMM
    # gradients instead of writing caller-allocated copies of both weights.
    compact_backward: bool = False


@dataclass(frozen=True)
class MoeBinding:
    """Selected implementation and the OpManager policy for both passes."""

    backend: MoeBackend
    impl_id: str
    policy: SelectionPolicy
    registry_generation: int

    def execution_policy(self, manager):
        """Keep both passes on this backend even if other providers register later."""
        if self.registry_generation == manager.registry.generation and self.policy == get_policy():
            return self.policy
        order = dict(self.policy.per_op_order)
        order.update({name: (f"impl:{self.impl_id}",) for name in OVERLAP_OPS})
        return replace(self.policy, per_op_order=tuple(sorted(order.items())))


def moe_bindings(manager, device=None, *, require_enabled=True):
    """Choose only complete implementations allowed by the policy for every operation."""
    policy = get_policy()
    generation = manager.registry.generation
    choices = [manager.resolve_candidates(name) for name in OVERLAP_OPS]
    for first in choices[0]:
        backend = getattr(first.fn, "_moe_backend", None)
        if backend is None or (device is not None and backend.device_type != device.type):
            continue
        if require_enabled and not backend.enabled():
            continue
        if not all(
            any(
                op.impl_id == first.impl_id
                and not op.allow_fallback
                and getattr(op.fn, "_moe_backend", None) is backend
                for op in candidates
            )
            for candidates in choices
        ):
            continue

        # Use the normal policy while all five choices agree. Otherwise restrict
        # the EP operations to this complete implementation for the duration of the call.
        primary = all(candidates[0].impl_id == first.impl_id for candidates in choices)
        yield MoeBinding(backend, first.impl_id, policy, generation if primary else -1)
