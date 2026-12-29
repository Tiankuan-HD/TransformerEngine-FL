# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.
"""PyTorch Expert Parallelism (EP) API."""

from __future__ import annotations

import atexit
import math
import struct
import warnings
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
from typing import Optional

import torch
import torch.distributed as dist
import transformer_engine_torch as tex

from transformer_engine.plugin.core.moe import OVERLAP_OPS, MoeBinding, moe_bindings

from .cpu_offload import mark_not_offload
from .distributed import symm_mem_alloc

__all__ = [
    "EpBuffer",
    "EpConfig",
    "MOE_PROTOCOL_VERSION",
    "MoeCapabilities",
    "MoeOverlapUnsupported",
    "is_moe_overlap_available",
    "moe_preflight_exchange",
    "query_moe_capabilities",
    "reject_moe_preflight",
    "supports_moe_spec",
    "ep_bootstrap",
    "ep_finalize",
    "ep_dispatch",
    "ep_combine",
    "symm_mem_alloc",
]


# ``symm_mem_alloc`` (imported from .distributed) allocates the symm-mem buffers
# used by the zero-copy IO path. Set ``ep_bootstrap(zero_copy=True)`` to opt in;
# the C++ backend then operates the EP group in zero-copy mode.


# Bootstrap


# NCCL EP requires NCCL >= 2.30.4 (matches the C++ backend's runtime check).
_MIN_NCCL_VERSION = (2, 30, 4)


def _check_nccl_runtime_version() -> None:
    """Raise with a clear message if the loaded libnccl is too old for NCCL EP."""
    import ctypes

    try:
        lib = ctypes.CDLL("libnccl.so.2", mode=ctypes.RTLD_GLOBAL)
        v = ctypes.c_int(0)
        if lib.ncclGetVersion(ctypes.byref(v)) != 0:
            warnings.warn("ncclGetVersion failed; skipping NCCL EP version check.")
            return
    except OSError:  # libnccl not findable; let the C++ side error
        return
    n = v.value
    # NCCL packs as (major*10000 + minor*100 + patch) up to ~2.x; newer
    # builds use the same scheme. Decode defensively.
    major, minor, patch = n // 10000, (n // 100) % 100, n % 100
    if (major, minor, patch) < _MIN_NCCL_VERSION:
        min_str = ".".join(str(x) for x in _MIN_NCCL_VERSION)
        raise RuntimeError(
            f"NCCL EP requires NCCL >= {min_str}, found {major}.{minor}.{patch} at runtime. "
            "Set LD_LIBRARY_PATH to a newer libnccl.so before launching."
        )


_BOOTSTRAPPED = False
_ATEXIT_REGISTERED = False
# EP group captured at bootstrap; EpBuffer uses it to allocate the symm-mem
# combine grad buffer in zero-copy mode.
_EP_GROUP: Optional[dist.ProcessGroup] = None


def _atexit_finalize() -> None:
    """Best-effort teardown at interpreter shutdown; swallows errors."""
    global _BOOTSTRAPPED, _EP_GROUP
    if _BOOTSTRAPPED:
        try:
            tex.ep_finalize()
        except Exception:  # pylint: disable=broad-exception-caught
            import traceback

            traceback.print_exc()
        finally:
            _BOOTSTRAPPED = False
            _EP_GROUP = None


def ep_bootstrap(
    ep_group: dist.ProcessGroup,
    num_experts: int,
    max_tokens_per_rank: int,
    recv_capacity_per_rank: int,
    hidden_dim: int,
    max_num_sms: int = 0,
    zero_copy: bool = False,
    max_token_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Initialize EP by borrowing ep_group's NCCL comm. Call once per process.

    max_token_dtype sets the widest token dtype this EP group will dispatch;
    it sizes NCCL EP staging buffers.

    ``zero_copy`` opts the EP group into the symm-mem zero-copy IO path; pass
    ``True`` only when payload tensors are allocated via ``symm_mem_alloc``.
    Defaults to ``False``.
    """
    global _BOOTSTRAPPED, _ATEXIT_REGISTERED, _EP_GROUP
    if _BOOTSTRAPPED:
        raise RuntimeError("ep_bootstrap was already called in this process")
    if ep_group.size() < 2:
        raise ValueError(f"ep_bootstrap requires ep_group.size() >= 2 (got {ep_group.size()}).")
    _check_nccl_runtime_version()
    if zero_copy:
        warnings.warn(
            "ep_bootstrap(zero_copy=True) is experimental; the symm-mem IO path "
            "and its alias contracts on EpBuffer slots are subject to change.",
            stacklevel=2,
        )

    # Materialize the PG's NCCL comm before borrowing its raw handle.
    dist.barrier(group=ep_group, device_ids=[torch.cuda.current_device()])
    comm_ptr = ep_group._get_backend(torch.device("cuda"))._comm_ptr()

    tex.ep_initialize(
        int(comm_ptr),
        str(ep_group.group_name),
        int(num_experts),
        int(max_tokens_per_rank),
        int(recv_capacity_per_rank),
        int(hidden_dim),
        int(max_num_sms),
        max_token_dtype,
        bool(zero_copy),
    )
    _BOOTSTRAPPED = True
    _EP_GROUP = ep_group
    if not _ATEXIT_REGISTERED:
        atexit.register(_atexit_finalize)
        _ATEXIT_REGISTERED = True


def ep_finalize() -> None:
    """Optional explicit EP teardown; idempotent.

    An atexit handler covers normal interpreter shutdown, so most users do not
    need to call this. Call it explicitly only before
    ``dist.destroy_process_group()``, since the borrowed NCCL comm becomes
    invalid once the PG is destroyed.
    """
    global _BOOTSTRAPPED, _EP_GROUP
    if not _BOOTSTRAPPED:
        return
    try:
        tex.ep_finalize()
    finally:
        _BOOTSTRAPPED = False
        _EP_GROUP = None


_OVERLAP_OPS = OVERLAP_OPS
_MOE_PAYLOAD_DTYPES = (torch.bfloat16, torch.float16)


MOE_PROTOCOL_VERSION = 3


class MoeOverlapUnsupported(RuntimeError):
    """A refusal is recoverable only after a completed group vote before payload."""

    def __init__(
        self,
        reason: str,
        *,
        stage: str = "unknown",
        collective: bool = False,
    ):
        super().__init__(reason)
        self.reason = reason
        self.stage = stage
        self.collective = collective

    @property
    def can_fallback(self) -> bool:
        """Whether all ranks have explicitly declined before any payload exchange."""
        return self.collective and self.stage in ("preflight", "prepare")


@dataclass(frozen=True)
class EpConfig:
    """One eager expert-parallel MLP on a real, consecutively partitioned EP group.

    Inputs and weights share the payload dtype. Router weights and their gradients
    remain FP32. The public output is always reduced into original token order.
    """

    ep_group: dist.ProcessGroup
    num_local_experts: int
    hidden_dim: int
    top_k: int
    alignment: int = 256
    clamp_value: Optional[float] = None
    preserve_fp32_scales: bool = True
    full_output: bool = False
    payload_dtype: torch.dtype = torch.bfloat16
    ffn_dim: int = 0
    gated_linear_unit: bool = True


@dataclass(frozen=True)
class MoeCapabilities:
    """Local eligibility for FusedMoE before checking the group and batch."""

    software_candidate: bool
    operations_available: bool = False
    native_limits: object = None
    reason: str = ""
    policy_key: str = ""
    binding: Optional[MoeBinding] = None

    @property
    def native(self) -> bool:
        """Whether the selected implementation can proceed to group agreement."""
        return self.native_limits is not None


def supports_moe_spec(config: EpConfig, ffn_dim: int | None = None) -> bool:
    """Check the software contract without importing an accelerator backend."""
    peers = config.ep_group.size()
    if ffn_dim is None:
        ffn_dim = config.ffn_dim
    local, hidden, limit = config.num_local_experts, config.hidden_dim, config.clamp_value
    return (
        all(type(v) is int for v in (peers, local, hidden, ffn_dim, config.top_k))
        and peers >= 2
        and local > 0
        and 1 <= config.top_k <= peers * local
        and config.payload_dtype in _MOE_PAYLOAD_DTYPES
        and hidden > 0
        and ffn_dim > 0
        and (config.ffn_dim == 0 or config.ffn_dim == ffn_dim)
        and type(config.alignment) is int
        and config.alignment > 0
        and config.gated_linear_unit
        and config.preserve_fp32_scales
        and not config.full_output
        and (limit is None or (math.isfinite(limit) and limit > 0))
    )


def _selected_moe_ops(device=None, *, require_enabled=True):
    """Consult the same manager as tex, before touching any communicator."""
    from transformer_engine.plugin import tefl
    from transformer_engine.plugin.core.manager import get_default_manager

    manager = get_default_manager()
    if tex is tefl and getattr(tefl, "_manager", None) is manager:
        yield from moe_bindings(manager, device, require_enabled=require_enabled)


def is_moe_overlap_available(
    group: Optional[dist.ProcessGroup] = None,
    device: Optional[torch.device] = None,
    *,
    require_enabled: bool = False,
) -> bool:
    """Check bindings separately from opt-in, unless require_enabled is set."""
    if group is not None and device is None:
        return False
    try:
        return any(
            group is None or binding.backend.supports_group(group, device)
            for binding in _selected_moe_ops(device, require_enabled=require_enabled)
        )
    except (ImportError, RuntimeError, ValueError, TypeError, AttributeError, OSError):
        return False


def _agreement_device(group: dist.ProcessGroup, preferred: Optional[torch.device]) -> torch.device:
    """Pick a process-group device even if the local input is malformed."""
    try:
        if str(dist.get_backend(group)).lower() == "gloo":
            return torch.device("cpu")
        devices = [d for d in group._device_types if d.type != "cpu"]
        if len(devices) == 1:
            kind = devices[0].type
            return torch.device(kind, torch.get_device_module(kind).current_device())
    except (AttributeError, RuntimeError, ValueError, TypeError):
        pass
    return preferred or torch.device("cpu")


def query_moe_capabilities(
    config: EpConfig,
    ffn_dim: int | None = None,
    device: torch.device | None = None,
    *,
    tensors: tuple[torch.Tensor, ...] = (),
) -> MoeCapabilities:
    """Check local bindings and operands without communicator lookup or collectives."""
    ffn_dim = config.ffn_dim if ffn_dim is None else ffn_dim
    if not supports_moe_spec(config, ffn_dim):
        return MoeCapabilities(False, reason="unsupported_software_spec")
    if device is None:
        device = tensors[0].device if tensors else _agreement_device(config.ep_group, None)
    if tensors:
        # X may still have a batch dimension at the Megatron boundary. The
        # actual two-dimensional contiguous operand is rechecked in preflight.
        x, *weights = tensors
        local, hidden = config.num_local_experts, config.hidden_dim
        if x.ndim < 2 or x.size(-1) != hidden:
            return MoeCapabilities(True, reason="invalid_input_shape")
        if (
            len(weights) != 2
            or weights[0].shape != (local, 2 * ffn_dim, hidden)
            or weights[1].shape != (local, hidden, ffn_dim)
        ):
            return MoeCapabilities(True, reason="invalid_weight_shape")
    reason = "no_compatible_ep_backend"
    try:
        from transformer_engine.plugin.core.policy import get_policy, get_policy_epoch

        for binding in _selected_moe_ops(device):
            backend = binding.backend
            if not backend.supports_group(config.ep_group, device):
                reason = "unsupported_ep_group"
                continue
            limits, reason = backend.local_capabilities(config, ffn_dim, device, tensors)
            if limits is not None:
                key = (
                    f"{binding.impl_id}:{get_policy().fingerprint()}:{get_policy_epoch()}:"
                    f"{tex._manager.registry.generation}"
                )
                return MoeCapabilities(True, True, limits, policy_key=key, binding=binding)
    except (ImportError, RuntimeError, ValueError, TypeError, AttributeError, OSError) as exc:
        reason = f"local_capability_probe_failed:{type(exc).__name__}"
    return MoeCapabilities(True, reason=reason)


@dataclass(frozen=True, eq=False)
class _OverlapBuffer:
    """Shared by the Dispatch and Combine operations. Contains no per-call state."""

    config: EpConfig

    def new_state(
        self,
        device: torch.device,
        topk_idx_dtype: torch.dtype,
        *,
        binding: MoeBinding | None = None,
    ) -> _OverlapState:
        return _OverlapState(self.config, device, topk_idx_dtype, binding)


class _OverlapState:
    """Own one forward's eager counts, handle, and backend routing metadata."""

    eager = True
    recv_capacity_per_rank = None

    def __init__(
        self,
        config: EpConfig,
        device: torch.device,
        topk_idx_dtype: torch.dtype,
        binding: MoeBinding | None,
    ):
        from transformer_engine.plugin.core.policy import get_policy

        self.binding = binding
        self.policy = get_policy()
        self.config = config
        self.device = device
        self.top_k = config.top_k
        self.alignment = config.alignment
        self.payload_dtype = config.payload_dtype
        self.limits = None
        self.payload_started = False
        self.topk_idx_dtype = topk_idx_dtype
        # The tensor is an identity token. Never expose Python addresses to the device.
        self.handle_mem = torch.empty(1, device=device, dtype=torch.uint8)
        self.total_recv_tokens = torch.empty(1, device="cpu", dtype=torch.int64)

    @contextmanager
    def bind(self):
        """Scope a handle to its forward or backward, including exceptional exits."""
        from transformer_engine.plugin.core.policy import get_policy, policy_context

        # A forward may have run in a temporary selection policy. Its backward
        # must use that policy even after control has left the original context.
        policy = self.binding.execution_policy(tex._manager) if self.binding else self.policy
        scope = nullcontext() if get_policy() == policy else policy_context(policy)
        token = _active_overlap.set(self)
        try:
            with scope, torch.autocast(device_type=self.device.type, enabled=False):
                yield self
        finally:
            _active_overlap.reset(token)


_active_overlap: ContextVar[Optional[_OverlapState]] = ContextVar("te_ep_overlap", default=None)


def _get_moe_overlap_state(handle_mem: torch.Tensor) -> _OverlapState:
    state = _active_overlap.get()
    if state is None or state.handle_mem is not handle_mem:
        raise RuntimeError("EP handle does not belong to the current MoE call")
    return state


# The IDs are part of the wire protocol. Keep rejected windows the same
# width as valid ones, including failures before a fuser was constructed.
_PREFLIGHT_REASONS = (
    "accepted",
    "unmatched_sequence",
    "invalid_setup",
    "invalid_operands_or_channels",
    "unsupported_native",
    "local_metadata_error",
)


_preflight_exchange = ContextVar("te_moe_preflight_exchange", default=None)


@contextmanager
def moe_preflight_exchange(exchange):
    """Coalesce one eager EP preflight with the caller's own agreement.

    The callback gathers the 29 int64 fields on the given EP group and returns
    their CPU matrix in rank order. It must also participate on a declined
    sequence. TE still checks the full contract before preparing any payload.
    """
    token = _preflight_exchange.set(exchange)
    try:
        yield
    finally:
        _preflight_exchange.reset(token)


def reject_moe_preflight(config: EpConfig, device: torch.device | None) -> None:
    """Decline a local sequence setup at the same vote as a matched peer.

    This is only for callers building the operation graph before any operator
    executes. A completed vote always raises a collective rejection.
    """
    _agree_moe_overlap(config, device, matched=False, reason="invalid_setup")


def _agree_moe_overlap(
    config: EpConfig,
    device: torch.device | None,
    *,
    matched: bool,
    ffn_dim: int = 0,
    backward: bool | None = None,
    limits=None,
    reason: str = "unmatched_sequence",
    impl_id: str = "",
) -> None:
    """Meet at one fixed-width vote on matched, unmatched and invalid sequences."""
    group = config.ep_group
    device = _agreement_device(group, device)
    # A setup failure may have no FC2 or gradient information. Such a rank
    # must still join this vote, never the variable-width expert count exchange.
    try:
        matched = matched and supports_moe_spec(config, ffn_dim)
        spec = [
            group.size(),
            config.num_local_experts,
            config.top_k,
            config.hidden_dim,
            config.ffn_dim or ffn_dim,
            {torch.bfloat16: 1, torch.float16: 2}.get(config.payload_dtype, -1),
            config.alignment,
            int(config.full_output),
            int(config.clamp_value is not None),
            *struct.pack("!d", config.clamp_value or 0.0),
        ]
        descriptor = tuple(getattr(limits, "descriptor", (0,) * 6))
        if len(descriptor) != 6 or any(
            type(v) is not int or not -(1 << 63) <= v < (1 << 63) for v in (*spec, *descriptor)
        ):
            raise ValueError("Invalid MoE descriptor field")
    except (TypeError, AttributeError, ValueError, OverflowError, struct.error):
        matched, reason = False, "local_metadata_error"
        spec, descriptor = [0] * 17, (0,) * 6
    fields = [
        MOE_PROTOCOL_VERSION,
        0 if matched else _PREFLIGHT_REASONS.index(reason),
        -1 if backward is None else int(backward),
        *spec,
        *descriptor,
        # Compare the selected implementation using one reserved word of the 29-word vote.
        int.from_bytes(sha256(impl_id.encode()).digest()[:7], "big"),
        0,
        0,
    ]
    exchange = _preflight_exchange.get()
    if exchange is None:
        local = torch.tensor(fields, dtype=torch.int64, device=device)
        gathered = local.new_empty(group.size() * local.numel())
        dist.all_gather_into_tensor(gathered, local, group=group)
        votes = gathered.view(group.size(), -1).cpu()
    else:
        # Do not retain the outer callback during subsequent operations.
        _preflight_exchange.set(None)
        votes = exchange(group, fields)
    # All fields, including the selected backend, limits and backward edges,
    # agree in the common case. Only decode individual fields on disagreement.
    if matched and torch.equal(votes, votes[:1].expand_as(votes)):
        return
    if not (votes[:, 0] == MOE_PROTOCOL_VERSION).all():
        raise RuntimeError("EP ranks disagree on the MoE protocol version")
    known = votes[votes[:, 2] >= 0, 2]
    if known.numel() and not (known == known[0]).all():
        raise RuntimeError("EP ranks disagree on MoE backward participation")
    declined = votes[votes[:, 1] != 0]
    if declined.numel():
        reasons = sorted({_PREFLIGHT_REASONS[i] for i in declined[:, 1].tolist()})
        raise MoeOverlapUnsupported(",".join(reasons), stage="preflight", collective=True)
    if not (votes[:, 3:] == votes[0, 3:]).all():
        raise MoeOverlapUnsupported(
            "inconsistent_spec_or_limits", stage="preflight", collective=True
        )


# Buffer


class EpBuffer:
    """Per-microbatch EP layer state holding handle_mem and token_counts.
    Use one EpBuffer per concurrently-in-flight call (e.g. per PP-1F1B microbatch).

    In zero-copy mode the buffer owns the symm-mem buffers the one-sided path
    requires: the dispatch recv outputs (recv_tokens, recv_topk_weights) and the
    combine backward grad target. One set per buffer, so each layer/microbatch is
    isolated. In normal mode these are None and allocated in-flight instead (recv
    outputs in the dispatch forward, the combine grad in the backward).
    """

    __slots__ = (
        "handle_mem",
        "top_k",
        "alignment",
        "max_tokens_per_rank",
        "recv_capacity_per_rank",
        "hidden_dim",
        "num_local_experts",
        "payload_dtype",
        "device",
        "token_counts",
        "zero_copy",
        "recv_tokens_symm_buf",
        "recv_topk_weights_symm_buf",
        "grad_expert_out_symm_buf",
    )

    @staticmethod
    def from_config(config: EpConfig) -> _OverlapBuffer:
        """Create the immutable buffer specification for a paired MoE sequence.

        Unlike the NCCL EP constructor, this does not allocate device state.
        Each invocation gets private buffers that live until its own backward.
        """
        return _OverlapBuffer(config)

    def _alloc_symm_buffers(self) -> None:
        """Fill in buffer-owned symm-mem buffers the caller did not supply.
        recv_topk_weights is always owned. In normal mode caller-supplied
        tensors are kept as-is and the rest stay None (allocated in-flight)."""
        if not self.zero_copy:
            self.recv_topk_weights_symm_buf = None
            return
        if _EP_GROUP is None:
            raise RuntimeError(
                "ep_bootstrap must be called before constructing a zero-copy EpBuffer"
            )
        rc, h = self.recv_capacity_per_rank, self.hidden_dim
        # Persistent across microbatches; keep resident under CPU offloading.
        self.recv_topk_weights_symm_buf = symm_mem_alloc(
            (rc,), torch.float32, _EP_GROUP, device=self.device
        )
        mark_not_offload(self.recv_topk_weights_symm_buf)
        if self.recv_tokens_symm_buf is None:
            self.recv_tokens_symm_buf = symm_mem_alloc(
                (rc, h), self.payload_dtype, _EP_GROUP, device=self.device
            )
            mark_not_offload(self.recv_tokens_symm_buf)
        if self.grad_expert_out_symm_buf is None:
            self.grad_expert_out_symm_buf = symm_mem_alloc(
                (rc, h), self.payload_dtype, _EP_GROUP, device=self.device
            )
            mark_not_offload(self.grad_expert_out_symm_buf)

    def __init__(
        self,
        top_k: int,
        max_tokens_per_rank: int,
        recv_capacity_per_rank: int,
        hidden_dim: int,
        num_local_experts: int,
        alignment: int = 0,
        payload_dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device] = None,
        dispatch_recv_tokens: Optional[torch.Tensor] = None,
        combine_grad_expert_out: Optional[torch.Tensor] = None,
    ) -> None:
        """Pass ``dispatch_recv_tokens`` (dispatch recv output) and/or
        ``combine_grad_expert_out`` (combine backward grad target) to use caller-owned
        buffers; the buffer then skips allocating them. Both must be symm-mem-backed
        under zero-copy. Whatever is left None is buffer-owned (zero-copy) or allocated
        in-flight (normal mode). recv_topk_weights is always owned by the buffer."""
        if device is None:
            device = torch.device("cuda", torch.cuda.current_device())
        alignment = int(alignment)
        if alignment > 1 and (alignment & (alignment - 1)) != 0:
            raise ValueError(f"alignment must be 0, 1, or a power of two (got {alignment}).")
        self.top_k = int(top_k)
        self.alignment = alignment
        self.max_tokens_per_rank = int(max_tokens_per_rank)
        self.recv_capacity_per_rank = int(recv_capacity_per_rank)
        self.hidden_dim = int(hidden_dim)
        self.num_local_experts = int(num_local_experts)
        self.payload_dtype = payload_dtype
        self.device = device
        self.zero_copy = bool(tex.ep_get_zero_copy())
        self.recv_tokens_symm_buf = dispatch_recv_tokens
        self.grad_expert_out_symm_buf = combine_grad_expert_out

        size_bytes = tex.ep_handle_mem_size(self.top_k, self.alignment)
        self.handle_mem = torch.empty(int(size_bytes), dtype=torch.uint8, device=device)
        self.token_counts = torch.empty(self.num_local_experts, dtype=torch.int32, device=device)
        # Persistent tensor; keep resident if activation CPU offloading is on.
        mark_not_offload(self.handle_mem)
        self._alloc_symm_buffers()


# torch.library custom ops (so they don't graph-break under torch.compile)

_LIB = "transformer_engine_ep"


@torch.library.custom_op(
    f"{_LIB}::prepare",
    mutates_args=("handle_mem", "token_counts"),
    device_types="cuda",
)
def _prepare_op(
    handle_mem: torch.Tensor,
    top_k: int,
    topk_idx: torch.Tensor,
    token_counts: torch.Tensor,
    alignment: int,
) -> None:
    tex.ep_prepare(handle_mem, topk_idx, token_counts, top_k, alignment)


@_prepare_op.register_fake
def _(*_args, **_kw):
    return None


@torch.library.custom_op(
    f"{_LIB}::dispatch",
    mutates_args=("recv_tokens", "recv_topk_weights"),
    device_types="cuda",
)
def _dispatch_op(
    handle_mem: torch.Tensor,
    topk_idx: torch.Tensor,
    tokens: torch.Tensor,
    topk_weights: torch.Tensor,
    recv_tokens: torch.Tensor,
    recv_topk_weights: torch.Tensor,
) -> None:
    tex.ep_dispatch(handle_mem, topk_idx, tokens, topk_weights, recv_tokens, recv_topk_weights)


@_dispatch_op.register_fake
def _(*_args, **_kw):
    return None


@torch.library.custom_op(
    f"{_LIB}::combine",
    mutates_args=("result",),
    device_types="cuda",
)
def _combine_op(
    handle_mem: torch.Tensor,
    expert_out: torch.Tensor,
    result: torch.Tensor,
) -> None:
    tex.ep_combine(handle_mem, expert_out, result)


@_combine_op.register_fake
def _(*_args, **_kw):
    return None


@torch.library.custom_op(
    f"{_LIB}::dispatch_bwd",
    mutates_args=("grad_tokens", "grad_topk_weights"),
    device_types="cuda",
)
def _dispatch_bwd_op(
    handle_mem: torch.Tensor,
    grad: torch.Tensor,
    g_recv_topk_weights: torch.Tensor,
    grad_tokens: torch.Tensor,
    grad_topk_weights: torch.Tensor,
) -> None:
    tex.ep_dispatch_bwd(handle_mem, grad, g_recv_topk_weights, grad_tokens, grad_topk_weights)


@_dispatch_bwd_op.register_fake
def _(*_args, **_kw):
    return None


@torch.library.custom_op(
    f"{_LIB}::combine_bwd",
    mutates_args=("grad_expert_out",),
    device_types="cuda",
)
def _combine_bwd_op(
    handle_mem: torch.Tensor,
    grad: torch.Tensor,
    grad_expert_out: torch.Tensor,
) -> None:
    tex.ep_combine_bwd(handle_mem, grad, grad_expert_out)


@_combine_bwd_op.register_fake
def _(*_args, **_kw):
    return None


# Non-autograd primitives


def ep_prepare(buffer: "EpBuffer", topk_idx: torch.Tensor) -> torch.Tensor:
    """AllGather the routing map; fills ``buffer.handle_mem`` and returns
    ``buffer.token_counts`` (int32, shape [num_local_experts]). topk_idx must
    be int64.
    """
    torch.ops.transformer_engine_ep.prepare(
        buffer.handle_mem, buffer.top_k, topk_idx, buffer.token_counts, buffer.alignment
    )
    return buffer.token_counts


def _ep_dispatch_raw(
    buffer: "EpBuffer",
    topk_idx: torch.Tensor,
    tokens: torch.Tensor,
    topk_weights: torch.Tensor,
    recv_tokens: torch.Tensor,
    recv_topk_weights: torch.Tensor,
) -> None:
    """Raw dispatch; no autograd, no prepare. Caller must run ep_prepare first."""
    tex.ep_dispatch(
        buffer.handle_mem, topk_idx, tokens, topk_weights, recv_tokens, recv_topk_weights
    )


def _ep_combine_raw(buffer: "EpBuffer", expert_out: torch.Tensor, result: torch.Tensor) -> None:
    """Raw combine; no autograd. Caller pre-weights expert_out."""
    tex.ep_combine(buffer.handle_mem, expert_out, result)


# autograd.Function wrappers


class _EpDispatch(torch.autograd.Function):
    """Autograd prepare+dispatch; bwd uses user-supplied grad inputs as-is."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        handle_mem: torch.Tensor,
        top_k: int,
        alignment: int,
        recv_tokens: torch.Tensor,
        recv_topk_weights: torch.Tensor,
        token_counts: torch.Tensor,
        topk_idx: torch.Tensor,
        tokens: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        """Prepare + dispatch fwd."""
        torch.ops.transformer_engine_ep.prepare(
            handle_mem, top_k, topk_idx, token_counts, alignment
        )
        torch.ops.transformer_engine_ep.dispatch(
            handle_mem,
            topk_idx,
            tokens,
            topk_weights,
            recv_tokens,
            recv_topk_weights,
        )
        ctx.save_for_backward(handle_mem)
        ctx.tokens_shape = tokens.shape
        ctx.tokens_dtype = tokens.dtype
        ctx.topk_weights_shape = topk_weights.shape
        ctx.tokens_T_flat = tokens.numel() // tokens.shape[-1]
        ctx.topk_T_flat = topk_weights.numel() // topk_weights.shape[-1]
        ctx.top_k = topk_weights.shape[-1]
        ctx.recv_capacity = recv_tokens.shape[0]
        ctx.hidden_dim = tokens.shape[-1]
        ctx.mark_non_differentiable(token_counts)
        # Detach so the long-lived buffers aren't tracked as differentiable outputs;
        # autograd re-attaches grad_fn pointing back at this Function.
        return recv_tokens.detach(), recv_topk_weights.detach(), token_counts

    @staticmethod
    def backward(ctx, g_recv_tokens, g_recv_topk_weights, _g_token_counts):  # type: ignore[override]
        """Dispatch bwd; normalizes grad-input layout, otherwise passes through."""
        (handle_mem,) = ctx.saved_tensors
        device = handle_mem.device
        g_recv_tokens = g_recv_tokens.contiguous()
        g_recv_topk_weights = g_recv_topk_weights.contiguous()
        grad_tokens = torch.empty(
            ctx.tokens_T_flat, ctx.hidden_dim, dtype=ctx.tokens_dtype, device=device
        )
        grad_topk_weights = torch.empty(
            ctx.topk_T_flat, ctx.top_k, dtype=torch.float32, device=device
        )
        torch.ops.transformer_engine_ep.dispatch_bwd(
            handle_mem,
            g_recv_tokens,
            g_recv_topk_weights,
            grad_tokens,
            grad_topk_weights,
        )
        return (
            None,  # handle_mem
            None,  # top_k
            None,  # alignment
            None,  # recv_tokens
            None,  # recv_topk_weights
            None,  # token_counts
            None,  # topk_idx
            grad_tokens.view(ctx.tokens_shape),
            grad_topk_weights.view(ctx.topk_weights_shape),
        )


class _EpCombine(torch.autograd.Function):
    """Autograd combine.

    bwd scatters the expert_out grad into ``grad_symm_buf`` (EpBuffer-owned
    symm-mem, one-sided) in zero-copy mode, or into a plain tensor allocated
    in-flight here otherwise. The latter keeps allocation torch.compile /
    CUDA-graph safe and lets autograd own the grad's lifetime.

    ``grad_symm_buf`` is the backward's scatter target (an output it writes, never
    reads), so it is stashed as a plain ctx attribute rather than via
    save_for_backward, which would version-track a tensor we mutate.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        handle_mem: torch.Tensor,
        num_local_tokens: int,
        hidden_dim: int,
        grad_symm_buf: Optional[torch.Tensor],
        expert_out: torch.Tensor,
    ):
        """Combine fwd; stashes the bwd grad target or expert_out shape to size it."""
        device = expert_out.device
        result = torch.empty(num_local_tokens, hidden_dim, dtype=expert_out.dtype, device=device)
        torch.ops.transformer_engine_ep.combine(handle_mem, expert_out, result)
        ctx.save_for_backward(handle_mem)
        ctx.grad_symm_buf = grad_symm_buf
        if grad_symm_buf is None:
            ctx.expert_out_shape = expert_out.shape
            ctx.expert_out_dtype = expert_out.dtype
            ctx.device = device
        return result

    @staticmethod
    def backward(ctx, g_result):  # type: ignore[override]
        """Combine bwd; scatters the result grad into the grad target."""
        if not g_result.is_contiguous():
            g_result = g_result.contiguous()
        (handle_mem,) = ctx.saved_tensors
        grad_expert_out = ctx.grad_symm_buf
        if grad_expert_out is None:
            grad_expert_out = torch.empty(
                ctx.expert_out_shape, dtype=ctx.expert_out_dtype, device=ctx.device
            )
        torch.ops.transformer_engine_ep.combine_bwd(handle_mem, g_result, grad_expert_out)
        return (
            None,  # handle_mem
            None,  # num_local_tokens
            None,  # hidden_dim
            None,  # grad_symm_buf
            grad_expert_out,
        )


# Public high-level wrappers


# NCCL EP currently only supports bfloat16 payload tensors.
def _require_bf16(name: str, t: torch.Tensor) -> None:
    if t.dtype is not torch.bfloat16:
        raise NotImplementedError(
            f"NCCL EP currently supports only bfloat16 payloads; got {name}.dtype={t.dtype}."
        )


def ep_dispatch(
    buffer: EpBuffer,
    tokens: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
):
    """Prepare + dispatch with autograd. topk_idx must be int64.

    recv_tokens comes from the EpBuffer (caller-supplied or buffer-owned under
    zero-copy) or is allocated in-flight (normal mode). recv_topk_weights is always
    owned by the buffer. Returns (recv_tokens, recv_topk_weights, token_counts);
    token_counts is non-diff.
    """
    _require_bf16("tokens", tokens)
    if topk_weights.dtype is not torch.float32:
        raise TypeError(
            f"topk_weights must be float32; got dtype={topk_weights.dtype}. "
            "Cast with topk_weights.float() before calling."
        )
    recv_tokens = buffer.recv_tokens_symm_buf
    if recv_tokens is None:
        recv_tokens = torch.empty(
            buffer.recv_capacity_per_rank,
            buffer.hidden_dim,
            dtype=buffer.payload_dtype,
            device=buffer.device,
        )
    recv_topk_weights = (
        buffer.recv_topk_weights_symm_buf
        if buffer.zero_copy
        else torch.empty(buffer.recv_capacity_per_rank, dtype=torch.float32, device=buffer.device)
    )
    return _EpDispatch.apply(
        buffer.handle_mem,
        buffer.top_k,
        buffer.alignment,
        recv_tokens,
        recv_topk_weights,
        buffer.token_counts,
        topk_idx,
        tokens,
        topk_weights,
    )


def ep_combine(
    buffer: EpBuffer,
    expert_out: torch.Tensor,
    *,
    num_local_tokens: Optional[int] = None,
):
    """Combine with autograd; caller pre-applies topk weighting.

    The backward scatters the expert_out grad into the EpBuffer grad target
    (caller-supplied or buffer-owned under zero-copy), or a tensor allocated
    in-flight (normal mode). Result shape is (num_local_tokens, buffer.hidden_dim);
    defaults to buffer.max_tokens_per_rank rows.
    """
    _require_bf16("expert_out", expert_out)
    if num_local_tokens is None:
        num_local_tokens = buffer.max_tokens_per_rank
    grad_expert_out = buffer.grad_expert_out_symm_buf
    return _EpCombine.apply(
        buffer.handle_mem,
        num_local_tokens,
        buffer.hidden_dim,
        grad_expert_out,
        expert_out,
    )
