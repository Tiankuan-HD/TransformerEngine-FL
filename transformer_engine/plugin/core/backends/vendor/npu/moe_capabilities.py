# Copyright (c) 2026, BAAI. All rights reserved.
# See LICENSE for license information.

"""Local Ascend MoE capability and compact route checks. Never launch a probe."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib import metadata

import torch
import torch.distributed as dist

_LOG = logging.getLogger(__name__)
_REPORTED_COUNTS = set()
_COMMON_CHECKS = ("weight_gradient", "variable_splits", "activation", "reduction")
_NATIVE_CHECKS = (
    "dispatch_forward",
    "dispatch_backward",
    "combine_forward",
    "combine_backward",
    "permute_out",
)


@dataclass(frozen=True)
class Mc2Limits:
    """Net payload budgets after algorithm-specific reservations. Zero means unspecified."""

    dispatch_bytes: int = 0
    combine_bytes: int = 0
    max_aligned_rows: int = 0
    zero_split: bool = False
    empty_expert: bool = True
    source: str = "TorchNPU documented range"
    stack_id: int = 0

    @property
    def descriptor(self) -> tuple[int, ...]:
        """All ranks must apply identical limits to the same global table."""
        return (
            self.dispatch_bytes,
            self.combine_bytes,
            self.max_aligned_rows,
            int(self.zero_split),
            int(self.empty_expert),
            self.stack_id,
        )


def count_rejection(counts, hidden_size, element_size, limits=Mc2Limits(), alignment=256):
    """Return the first shared rejection for a [source, global expert] host table."""
    if (
        hidden_size <= 0
        or element_size <= 0
        or counts.ndim != 2
        or counts.numel() == 0
        or counts.device.type != "cpu"
        or counts.size(1) % counts.size(0)
        or counts.dtype not in (torch.int32, torch.int64)
        or counts.min().item() < 0
    ):
        return "invalid_counts"
    if counts.max().item() >= 65536:
        return "source_expert_count"
    peers = counts.size(0)
    blocks = counts.long().reshape(peers, peers, -1)
    splits = blocks.sum(2)
    sent, received = splits.sum(1), splits.sum(0)
    max_sent, max_received = sent.max().item(), received.max().item()
    sizes = blocks.sum(0)
    aligned = max_received
    if alignment > 1:
        aligned = ((sizes + alignment - 1) // alignment * alignment).sum(1).max().item()
    row_bytes = hidden_size * element_size
    if sent.min().item() == 0 or received.min().item() == 0:
        reason = "empty_source_or_destination"
    elif max(max_sent, max_received) >= 52428800:
        reason = "rank_row_count"
    elif not limits.zero_split and splits.min().item() == 0:
        reason = "empty_peer_split"
    elif not limits.empty_expert and sizes.min().item() == 0:
        reason = "empty_expert"
    elif aligned > torch.iinfo(torch.int32).max:
        reason = "aligned_row_index"
    elif limits.max_aligned_rows and max_received > limits.max_aligned_rows:
        reason = "compact_workspace"
    elif limits.max_aligned_rows and aligned > limits.max_aligned_rows:
        reason = "aligned_workspace"
    elif limits.dispatch_bytes and max_sent * row_bytes > limits.dispatch_bytes:
        reason = "dispatch_window"
    elif limits.combine_bytes and max_received * row_bytes > limits.combine_bytes:
        reason = "combine_window"
    else:
        reason = ""
    if _LOG.isEnabledFor(logging.INFO):
        key = (peers, hidden_size, limits, reason)
        first = key not in _REPORTED_COUNTS and len(_REPORTED_COUNTS) < 128
        if first:
            _REPORTED_COUNTS.add(key)
        _LOG.log(
            logging.INFO if first else logging.DEBUG,
            "MoE mode=fused_mc2 EP=%s H=%s max_send_bytes=%s max_recv_bytes=%s "
            "max_aligned_rows=%s limits=%s reason=%s",
            peers,
            hidden_size,
            max_sent * row_bytes,
            max_received * row_bytes,
            aligned,
            limits,
            reason or "accepted",
        )
    return reason


@lru_cache(maxsize=16)
def runtime_versions(device, backend):
    """Use the loaded stack, independent of host installation paths."""
    import torch_npu
    from torch_npu.npu.utils import get_cann_version

    import transformer_engine

    versions = {
        "soc": transformer_engine.te_platform().get_device_name(device),
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
        "te": str(transformer_engine.__version__),
        "backend": backend,
    }
    for module in ("CANN", "DRIVER", "OPP", "HCCL"):
        try:
            versions[module.lower()] = str(get_cann_version(module) or "")
        except (RuntimeError, ValueError, OSError):
            versions[module.lower()] = ""
    if backend == "flagcx":
        try:
            versions["flagcx"] = metadata.version("flagcx")
        except metadata.PackageNotFoundError:
            import flagcx

            versions["flagcx"] = getattr(flagcx, "__version__", "")
    _LOG.info(
        "MoE runtime=%s topology=%s requested_HCCL_BUFFSIZE=%s",
        versions,
        os.getenv("NVTE_MOE_TOPOLOGY"),
        os.getenv("HCCL_BUFFSIZE"),
    )
    return versions


def _stack_id(key):
    """Fixed-width identity excludes rank, device index and local file paths."""
    packed = json.dumps(key, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return int.from_bytes(sha256(packed.encode()).digest()[:7], "big")


@lru_cache(maxsize=8)
def _profiles(path):
    # Deployment records are immutable for the lifetime of a job.
    with open(path, encoding="utf-8") as stream:
        entries = json.load(stream)
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise ValueError("Expected an array of MoE capability records")
    for entry in entries:
        _LOG.info(
            "MoE profile source=%s key=%s limits=%s evidence=%s",
            path,
            entry.get("key"),
            entry.get("limits"),
            entry.get("evidence"),
        )
    return entries


def _profile_limits(path, key):
    if any(
        v is None or (isinstance(v, str) and v.strip().lower() in ("", "unknown", "n/a"))
        for v in key.values()
    ):
        return None, "missing_runtime_or_topology"
    matches = [
        entry
        for entry in _profiles(path)
        if entry.get("key") == key and _stack_id(entry["key"]) == _stack_id(key)
    ]
    if len(matches) != 1:
        return None, "no_unique_profile"
    profile = matches[0]
    checks = profile.get("checks", {})
    required = _COMMON_CHECKS + _NATIVE_CHECKS
    if key["backend"] == "flagcx":
        required += ("hccl_rank_order",)
    if (
        not isinstance(checks, dict)
        or not all(checks.get(k) is True for k in required)
        or type(checks.get("zero_split")) is not bool
        or type(checks.get("empty_expert")) is not bool
    ):
        return None, "incomplete_validation"
    budgets = profile.get("limits", {})
    if not isinstance(budgets, dict) or any(
        type(budgets.get(k)) is not int or not 0 < budgets[k] < (1 << 63)
        for k in ("dispatch_bytes", "combine_bytes", "max_aligned_rows")
    ):
        return None, "missing_payload_budget"
    return (
        Mc2Limits(
            dispatch_bytes=budgets["dispatch_bytes"],
            combine_bytes=budgets["combine_bytes"],
            max_aligned_rows=budgets["max_aligned_rows"],
            zero_split=checks["zero_split"],
            empty_expert=checks["empty_expert"],
            source=path,
            stack_id=_stack_id(key),
        ),
        "",
    )


def _native_limits(config, key, extension, backend):
    for name in ("npu_alltoallv_gmm", "npu_gmm_alltoallv"):
        if not callable(getattr(extension, name, None)):
            return None, "missing_" + name
    if key["backend"] == "hccl" and not callable(getattr(backend, "get_hccl_comm_name", None)):
        return None, "missing_hccl_export"
    if key["backend"] == "flagcx":
        import flagcx

        if not callable(getattr(flagcx, "get_hccl_comm_name", None)):
            return None, "missing_flagcx_hccl_export"
    path = os.getenv("NVTE_MOE_MC2_PROFILE")
    if path:
        return _profile_limits(path, dict(key, implementation="native"))
    # Use the documented A3 range when no explicit qualification record is supplied.
    # Neither a single 128-rank kernel nor HCCL_BUFFSIZE proves a dual-MC2 budget.
    if config.ep_group.size() == 128:
        return None, "ep128_requires_mc2_profile"
    if not key["soc"].startswith(("Ascend910_93", "Ascend910C")):
        return None, "undocumented_mc2_soc"
    if key["torch_npu"].split("+")[0] != "2.7.1.post8" or not key["cann"].startswith("9.1.0"):
        return None, "unqualified_mc2_stack"
    if key["hidden_dim"] % 128 or key["ffn_dim"] % 128:
        return None, "unaligned_shape_requires_mc2_profile"
    # Allow empty peer blocks for EP8 and EP16 on this FlagCX stack.
    # Each rank must still send and receive at least one row in total.
    zero_split = (
        key["backend"] == "flagcx"
        and key["ep_size"] in (8, 16)
        and key["dtype"] == "bfloat16"
        and key["soc"] == "Ascend910_9382"
        and key["hccl"] == "9.1.0"
        and key["flagcx"] == "0.14.0rc2.post2.dev28+opt4.20261020"
    )
    return Mc2Limits(stack_id=_stack_id(key), zero_split=zero_split), ""


def enabled():
    """Opt in to MC2 independently of other EP implementations."""
    return os.getenv("NPU_MOE_MC2", "0") == "1"


def supports_mc2_spec(config, ffn_dim):
    """Ascend constraints in addition to the common expert MLP contract."""
    peers, local = config.ep_group.size(), config.num_local_experts
    return (
        peers in (8, 16, 32, 64, 128)
        and 1 <= local <= 32
        and peers * local <= 256
        and 2 <= config.top_k <= min(8, peers * local)
        and config.hidden_dim % 128 == ffn_dim % 128 == 0
        and config.alignment in (1, 256)
    )


def local_capabilities(config, ffn_dim, device, tensors):
    """Resolve MC2 capabilities without group communication."""
    from . import npu

    if not supports_mc2_spec(config, ffn_dim):
        return None, "unsupported_mc2_spec"
    group_backend = config.ep_group._get_backend(device)
    backend = group_backend.name()
    if backend not in ("hccl", "flagcx") or not callable(getattr(dist, "all_to_all_single", None)):
        return None, "unsupported_all_to_all_backend"
    extension = npu._get_torch_npu()
    if not callable(getattr(extension, "npu_grouped_matmul", None)):
        return None, "missing_npu_grouped_matmul"
    get_format = getattr(extension, "get_npu_format", None)
    if any(
        t.device != device
        or not t.is_contiguous()
        or t.dtype != config.payload_dtype
        or get_format is None
        or get_format(t) != 2  # ACL_FORMAT_ND
        for t in tensors
    ):
        return None, "non_nd_or_mixed_operands"
    from .triton_permutation_kernels import _combine_mc2_rows

    if _combine_mc2_rows is None:
        return None, "missing_reduction"
    if config.clamp_value is not None:
        from .triton_moe_activation import clamped_swiglu

        if not callable(clamped_swiglu):
            return None, "missing_activation"
    key = dict(
        runtime_versions(device, backend),
        topology=os.getenv("NVTE_MOE_TOPOLOGY", ""),
        ep_size=config.ep_group.size(),
        local_experts=config.num_local_experts,
        hidden_dim=config.hidden_dim,
        ffn_dim=ffn_dim,
        fc1_out=2 * ffn_dim,
        top_k=config.top_k,
        dtype=str(config.payload_dtype).removeprefix("torch."),
        alignment=config.alignment,
        full_output=config.full_output,
        clamp="none" if config.clamp_value is None else float(config.clamp_value),
    )
    try:
        return _native_limits(config, key, extension, group_backend)
    except (ImportError, OSError, ValueError):
        return None, "invalid_mc2_profile_or_export"
