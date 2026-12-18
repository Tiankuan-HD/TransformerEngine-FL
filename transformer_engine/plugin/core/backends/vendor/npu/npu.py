# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""NPU vendor backend for TE-FL plugin system.

Bridges Ascend NPU operations into the TE-FL unified plugin interface
by delegating to transformer_engine_npu (pip-installed from TransformerEngineNPU).
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import lru_cache
from importlib.util import find_spec
from math import prod
from typing import Any, List, Optional, Tuple, Union
import math
import os
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint

from ....logger_manager import get_logger
from ....manager import get_default_manager
from ....ops import TEFLBackendBase, NVTE_Fused_Attn_Backend, DType
from .flash_attention import NPUFlashAttention


_DTYPE_TO_TORCH = {
    0: torch.uint8,
    2: torch.int32,
    4: torch.float32,
    5: torch.float16,
    6: torch.bfloat16,
    7: torch.float8_e4m3fn,
    8: torch.float8_e5m2,
}


def _noop_requested(noop: Optional[torch.Tensor]) -> bool:
    """Return whether TE's optional no-op flag requests skipping an update."""
    if noop is None or noop.numel() == 0:
        return False
    return bool(noop.detach().reshape(-1)[0].item())


def _to_torch_dtype(dtype: Any) -> Optional[torch.dtype]:
    if dtype is None:
        return None
    if isinstance(dtype, torch.dtype):
        return dtype

    value = getattr(dtype, "value", dtype)
    try:
        return _DTYPE_TO_TORCH.get(int(value))
    except (TypeError, ValueError):
        return None


def _check_npu_available() -> bool:
    """Check if NPU hardware and torch_npu are available."""
    try:
        import torch_npu  # noqa: F401
        import transformer_engine_npu

        return torch.npu.is_available()
    except (ImportError, AttributeError):
        return False


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def _hadamard_matrix(width, device):
    """Materialize the leading square of the zero-padded Sylvester transform."""
    matrix = torch.ones((1, 1), dtype=torch.float32, device="cpu")
    while matrix.size(0) < width:
        upper = torch.cat((matrix, matrix), dim=1)
        lower = torch.cat((matrix, -matrix), dim=1)
        matrix = torch.cat((upper, lower), dim=0)
    return matrix[:width, :width].contiguous().to(device)


def _get_torch_npu():
    """Ensure torch_npu is imported (activates NPU device support in PyTorch)."""
    import torch_npu  # noqa: F401

    return torch_npu


def _get_tenpu_optimizers():
    """Get optimizers subpackage directly, bypassing transformer_engine_npu/__init__.py
    which triggers circular imports via pytorch/__init__.py -> module -> ops."""
    import transformer_engine_npu

    return transformer_engine_npu.pytorch.optimizers


def _get_tenpu_gemm():
    """Get GEMM ops subpackage."""
    import transformer_engine_npu

    return transformer_engine_npu.pytorch.ops.gemm


def _communicator(group, device):
    backend = group._get_backend(device)
    backend_name = backend.name()
    if backend_name == "hccl":
        return backend.get_hccl_comm_name(dist.get_rank())
    if backend_name == "flagcx":
        import flagcx

        get_name = getattr(flagcx, "get_hccl_comm_name", None)
        if get_name is not None:
            return get_name(backend, device.index)
    return None


def supports_moe_group(group, device):
    """Probe the existing communicator; all EP ranks must participate."""
    return _communicator(group, device) is not None


def _group_sizes(counts, experts, device):
    return torch.tensor(counts, dtype=torch.int64, device=device).reshape(-1, experts).sum(0)


def _weight_gradient(grad, x, sizes):
    return _get_torch_npu().npu_grouped_matmul(
        [grad.t()], [x], group_list=sizes, group_list_type=1, split_item=3, group_type=2
    )[0]


class _AllToAllVGroupedMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, group, send_counts, recv_counts):
        name = _communicator(group, x.device)
        if name is None:
            raise NotImplementedError("MoE fusion requires an HCCL communicator")
        output, _, permuted = _get_torch_npu().npu_alltoallv_gmm(
            x,
            weight,
            name,
            group.size(),
            send_counts,
            recv_counts,
            trans_gmm_weight=True,
            permute_out_flag=ctx.needs_input_grad[1],
        )
        ctx.save_for_backward(permuted, weight)
        ctx.group, ctx.name = group, name
        ctx.send_counts, ctx.recv_counts = send_counts, recv_counts
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad = grad.contiguous()
        dx, _ = _get_torch_npu().npu_gmm_alltoallv(
            grad,
            weight,
            ctx.name,
            ctx.group.size(),
            ctx.recv_counts,
            ctx.send_counts,
        )
        dw = None
        if ctx.needs_input_grad[1]:
            sizes = _group_sizes(ctx.recv_counts, weight.shape[0], grad.device)
            dw = _weight_gradient(grad, x, sizes)
        return dx if ctx.needs_input_grad[0] else None, dw, None, None, None


class _GroupedMatmulAllToAllV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, group, send_counts, recv_counts):
        name = _communicator(group, x.device)
        if name is None:
            raise NotImplementedError("MoE fusion requires an HCCL communicator")
        output, _ = _get_torch_npu().npu_gmm_alltoallv(
            x,
            weight,
            name,
            group.size(),
            recv_counts,
            send_counts,
            trans_gmm_weight=True,
        )
        ctx.save_for_backward(x, weight)
        ctx.group, ctx.name = group, name
        ctx.send_counts, ctx.recv_counts = send_counts, recv_counts
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        dx, _, permuted = _get_torch_npu().npu_alltoallv_gmm(
            grad.contiguous(),
            weight,
            ctx.name,
            ctx.group.size(),
            ctx.send_counts,
            ctx.recv_counts,
            permute_out_flag=ctx.needs_input_grad[1],
        )
        dw = None
        if ctx.needs_input_grad[1]:
            sizes = _group_sizes(ctx.recv_counts, weight.shape[0], grad.device)
            dw = _weight_gradient(permuted, x, sizes)
        return dx if ctx.needs_input_grad[0] else None, dw, None, None, None


def _packed_weight(weights, dtype):
    # Stack only the legacy tuple input; preserve the parent Parameter's gradient path.
    weight = weights if isinstance(weights, torch.Tensor) else torch.stack(tuple(weights))
    return weight.to(dtype).contiguous()


def is_moe_available():
    try:
        torch_npu = _get_torch_npu()
    except ImportError:
        return False
    return all(
        callable(getattr(torch_npu, name, None))
        for name in (
            "npu_alltoallv_gmm",
            "npu_gmm_alltoallv",
            "npu_grouped_matmul",
        )
    )


def is_moe_fusion_available(group=None, device=None):
    """Probe locally first. All EP ranks must participate in the group probe."""
    manager = get_default_manager()
    for name in ("moe_alltoallv_grouped_matmul", "moe_grouped_matmul_alltoallv"):
        try:
            fn = manager.resolve(name)
        except RuntimeError:
            return False
        if group is not None:
            supports_group = getattr(fn, "_supports_group", None)
            if supports_group is None or not supports_group(group, device):
                return False
    return True


def supports_moe_counts(counts, hidden_size, element_size):
    """Check both collective directions from the shared [source, expert] CPU counts."""
    ep_size = counts.size(0)
    if hidden_size <= 0 or element_size <= 0 or counts.max().item() >= 65536:
        return False
    # FC1 dispatch and FC2 combine exchange hidden-size rows in opposite directions.
    sent = counts.sum(dim=1)
    received = counts.reshape(ep_size, ep_size, -1).sum(dim=(0, 2))
    max_rows = max(sent.max().item(), received.max().item())
    return sent.min().item() > 0 and max_rows < 52428800


_FLASH_REPLAY = ContextVar("npu_attention_replay", default=None)


def _attention_tensor_meta(x):
    return (x.device, x.dtype, tuple(x.shape), x.stride())


def _attention_tensor_identity(x):
    return (_attention_tensor_meta(x), x.data_ptr(), x._version)


class _FlashReplayMode(TorchDispatchMode):
    """Reuse only the fused operator below Autograd, never the Python attention output."""

    def __init__(self, apply):
        super().__init__()
        self.apply = apply

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        if func._schema.name != "npu::npu_fusion_attention":
            return func(*args, **kw)
        schema = func._schema.arguments
        values = {arg.name: arg.default_value for arg in schema}
        values.update((a.name, x) for a, x in zip(schema, args))
        values.update(kw)
        if (
            values.get("keep_prob") != 1.0
            or values.get("input_layout") != "TND"
            or len(args) < 3
            or any(x.dtype != torch.bfloat16 or x.device.type != "npu" for x in args[:3])
            or values.get("pse") is not None
            or any(r.alias_info is not None for r in func._schema.returns)
        ):
            return func(*args, **kw)
        # Compare actual THD boundary lists, masks, scale, layout and all other
        # scalar attributes. Query, key and value are newly computed tensors.
        key = tuple(_attention_tensor_meta(x) for x in args[:3])
        for field in schema[3:]:
            x = values[field.name]
            if torch.is_tensor(x):
                if x.is_inference():
                    return func(*args, **kw)
                x = _attention_tensor_identity(x)
            elif isinstance(x, list):
                x = tuple(x)
            key += (x,)
        return self.apply("fa", key, lambda: func(*args, **kw))


class _ReplayableNPUFlashAttention(NPUFlashAttention):
    """Enable checkpoint-local replay for packed NPU attention."""

    @staticmethod
    @contextmanager
    def replay_context(apply):
        """Scope fused attention replay to the checkpoint that owns its tensors."""
        token = _FLASH_REPLAY.set(apply)
        try:
            yield
        finally:
            _FLASH_REPLAY.reset(token)

    def _forward_impl(self, *args, **kwargs):
        # FlashAttentionBase.forward passes layout and precision options by name.
        replay = _FLASH_REPLAY.get()
        reuse = (
            replay is not None
            and self.training
            and not self.attention_dropout
            and self._layout_to_format(kwargs.get("qkv_layout")) == "thd"
            and kwargs.get("inference_params") is None
            and not kwargs.get("fp8", False)
            and not kwargs.get("fp8_output", False)
        )
        with _FlashReplayMode(replay) if reuse else nullcontext():
            return super()._forward_impl(*args, **kwargs)


_SP_COMM_STREAMS = {}


class _SequenceParallelWork:
    """Keep buffers alive. A wait must not depend on subsequent side-stream ops."""

    def __init__(self, work, done, src, out, name):
        self.work = work
        self.done = done
        self.refs = (src, out)
        self.device = src.device
        self.name = name

    def wait(self):
        # Honor the backend's own completion contract, including backends that
        # internally schedule communication on a third stream.
        result = self.work.wait()
        if result is False:
            raise RuntimeError(f"{self.name} Work.wait returned False")
        current = torch.npu.current_stream(self.device)
        current.wait_event(self.done)
        if self.refs is not None:
            self.refs[1].record_stream(current)
            self.refs = None
        return result


def _launch_sp_collective(inp, group, name, gather):
    # Allocate on the consuming stream and make any contiguous copy before the
    # dependency edge. Forward calls and existing tensor layouts remain intact.
    src = inp.contiguous()
    shape = list(src.shape)
    if gather:
        shape[0] *= 4
    else:
        if shape[0] % 4:
            raise ValueError("TP4 reduce-scatter needs four equal leading shards")
        shape[0] //= 4
    out = torch.empty(shape, dtype=src.dtype, device=src.device)
    main = torch.npu.current_stream(src.device)
    side = _SP_COMM_STREAMS.get(src.device)
    if side is None:
        side = torch.npu.Stream(device=src.device)
        _SP_COMM_STREAMS[src.device] = side
    if main == side:
        raise RuntimeError("The communication stream aliases the caller stream")
    side.wait_stream(main)
    with torch.npu.stream(side):
        src.record_stream(side)
        out.record_stream(side)
        op = dist.all_gather_into_tensor if gather else dist.reduce_scatter_tensor
        work = op(out, src, group=group, async_op=True)
        if work is None:
            raise RuntimeError(f"{name} did not return a Work")
        done = torch.npu.Event()
        done.record(side)
    return out, _SequenceParallelWork(work, done, src, out, name)


def _sp_gemm(left, right, left_usage, right_usage):
    return _get_tenpu_gemm().general_gemm(
        left.flatten(0, -2), right.flatten(0, -2), left_usage, right_usage, torch.bfloat16, bias=None
    )


_SP_MC2_COMMS = WeakKeyDictionary()


def _sp_mc2_comm(group, device):
    """Agree once per FlagCX TP group, including ranks without MC² support."""
    if group in _SP_MC2_COMMS:
        return _SP_MC2_COMMS[group]

    local_size = int(os.getenv("LOCAL_WORLD_SIZE", "0"))
    capable = (
        local_size >= 4
        and len({rank // local_size for rank in dist.get_process_group_ranks(group)}) == 1
        and device.index == int(os.getenv("LOCAL_RANK", "-1"))
        and "910" in torch.npu.get_device_name(device.index)
        and callable(getattr(_get_torch_npu(), "npu_all_gather_base_mm", None))
        and not any(os.getenv(key) for key in ("HCCL_BUFFSIZE", "HCCL_ALGO", "HCCL_DETERMINISTIC"))
    )
    # Initialize the communicator before looking up its name. Every rank takes
    # the same path even if its local runtime lacks the fused operator.
    ready = torch.tensor([int(capable)], dtype=torch.int32, device=device)
    dist.all_reduce(ready, group=group)
    name = None
    if ready.item() == 4:
        try:
            name = _communicator(group, device)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            name = None
        ready.fill_(int(isinstance(name, str) and bool(name)))
        dist.all_reduce(ready, group=group)
        if ready.item() != 4:
            name = None
    _SP_MC2_COMMS[group] = name
    return name


def _sp_gather_mm(x, weight, group):
    # These projection dimensions are shared across all four TP ranks. The
    # backend has already checked BF16, bias, sequence layout and TP size.
    rows, width = x.shape[0], weight.shape[0]
    if x.shape[-1] != 5120 or width not in (3584, 4120, 8704) or not 512 <= rows <= 16384:
        return None
    name = _sp_mc2_comm(group, x.device)
    if name is None:
        return None

    # Never retry with a second collective after the fused operation launches.
    out, _ = _get_torch_npu().npu_all_gather_base_mm(
        x.contiguous().view(rows, -1), weight.t(), name, 4,
        bias=None, gather_index=0, gather_output=False, comm_mode="ai_cpu",
    )
    if out.shape != (4 * rows, width) or out.dtype != x.dtype or out.device != x.device:
        raise RuntimeError("Unexpected sequence-parallel AllGatherMatmul result")
    return out.view(4 * rows, *x.shape[1:-1], width)


class _SequenceParallelLinear(torch.autograd.Function):
    """Rebuild the backward state from live inputs even when the row output is cached."""

    @staticmethod
    def forward(ctx, x, weight, group, row, cached):
        from transformer_engine.pytorch.distributed import (
            gather_along_first_dim,
            reduce_scatter_along_first_dim,
        )

        ctx.save_for_backward(x, weight)
        ctx.group = group
        ctx.row = row
        if cached is not None:
            return cached.detach()
        if not row:
            fused = _sp_gather_mm(x, weight, group)
            if fused is not None:
                return fused
            x, _ = gather_along_first_dim(x, group)
        out = _sp_gemm(x, weight, "LN", "RT").view(*x.shape[:-1], weight.shape[0])
        if row:
            out, _ = reduce_scatter_along_first_dim(out, group)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, weight = ctx.saved_tensors
        dy = grad_output.contiguous()
        if ctx.row:
            dy, gather = _launch_sp_collective(dy, ctx.group, "row dY", gather=True)
            gather.wait()
            dx = _sp_gemm(dy, weight, "LN", "RN") if ctx.needs_input_grad[0] else None
            dw = _sp_gemm(dy, x, "LT", "RN") if ctx.needs_input_grad[1] else None
        else:
            # Gather X while computing dX, then reduce-scatter dX during dW.
            full_x, gather = _launch_sp_collective(x, ctx.group, "column X", gather=True)
            dx = _sp_gemm(dy, weight, "LN", "RN").view(*dy.shape[:-1], weight.shape[1])
            dx, scatter = _launch_sp_collective(dx, ctx.group, "column dX", gather=False)
            gather.wait()
            dw = _sp_gemm(dy, full_x, "LT", "RN") if ctx.needs_input_grad[1] else None
            scatter.wait()
        if dx is not None:
            dx = dx.view_as(x)
        return dx, dw, None, None, None


def _supports_sp_linear(module, x, weight):
    from transformer_engine.pytorch.cpu_offload import is_cpu_offload_enabled
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    return (
        type(x) is torch.Tensor
        and type(weight) is torch.nn.Parameter
        and x.device.type == "npu"
        and x.device == weight.device
        and x.dtype == weight.dtype == torch.bfloat16
        and x.ndim in (2, 3)
        and (x.ndim == 2 or x.shape[1] == 1)
        and 0 < x.shape[0] <= 65536
        and x.shape[-1] == weight.shape[1]
        and not weight.is_inference()
        and weight.is_contiguous()
        and weight.requires_grad
        and not module.wgrad_store.delay_wgrad_compute()
        and module.weight_names == ["weight"]
        and not module.use_bias
        and not module.return_bias
        and not module.fuse_wgrad_accumulation
        and not module.is_debug_iter()
        and not module.fp8
        and not module.fp8_calibration
        and not FP8GlobalStateManager.is_fp8_enabled()
        and not FP8GlobalStateManager.is_fp8_calibration()
        and not module.is_fsdp2
        and module.fsdp_group is None
        and not is_cpu_offload_enabled()
        and not any(
            getattr(module, name, False)
            for name in (
                "ub_overlap_ag_fprop", "ub_overlap_rs_fprop", "ub_overlap_ag_dgrad",
                "ub_overlap_rs_dgrad", "ub_bulk_dgrad", "ub_bulk_wgrad",
            )
        )
    )


def _supports_sp_rmsnorm(module, x):
    return (
        module.parallel_mode == "column"
        and module.normalization == "RMSNorm"
        and not module.return_layernorm_output
        and module.layer_norm_weight.dtype == x.dtype
        and module.layer_norm_weight.device == x.device
    )


def _agreed_fc2_output(recording, key, group, device):
    cached, invalid = recording.take_row(key)
    # All TP ranks vote, even on a local budget miss or unsupported tensor.
    flags = torch.tensor([int(cached is not None), int(invalid)], device=device, dtype=torch.int32)
    dist.all_reduce(flags, group=group)
    hits, errors = flags.cpu().tolist()
    if errors:
        raise RuntimeError("FC2 replay order, metadata or tensor version changed")
    return cached if hits == 4 else None


class NPUBackend(TEFLBackendBase):
    """NPU backend delegating to transformer_engine_npu + torch_npu."""

    def is_available(self) -> bool:
        return _check_npu_available()

    def get_num_cublas_streams(self) -> int:
        return 4

    def get_cudnn_version(self) -> int:
        """Return zero because cuDNN is not available on Ascend NPU."""
        return 0

    # ===================== splits_to_offsets adaptation =====================

    @staticmethod
    def mla_interleaved_rope(x, cos, sin, *, inverse=False):
        """Rotate adjacent channels of THD or SBHD input without modifying the input."""
        if x.numel() == 0:
            return x.clone()

        rows, width = x.size(0), x.size(-1)
        heads = prod(x.shape[1:-1])

        def interleave(table):
            return table.reshape(rows, 2, width // 2).transpose(1, 2).reshape(1, rows, 1, width)

        cos, sin = interleave(cos), interleave(sin)
        if inverse:
            sin = -sin
        rotary = x.reshape(1, rows, heads, width)
        if heads < 1000 and width < 896 and x.dtype in (torch.float16, torch.bfloat16, torch.float32):
            output = _get_torch_npu().npu_rotary_mul(
                rotary.contiguous(), cos, sin, rotary_mode="interleave"
            )
        else:
            values = rotary.to(torch.promote_types(rotary.dtype, torch.float32))
            pairs = values.unflatten(-1, (-1, 2))
            partner = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
            output = (values * cos + partner * sin).to(x.dtype)
        return output.reshape_as(x)

    def splits_to_offsets(
        self,
        first_dims: torch.Tensor,
        logical_last_dim: int,
    ) -> torch.Tensor:
        """Convert grouped-tensor first dimensions to flattened element offsets."""
        if not isinstance(first_dims, torch.Tensor):
            raise TypeError("first_dims must be a torch.Tensor")
        if first_dims.device.type != "npu":
            raise ValueError(f"first_dims must be on NPU, got {first_dims.device}")
        if first_dims.dtype != torch.int64:
            raise TypeError(f"first_dims must have dtype torch.int64, got {first_dims.dtype}")
        if first_dims.ndim != 1:
            raise ValueError(f"first_dims must be one-dimensional, got shape={first_dims.shape}")
        if first_dims.numel() == 0:
            raise ValueError("first_dims must contain at least one split")
        if type(logical_last_dim) is not int or logical_last_dim <= 0:
            raise ValueError(
                f"logical_last_dim must be a positive integer, got {logical_last_dim!r}"
            )

        cumulative = torch.cumsum(first_dims.contiguous(), dim=0)
        if logical_last_dim != 1:
            cumulative = cumulative * logical_last_dim
        return torch.cat((torch.zeros_like(first_dims[:1]), cumulative), dim=0)

    @staticmethod
    def alltoallv_grouped_matmul(x, weights, group, send_counts, recv_counts):
        """Exchange expert tokens and apply FC1; differentiate inputs and weights."""
        return _AllToAllVGroupedMatmul.apply(
            x.contiguous(),
            _packed_weight(weights, x.dtype),
            group,
            tuple(send_counts),
            tuple(recv_counts),
        )

    @staticmethod
    def grouped_matmul_alltoallv(x, weights, group, send_counts, recv_counts):
        """Apply FC2 and return tokens to their source ranks, including backward."""
        return _GroupedMatmulAllToAllV.apply(
            x.contiguous(),
            _packed_weight(weights, x.dtype),
            group,
            tuple(send_counts),
            tuple(recv_counts),
        )

    # ===================== Attention =====================

    @staticmethod
    def hadamard_transform(x: torch.Tensor, scale: float) -> torch.Tensor:
        """Zero-pad the last axis, rotate in FP32, then trim to the original shape."""
        if x.numel() == 0:
            return x.clone()
        width = x.size(-1)
        padded_width = 1 << (width - 1).bit_length()
        rows_per_chunk = max(1, (8 * 1024 * 1024) // padded_width)
        if (
            x.device.type == "npu"
            and x.dtype in (torch.bfloat16, torch.float16)
            and 1 < width <= 256
            and not torch.npu.matmul.allow_hf32
            and not torch.npu.is_current_stream_capturing()
        ):
            matrix = _hadamard_matrix(width, x.device)
            with torch.autocast(device_type="npu", enabled=False):
                parts = [
                    ((rows.float() @ matrix) * scale).to(x.dtype)
                    for rows in x.reshape(-1, width).split(rows_per_chunk)
                ]
            result = parts[0] if len(parts) == 1 else torch.cat(parts)
            return result.reshape_as(x)
        outputs = []
        for rows in x.reshape(-1, width).split(rows_per_chunk):
            values = torch.nn.functional.pad(rows.float(), (0, padded_width - width))
            stride = 1
            while stride < padded_width:
                left, right = values.reshape(rows.size(0), -1, 2, stride).unbind(dim=2)
                values = torch.stack((left + right, left - right), dim=2)
                stride *= 2
            rotated = values.reshape(rows.size(0), padded_width)[:, :width]
            outputs.append((rotated * scale).to(x.dtype))
        return torch.cat(outputs).reshape_as(x)

    def get_attention_backend(self, attention_params=None):
        """Return NPU attention backend selection as a 6-tuple.

        The caller (dot_product_attention.py) expects:
            (use_flash_attention, flash_attention_backend,
             use_fused_attention, fused_attention_backend,
             use_unfused_attention, available_backends)
        TransformerEngineNPU only supports FlashAttention backend
        """
        from packaging.version import Version as PkgVersion
        from ....logger_manager import get_logger

        logger = get_logger()

        # Read environment variables to determine which backends to enable
        use_flash_attention = 1
        use_fused_attention = 0
        use_unfused_attention = 0

        # Log disabled backends
        logger.info_once("TransformerEngineNPU only supports FlashAttentionNPU backend")

        # Ascend only supports FlashAttention backend, and the FlashAttention version cannot be specified.
        flash_attention_backend = 0
        fused_attention_backend = NVTE_Fused_Attn_Backend.NVTE_No_Backend

        available_backends = [use_flash_attention, use_fused_attention, use_unfused_attention]

        return (
            use_flash_attention,
            flash_attention_backend,
            use_fused_attention,
            fused_attention_backend,
            use_unfused_attention,
            available_backends,
        )

    def get_flash_attention_class(self):
        """Return FlashAttention adapter class for NPU.

        Returns the adapter that bridges TE-FL's calling convention
        to NPU's FlashAttention interface.
        """
        return _ReplayableNPUFlashAttention

    # ===================== LayerNorm =====================

    # NPU backend adaptation: return output and saved statistics from one native NPU call.
    def layernorm_fwd(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        eps: float,
        ln_out: Any,
        quantizer: Any,
        otype: DType,
        sm_margin: int,
        zero_centered_gamma: bool,
    ) -> Tuple[Any, torch.Tensor, torch.Tensor]:
        """Apply LayerNorm with the NPU native three-output operator."""

        del sm_margin
        gamma = weight + 1 if zero_centered_gamma else weight
        _get_torch_npu()  # Register the NPU implementation for aten native operators.
        output, mean, rsigma = torch.ops.aten.native_layer_norm.default(
            input.contiguous(),
            list(weight.shape),
            gamma.contiguous(),
            None if bias is None else bias.contiguous(),
            eps,
        )

        output_dtype = _to_torch_dtype(otype)
        if output_dtype is not None and output.dtype != output_dtype:
            output = output.to(output_dtype)

        if quantizer is not None:
            output = quantizer.quantize(output, out=ln_out)
        elif ln_out is not None:
            if not isinstance(ln_out, torch.Tensor):
                raise TypeError(
                    "Dense NPU LayerNorm output reuse requires a torch.Tensor, "
                    f"got {type(ln_out).__name__}"
                )
            if tuple(ln_out.shape) != tuple(output.shape):
                raise ValueError(
                    "NPU LayerNorm output buffer has incompatible shape: "
                    f"expected={tuple(output.shape)}, got={tuple(ln_out.shape)}"
                )
            if ln_out.device != output.device or ln_out.dtype != output.dtype:
                raise ValueError(
                    "NPU LayerNorm output buffer must match result device and dtype: "
                    f"result=({output.device}, {output.dtype}), "
                    f"buffer=({ln_out.device}, {ln_out.dtype})"
                )
            ln_out.copy_(output)
            output = ln_out

        # TE-FL exposes statistics without the trailing normalized dimension.
        # TENPU keeps that singleton during its local calculation, so squeeze
        # only that dimension before feeding the common backward ABI.
        return output, mean.squeeze(-1), rsigma.squeeze(-1)

    # NPU backend adaptation: consume saved statistics with the native NPU backward operator.
    def layernorm_bwd(
        self,
        dz: torch.Tensor,
        x: torch.Tensor,
        mu: torch.Tensor,
        rsigma: torch.Tensor,
        gamma: torch.Tensor,
        sm_margin: int,
        zero_centered_gamma: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiate LayerNorm with the NPU native backward operator."""

        del sm_margin
        if mu.ndim < x.ndim:
            mu = mu.unsqueeze(-1)
        if rsigma.ndim < x.ndim:
            rsigma = rsigma.unsqueeze(-1)

        gamma_adjusted = gamma + 1 if zero_centered_gamma else gamma
        _get_torch_npu()  # Register the NPU implementation for aten native operators.
        dx, dgamma, dbeta = torch.ops.aten.native_layer_norm_backward.default(
            dz.contiguous(),
            x.contiguous(),
            list(gamma.shape),
            mu.contiguous(),
            rsigma.contiguous(),
            gamma_adjusted.contiguous(),
            None,
            [True, True, True],
        )

        # CANN accumulates parameter gradients in FP32 for FP16/BF16 inputs,
        # while Transformer Engine returns gradients in the parameter dtype.
        if dgamma.dtype != gamma.dtype:
            dgamma = dgamma.to(gamma.dtype)
        if dbeta.dtype != gamma.dtype:
            dbeta = dbeta.to(gamma.dtype)
        return dx, dgamma, dbeta

    # ===================== RMSNorm =====================

    def rmsnorm_fwd(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        ln_out: Any,
        quantizer: Any,
        otype: Any,
        sm_margin: int,
        zero_centered_gamma: bool,
    ) -> Tuple[torch.Tensor, None, torch.Tensor]:
        """RMSNorm forward using torch_npu.npu_rms_norm.

        TE-FL calls with: (input, weight, eps, ln_out, quantizer, otype, sm_margin, zero_centered_gamma)
        NPU kernel: npu_rms_norm(input, gamma, epsilon=eps) → (output, rstd)

        NPU kernel requires 2D input [outer_dim, inner_dim]. We reshape accordingly.
        We ignore ln_out (pre-allocated output buffer), otype, sm_margin.
        """

        if zero_centered_gamma:
            weight = weight + 1

        # NPU npu_rms_norm requires 2D input: [outer_dim, hidden_size]
        input_shape = input.shape
        inner_dim = weight.shape[0]
        x_2d = input.reshape(-1, inner_dim)

        out_2d, inv_rms = _get_torch_npu().npu_rms_norm(x_2d, weight, epsilon=eps)

        # Reshape output back to original input shape
        out = out_2d.reshape(input_shape)

        if quantizer is not None and hasattr(quantizer, "quantize"):
            out = quantizer.quantize(out)

        # TE-FL expects (ln_out, mu, rsigma); mu is None for RMSNorm
        # inv_rms shape is [outer_dim, 1] from NPU kernel
        return out, None, inv_rms

    def rmsnorm_bwd(
        self,
        dz: torch.Tensor,
        x: torch.Tensor,
        rsigma: torch.Tensor,
        gamma: torch.Tensor,
        sm_margin: int,
        zero_centered_gamma: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """RMSNorm backward using torch_npu.npu_rms_norm_backward.

        TE-FL calls with: (dz, x, rsigma, gamma, sm_margin, zero_centered_gamma)
        NPU kernel expects: npu_rms_norm_backward(dy, x, gamma, rstd)
        where rstd must be FP32 and x/dy must be 2D [outer_dim, inner_dim].

        NPU supported combo (BF16):
          dy(BF16) x(BF16) rstd(FP32) gamma(BF16) → dx(BF16) dgamma(FP32)
        """

        if zero_centered_gamma:
            gamma = gamma + 1

        # NPU kernel requires 2D input
        input_shape = x.shape
        inner_dim = gamma.shape[0]
        x_2d = x.reshape(-1, inner_dim)
        dz_2d = dz.reshape(-1, inner_dim)

        # NPU kernel requires rstd in float32
        rsigma_fp32 = rsigma.float() if rsigma.dtype != torch.float32 else rsigma

        dx_2d, dw = _get_torch_npu().npu_rms_norm_backward(dz_2d, x_2d, gamma, rsigma_fp32)

        # Reshape dx back to original input shape
        dx = dx_2d.reshape(input_shape)

        return dx, dw

    # ===================== Multi-tensor Optimizers =====================

    def multi_tensor_scale(
        self,
        chunk_size: int,
        noop_flag: torch.Tensor,
        tensor_lists: List[List[torch.Tensor]],
        scale: float,
    ):
        """Multi-tensor scale."""
        opt = _get_tenpu_optimizers()
        opt.multi_tensor_scale(chunk_size, noop_flag, tensor_lists, scale)

    # NPU backend adaptation: keep the tensor scale on device and use ACLNN AMP foreach.

    @torch.no_grad()
    def multi_tensor_scale_tensor(
        self,
        chunk_size: int,
        noop_flag: torch.Tensor,
        tensor_lists: List[List[torch.Tensor]],
        scale: torch.Tensor,
    ) -> None:
        if len(tensor_lists) != 2:
            raise AssertionError("tensor_lists must contain 2 lists")

        inputs, outputs = tensor_lists

        if len(inputs) != len(outputs):
            raise AssertionError("input/output tensor counts must match")

        valid_pairs = [(x, y) for x, y in zip(inputs, outputs) if x.numel() > 0]

        if not valid_pairs:
            return

        found_inf = noop_flag.to(torch.float32)

        common_dtype = valid_pairs[0][0].dtype
        need_fp32_temp = any(
            x.dtype != common_dtype or y.dtype != common_dtype for x, y in valid_pairs
        )

        if need_fp32_temp:
            grads = [x.to(dtype=torch.float32, copy=True) for x, _ in valid_pairs]

        else:
            for x, y in valid_pairs:
                if x is not y:
                    y.copy_(x)

            grads = [y for _, y in valid_pairs]

        torch._amp_foreach_non_finite_check_and_unscale_(
            grads,
            found_inf,
            scale,
        )

        if need_fp32_temp:
            for grad, (_, y) in zip(grads, valid_pairs):
                y.copy_(grad)

        noop_flag.copy_(found_inf)

    def multi_tensor_l2norm(
        self,
        chunk_size: int,
        noop_flag: torch.Tensor,
        tensor_lists: List[List[torch.Tensor]],
        per_tensor: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Multi-tensor L2 norm."""
        opt = _get_tenpu_optimizers()
        return opt.multi_tensor_l2norm(chunk_size, noop_flag, tensor_lists, per_tensor)

    @torch.no_grad()
    def multi_tensor_adam(
        self,
        chunk_size: int,
        noop_flag: torch.Tensor,
        tensor_lists: List[List[torch.Tensor]],
        lr: float,
        beta1: float,
        beta2: float,
        epsilon: float,
        step: int,
        mode: int,
        bias_correction: int,
        weight_decay: float,
    ) -> None:
        """Update Adam state with TENPU's NPU fused-AdamW execution path."""
        del chunk_size  # CUDA launch partitioning has no NPU equivalent.
        if _noop_requested(noop_flag):
            return None
        if len(tensor_lists) not in (4, 5):
            raise ValueError(
                "NPU multi_tensor_adam expects four tensor lists, or five "
                "when FP32 master parameters are provided"
            )
        if mode not in (0, 1):
            raise ValueError(f"NPU multi_tensor_adam mode must be 0 or 1, got {mode}")
        if step < 1:
            raise ValueError(f"NPU multi_tensor_adam step must be positive, got {step}")

        grads, params, exp_avgs, exp_avg_sqs = tensor_lists[:4]
        master_params = tensor_lists[4] if len(tensor_lists) == 5 else None
        expected_length = len(grads)
        named_lists = {
            "params": params,
            "exp_avgs": exp_avgs,
            "exp_avg_sqs": exp_avg_sqs,
        }
        if master_params is not None:
            named_lists["master_params"] = master_params
        for name, tensors in named_lists.items():
            if len(tensors) != expected_length:
                raise ValueError(
                    "All NPU multi_tensor_adam tensor lists must have equal length: "
                    f"grads={expected_length}, {name}={len(tensors)}"
                )

        # TENPU's fused path always applies bias correction. Preserve TE-FL's
        # granular ABI for bias_correction=0 with explicit FP32 equations.
        if not bias_correction:
            for index, (grad, param, exp_avg, exp_avg_sq) in enumerate(
                zip(grads, params, exp_avgs, exp_avg_sqs)
            ):
                if grad is None:
                    continue
                update_param = master_params[index] if master_params is not None else param
                grad_fp32 = grad.float()
                param_fp32 = update_param.float()
                if mode == 0:
                    grad_fp32 = grad_fp32 + weight_decay * param_fp32
                next_exp_avg = beta1 * exp_avg.float() + (1.0 - beta1) * grad_fp32
                next_exp_avg_sq = beta2 * exp_avg_sq.float() + (1.0 - beta2) * grad_fp32 * grad_fp32
                update = next_exp_avg / (next_exp_avg_sq.sqrt() + epsilon)
                if mode == 1:
                    update = update + weight_decay * param_fp32
                next_param = param_fp32 - lr * update
                update_param.copy_(next_param.to(update_param.dtype))
                if master_params is not None:
                    param.copy_(update_param.to(param.dtype))
                exp_avg.copy_(next_exp_avg.to(exp_avg.dtype))
                exp_avg_sq.copy_(next_exp_avg_sq.to(exp_avg_sq.dtype))
            return None

        fused_adamw = getattr(torch, "_fused_adamw_", None)
        if fused_adamw is None:
            raise RuntimeError(
                "TENPU-compatible NPU multi_tensor_adam requires torch._fused_adamw_"
            )

        groups = {}
        copyback = []
        for index, (grad, param, exp_avg, exp_avg_sq) in enumerate(
            zip(grads, params, exp_avgs, exp_avg_sqs)
        ):
            if grad is None:
                continue
            update_param = master_params[index] if master_params is not None else param
            direct = (
                update_param.dtype in (torch.float32, torch.float16, torch.bfloat16)
                and grad.dtype == update_param.dtype
                and exp_avg.dtype == torch.float32
                and exp_avg_sq.dtype == torch.float32
            )
            if direct:
                work_param = update_param
                work_grad = grad
                work_exp_avg = exp_avg
                work_exp_avg_sq = exp_avg_sq
            else:
                work_param = (
                    update_param
                    if update_param.dtype == torch.float32
                    else update_param.detach().float().clone()
                )
                work_grad = grad.detach().float()
                work_exp_avg = (
                    exp_avg if exp_avg.dtype == torch.float32 else exp_avg.detach().float()
                )
                work_exp_avg_sq = (
                    exp_avg_sq if exp_avg_sq.dtype == torch.float32 else exp_avg_sq.detach().float()
                )

            fused_grad = (
                work_grad + weight_decay * work_param
                if mode == 0 and weight_decay != 0.0
                else work_grad
            )
            key = (
                work_param.device,
                work_param.dtype,
                fused_grad.dtype,
                work_exp_avg.dtype,
                work_exp_avg_sq.dtype,
            )
            group = groups.setdefault(
                key,
                {"params": [], "grads": [], "exp_avgs": [], "exp_avg_sqs": []},
            )
            group["params"].append(work_param)
            group["grads"].append(fused_grad)
            group["exp_avgs"].append(work_exp_avg)
            group["exp_avg_sqs"].append(work_exp_avg_sq)
            copyback.append(
                (
                    param,
                    update_param,
                    exp_avg,
                    exp_avg_sq,
                    work_param,
                    work_exp_avg,
                    work_exp_avg_sq,
                )
            )

        for group in groups.values():
            if not group["params"]:
                continue
            step_tensor = torch.tensor(
                step,
                dtype=torch.int64,
                device=group["params"][0].device,
            )
            fused_adamw(
                group["params"],
                group["grads"],
                group["exp_avgs"],
                group["exp_avg_sqs"],
                [],
                [step_tensor] * len(group["params"]),
                amsgrad=False,
                lr=lr,
                beta1=beta1,
                beta2=beta2,
                weight_decay=weight_decay if mode == 1 else 0.0,
                eps=epsilon,
                maximize=False,
            )

        for (
            param,
            update_param,
            exp_avg,
            exp_avg_sq,
            work_param,
            work_exp_avg,
            work_exp_avg_sq,
        ) in copyback:
            if work_param is not update_param:
                update_param.copy_(work_param.to(update_param.dtype))
            if master_params is not None:
                param.copy_(update_param.to(param.dtype))
            if work_exp_avg is not exp_avg:
                exp_avg.copy_(work_exp_avg.to(exp_avg.dtype))
            if work_exp_avg_sq is not exp_avg_sq:
                exp_avg_sq.copy_(work_exp_avg_sq.to(exp_avg_sq.dtype))
        return None

    @torch.no_grad()
    def multi_tensor_adam_param_remainder(
        self,
        chunk_size: int,
        noop_flag: torch.Tensor,
        tensor_lists: List[List[torch.Tensor]],
        lr: float,
        beta1: float,
        beta2: float,
        epsilon: float,
        step: int,
        mode: int,
        bias_correction: int,
        weight_decay: float,
    ) -> None:
        """Update BF16 weights and int16 remainders without full-size FP32 temporaries."""
        del chunk_size  # The kernel bounds its launch grid independently of CUDA chunking.
        if _noop_requested(noop_flag):
            return
        from .fused_adam import adam_param_remainder

        adam_param_remainder(
            tensor_lists, lr, beta1, beta2, epsilon, step, mode, bias_correction, weight_decay
        )

    def multi_tensor_unscale_l2norm(
        self,
        chunk_size: int,
        noop_flag: torch.Tensor,
        tensor_lists: List[List[torch.Tensor]],
        inv_scale: torch.Tensor,
        per_tensor: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Multi-tensor unscale + L2 norm."""
        opt = _get_tenpu_optimizers()
        return opt.multi_tensor_unscale_l2norm(
            chunk_size, noop_flag, tensor_lists, inv_scale, per_tensor
        )

    def multi_tensor_compute_scale_and_scale_inv(
        self,
        chunk_size: int,
        noop_flag: torch.Tensor,
        tensor_lists: List[List[torch.Tensor]],
        max_fp8: float,
        force_pow_2_scales: bool,
        epsilon: float,
    ):
        """Compute per-tensor FP8 scale and scale_inv."""
        if _noop_requested(noop_flag):
            return

        opt = _get_tenpu_optimizers()
        opt.multi_tensor_compute_scale_and_scale_inv(
            chunk_size, noop_flag, tensor_lists, max_fp8, force_pow_2_scales, epsilon
        )

    def multi_tensor_compute_scale_inv_e8m0(
        self,
        chunk_size: int,
        noop_flag: torch.Tensor,
        tensor_lists: List[List[torch.Tensor]],
        block_len: int,
    ):
        """Compute scale_inv in e8m0 format for MXFP8."""
        opt = _get_tenpu_optimizers()
        opt.multi_tensor_compute_scale_inv_e8m0(chunk_size, noop_flag, tensor_lists)

    # ===================== GEMM =====================

    def sequence_parallel_linear(self, module, x, recording):
        """Return None before computation when the caller should use its standard TE path."""
        group = module.tp_group
        if (
            not module.training
            or not module.sequence_parallel
            or module.parallel_mode not in ("column", "row")
            or group is None
            or dist.get_world_size(group) != 4
            or torch.npu.is_current_stream_capturing()
        ):
            return None
        backends = str(dist.get_backend_config(group)).lower().replace(" ", "").split(",")
        if "npu:flagcx" not in backends and str(dist.get_backend(group)).lower() != "flagcx":
            return None
        weight = getattr(module, "weight", None)
        row = module.parallel_mode == "row"
        fc2 = row and recording is not None
        normalized = hasattr(module, "layer_norm_weight")
        valid = (
            _supports_sp_linear(module, x, weight)
            and (not row or x.shape[0] % 4 == 0)
            and (not normalized or _supports_sp_rmsnorm(module, x))
        )
        cached = None
        if fc2:
            key = None
            if valid:
                key = (
                    id(module), id(group), weight.data_ptr(), weight._version,
                    x.device, x.dtype, x.shape, x.stride(),
                )
            if recording.replaying:
                cached = _agreed_fc2_output(recording, key, group, x.device)
                if cached is None:
                    return None
            elif not valid:
                recording.save_row(None, None)
        if not valid:
            return None

        with module.prepare_forward_ctx(x) as inputs:
            if normalized:
                inputs, _, _ = self.rmsnorm_fwd(
                    inputs, module.layer_norm_weight, module.eps, None, None,
                    torch.bfloat16, 0, module.zero_centered_gamma,
                )
            output = _SequenceParallelLinear.apply(inputs, weight, group, row, cached)
            if fc2 and not recording.replaying:
                expected = (x.shape[0] // 4, *x.shape[1:-1], weight.shape[0])
                reusable = (
                    not torch.is_grad_enabled() and output.shape == expected
                    and output.dtype == torch.bfloat16 and output.is_contiguous()
                )
                recording.save_row(key, output if reusable else None)
            return output

    def generic_gemm(
        self,
        A: Any,
        transA: bool,
        B: Any,
        transB: bool,
        D: Any,
        quantizer: Any,
        output_dtype: Optional[Any],
        bias: Optional[torch.Tensor],
        bias_type: Any,
        gelu: bool,
        gelu_in: Optional[torch.Tensor],
        grad: bool,
        workspace: torch.Tensor,
        workspace_size: int,
        accumulate: bool,
        use_split_accumulator: bool,
        comm_overlap: Optional[Any] = None,
        comm_type: Optional[Any] = None,
        extra_output: Optional[torch.Tensor] = None,
        bulk_overlap: bool = False,
        alpha: float = 1.0,
        beta: Optional[float] = None,
    ) -> List[Any]:
        """General GEMM aligned with the generic_gemm interface.

        Computes out = B_comp @ A_comp (same as reference impl), where:
          B_comp = B.T if transB else B
          A_comp = A.T if transA else A

        Delegates to TransformerEngineNPU's general_gemm which computes:
          out = matmul(NPU_A, NPU_B) with usage-based transposition.

        Mapping: NPU_A=B, NPU_B=A, usage_a reflects transB, usage_b reflects transA.
        """
        import torch.nn.functional as F

        gemm_mod = _get_tenpu_gemm()

        # Map transA/transB to NPU TensorUsage strings
        # NPU general_gemm(A, B, usage_a, usage_b): transposes A if usage_a in USAGE_WITH_TRANS
        # We pass (B, A) as (NPU_A, NPU_B) so that NPU computes B_comp @ A_comp
        usage_a = "LT" if transB else "LN"  # controls transpose of NPU_A (which is our B)
        usage_b = "RT" if transA else "RN"  # controls transpose of NPU_B (which is our A)

        # Determine output dtype
        from ....ops import DType

        _DTYPE_TO_TORCH = {
            0: torch.uint8,
            2: torch.int32,
            4: torch.float32,
            5: torch.float16,
            6: torch.bfloat16,
            7: torch.float8_e4m3fn,
            8: torch.float8_e5m2,
        }
        torch_out_dtype = None
        if output_dtype is not None:
            if isinstance(output_dtype, torch.dtype):
                torch_out_dtype = output_dtype
            elif isinstance(output_dtype, int):
                torch_out_dtype = _DTYPE_TO_TORCH.get(output_dtype, None)
            elif hasattr(output_dtype, "value"):
                torch_out_dtype = _DTYPE_TO_TORCH.get(output_dtype.value, None)

        # Use the activation dtype of B as fallback for out_dtype
        if torch_out_dtype is None:
            torch_out_dtype = (
                B.dtype
                if B.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2)
                else torch.bfloat16
            )

        # Flatten leading activation dimensions before applying the GEMM layout.
        original_B_shape = None
        if B.ndim > 2:
            original_B_shape = B.shape
            B = B.reshape(-1, B.shape[-1])
        if A.ndim > 2:
            A = A.reshape(-1, A.shape[-1])

        # Core GEMM: general_gemm(A, B, usage_a, usage_b, out_dtype, bias=None)
        # We pass bias=None here and handle bias/gelu ourselves to match reference semantics
        out = gemm_mod.general_gemm(B, A, usage_a, usage_b, torch_out_dtype, bias=None)

        # Only a non-transposed B contributes activation dimensions to the output.
        if original_B_shape is not None and not transB:
            out = out.reshape(*original_B_shape[:-1], out.shape[-1])

        if alpha != 1.0:
            out = out * alpha

        gelu_input_ret = None

        # Bias handling: in backward (grad=True), bias only requests fused BGRAD epilogue,
        # its value is NOT added to the GEMM result.
        if bias is not None and not grad:
            out = out + bias

        # GeLU handling
        if gelu:
            if grad:
                # Backward: compute dgelu(out, gelu_in)
                # out is the upstream gradient, gelu_in is the saved forward pre-activation
                if gelu_in is None:
                    raise ValueError("gelu_in must be provided for a backward GELU GEMM")
                x = gelu_in.detach().requires_grad_(True)
                with torch.enable_grad():
                    y = F.gelu(x, approximate="tanh")
                    y.backward(out)
                out = x.grad
            else:
                # Forward: save pre-gelu input and apply gelu
                if gelu_in is not None:
                    gelu_in.copy_(out)
                    gelu_input_ret = gelu_in
                else:
                    gelu_input_ret = out.clone()
                out = F.gelu(out, approximate="tanh")

        # Cast to output dtype if needed
        if torch_out_dtype is not None and out.dtype != torch_out_dtype:
            out = out.to(torch_out_dtype)

        # Accumulate into D if provided
        if D is not None:
            if accumulate:
                beta_val = beta if beta is not None else 1.0
                D.mul_(beta_val).add_(out)
                out = D
            else:
                D.copy_(out)
                out = D

        # Compute bias gradient in backward pass
        bias_grad = None
        if grad and bias is not None:
            # BGRADB epilogue: reduce over the batch/sequence dimension of B
            # At this point B is already 2D (flattened above), matching reference behavior
            bias_grad = B.sum(dim=0).to(dtype=out.dtype)

        extra_output_ret = None

        return out, bias_grad, gelu_input_ret, extra_output_ret

    # ===================== Discrete GroupedTensor GEMM adaptation =====================

    @staticmethod
    def _dense_grouped_tensor_parts(
        grouped_tensor: Any,
        name: str,
        expected_num_tensors: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Tuple[int, int], torch.Tensor, int]:
        """Validate a dense GroupedTensor and expose its packed 2D representation."""

        num_tensors = getattr(grouped_tensor, "num_tensors", None)
        if not isinstance(num_tensors, int) or num_tensors <= 0:
            raise ValueError(f"{name}.num_tensors must be a positive integer")
        if expected_num_tensors is not None and num_tensors != expected_num_tensors:
            raise ValueError(
                f"{name}.num_tensors must be {expected_num_tensors}, got {num_tensors}"
            )
        if num_tensors > 128:
            raise ValueError(f"NPU grouped GEMM supports at most 128 groups, got {num_tensors}")
        if not hasattr(grouped_tensor, "quantizer"):
            raise TypeError(f"{name} must be a TE-FL GroupedTensor")
        if grouped_tensor.quantizer is not None:
            raise NotImplementedError(
                f"NPU discrete grouped GEMM supports quantizer=None only; {name}.quantizer is set"
            )
        if getattr(grouped_tensor, "last_dims", None) is not None:
            raise NotImplementedError(
                f"NPU discrete grouped GEMM requires a uniform last dimension for {name}"
            )

        data = getattr(grouped_tensor, "rowwise_data", None)
        if not isinstance(data, torch.Tensor):
            raise TypeError(f"{name}.rowwise_data must be a torch.Tensor")
        if data.device.type != "npu":
            raise ValueError(f"{name}.rowwise_data must be on NPU, got {data.device}")
        if not data.is_contiguous():
            raise ValueError(f"{name}.rowwise_data must be contiguous")

        logical_shape = getattr(grouped_tensor, "logical_shape", None)
        if logical_shape is None or len(logical_shape) != 2:
            raise ValueError(f"{name}.logical_shape must be two-dimensional")
        logical_shape = (int(logical_shape[0]), int(logical_shape[1]))
        if logical_shape[0] < 0 or logical_shape[1] <= 0:
            raise ValueError(f"Invalid {name}.logical_shape: {logical_shape}")
        if data.numel() != logical_shape[0] * logical_shape[1]:
            raise ValueError(
                f"{name}.rowwise_data has {data.numel()} elements, but "
                f"logical_shape={logical_shape} requires "
                f"{logical_shape[0] * logical_shape[1]}"
            )

        first_dims = getattr(grouped_tensor, "first_dims", None)
        if first_dims is None:
            if logical_shape[0] % num_tensors != 0:
                raise ValueError(
                    f"{name}.logical_shape[0]={logical_shape[0]} is not divisible by "
                    f"num_tensors={num_tensors}"
                )
            group_sizes = torch.full(
                (num_tensors,),
                logical_shape[0] // num_tensors,
                dtype=torch.int64,
                device=data.device,
            )
        else:
            if not isinstance(first_dims, torch.Tensor):
                raise TypeError(f"{name}.first_dims must be a torch.Tensor or None")
            if first_dims.dtype != torch.int64 or first_dims.numel() != num_tensors:
                raise ValueError(f"{name}.first_dims must be int64 with {num_tensors} elements")
            if first_dims.device != data.device:
                raise ValueError(f"{name}.first_dims and rowwise_data must share a device")
            group_sizes = first_dims.contiguous().view(-1)

        return data.view(logical_shape), logical_shape, group_sizes, num_tensors

    @staticmethod
    def _validate_dense_grouped_coefficients(
        alpha: torch.Tensor,
        beta: torch.Tensor,
        device: torch.device,
        num_tensors: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Validate TE grouped-GEMM alpha/beta tensors."""

        for name, coefficient in (("alpha", alpha), ("beta", beta)):
            if not isinstance(coefficient, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
            if coefficient.device != device:
                raise ValueError(f"{name} must be on {device}, got {coefficient.device}")
            if coefficient.dtype != torch.float32:
                raise TypeError(f"{name} must have dtype torch.float32")
            if coefficient.numel() not in (1, num_tensors):
                raise ValueError(
                    f"{name} must contain 1 or {num_tensors} values, got {coefficient.numel()}"
                )
        if alpha.numel() != beta.numel():
            raise ValueError("alpha and beta must contain the same number of values")
        return alpha.reshape(-1), beta.reshape(-1)

    @staticmethod
    def _write_packed_grouped_output(
        destination: torch.Tensor,
        product: torch.Tensor,
        group_sizes: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
    ) -> None:
        """Apply TE alpha/beta semantics and update a packed grouped destination."""

        if product.numel() != destination.numel():
            raise RuntimeError(
                "Unexpected NPU grouped GEMM output size: "
                f"expected {destination.numel()} elements, got {product.numel()}"
            )
        destination_2d = destination.view(destination.shape[0], -1)
        product_2d = product.reshape_as(destination_2d)

        def expand(values: torch.Tensor) -> torch.Tensor:
            if values.numel() == 1:
                return values.reshape(())
            return torch.repeat_interleave(
                values,
                group_sizes,
                output_size=destination_2d.shape[0],
            ).view(-1, 1)

        combined = product_2d.float() * expand(alpha)
        beta_expanded = expand(beta)
        destination_term = destination_2d.float() * beta_expanded
        destination_term.masked_fill_(beta_expanded == 0, 0.0)
        combined = combined + destination_term
        destination_2d.copy_(combined.to(destination.dtype))

    def te_general_grouped_gemm_for_discrete_in(
        self,
        A: List[torch.Tensor],
        transa: bool,
        B: Any,
        transb: bool,
        D: Any,
        bias: Optional[Any],
        bias_scale: Optional[torch.Tensor],
        alpha: torch.Tensor,
        beta: torch.Tensor,
        workspace_setup: torch.Tensor,
        workspace_cublas: torch.Tensor,
        use_split_accumulator: bool,
        math_sm_count: int,
    ) -> Any:
        """Run dense grouped GEMM with a discrete A list and packed B/D tensors."""

        del workspace_setup, workspace_cublas, use_split_accumulator, math_sm_count

        layout = ("T" if transa else "N") + ("T" if transb else "N")
        if layout not in ("TN", "NN", "NT"):
            raise NotImplementedError(
                f"NPU discrete-input grouped GEMM supports TN, NN, and NT; got {layout}"
            )

        b_data, b_shape, b_group_sizes, num_tensors = self._dense_grouped_tensor_parts(B, "B")
        d_data, d_shape, d_group_sizes, _ = self._dense_grouped_tensor_parts(D, "D", num_tensors)
        if not isinstance(A, list) or len(A) != num_tensors:
            raise ValueError(f"A must be a list containing {num_tensors} tensors")

        supported_dtypes = (torch.float16, torch.bfloat16)
        input_dtype = b_data.dtype
        if input_dtype not in supported_dtypes:
            raise TypeError(
                f"NPU discrete-input grouped GEMM supports FP16 and BF16, got {input_dtype}"
            )
        for index, tensor in enumerate(A):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"A[{index}] must be a torch.Tensor")
            if tensor.ndim != 2:
                raise ValueError(f"A[{index}] must be 2D, got shape={tuple(tensor.shape)}")
            if tensor.device != b_data.device or tensor.dtype != input_dtype:
                raise ValueError(
                    f"A[{index}] must use device={b_data.device} and dtype={input_dtype}"
                )
            if not tensor.is_contiguous():
                raise ValueError(f"A[{index}] must be contiguous")
        if d_data.device != b_data.device or d_data.dtype != input_dtype:
            raise ValueError("B and D must have the same NPU device and dtype")

        alpha, beta = self._validate_dense_grouped_coefficients(
            alpha, beta, b_data.device, num_tensors
        )
        b_rows, b_cols = b_shape
        d_rows, d_cols = d_shape
        torch_npu = _get_torch_npu()

        if layout in ("TN", "NN"):
            weight_rows, weight_cols = map(int, A[0].shape)
            if any(tuple(tensor.shape) != (weight_rows, weight_cols) for tensor in A):
                raise ValueError("TN/NN discrete-input grouped GEMM requires uniform A shapes")
            expected_b_cols = weight_cols if layout == "TN" else weight_rows
            expected_d_cols = weight_rows if layout == "TN" else weight_cols
            if b_cols != expected_b_cols or d_shape != (b_rows, expected_d_cols):
                raise ValueError(
                    f"Invalid {layout} shapes: A[0]={tuple(A[0].shape)}, B={b_shape}, D={d_shape}"
                )
            if b_rows == 0:
                product = torch.zeros_like(d_data)
            elif num_tensors == 1:
                weight = A[0].transpose(0, 1) if layout == "TN" else A[0]
                product = torch.matmul(b_data, weight)
            else:
                weights = [tensor.transpose(0, 1) for tensor in A] if layout == "TN" else A
                product = torch_npu.npu_grouped_matmul(
                    [b_data],
                    weights,
                    group_list=b_group_sizes,
                    output_dtype=input_dtype,
                    group_type=0,
                    group_list_type=1,
                    split_item=3,
                )[0]
        else:
            a_cols = int(A[0].shape[1])
            if any(int(tensor.shape[1]) != a_cols for tensor in A):
                raise ValueError("NT discrete-input grouped GEMM requires a common A last dim")
            packed_a_rows = sum(int(tensor.shape[0]) for tensor in A)
            if packed_a_rows != b_rows or d_cols != a_cols or d_rows % num_tensors != 0:
                raise ValueError(
                    f"Invalid NT shapes: A rows={packed_a_rows}, A cols={a_cols}, "
                    f"B={b_shape}, D={d_shape}"
                )
            output_rows = d_rows // num_tensors
            if b_cols != output_rows:
                raise ValueError(
                    f"Invalid NT output: expected D group shape {(b_cols, a_cols)}, "
                    f"got {(output_rows, d_cols)}"
                )
            if b_rows == 0:
                product = torch.zeros(
                    (num_tensors, output_rows, a_cols),
                    dtype=torch.float32,
                    device=b_data.device,
                )
            elif num_tensors == 1:
                product = torch.matmul(b_data.transpose(0, 1), A[0]).float().unsqueeze(0)
            else:
                packed_a = torch.cat(A, dim=0)
                product = torch.zeros(
                    (num_tensors, output_rows, a_cols),
                    dtype=torch.float32,
                    device=b_data.device,
                )
                a_group_sizes = torch.tensor(
                    [int(tensor.shape[0]) for tensor in A],
                    dtype=torch.int64,
                    device=b_data.device,
                )
                torch_npu.npu_grouped_matmul_add_(
                    product,
                    b_data,
                    packed_a,
                    torch.cumsum(a_group_sizes, dim=0),
                )
            product = product.view(d_shape)

        self._write_packed_grouped_output(d_data, product, d_group_sizes, alpha, beta)

        if bias_scale is not None and bias is None:
            raise ValueError("bias_scale requires bias")
        if bias is not None:
            bias_data, bias_shape, _, _ = self._dense_grouped_tensor_parts(
                bias, "bias", num_tensors
            )
            if bias_data.device != d_data.device or bias_data.dtype != d_data.dtype:
                raise ValueError("bias must have the same device and dtype as D")
            if bias_shape != (num_tensors, d_cols):
                raise ValueError(
                    f"bias must have logical shape {(num_tensors, d_cols)}, got {bias_shape}"
                )
            expanded_bias = torch.repeat_interleave(
                bias_data.view(num_tensors, d_cols).float(),
                d_group_sizes,
                dim=0,
                output_size=d_rows,
            )
            if bias_scale is not None:
                if (
                    not isinstance(bias_scale, torch.Tensor)
                    or bias_scale.device != d_data.device
                    or bias_scale.dtype != torch.float32
                    or bias_scale.numel() != d_rows
                ):
                    raise ValueError(
                        f"bias_scale must be FP32 on {d_data.device} with {d_rows} elements"
                    )
                expanded_bias = expanded_bias * bias_scale.view(d_rows, 1)
            d_data.copy_((d_data.float() + expanded_bias).to(d_data.dtype))

        return D

    def te_general_grouped_gemm_for_discrete_out(
        self,
        A: Any,
        transa: bool,
        B: Any,
        transb: bool,
        D: List[torch.Tensor],
        bias: Optional[Any],
        bias_scale: Optional[torch.Tensor],
        alpha: torch.Tensor,
        beta: torch.Tensor,
        workspace_setup: torch.Tensor,
        workspace_cublas: torch.Tensor,
        use_split_accumulator: bool,
        math_sm_count: int,
    ) -> List[torch.Tensor]:
        """Run dense grouped GEMM with packed A/B tensors and a discrete D list."""

        del workspace_setup, workspace_cublas, use_split_accumulator, math_sm_count
        if bias is not None or bias_scale is not None:
            raise ValueError("bias and bias_scale are not supported with discrete output")

        layout = ("T" if transa else "N") + ("T" if transb else "N")
        if layout not in ("TN", "NN", "NT"):
            raise NotImplementedError(
                f"NPU discrete-output grouped GEMM supports TN, NN, and NT; got {layout}"
            )

        a_data, a_shape, a_group_sizes, num_tensors = self._dense_grouped_tensor_parts(A, "A")
        b_data, b_shape, b_group_sizes, _ = self._dense_grouped_tensor_parts(B, "B", num_tensors)
        if not isinstance(D, list) or len(D) != num_tensors:
            raise ValueError(f"D must be a list containing {num_tensors} tensors")

        supported_dtypes = (torch.float16, torch.bfloat16)
        input_dtype = a_data.dtype
        if input_dtype not in supported_dtypes or b_data.dtype != input_dtype:
            raise TypeError("A and B must both use FP16 or BF16 with one common dtype")
        if b_data.device != a_data.device:
            raise ValueError("A and B must be on the same NPU device")

        output_dtype = D[0].dtype if D and isinstance(D[0], torch.Tensor) else None
        for index, tensor in enumerate(D):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"D[{index}] must be a torch.Tensor")
            if tensor.ndim != 2:
                raise ValueError(f"D[{index}] must be 2D, got shape={tuple(tensor.shape)}")
            if tensor.device != a_data.device or tensor.dtype != output_dtype:
                raise ValueError("All D tensors must have one NPU device and dtype")
            if not tensor.is_contiguous():
                raise ValueError(f"D[{index}] must be contiguous")
        if output_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError(f"Unsupported discrete output dtype: {output_dtype}")

        alpha, beta = self._validate_dense_grouped_coefficients(
            alpha, beta, a_data.device, num_tensors
        )
        a_rows, a_cols = a_shape
        b_rows, b_cols = b_shape
        torch_npu = _get_torch_npu()

        if layout in ("TN", "NN"):
            if getattr(A, "first_dims", None) is not None or a_rows % num_tensors != 0:
                raise ValueError(f"A must have a uniform first dimension for layout {layout}")
            weight_rows = a_rows // num_tensors
            expected_b_cols = a_cols if layout == "TN" else weight_rows
            expected_d_cols = weight_rows if layout == "TN" else a_cols
            d_rows = [int(tensor.shape[0]) for tensor in D]
            if (
                b_cols != expected_b_cols
                or sum(d_rows) != b_rows
                or any(
                    tuple(tensor.shape) != (d_rows[i], expected_d_cols)
                    for i, tensor in enumerate(D)
                )
            ):
                raise ValueError(
                    f"Invalid {layout} shapes: A={a_shape}, B={b_shape}, "
                    f"D={[tuple(tensor.shape) for tensor in D]}"
                )
            if output_dtype != input_dtype:
                raise NotImplementedError(
                    f"NPU {layout} discrete-output GEMM requires output dtype {input_dtype}"
                )
            if b_rows == 0:
                packed_product = torch.zeros(
                    (b_rows, expected_d_cols), dtype=output_dtype, device=a_data.device
                )
            else:
                weight = a_data.view(num_tensors, weight_rows, a_cols)
                if layout == "TN":
                    weight = weight.transpose(1, 2).contiguous()
                if num_tensors == 1:
                    packed_product = torch.matmul(b_data, weight[0])
                else:
                    packed_product = torch_npu.npu_grouped_matmul(
                        [b_data],
                        [weight],
                        group_list=b_group_sizes,
                        output_dtype=output_dtype,
                        group_type=0,
                        group_list_type=1,
                        split_item=3,
                    )[0]
            products = torch.split(packed_product, d_rows, dim=0)
        else:
            if a_rows != b_rows:
                raise ValueError(f"NT requires equal A/B row counts, got {a_rows} and {b_rows}")
            expected_shape = (b_cols, a_cols)
            if any(tuple(tensor.shape) != expected_shape for tensor in D):
                raise ValueError(
                    f"NT requires every D tensor to have shape {expected_shape}, "
                    f"got {[tuple(tensor.shape) for tensor in D]}"
                )
            if a_rows == 0:
                packed_product = torch.zeros(
                    (num_tensors, b_cols, a_cols),
                    dtype=torch.float32,
                    device=a_data.device,
                )
            elif num_tensors == 1:
                packed_product = torch.matmul(b_data.transpose(0, 1), a_data).float().unsqueeze(0)
            else:
                packed_product = torch.zeros(
                    (num_tensors, b_cols, a_cols),
                    dtype=torch.float32,
                    device=a_data.device,
                )
                torch_npu.npu_grouped_matmul_add_(
                    packed_product,
                    b_data,
                    a_data,
                    torch.cumsum(a_group_sizes, dim=0),
                )
            products = packed_product.unbind(0)

        for index, (destination, product) in enumerate(zip(D, products)):
            alpha_i = alpha[0] if alpha.numel() == 1 else alpha[index]
            beta_i = beta[0] if beta.numel() == 1 else beta[index]
            combined = product.float() * alpha_i
            destination_term = destination.float() * beta_i
            destination_term.masked_fill_(beta_i == 0, 0.0)
            combined = combined + destination_term
            destination.copy_(combined.to(destination.dtype))

        return D

    def te_general_grouped_gemm(
        self,
        A: List[Any],
        transa: bool,
        B: List[Any],
        transb: bool,
        D: Optional[List[torch.Tensor]],
        D_type: DType,
        m_splits: List[int],
        bias: List[torch.Tensor],
        bias_type: DType,
        single_output: bool,
        pre_gelu_out: List[torch.Tensor],
        grad: bool,
        workspace: List[torch.Tensor],
        workspaceSizes: int,
        accumulate: bool,
        use_split_accumulator: bool,
        math_sm_count: int,
    ) -> Optional[List[torch.Tensor]]:
        """Grouped GEMM adapter for TransformerEngineNPU.

        TE-FL semantics for every group:

            D[i] = op(B[i], transb) @ op(A[i], transa)

        Native NPU mappings:
            Forward:  layout="TN", group_type=0
            dgrad:    layout="NN", group_type=0
            wgrad:    layout="NT", group_type=2

        The group_type=2 path requires an Ascend A2/A3 device. Operations that
        require bgrad, GELU/dGELU, mixed per-group epilogues, unsupported dtypes,
        or non-standard transpose layouts fall back to per-group generic_gemm.
        """

        num_gemms = len(A)
        if len(B) != num_gemms:
            raise ValueError(f"A/B group count mismatch: len(A)={len(A)}, len(B)={len(B)}")
        if num_gemms == 0:
            return bias

        def op_shape(tensor: Any, transpose: bool) -> Tuple[int, int]:
            if tensor.ndim != 2:
                raise ValueError(f"Grouped GEMM requires 2D tensors, got {tuple(tensor.shape)}")
            rows, cols = map(int, tensor.shape)
            return (cols, rows) if transpose else (rows, cols)

        def has_tensor(tensors, index: int) -> bool:
            return (
                tensors is not None
                and index < len(tensors)
                and tensors[index] is not None
                and tensors[index].numel() > 0
            )

        # 1. Validate GEMMs and prepare destinations.
        output_shapes: List[Tuple[int, int]] = []
        for index, (a_tensor, b_tensor) in enumerate(zip(A, B)):
            a_rows, a_cols = op_shape(a_tensor, transa)
            b_rows, b_cols = op_shape(b_tensor, transb)
            if b_cols != a_rows:
                raise ValueError(
                    f"Incompatible shapes for group {index}: "
                    f"op(B)=({b_rows}, {b_cols}), op(A)=({a_rows}, {a_cols})"
                )
            output_shapes.append((b_rows, a_cols))

        out_dtype = _to_torch_dtype(D_type)
        if out_dtype is None:
            out_dtype = D[0].dtype if D else B[0].dtype
            if out_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                out_dtype = torch.bfloat16

        if single_output:
            if D is None or len(D) != 1:
                raise ValueError("single_output=True requires exactly one D tensor")
            if len({shape[1] for shape in output_shapes}) != 1:
                raise ValueError("single_output=True requires a common output width")
            expected_shape = (
                sum(shape[0] for shape in output_shapes),
                output_shapes[0][1],
            )
            if tuple(D[0].shape) != expected_shape:
                raise ValueError(
                    f"Invalid D shape: expected {expected_shape}, got {tuple(D[0].shape)}"
                )
        else:
            if D is None:
                D = [
                    torch.empty(
                        shape,
                        dtype=out_dtype,
                        device=B[index].device,
                    )
                    for index, shape in enumerate(output_shapes)
                ]
            if len(D) != num_gemms:
                raise ValueError(f"Expected {num_gemms} output tensors, got {len(D)}")
            for index, (destination, expected_shape) in enumerate(zip(D, output_shapes)):
                if tuple(destination.shape) != expected_shape:
                    raise ValueError(
                        f"Invalid D[{index}] shape: expected {expected_shape}, "
                        f"got {tuple(destination.shape)}"
                    )

        bias_flags = [has_tensor(bias, i) for i in range(num_gemms)]
        gelu_flags = [has_tensor(pre_gelu_out, i) for i in range(num_gemms)]

        # 2. Decide whether the official native wrapper can represent this call.
        if not transb:
            native_mode = "m_split"
        elif not transa:
            native_mode = "k_split"
        else:
            native_mode = None

        dense_tensors = all(isinstance(tensor, torch.Tensor) for tensor in (*A, *B))
        dtype_ok = False
        device_ok = False
        shape_ok = False

        if dense_tensors:
            input_dtypes = {tensor.dtype for tensor in (*A, *B)}
            input_dtype = next(iter(input_dtypes)) if len(input_dtypes) == 1 else None
            dtype_ok = (
                input_dtype
                in {
                    torch.float16,
                    torch.bfloat16,
                    torch.float32,
                }
                and out_dtype == input_dtype
            )
            device_ok = len({tensor.device for tensor in (*A, *B)}) == 1

            if native_mode == "m_split":
                shape_ok = (
                    len({int(tensor.shape[1]) for tensor in B}) == 1
                    and len({shape[1] for shape in output_shapes}) == 1
                )
            elif native_mode == "k_split":
                # K-split packs both operands, so every group must produce the
                # same [M, N] shape.
                shape_ok = len(set(output_shapes)) == 1

        has_bias = any(bias_flags)
        epilogue_ok = not any(gelu_flags) and (
            not has_bias or (native_mode == "m_split" and not grad and all(bias_flags))
        )

        use_native = (
            1 < num_gemms <= 128
            and native_mode is not None
            and dense_tensors
            and dtype_ok
            and device_ok
            and shape_ok
            and epilogue_ok
        )

        # 3. Native M-split/K-split path.
        if use_native:
            expected_splits = [int(tensor.shape[0]) for tensor in B]
            split_sizes = (
                [int(size) for size in m_splits]
                if m_splits is not None and len(m_splits) > 0
                else expected_splits
            )
            if split_sizes != expected_splits:
                raise ValueError(
                    "m_splits must equal the original B row counts: "
                    f"expected {expected_splits}, got {split_sizes}"
                )

            # No kernel work is needed for an entirely empty token batch.
            if sum(split_sizes) == 0:
                if native_mode == "k_split" and not accumulate:
                    for destination in D:
                        destination.zero_()
                return bias

            group_split = torch.tensor(
                split_sizes,
                dtype=torch.int64,
                device=B[0].device,
            )
            packed_b = torch.cat(B, dim=0)

            if native_mode == "m_split":
                # Final NPU operands: x=[cat(B)], weight=A.
                npu_weight = A
                group_type = 0
            else:
                # layout="NT" turns cat(B) into the left operand:
                #
                #   x      = [cat(B).T]  -> [M, sum(K_i)]
                #   weight = [cat(A)]    -> [sum(K_i), N]
                #
                # Both lists therefore have length 1, as required by K-split.
                npu_weight = torch.cat(A, dim=0)
                group_type = 2

            layout = ("T" if transa else "N") + ("T" if transb else "N")
            use_forward_bias = native_mode == "m_split" and not grad and all(bias_flags)

            packed_output = _get_tenpu_gemm().general_grouped_gemm(
                npu_weight,
                packed_b,
                group_split,
                layout=layout,
                use_bias=use_forward_bias,
                biases=bias if use_forward_bias else None,
                group_type=group_type,
                group_list_type=1,
                split_item=3,
                out_dtype=out_dtype,
            )

            if not isinstance(packed_output, torch.Tensor):
                raise TypeError(
                    "general_grouped_gemm must return one Tensor "
                    f"for split_item=3, got {type(packed_output)}"
                )

            packed_shape = (
                sum(shape[0] for shape in output_shapes),
                output_shapes[0][1],
            )
            packed_numel = packed_shape[0] * packed_shape[1]
            if packed_output.numel() != packed_numel:
                raise RuntimeError(
                    "Unexpected grouped GEMM output: "
                    f"expected {packed_numel} elements, "
                    f"got shape={tuple(packed_output.shape)}"
                )

            # M-split is already 2D. K-split [G, M, N] is flattened to TE's
            # packed [G*M, N] representation.
            packed_output = packed_output.reshape(packed_shape)

            if single_output:
                outputs = [packed_output]
            else:
                outputs = torch.split(
                    packed_output,
                    [shape[0] for shape in output_shapes],
                    dim=0,
                )

            for destination, source in zip(D, outputs):
                source = source.to(destination.dtype)
                if accumulate:
                    destination.add_(source)
                else:
                    destination.copy_(source)

            return bias

        # 4. Correctness fallback.
        output_offset = 0
        for index in range(num_gemms):
            if single_output:
                rows = output_shapes[index][0]
                destination = D[0][output_offset : output_offset + rows]
                output_offset += rows
            else:
                destination = D[index]

            if workspace:
                gemm_workspace = workspace[min(index, len(workspace) - 1)]
            else:
                gemm_workspace = torch.empty(
                    0,
                    dtype=torch.uint8,
                    device=B[index].device,
                )

            _, bias_grad, _, _ = self.generic_gemm(
                A=A[index],
                transA=transa,
                B=B[index],
                transB=transb,
                D=destination,
                quantizer=None,
                output_dtype=D_type,
                bias=bias[index] if bias_flags[index] else None,
                bias_type=bias_type,
                gelu=gelu_flags[index],
                gelu_in=(pre_gelu_out[index] if gelu_flags[index] else None),
                grad=grad,
                workspace=gemm_workspace,
                workspace_size=workspaceSizes,
                accumulate=accumulate,
                use_split_accumulator=use_split_accumulator,
            )

            if grad and bias_flags[index] and bias_grad is not None:
                bias_grad = bias_grad.to(bias[index].dtype)
                if accumulate:
                    bias[index].add_(bias_grad)
                else:
                    bias[index].copy_(bias_grad)

        _ = math_sm_count  # CUDA-only tuning knob.
        return bias

    # ===================== Dense GroupedTensor GEMM adaptation =====================

    def get_grouped_gemm_setup_workspace_size(self, num_tensors: int) -> int:
        """Return the NPU setup-workspace size for grouped-tensor GEMM.

        CUDA uses this buffer to materialize cuBLASLt pointer arrays. Ascend's
        grouped-matmul operators consume packed tensors and a group-list tensor,
        so no corresponding setup workspace is required.
        """

        if num_tensors < 0:
            raise ValueError(f"num_tensors must be non-negative, got {num_tensors}")
        return 0

    def te_general_grouped_gemm_for_grouped_tensor(
        self,
        A: Any,
        transa: bool,
        B: Any,
        transb: bool,
        D: Any,
        bias: Optional[Any],
        bias_scale: Optional[torch.Tensor],
        alpha: Optional[torch.Tensor],
        beta: Optional[torch.Tensor],
        workspace_setup: torch.Tensor,
        workspace_cublas: torch.Tensor,
        use_split_accumulator: bool,
        math_sm_count: int,
    ) -> Any:
        """Run dense TE-FL GroupedTensor GEMM with native Ascend operators.

        For each group, this implements the TE-FL contract

            D[i] = alpha[i] * op(B[i]) @ op(A[i]) + beta[i] * D[i]

        followed by the optional grouped bias addition. TN and NN use
        ``torch_npu.npu_grouped_matmul``. NT (weight gradient) uses
        ``torch_npu.npu_grouped_matmul_add_`` with a temporary destination so
        arbitrary alpha/beta values retain the TE-FL meaning.

        Only dense GroupedTensors (``quantizer is None``) are accepted. The
        quantizer fields are validated but never changed by this backend.
        With alpha=beta=None, the operation uses alpha=1 and beta=0.
        An output without storage adopts the native result in this mode.
        """

        del workspace_setup, workspace_cublas, use_split_accumulator, math_sm_count

        layout = ("T" if transa else "N") + ("T" if transb else "N")
        if layout not in ("TN", "NN", "NT"):
            raise NotImplementedError(
                f"NPU grouped-tensor GEMM supports layouts TN, NN, and NT; got {layout}"
            )

        grouped_tensors = {"A": A, "B": B, "D": D}
        if bias is not None:
            grouped_tensors["bias"] = bias

        num_tensors = getattr(A, "num_tensors", None)
        if not isinstance(num_tensors, int) or num_tensors <= 0:
            raise ValueError("NPU grouped-tensor GEMM requires a positive integer A.num_tensors")
        if num_tensors > 128:
            raise ValueError(
                f"torch_npu.npu_grouped_matmul supports at most 128 groups, got {num_tensors}"
            )

        allocate_output = D.rowwise_data is None
        identity_epilogue = alpha is None and beta is None
        if allocate_output and not identity_epilogue:
            raise ValueError("An output without storage requires alpha=beta=None")

        rowwise_data: dict[str, torch.Tensor] = {}
        logical_shapes: dict[str, Tuple[int, int]] = {}
        for name, grouped_tensor in grouped_tensors.items():
            if getattr(grouped_tensor, "num_tensors", None) != num_tensors:
                raise ValueError(
                    "A, B, D, and bias must contain the same number of groups: "
                    f"A has {num_tensors}, {name} has "
                    f"{getattr(grouped_tensor, 'num_tensors', None)}"
                )
            if not hasattr(grouped_tensor, "quantizer"):
                raise TypeError(f"{name} must be a TE-FL GroupedTensor")
            if grouped_tensor.quantizer is not None:
                raise NotImplementedError(
                    "NPU te_general_grouped_gemm_for_grouped_tensor currently "
                    f"supports quantizer=None only; {name}.quantizer is set"
                )

            data = getattr(grouped_tensor, "rowwise_data", None)
            if name == "D" and allocate_output:
                data = rowwise_data["A"].new_empty(0, dtype=grouped_tensor.fake_dtype)
            if not isinstance(data, torch.Tensor):
                raise TypeError(f"{name}.rowwise_data must be a torch.Tensor")
            if data.device.type != "npu":
                raise ValueError(f"{name}.rowwise_data must be on NPU, got {data.device}")
            if not data.is_contiguous():
                raise ValueError(f"{name}.rowwise_data must be contiguous")

            logical_shape = getattr(grouped_tensor, "logical_shape", None)
            if logical_shape is None or len(logical_shape) != 2:
                raise ValueError(f"{name}.logical_shape must be two-dimensional")
            logical_shape = (int(logical_shape[0]), int(logical_shape[1]))
            if logical_shape[0] < 0 or logical_shape[1] <= 0:
                raise ValueError(f"Invalid {name}.logical_shape: {logical_shape}")
            if not (name == "D" and allocate_output) and (
                data.numel() != logical_shape[0] * logical_shape[1]
            ):
                raise ValueError(
                    f"{name}.rowwise_data has {data.numel()} elements, but "
                    f"logical_shape={logical_shape} requires "
                    f"{logical_shape[0] * logical_shape[1]}"
                )

            first_dims = getattr(grouped_tensor, "first_dims", None)
            if first_dims is not None:
                if not isinstance(first_dims, torch.Tensor):
                    raise TypeError(f"{name}.first_dims must be a torch.Tensor or None")
                if first_dims.dtype != torch.int64 or first_dims.numel() != num_tensors:
                    raise ValueError(
                        f"{name}.first_dims must be an int64 tensor with {num_tensors} elements"
                    )
                if first_dims.device != data.device:
                    raise ValueError(
                        f"{name}.first_dims and rowwise_data must be on the same device"
                    )

            rowwise_data[name] = data
            logical_shapes[name] = logical_shape

        data_device = rowwise_data["A"].device
        input_dtype = rowwise_data["A"].dtype
        supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
        if input_dtype not in supported_dtypes:
            raise TypeError(
                f"NPU dense grouped-tensor GEMM supports FP16, BF16, and FP32, got {input_dtype}"
            )
        for name in ("B", "D"):
            if rowwise_data[name].device != data_device:
                raise ValueError(f"A, B, and D must be on one NPU device; {name} differs")
            if rowwise_data[name].dtype != input_dtype:
                raise TypeError(
                    f"A, B, and D must have one dtype; A is {input_dtype}, "
                    f"{name} is {rowwise_data[name].dtype}"
                )

        if not identity_epilogue:
            for name, coefficient in (("alpha", alpha), ("beta", beta)):
                if not isinstance(coefficient, torch.Tensor):
                    raise TypeError(f"{name} must be a torch.Tensor")
                if coefficient.device != data_device:
                    raise ValueError(f"{name} must be on {data_device}, got {coefficient.device}")
                if coefficient.dtype != torch.float32:
                    raise TypeError(f"{name} must have dtype torch.float32")
                if coefficient.numel() not in (1, num_tensors):
                    raise ValueError(
                        f"{name} must contain 1 or {num_tensors} values, got {coefficient.numel()}"
                    )
            if alpha.numel() != beta.numel():
                raise ValueError("alpha and beta must contain the same number of values")

        def require_uniform_first_dim(name: str) -> int:
            grouped_tensor = grouped_tensors[name]
            if getattr(grouped_tensor, "first_dims", None) is not None:
                raise ValueError(f"{name} must have a uniform first dimension for layout {layout}")
            total_rows = logical_shapes[name][0]
            if total_rows % num_tensors != 0:
                raise ValueError(
                    f"{name}.logical_shape[0]={total_rows} is not divisible by "
                    f"num_tensors={num_tensors}"
                )
            return total_rows // num_tensors

        def group_sizes(name: str) -> torch.Tensor:
            grouped_tensor = grouped_tensors[name]
            first_dims = getattr(grouped_tensor, "first_dims", None)
            if first_dims is not None:
                return first_dims
            common_first_dim = require_uniform_first_dim(name)
            return torch.full(
                (num_tensors,),
                common_first_dim,
                dtype=torch.int64,
                device=data_device,
            )

        a_rows, a_cols = logical_shapes["A"]
        b_rows, b_cols = logical_shapes["B"]
        d_rows, d_cols = logical_shapes["D"]

        if layout == "TN":
            weight_rows = require_uniform_first_dim("A")
            if b_cols != a_cols or d_rows != b_rows or d_cols != weight_rows:
                raise ValueError(
                    "Invalid TN grouped GEMM shapes: expected B[:, K] @ "
                    "A[G, N, K].T -> D[:, N], got "
                    f"A={logical_shapes['A']}, B={logical_shapes['B']}, "
                    f"D={logical_shapes['D']}"
                )
            split_sizes = group_sizes("B")
            x = rowwise_data["B"].view(b_rows, b_cols)
            weight = (
                rowwise_data["A"]
                .view(num_tensors, weight_rows, a_cols)
                .transpose(1, 2)
                .contiguous()
            )
        elif layout == "NN":
            weight_rows = require_uniform_first_dim("A")
            if b_cols != weight_rows or d_rows != b_rows or d_cols != a_cols:
                raise ValueError(
                    "Invalid NN grouped GEMM shapes: expected B[:, N] @ "
                    "A[G, N, K] -> D[:, K], got "
                    f"A={logical_shapes['A']}, B={logical_shapes['B']}, "
                    f"D={logical_shapes['D']}"
                )
            split_sizes = group_sizes("B")
            x = rowwise_data["B"].view(b_rows, b_cols)
            weight = rowwise_data["A"].view(num_tensors, weight_rows, a_cols)
        else:
            output_rows = require_uniform_first_dim("D")
            if a_rows != b_rows or d_rows != num_tensors * output_rows:
                raise ValueError(
                    "Invalid NT grouped GEMM row dimensions: expected "
                    "B_i.T @ A_i -> D_i, got "
                    f"A={logical_shapes['A']}, B={logical_shapes['B']}, "
                    f"D={logical_shapes['D']}"
                )
            if output_rows != b_cols or d_cols != a_cols:
                raise ValueError(
                    "Invalid NT grouped GEMM inner/output dimensions: expected "
                    "B[:, N].T @ A[:, K] -> D[G, N, K], got "
                    f"A={logical_shapes['A']}, B={logical_shapes['B']}, "
                    f"D={logical_shapes['D']}"
                )
            split_sizes = group_sizes("A")
            x = rowwise_data["B"].view(b_rows, b_cols)
            weight = rowwise_data["A"].view(a_rows, a_cols)

        output_group_sizes = group_sizes("D")
        if bias_scale is not None and bias is None:
            raise ValueError("bias_scale requires bias")
        if bias is not None:
            bias_data = rowwise_data["bias"]
            if bias_data.device != data_device or bias_data.dtype != input_dtype:
                raise ValueError("bias must have the same device and dtype as A, B, and D")
            if logical_shapes["bias"] != (num_tensors, d_cols):
                raise ValueError(
                    "Grouped bias must contain one row per group with D's last "
                    f"dimension; expected {(num_tensors, d_cols)}, "
                    f"got {logical_shapes['bias']}"
                )
            if bias_scale is not None:
                if not isinstance(bias_scale, torch.Tensor):
                    raise TypeError("bias_scale must be a torch.Tensor")
                if bias_scale.device != data_device:
                    raise ValueError("bias_scale must be on the same NPU device as D")
                if bias_scale.numel() != d_rows:
                    raise ValueError(
                        f"bias_scale must contain {d_rows} values, got {bias_scale.numel()}"
                    )

        # A one-group group_list_type=1 call is rejected by some torch_npu
        # versions. A regular NPU matmul is semantically identical in that case.
        if num_tensors == 1:
            if layout == "TN":
                product = torch.matmul(x, weight[0])
            elif layout == "NN":
                product = torch.matmul(x, weight[0])
            else:
                product = torch.matmul(x.transpose(0, 1), weight)
        elif d_rows == 0 or (layout == "NT" and a_rows == 0):
            product = torch.zeros((d_rows, d_cols), dtype=input_dtype, device=data_device)
        else:
            torch_npu = _get_torch_npu()
            if layout in ("TN", "NN"):
                product = torch_npu.npu_grouped_matmul(
                    [x],
                    [weight],
                    group_list=split_sizes,
                    output_dtype=rowwise_data["D"].dtype,
                    group_type=0,
                    group_list_type=1,
                    split_item=3,
                )[0]
            else:
                # aclnnGroupedMatmulAdd requires an FP32 accumulation target
                # for dense BF16/FP16 inputs on the tested Ascend stack.
                product = torch.zeros(
                    (num_tensors, b_cols, a_cols),
                    dtype=torch.float32,
                    device=data_device,
                )
                torch_npu.npu_grouped_matmul_add_(
                    product,
                    x,
                    weight,
                    torch.cumsum(split_sizes, dim=0),
                )

        if product.numel() != d_rows * d_cols:
            raise RuntimeError(
                "Unexpected NPU grouped GEMM output size: expected "
                f"{d_rows * d_cols} elements, got {product.numel()}"
            )

        product_2d = product.reshape(d_rows, d_cols)
        if allocate_output:
            destination_2d = product_2d.to(input_dtype)
        else:
            destination_2d = rowwise_data["D"].view(d_rows, d_cols)

        def expand_group_values(values: torch.Tensor) -> torch.Tensor:
            if values.numel() == 1:
                return values.reshape(())
            return torch.repeat_interleave(
                values,
                output_group_sizes,
                output_size=d_rows,
            ).view(d_rows, 1)

        # Explicit alpha/beta scaling and accumulation are performed in FP32.
        if identity_epilogue:
            if not allocate_output:
                destination_2d.copy_(product_2d)
        else:
            expanded_beta = expand_group_values(beta)
            old_destination = torch.where(expanded_beta == 0, 0.0, destination_2d.float())
            combined = product_2d.float() * expand_group_values(alpha)
            combined = combined + old_destination * expanded_beta
            destination_2d.copy_(combined.to(destination_2d.dtype))

        if bias is not None:
            bias_2d = bias_data.view(num_tensors, d_cols).float()
            expanded_bias = torch.repeat_interleave(
                bias_2d,
                output_group_sizes,
                dim=0,
                output_size=d_rows,
            )
            if bias_scale is not None:
                expanded_bias = expanded_bias * bias_scale.view(d_rows, 1).float()
            destination_2d.copy_((destination_2d.float() + expanded_bias).to(input_dtype))

        if allocate_output:
            D.rowwise_data = destination_2d.reshape(-1)
        return D


def _tiles(rows, width, channels):
    step = max(1, (32 << 20) // (4 * max(1, width) * max(1, channels)))
    for start in range(0, rows, step):
        yield slice(start, min(rows, start + step))


def _checkpoint(fn, *args):
    if torch.is_grad_enabled() and any(t.requires_grad for t in args if torch.is_tensor(t)):
        return checkpoint(fn, *args, use_reentrant=False, preserve_rng_state=False)
    return fn(*args)


def _gather(keys, indices):
    return keys.index_select(0, indices.clamp_min(0).long().flatten()).reshape(
        *indices.shape, keys.shape[-1]
    )


def _index_scores(q, keys, weights, scale):
    dots = torch.bmm(q.float(), keys.transpose(1, 2)).relu()
    return (dots * weights.reshape(q.shape[0], -1, 1).float()).sum(1) * scale


def _doc_indices(starts, lengths, width, capacity):
    columns = torch.arange(width, device=starts.device)
    indices = starts[:, None] + columns
    return indices.masked_fill((columns >= lengths[:, None]) | (indices >= capacity), -1)


@torch.no_grad()
def packed_csa_indexer_topk(q, k, weights, starts, lengths, max_keys, topk, scale, *, document_layout=None):
    """Select document-relative compressed key indices with the supplied causal lengths."""
    if _native_enabled(q.device, document_layout):
        result = _native_packed_csa_indexer(q, k, weights, topk, scale, document_layout)
        if result is not None:
            return result.masked_fill((result < 0) | (result >= lengths[:, None]), -1)
    width = min(max_keys, k.shape[0])
    result = torch.full((q.shape[0], topk), -1, device=q.device, dtype=torch.int32)
    if width:
        keys = k.float()
        scaled_weights = (weights.float() * scale).to(weights.dtype)
        for rows in _tiles(q.shape[0], width, max(k.shape[-1], q.shape[1])):
            indices = _doc_indices(starts[rows], lengths[rows], width, k.shape[0])
            scores = _index_scores(q[rows], _gather(keys, indices), scaled_weights[rows], 1.0)
            values, selected = scores.masked_fill(indices < 0, -torch.inf).topk(min(topk, width))
            result[rows, : selected.shape[1]] = selected.masked_fill(~values.isfinite(), -1).int()
    return result


def _packed_attention_reference(q, kv, sink, indices, scale):
    selected = _gather(kv, indices)
    scores = torch.bmm(q.float(), selected.transpose(1, 2)) * scale
    scores = scores.masked_fill(indices[:, None, :] < 0, -torch.inf)
    logits = torch.cat((scores, sink.float().view(1, -1, 1).expand(*scores.shape[:2], 1)), dim=-1)
    probs = torch.softmax(logits, dim=-1)[..., :-1]
    return torch.bmm(probs, selected).to(q.dtype).flatten(1), logits


def packed_csa_attention(q, kv, sink, indices, scale, *, document_layout=None):
    """Return packed outputs, retaining gradients for shared KV and the sink."""
    if _native_enabled(q.device, document_layout):
        result = _native_packed_csa_attention(q, kv, sink, scale, document_layout)
        if result is not None:
            return result[0]
    kv = kv.float()

    def output(q_part, kv, sink, ids):
        return _packed_attention_reference(q_part, kv, sink, ids, scale)[0]

    return torch.cat(
        [
            _checkpoint(output, q[rows], kv, sink, indices[rows])
            for rows in _tiles(q.shape[0], indices.shape[1], max(kv.shape[-1], q.shape[1]))
        ]
    )


def packed_csa_attention_with_loss(
    q,
    kv,
    sink,
    indices,
    scale,
    iq,
    ik,
    weights,
    compressed_kv,
    loss_keys,
    window,
    index_scale,
    padding,
    *,
    document_layout=None,
):
    """Return packed outputs and the sum of KL divergences on valid query rows."""
    if _native_enabled(q.device, document_layout):
        result = _native_packed_csa_attention(
            q, kv, sink, scale, document_layout, (iq, ik, weights, index_scale)
        )
        if result is not None:
            return result
    sparse = torch.is_tensor(loss_keys)
    width = loss_keys.shape[-1] if sparse else min(loss_keys[2], ik.shape[0])
    kv, ik, compressed_kv = kv.float(), ik.float(), compressed_kv.float()
    if sparse:
        weights = (weights.float() * index_scale).to(weights.dtype)
        index_scale = 1.0

    def forward_chunk(q, kv, sink, ids, iq, ik, weights, compressed_kv, locations, lengths, padded):
        keys = locations if sparse else _doc_indices(locations, lengths, width, ik.shape[0])
        if padded is not None:
            keys = keys.masked_fill(padded[:, None], -1)
        out, logits = _packed_attention_reference(q, kv, sink, ids, scale)
        valid = keys >= 0
        if not width:
            return out, (iq.sum() + ik.sum() + weights.sum()) * 0.0
        with torch.no_grad():
            if sparse:
                mass = logits.softmax(-1)[..., :width].sum(1)
            else:
                teacher = torch.bmm(q.float(), _gather(compressed_kv, keys).transpose(1, 2)) * scale
                teacher = teacher.masked_fill(~valid[:, None, :], -torch.inf)
                full = torch.cat((teacher, logits[..., -(window + 1) :]), dim=-1)
                mass = full.softmax(-1)[..., :width].sum(1)
            mass = mass.masked_fill(~valid, 0)
            total = mass.sum(-1, keepdim=True)
            row_valid = total > (1e-10 if sparse else torch.finfo(mass.dtype).tiny)
            target = mass / torch.where(row_valid, total, 1.0)
        score = _index_scores(iq, _gather(ik, keys), weights, index_scale)
        score = score.masked_fill(~valid, -torch.inf)
        row_valid = row_valid & score.amax(-1, keepdim=True).isfinite()
        score = torch.where(row_valid, score, 0.0)
        target = torch.where(row_valid, target, 0.0)
        log_probs = score.log_softmax(-1).masked_fill(~valid, 0.0)
        tiny = torch.finfo(target.dtype).tiny
        forward_log_probs = log_probs.clamp_min(math.log(tiny)) if sparse else log_probs
        loss = (target * (target.clamp_min(tiny).log() - forward_log_probs)).sum()

        grad_target = target if sparse else mass / (total + 1e-10)
        grad_target = torch.where(row_valid & valid, grad_target.clamp_min(math.exp(-100)), 0.0)
        surrogate = -(grad_target * log_probs.clamp_min(-100.0)).sum()
        return out, loss.detach() + (surrogate - surrogate.detach())

    outputs, losses = [], []
    for rows in _tiles(
        q.shape[0],
        max(width, indices.shape[1]),
        max(q.shape[1], kv.shape[-1], iq.shape[1], ik.shape[-1]),
    ):
        out, loss = _checkpoint(
            forward_chunk,
            q[rows],
            kv,
            sink,
            indices[rows],
            iq[rows],
            ik,
            weights[rows],
            compressed_kv,
            loss_keys[rows] if sparse else loss_keys[0][rows],
            None if sparse else loss_keys[1][rows],
            None if padding is None else padding[rows],
        )
        outputs.append(out)
        losses.append(loss)
    return torch.cat(outputs), torch.stack(losses).sum()


def native_packed_csa_enabled():
    return os.getenv("NVTE_NPU_NATIVE_PACKED_CSA") == "1"


def validate_packed_csa_backend(device, *, has_indexer, use_loss, sparse_loss, needs_grad, fused_rope):
    _validate_packed_csa_ops(
        get_default_manager(), device, native_packed_csa_enabled(),
        has_indexer, use_loss, sparse_loss, needs_grad, fused_rope,
    )


@lru_cache(maxsize=64)
def _validate_packed_csa_ops(
    manager, device, native, has_indexer, use_loss, sparse_loss, needs_grad, fused_rope,
):
    ops = ["packed_csa_attention_with_loss" if use_loss else "packed_csa_attention"]
    if has_indexer:
        ops.extend(("packed_csa_indexer_topk", "hadamard_transform"))
    if fused_rope:
        ops.append("mla_interleaved_rope")
    if native:
        if not has_mla_ops():
            raise RuntimeError("NVTE_NPU_NATIVE_PACKED_CSA=1 requires cann_ops_transformer.")
        import cann_ops_transformer

        native_ops = []
        if has_indexer:
            native_ops.extend(("lightning_indexer_metadata", "lightning_indexer"))
        if not use_loss or sparse_loss:
            native_ops.extend(("sparse_flash_mla_metadata", "sparse_flash_mla"))
            if needs_grad:
                native_ops.append("sparse_flash_mla_grad")
                if _needs_mla_grad_metadata(device):
                    native_ops.append("sparse_flash_mla_grad_metadata")
            if sparse_loss:
                native_ops.extend((
                    "sparse_lightning_indexer_kl_loss_grad_metadata",
                    "sparse_lightning_indexer_kl_loss_grad",
                ))
        for name in native_ops:
            if not callable(getattr(cann_ops_transformer, name, None)):
                raise RuntimeError(f"NVTE_NPU_NATIVE_PACKED_CSA=1 requires cann_ops_transformer.{name}.")
    for name in ops:
        manager.resolve(name)


@lru_cache(maxsize=None)
def _needs_mla_grad_metadata(device):
    return "Ascend950" in torch.npu.get_device_name(device)


def _native_enabled(device, layout):
    if device.type != "npu" or layout is None or not native_packed_csa_enabled():
        return False
    if not has_mla_ops():
        raise RuntimeError("NVTE_NPU_NATIVE_PACKED_CSA=1 requires cann_ops_transformer.")
    return True


def _native_packed_csa_indexer(q, k, weights, topk, scale, layout):
    cu_q, cu_k, offsets, ratio = layout
    if (
        torch.npu.is_current_stream_capturing()
        or not 1 <= ratio <= 128
        or q.dtype not in (torch.bfloat16, torch.float16)
        or q.shape[-1] != 128
        or q.shape[1] > 64
        or weights.dtype not in (q.dtype, torch.float32)
        or k.dtype != q.dtype
        or not (1 <= topk <= 2048 or topk in (3072, 4096, 5120, 6144, 7168, 8192))
    ):
        return None
    if offsets is None:
        offsets = torch.zeros_like(cu_q[:-1])
    spans = torch.stack((cu_q[:-1], cu_q[1:], cu_k[:-1], cu_k[1:], offsets)).T.tolist()
    if any(
        (offset + qe - qs) // ratio > ke - ks
        for qs, qe, ks, ke, offset in spans if qe > qs and ke > ks
    ):
        return None
    scaled = (weights.float() * scale).to(weights.dtype)
    return _batched_packed_indexer(q, k, scaled, topk, ratio, spans)


def _row_selection(spans, device):
    if all(left[1] == right[0] for left, right in zip(spans, spans[1:])):
        return slice(spans[0][0], spans[-1][1])
    indices = []
    for start, end in spans:
        indices.extend(range(start, end))
    return torch.tensor(indices, dtype=torch.long, device=device)


def _batched_packed_indexer(q, k, weights, topk, ratio, spans):
    """Run right-aligned compressed causal top-k on all active documents in this CP shard."""
    q_spans, k_spans, residuals = [], [], []
    for qs, qe, ks, ke, offset in spans:
        count, residual = divmod(offset + qe - qs, ratio)
        if qe > qs and ke > ks and count:
            q_spans.append((qs, qe))
            k_spans.append((ks, ks + count))
            residuals.append(residual)
    if not q_spans:
        return q.new_full((q.size(0), topk), -1, dtype=torch.int32)

    import cann_ops_transformer

    q_rows = _row_selection(q_spans, q.device)
    k_rows = _row_selection(k_spans, k.device)
    options = dict(
        cu_seqlens_q=_prefix(q_spans, q.device),
        cu_seqlens_k=_prefix(k_spans, k.device),
        layout_q="TND",
        layout_k="TND",
        mask_mode=3,
        cmp_ratio=ratio,
    )
    if ratio > 1:
        options["cmp_residual_k"] = torch.tensor(residuals, dtype=torch.int32, device=q.device)
    metadata = cann_ops_transformer.lightning_indexer_metadata(
        q.size(1), 1, q.size(2), topk,
        batch_size=len(q_spans), max_seqlen_q=max(b - a for a, b in q_spans),
        max_seqlen_k=max(b - a for a, b in k_spans), **options,
    )
    selected, _ = cann_ops_transformer.lightning_indexer(
        q[q_rows].contiguous(), k[k_rows, None].contiguous(),
        weights[q_rows].reshape(-1, q.size(1)).float().contiguous(), topk,
        metadata=metadata, **options,
    )
    selected = selected[:, 0]
    if selected.size(0) == q.size(0):
        return selected
    out = q.new_full((q.size(0), topk), -1, dtype=torch.int32)
    out[q_rows] = selected
    return out


@lru_cache(None)
def has_mla_ops():
    return find_spec("cann_ops_transformer") is not None


class _PackedCSAAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, raw, compressed, sink, ids, options, lengths, scale, teacher):
        import cann_ops_transformer

        inputs = dict(
            ori_kv=raw,
            cmp_kv=compressed,
            cmp_sparse_indices=ids,
            sinks=sink,
            softmax_scale=scale,
            **options,
        )
        meta = cann_ops_transformer.sparse_flash_mla_metadata(
            q.size(1), 1, q.size(2), **lengths, **options
        )
        out, lse = cann_ops_transformer.sparse_flash_mla(
            q, metadata=meta, return_softmax_lse=True, **inputs
        )
        grad_metadata = None
        if teacher and _needs_mla_grad_metadata(q.device):
            grad_metadata = cann_ops_transformer.sparse_flash_mla_grad_metadata(
                q.size(1), 1, q.size(2), **lengths, **options
            )
        mass = None
        if teacher:
            *_, mass = cann_ops_transformer.sparse_flash_mla_grad(
                q, torch.zeros_like(q), out, lse, metadata=grad_metadata, **inputs
            )
            ctx.mark_non_differentiable(mass)
        ctx.save_for_backward(q, raw, compressed, sink, ids, out, lse, grad_metadata)
        ctx.lengths = lengths
        ctx.options = options
        ctx.scale = scale
        return out, mass

    @staticmethod
    def backward(ctx, dout, _):
        import cann_ops_transformer

        q, raw, compressed, sink, ids, out, lse, grad_metadata = ctx.saved_tensors
        if grad_metadata is None and _needs_mla_grad_metadata(q.device):
            grad_metadata = cann_ops_transformer.sparse_flash_mla_grad_metadata(
                q.size(1), 1, q.size(2), **ctx.lengths, **ctx.options
            )
        dq, dk, dc, ds, *_ = cann_ops_transformer.sparse_flash_mla_grad(
            q,
            dout.contiguous(),
            out,
            lse,
            ori_kv=raw,
            cmp_kv=compressed,
            cmp_sparse_indices=ids,
            sinks=sink,
            softmax_scale=ctx.scale,
            metadata=grad_metadata,
            **ctx.options,
        )
        return dq, dk, dc if compressed is not None else None, ds, None, None, None, None, None


class _PackedCSAIndexerLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, iq, ik, scaled, ids, mass, options, lengths, heads):
        import cann_ops_transformer

        sums = mass.sum(-1, keepdim=True)
        active = sums * heads > 1e-10
        target = torch.where(active, mass / torch.where(active, sums, 1.0), 0.0)
        meta = cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad_metadata(
            iq.size(1),
            1,
            iq.size(-1),
            **options,
            **lengths,
        )
        dq, dk, dw, prob = cann_ops_transformer.sparse_lightning_indexer_kl_loss_grad(
            iq,
            ik,
            scaled,
            ids,
            target,
            metadata=meta,
            **options,
        )
        tiny = torch.finfo(target.dtype).tiny
        loss = (target * (target.clamp_min(tiny).log() - prob.clamp_min(tiny).log())).sum()
        unsafe = ((ids >= 0) & active & (prob < tiny)).any()
        ctx.mark_non_differentiable(unsafe)
        ctx.save_for_backward(dq, dk, dw)
        return loss, unsafe

    @staticmethod
    def backward(ctx, dloss, _):
        dq, dk, dw = ctx.saved_tensors
        return dq * dloss, dk * dloss, dw * dloss, None, None, None, None, None


def packed_csa_scatter_rows_(output, rows, values):
    """Write disjoint physical rows of a packed attention output in place."""
    scatter = getattr(_get_torch_npu(), "npu_scatter_nd_update_", None)
    if scatter is None:
        output[rows] = values
        return output
    return scatter(output, rows.unsqueeze(-1), values)


class _AssemblePackedRows(torch.autograd.Function):
    """Restore disjoint document groups to their physical rows; leave padding zero."""

    @staticmethod
    def forward(ctx, num_rows, selections, *parts):
        output = parts[0].new_zeros((num_rows, *parts[0].shape[1:]))
        ctx.slices = tuple(rows if isinstance(rows, slice) else None for rows in selections)
        ctx.save_for_backward(*(rows if torch.is_tensor(rows) else None for rows in selections))
        for rows, part in zip(selections, parts):
            if isinstance(rows, slice):
                output[rows].copy_(part)
            else:
                packed_csa_scatter_rows_(output, rows, part)
        return output

    @staticmethod
    def backward(ctx, grad):
        return None, None, *(
            grad[span if span is not None else indices]
            for span, indices in zip(ctx.slices, ctx.saved_tensors)
        )


def _prefix(spans, device):
    sizes = [end - start for start, end in spans]
    return torch.tensor([0, *sizes], device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)


class _PaddingOnlyAttention(torch.autograd.Function):
    """Zero local queries still need a dKV edge to the CP gather backward."""

    @staticmethod
    def forward(ctx, q, kv, sink):
        # Retain only metadata, not the full gathered KV or the query activations.
        ctx.specs = tuple((t.shape, t.dtype) for t in (q, kv, sink))
        return q.new_zeros((q.size(0), q.size(1) * q.size(2)))

    @staticmethod
    def backward(ctx, grad_output):
        return tuple(
            grad_output.new_zeros(shape, dtype=dtype) if needed else None
            for (shape, dtype), needed in zip(ctx.specs, ctx.needs_input_grad)
        )


def _native_packed_csa_attention(q, kv, sink, scale, layout, indexer_inputs=None):
    segments, compressed_base, window, ratio, mapping, topk = layout
    if (
        torch.npu.is_current_stream_capturing()
        or q.dtype not in (torch.bfloat16, torch.float16)
        or kv.dtype != q.dtype
        or sink.dtype != torch.float32
        or q.size(-1) != 512
        or q.size(1) not in (1, 2, 4, 8, 16, 32, 64, 128)
        or window != 128
        or ratio not in (0, 1, 4, 128)
        or (ratio == 4 and (topk is None or topk.size(-1) not in (512, 1024)))
        or (ratio == 128 and topk is not None)
    ):
        return None
    if indexer_inputs is not None:
        iq, ik, weights, index_scale = indexer_inputs
        if (
            ratio != 4
            or iq.dtype not in (torch.bfloat16, torch.float16)
            or ik.dtype != iq.dtype
            or iq.size(1) not in (8, 16, 32, 64)
            or iq.size(-1) != 128
        ):
            return None
    groups = {False: [], True: []}
    for qs, qe, ks, ke, cs, ce, residual in segments.tolist():
        if qs == qe:
            continue
        if ks < 0 or (indexer_inputs is not None and ce > cs and qe - qs > 8192):
            return None
        groups[ce > cs].append(((qs, qe), (ks, ke), (cs, ce), residual))
    if any(len(group) > 256 for group in groups.values()):
        return None

    device = q.device
    selections, parts = [], []
    loss = None
    if indexer_inputs is not None:
        loss = sum(t.flatten()[:0].sum(dtype=torch.float32) for t in (iq, ik, weights))
    if not any(groups.values()):
        # All query spans are empty. Keep the zero loss above connected to the
        # indexer K gather, and skip both the MLA kernels and reference tiling.
        return _PaddingOnlyAttention.apply(q, kv, sink), loss

    for has_cmp, docs in groups.items():
        if not docs:
            continue
        qr, kr, cr, residual = zip(*docs)
        rows = _row_selection(qr, device)
        qc, raw_cu = _prefix(qr, device), _prefix(kr, device)
        query = q[rows].contiguous()
        raw = kv[_row_selection(kr, device)][:, None].contiguous()
        opts = dict(
            cu_seqlens_q=qc,
            cu_seqlens_ori_kv=raw_cu,
            cmp_ratio=ratio if has_cmp else 1,
            ori_mask_mode=4,
            cmp_mask_mode=3,
            ori_win_left=window - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="TND",
        )
        lengths = dict(
            batch_size=len(docs),
            max_seqlen_q=max(b - a for a, b in qr),
            max_seqlen_ori_kv=max(b - a for a, b in kr),
            has_ori_kv=True,
            has_cmp_kv=has_cmp,
            cmp_topk=topk.size(-1) if has_cmp and topk is not None else 0,
        )
        compressed = ids = None
        if has_cmp:
            idx = mapping[_row_selection(cr, device)].long()
            compressed = kv.index_select(0, idx + compressed_base)[:, None]
            cmp_cu = _prefix(cr, device)
            rem = torch.tensor(residual, device=device, dtype=torch.int32)
            opts.update(cu_seqlens_cmp_kv=cmp_cu, cmp_residual_kv=rem)
            lengths["max_seqlen_cmp_kv"] = max(b - a for a, b in cr)
            if topk is not None:
                ids = topk[rows][:, None].int().contiguous()
        teacher = has_cmp and indexer_inputs is not None
        out, mass = _PackedCSAAttention.apply(
            query, raw, compressed, sink, ids, opts, lengths, scale, teacher
        )
        selections.append(rows)
        parts.append(out)
        if teacher:
            scaled = (weights[rows].float() * index_scale).to(weights.dtype).float()
            kl_opts = dict(
                cu_seqlens_q=qc,
                cu_seqlens_k=cmp_cu,
                cmp_residual_k=rem,
                layout_q="TND",
                layout_k="TND",
                mask_mode=3,
                cmp_ratio=ratio,
            )
            kl_lengths = dict(
                batch_size=len(docs),
                max_seqlen_q=lengths["max_seqlen_q"],
                max_seqlen_k=lengths["max_seqlen_cmp_kv"],
                topk=ids.size(-1),
            )
            value, unsafe = _PackedCSAIndexerLoss.apply(
                iq[rows].contiguous(),
                ik.index_select(0, idx)[:, None],
                scaled,
                ids,
                mass,
                kl_opts,
                kl_lengths,
                q.size(1),
            )
            if unsafe.item():
                get_logger().warning_once(
                    "Packed CSA recomputes attention and KL with the reference path to preserve "
                    "clipped gradients after student probability underflow."
                )
                return None
            loss = loss + value
    if len(parts) == 1 and isinstance(selections[0], slice) and parts[0].size(0) == q.size(0):
        output = parts[0]
    else:
        output = _AssemblePackedRows.apply(q.size(0), selections, *parts)
    return output.flatten(1), loss
