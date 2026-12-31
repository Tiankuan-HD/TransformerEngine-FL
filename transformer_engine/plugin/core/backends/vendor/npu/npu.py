# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""NPU vendor backend for TE-FL plugin system.

Bridges Ascend NPU operations into the TE-FL unified plugin interface
by delegating to transformer_engine_npu (pip-installed from TransformerEngineNPU).
"""

from __future__ import annotations

import os
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any, List, Optional, Tuple, Union
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode

from ....manager import get_default_manager
from ....ops import DType, NVTE_Fused_Attn_Backend, TEFLBackendBase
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
        # TorchNPU's get_hccl_comm_name takes a global rank even for a subgroup.
        # The backend object, not the rank argument, selects the communicator.
        name = backend.get_hccl_comm_name(dist.get_rank())
        return name if _valid_moe_comm_name(name) else None
    if backend_name == "flagcx":
        import flagcx

        get_name = getattr(flagcx, "get_hccl_comm_name", None)
        if get_name is not None:
            name = get_name(backend, device.index)
            return name if _valid_moe_comm_name(name) else None
    return None


def _valid_moe_comm_name(name):
    """Validate the public TorchNPU communicator-name contract."""
    try:
        return (
            isinstance(name, str) and bool(name) and "\0" not in name and len(name.encode()) < 128
        )
    except UnicodeEncodeError:
        return False


def supports_moe_group(group, device):
    """Check the transport locally. Only ep_prepare may obtain the communicator."""
    return group._get_backend(device).name() in ("hccl", "flagcx") and is_moe_available()


def _dispatch_matmul(x, weight, name, peers, send, recv, *, transpose=False, save_input=True):
    """Dispatch compact rows to experts for FC1 or the FC2 input gradient."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        output, _, received = _get_torch_npu().npu_alltoallv_gmm(
            x,
            weight,
            name,
            peers,
            send,
            recv,
            trans_gmm_weight=transpose,
            permute_out_flag=save_input,
        )
    rows = sum(recv)
    if (
        output.shape != (rows, weight.size(1 if transpose else 2))
        or output.dtype != x.dtype
        or output.device != x.device
    ):
        raise RuntimeError("Unexpected MoE dispatch GEMM result")
    if save_input and (
        received is None
        or received.shape != (rows, x.size(1))
        or received.dtype != x.dtype
        or received.device != x.device
    ):
        raise RuntimeError("Unexpected MoE dispatch permute_out")
    return output, received if save_input else None


def _return_matmul(x, weight, name, peers, send, recv, *, transpose=False):
    """Return compact rows to their sources, reversing the count vectors once."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        output, _ = _get_torch_npu().npu_gmm_alltoallv(
            x, weight, name, peers, recv, send, trans_gmm_weight=transpose
        )
    if (
        output.shape != (sum(send), weight.size(1 if transpose else 2))
        or output.dtype != x.dtype
        or output.device != x.device
    ):
        raise RuntimeError("Unexpected MoE return GEMM result")
    return output


def _weight_gradient(grad, x, sizes, empty_experts):
    # Keep the saved payload dtype across both grouped and one-expert paths.
    with torch.autocast(device_type=grad.device.type, enabled=False):
        if sizes.numel() == 1:
            # Tensor-form group_list_type=1 rejects a one-element list on some
            # supported TorchNPU releases. Keep the [1, out, in] result layout.
            return (grad.t() @ x).unsqueeze(0)
        product = _get_torch_npu().npu_grouped_matmul(
            [grad.t()], [x], group_list=sizes, group_list_type=1, split_item=3, group_type=2
        )[0]
    if (
        product.shape != (sizes.numel(), grad.size(1), x.size(1))
        or product.device != grad.device
        or product.dtype != grad.dtype
    ):
        raise RuntimeError("Unexpected MoE weight gradient")
    # A zero-sized expert must not contribute uninitialized storage to DDP.
    for index in empty_experts:
        product[index].zero_()
    return product


def is_moe_available():
    """All five TE operations require the same MC2 pair and backward primitives."""
    try:
        extension = _get_torch_npu()
    except ImportError:
        return False
    return callable(getattr(dist, "all_to_all_single", None)) and all(
        callable(getattr(extension, name, None))
        for name in ("npu_alltoallv_gmm", "npu_gmm_alltoallv", "npu_grouped_matmul")
    )


_FLASH_REPLAY = ContextVar("npu_attention_replay", default=None)


def _replay_recording(scope, group=None):
    """Consume only the existing shared BF16 checkpoint queues on this backend."""
    if scope is None:
        return None
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    ctx, state = scope
    if (
        state is None
        or state is not ctx.recompute_ctx
        or ctx.distribute_saved_activations
        or ctx.tp_group is None
        or (group is not None and ctx.tp_group is not group)
        or FP8GlobalStateManager.is_fp8_enabled()
        or FP8GlobalStateManager.is_fp8_calibration()
        or not all(
            callable(getattr(type(state), name, None))
            for name in ("apply", "save_row", "take_row", "record_row_result")
        )
        or getattr(state, "replaying", None) is not torch.is_grad_enabled()
    ):
        return None
    return state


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

    def forward(self, *args, **kwargs):
        from transformer_engine.pytorch.distributed import _checkpoint_context

        if (
            not self.training
            or self.attention_dropout
            or self._layout_to_format(kwargs.get("qkv_layout")) != "thd"
            or kwargs.get("inference_params") is not None
            or kwargs.get("fp8", False)
            or kwargs.get("fp8_output", False)
        ):
            return super().forward(*args, **kwargs)

        replay = _FLASH_REPLAY.get()
        state = _replay_recording(_checkpoint_context.get())
        if replay is None and state is None:
            return super().forward(*args, **kwargs)
        # Honor the current policy, including changes since construction. Once
        # the selected backend consumes a checkpoint slot, retrying this call
        # through call_with_custom_impl would consume a second slot.
        if self._manager is not None:
            selected = self._manager.resolve("get_flash_attention_class")
            if selected() is not type(self):
                return super().forward(*args, **kwargs)
        if replay is None:

            def replay(kind, key, compute):
                # The recording only ever receives data, not a kernel handle.
                if state.replaying:
                    cached = state.apply(kind, key, lambda: None)
                    return compute() if cached is None else cached
                output = compute()
                return state.apply(kind, key, lambda: output)

        with _FlashReplayMode(replay):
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
        from transformer_engine import te_platform

        # Honor the backend's own completion contract, including backends that
        # internally schedule communication on a third stream.
        result = self.work.wait()
        if result is False:
            raise RuntimeError(f"{self.name} Work.wait returned False")
        current = te_platform().current_stream(self.device)
        current.wait_event(self.done)
        if self.refs is not None:
            self.refs[1].record_stream(current)
            self.refs = None
        return result


def _launch_sp_collective(inp, group, name, gather):
    from transformer_engine import te_platform

    # Allocate on the consuming stream and make any contiguous copy before the
    # dependency edge. Forward calls and existing tensor layouts remain intact.
    src = inp.contiguous()
    shape = list(src.shape)
    size = dist.get_world_size(group)
    if gather:
        shape[0] *= size
    else:
        if shape[0] % size:
            raise ValueError("Reduce-scatter needs equal leading shards")
        shape[0] //= size
    out = torch.empty(shape, dtype=src.dtype, device=src.device)
    platform = te_platform()
    main = platform.current_stream(src.device)
    side = _SP_COMM_STREAMS.get(src.device)
    if side is None:
        side = platform.Stream(device=src.device)
        _SP_COMM_STREAMS[src.device] = side
    if main == side:
        raise RuntimeError("The communication stream aliases the caller stream")
    side.wait_stream(main)
    with platform.stream(side):
        src.record_stream(side)
        out.record_stream(side)
        op = dist.all_gather_into_tensor if gather else dist.reduce_scatter_tensor
        work = op(out, src, group=group, async_op=True)
        if work is None:
            raise RuntimeError(f"{name} did not return a Work")
        done = platform.Event()
        done.record(side)
    return out, _SequenceParallelWork(work, done, src, out, name)


def _sp_gemm(left, right, left_usage, right_usage):
    return _get_tenpu_gemm().general_gemm(
        left.flatten(0, -2), right.flatten(0, -2), left_usage, right_usage, torch.bfloat16, bias=None
    )


# Only remember which group/device has run a collective. A communicator name
# or a peer's eligibility can change between two calls on the same group.
_SP_MC2_COMMS = WeakKeyDictionary()


def _sp_mc2_capable(group, device):
    from transformer_engine import te_platform

    try:
        local_size = int(os.getenv("LOCAL_WORLD_SIZE", "0"))
        return (
            local_size >= 4
            and len({rank // local_size for rank in dist.get_process_group_ranks(group)}) == 1
            and device.index == int(os.getenv("LOCAL_RANK", "-1"))
            and "910" in te_platform().get_device_name(device.index)
            and callable(getattr(_get_torch_npu(), "npu_all_gather_base_mm", None))
            and not any(os.getenv(key) for key in ("HCCL_BUFFSIZE", "HCCL_ALGO", "HCCL_DETERMINISTIC"))
        )
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        return False


def _sp_mc2_comm(group, device, enabled=True):
    """Query a live name only after a collective has initialized this group."""
    if not enabled:
        return None
    try:
        return _communicator(group, device)
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError):
        return None


def _prepare_sp_mc2(module, x, device, valid):
    """Agree on column forward (native, SP or MC²) and backward before any payload."""
    group = module.tp_group
    size = dist.get_world_size(group)
    trainable = getattr(getattr(module, "weight", None), "requires_grad", False)
    norm_weight = getattr(module, "layer_norm_weight", None)
    dgrad = torch.is_grad_enabled() and (
        getattr(x, "requires_grad", False) or getattr(norm_weight, "requires_grad", False)
    )
    wgrad = torch.is_grad_enabled() and trainable
    enabled = valid and (trainable or dgrad)
    cold = _SP_MC2_COMMS.get(group) != device
    # Short packs and other widths still need the same backward agreement.
    # Only the fused forward is restricted to these projection dimensions.
    capable = (
        enabled
        and trainable
        and module.in_features == 5120
        and module.out_features in (3584, 4120, 8704)
        and 512 <= x.shape[0] <= 16384
        and _sp_mc2_capable(group, device)
    )
    name = _sp_mc2_comm(group, device, capable and not cold)
    ready = capable and (cold or bool(name))
    flags = torch.tensor([enabled, ready, cold, dgrad, wgrad], dtype=torch.int32, device=device)
    dist.all_reduce(flags, group=group)
    enabled, ready, cold, dgrads, wgrads = flags.cpu().tolist()
    _SP_MC2_COMMS[group] = device

    # Native column backward gathers X only for dW and scatters only for dX.
    # Mixed requirements need the paired SP backward on every rank. If a peer
    # rejected SP or might not enter backward, fail together before forward AG.
    if dgrads not in (0, size) or wgrads not in (0, size):
        if enabled != size or (dgrads != size and wgrads != size):
            raise RuntimeError("Incompatible TP gradients for sequence-parallel column projection")
        return _SPProjection(None, None, None, None)
    if enabled != size or (dgrads and not wgrads):
        return None
    if ready != size:
        return _SPProjection(None, None, None, None)
    if cold:
        # Even a single lost local marker sends the whole group through the
        # same confirmation. The preceding vote has initialized FlagCX.
        name = _sp_mc2_comm(group, device)
        confirmed = torch.tensor([int(bool(name))], dtype=torch.int32, device=device)
        dist.all_reduce(confirmed, group=group)
        if confirmed.item() != size:
            name = None
    return _SPProjection(None, None, None, name)


def _sp_gather_mm(x, weight, name):
    rows, width = x.shape[0], weight.shape[0]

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
    def forward(ctx, x, weight, group, row, cached, comm):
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
            if comm is not None:
                return _sp_gather_mm(x, weight, comm)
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
        return dx, dw, None, None, None, None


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
        and weight.ndim == 2
        and weight.shape == (module.out_features, module.in_features)
        and (x.ndim == 2 or x.shape[1] == 1)
        and 0 < x.shape[0] <= 65536
        and x.shape[-1] == weight.shape[1]
        and not weight.is_inference()
        and weight.is_contiguous()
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
    # Use the original, single FC2 vote for both eligibility and cache status.
    # A missing local recording is a miss. A missing slot in a live queue is
    # an order violation. Report it on every member before any reduce-scatter.
    cached, invalid = recording.take_row(key) if recording is not None else (None, False)
    flags = torch.tensor([int(cached is not None), int(invalid)], device=device, dtype=torch.int32)
    dist.all_reduce(flags, group=group)
    hits, errors = flags.cpu().tolist()
    if errors:
        raise RuntimeError("FC2 replay order, metadata or tensor version changed")
    return cached if hits == dist.get_world_size(group) else None


def _sp_layout(module):
    """Only the model's shared parallel configuration defines the TP decision."""
    config = getattr(module, "config", None)
    return (
        getattr(config, "experimental_attention_variant", None) == "gated_delta_net"
        and not getattr(config, "num_moe_experts", None)
        and getattr(config, "tensor_model_parallel_size", None) == 4
        and getattr(config, "pipeline_model_parallel_size", None) == 4
        and getattr(config, "virtual_pipeline_model_parallel_size", None) == 2
        and getattr(config, "context_parallel_size", None) == 1
    )


def _sp_groups_valid(module):
    """Missing or stale optional group metadata is a local miss at the vote."""
    groups = getattr(module, "pg_collection", None)
    return (
        module.tp_group is getattr(groups, "tp", None)
        and module.tp_size == groups.tp.size() == 4
        and all(isinstance(getattr(groups, name, None), dist.ProcessGroup) for name in ("pp", "cp", "dp"))
        and groups.pp.size() == 4
        and groups.cp.size() == 1
        and dist.get_world_size() == groups.tp.size() * groups.pp.size() * groups.dp.size()
    )


def _sp_training(module):
    """Shared model recipe. Per-shard eligibility is checked separately."""
    config = module.config
    return (
        config.hidden_dropout == config.attention_dropout == 0.0
        and not config.fp8
        and not config.fp4
        and not config.cpu_offloading
        and not config.delay_wgrad_compute
        and not config.gradient_accumulation_fusion
        and not config.add_bias_linear
        and not config.tp_comm_overlap
    )


class _SPProjection:
    """Backend-local inputs for one dispatch. Never attach them to the module."""

    def __init__(self, recording, key, cached, comm):
        self.recording = recording
        self.key = key
        self.cached = cached
        self.comm = comm


def _prepare_sp_projection(module, x, scope, enabled, *, legacy=False):
    from transformer_engine import te_platform

    platform = te_platform()
    group = module.tp_group
    if (
        group is None
        or not module.sequence_parallel
        or module.parallel_mode not in ("column", "row")
        or dist.get_world_size(group) != 4
        or platform.is_current_stream_capturing()
        or (not legacy and (not _sp_layout(module) or not _sp_training(module)))
    ):
        return None
    backends = str(dist.get_backend_config(group)).lower().replace(" ", "").split(",")
    if "npu:flagcx" not in backends and str(dist.get_backend(group)).lower() != "flagcx":
        return None
    device = torch.device("npu", platform.current_device())
    recording = scope if legacy else _replay_recording(scope, group)
    row = module.parallel_mode == "row"
    weight = getattr(module, "weight", None)
    valid = (
        enabled
        and module.training
        and (
            legacy
            or (_sp_groups_valid(module) and module.te_quant_params is None and not module.te_return_bias)
        )
        and _supports_sp_linear(module, x, weight)
        and x.device == device
        and (not row or x.shape[0] % 4 == 0)
        and (not hasattr(module, "layer_norm_weight") or _supports_sp_rmsnorm(module, x))
    )
    if not row:
        return _prepare_sp_mc2(module, x, device, valid)
    valid = valid and weight.requires_grad
    # Identify the slot from the shared projection dimensions even on a rank
    # with a missing/unsupported parameter, disabled policy or no cached data.
    if legacy:
        fc2 = recording is not None
        replaying = fc2 and recording.replaying
    else:
        config = module.config
        fc2 = module.out_features == config.hidden_size and module.in_features * 4 == config.ffn_hidden_size
        # Both reentrant checkpoint engines rebuild the FC2 graph inside an
        # autograd task. As in torch.utils.checkpoint, a negative task ID means
        # a normal forward. Never use rank-local cache or context presence to
        # decide whether to issue the collective.
        replaying = (
            fc2 and torch.is_grad_enabled() and torch._C._current_graph_task_id() >= 0
        )
    key = cached = None
    if fc2:
        if valid:
            key = (
                id(module), id(group), weight.data_ptr(), weight._version,
                x.device, x.dtype, x.shape, x.stride(),
            )
        if replaying:
            cached = _agreed_fc2_output(recording, key, group, device)
            if not legacy and recording is not None:
                recording.record_row_result(cached)
            if cached is None:
                return None
        elif not valid and recording is not None:
            recording.save_row(None, None)
    if not valid:
        return None
    return _SPProjection(recording if fc2 else None, key, cached, None)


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

    # ===================== Attention =====================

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

    @staticmethod
    def _check_write_targets(tensors, *, read_only=()):
        """Check writes and buffers still needed by later groups without device reads."""
        spans = []
        for tensor in tensors:
            size = tensor.numel()
            if not size:
                continue
            if torch.is_grad_enabled() and tensor.requires_grad:
                base = tensor._base
                if tensor.is_leaf or (base is not None and base.is_leaf and base.requires_grad):
                    raise ValueError("Cannot write to a leaf tensor requiring gradients")
            if tensor.is_inference() and not torch.is_inference_mode_enabled():
                raise ValueError("Cannot write to an inference tensor outside inference mode")
            if not tensor.is_contiguous():
                size = 1
                for stride, dim in sorted(zip(tensor.stride(), tensor.shape)):
                    if dim > 1:
                        if stride < size:
                            raise ValueError("Output tensor has overlapping elements")
                        size += (dim - 1) * stride
            if len(tensors) == 1 and not read_only:
                return
            start = tensor.data_ptr()
            spans.append((start, start + size * tensor.element_size(), True))
        for tensor in read_only:
            if not tensor.numel():
                continue
            start = tensor.data_ptr()
            size = tensor.numel() if tensor.is_contiguous() else 1 + sum(
                (dim - 1) * stride for dim, stride in zip(tensor.shape, tensor.stride())
            )
            spans.append((start, start + size * tensor.element_size(), False))
        # Disjoint slices of a shared buffer are common. Two readers may also
        # share storage, but an overlapping writer could corrupt a later read.
        write_end = read_end = 0
        for start, end, write in sorted(spans):
            if start < write_end or (write and start < read_end):
                raise ValueError("Output buffers must not overlap other live buffers")
            if write:
                write_end = end
            else:
                read_end = max(read_end, end)

    @torch.no_grad()
    def multi_tensor_scale_tensor(
        self,
        chunk_size: int,
        noop_flag: torch.Tensor,
        tensor_lists: List[List[torch.Tensor]],
        scale: torch.Tensor,
    ) -> None:
        """Scale gradients once on device. The overflow flag reports non-finite inputs."""
        if len(tensor_lists) != 2:
            raise AssertionError("tensor_lists must contain 2 lists")

        inputs, outputs = tensor_lists

        if len(inputs) != len(outputs):
            raise AssertionError("input/output tensor counts must match")

        if not isinstance(scale, torch.Tensor) or scale.dtype != torch.float32:
            raise TypeError("scale must be an FP32 tensor")
        if not isinstance(noop_flag, torch.Tensor) or noop_flag.dtype not in (
            torch.int32, torch.float32
        ):
            raise TypeError("noop_flag must be an int32 or FP32 tensor")
        if scale.numel() != 1 or noop_flag.numel() != 1 or scale.device != noop_flag.device:
            raise ValueError("scale and noop_flag must be single elements on the same device")
        if scale.layout != torch.strided or noop_flag.layout != torch.strided:
            raise ValueError("scale and noop_flag must be dense tensors")

        valid_pairs = []
        dtypes = (torch.float32, torch.float16, torch.bfloat16)
        for i, (x, y) in enumerate(zip(inputs, outputs)):
            if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
                raise TypeError(f"Expected tensors at index {i}")
            if x.shape != y.shape or x.device != scale.device or y.device != scale.device:
                raise ValueError(f"Mismatched input/output shape or device at index {i}")
            if x.dtype not in dtypes or y.dtype not in dtypes:
                raise TypeError(f"Expected FP16, BF16 or FP32 tensors at index {i}")
            if x.layout != torch.strided or y.layout != torch.strided:
                raise ValueError(f"Expected dense tensors at index {i}")
            if x.numel():
                valid_pairs.append((x, y))

        if not valid_pairs:
            return

        self._check_write_targets([noop_flag, *(y for _, y in valid_pairs)], read_only=(scale,))
        found_inf = noop_flag.to(torch.float32)
        common_dtype = valid_pairs[0][0].dtype
        # Keep MG's in-place clipping path allocation-free for the gradients.
        # Snapshot other inputs before any output write, including cross-list aliases.
        direct = all(
            x is y and x.dtype == common_dtype and x.is_contiguous() for x, y in valid_pairs
        )
        if direct:
            grads = [y for _, y in valid_pairs]
        else:
            grads = [
                x.to(dtype=torch.float32, memory_format=torch.contiguous_format, copy=True)
                for x, _ in valid_pairs
            ]

        torch._amp_foreach_non_finite_check_and_unscale_(
            grads,
            found_inf,
            scale,
        )

        if not direct:
            for grad, (_, y) in zip(grads, valid_pairs):
                y.copy_(grad)

        if found_inf is not noop_flag:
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
        """Run the selected projection once, preserving older plugin callers."""
        if isinstance(recording, _SPProjection):
            plan = recording
        else:
            plan = _prepare_sp_projection(module, x, recording, True, legacy=True)
            if plan is None:
                return None
        row = module.parallel_mode == "row"
        weight = module.weight
        with module.prepare_forward_ctx(x) as inputs:
            if hasattr(module, "layer_norm_weight"):
                inputs, _, _ = self.rmsnorm_fwd(
                    inputs, module.layer_norm_weight, module.eps, None, None,
                    torch.bfloat16, 0, module.zero_centered_gamma,
                )
            output = _SequenceParallelLinear.apply(
                inputs, weight, module.tp_group, row, plan.cached, plan.comm
            )
            if plan.recording is not None and not plan.recording.replaying:
                expected = (x.shape[0] // 4, *x.shape[1:-1], weight.shape[0])
                reusable = (
                    not torch.is_grad_enabled() and output.shape == expected
                    and output.dtype == torch.bfloat16 and output.is_contiguous()
                )
                plan.recording.save_row(plan.key, output if reusable else None)
            return output

    # The existing registration preserves these attributes via functools.wraps.
    sequence_parallel_linear._sp_device = "npu"
    sequence_parallel_linear._sp_prepare = _prepare_sp_projection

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
    def _empty_grouped_rows(grouped_tensor):
        # TE can reserve nonzero capacity for all-zero splits. Only consult
        # existing host metadata, never materialize device splits on the host.
        shapes = getattr(grouped_tensor, "tensor_shapes", None)
        return (
            shapes is not None
            and len(shapes) == grouped_tensor.num_tensors
            and all(shape[0] == 0 for shape in shapes)
        )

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
        if min(logical_shape) < 0:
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
            if first_dims.dtype != torch.int64 or first_dims.shape != (num_tensors,):
                raise ValueError(f"{name}.first_dims must be int64 with {num_tensors} elements")
            if first_dims.device != data.device:
                raise ValueError(f"{name}.first_dims and rowwise_data must share a device")
            group_sizes = first_dims.contiguous().view(-1)
            if NPUBackend._empty_grouped_rows(grouped_tensor):
                data = data.view(-1)[:0]
                logical_shape = (0, logical_shape[1])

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
            if coefficient.dtype != torch.float32 or coefficient.layout != torch.strided:
                raise TypeError(f"{name} must be a dense FP32 tensor")
            if coefficient.numel() not in (1, num_tensors):
                raise ValueError(
                    f"{name} must contain 1 or {num_tensors} values, got {coefficient.numel()}"
                )
        if alpha.numel() != beta.numel():
            raise ValueError("alpha and beta must contain the same number of values")
        return alpha.reshape(-1), beta.reshape(-1)

    def _validate_grouped_bias(self, bias, bias_scale, num_tensors, d_shape, device, dtype):
        """Validate the whole bias epilogue before launching a GEMM or updating D."""
        if bias is None:
            if bias_scale is not None:
                raise ValueError("bias_scale requires bias")
            return None
        data, shape, _, _ = self._dense_grouped_tensor_parts(bias, "bias", num_tensors)
        rows, cols = d_shape
        if data.device != device or data.dtype != dtype or shape != (num_tensors, cols):
            raise ValueError("bias must have one row per group and match D's width, device and dtype")
        if bias_scale is not None and (
            not isinstance(bias_scale, torch.Tensor)
            or bias_scale.device != device
            or bias_scale.dtype != torch.float32
            or bias_scale.layout != torch.strided
            or bias_scale.numel() != rows
        ):
            raise ValueError(f"bias_scale must be FP32 on {device} with {rows} elements")
        return data

    @staticmethod
    def _write_packed_grouped_output(
        destination: torch.Tensor,
        product: torch.Tensor,
        group_sizes: Optional[torch.Tensor],
        alpha: Optional[torch.Tensor],
        beta: Optional[torch.Tensor],
        bias: Optional[torch.Tensor] = None,
        bias_scale: Optional[torch.Tensor] = None,
    ) -> None:
        """Finish the packed epilogue before the only write to the caller's buffer."""
        if product.numel() != destination.numel():
            raise RuntimeError(
                "Unexpected NPU grouped GEMM output size: "
                f"expected {destination.numel()} elements, got {product.numel()}"
            )
        if destination.numel() == 0:
            return
        rows = destination.shape[0]
        result = product.reshape_as(destination)

        def expand(values: torch.Tensor) -> torch.Tensor:
            if values.numel() == 1:
                return values.reshape(())
            return torch.repeat_interleave(values, group_sizes, output_size=rows).view(rows, 1)

        if alpha is not None:
            multiplier = expand(beta)
            # D may be uninitialized (including NaNs) when beta is zero.
            old = torch.where(multiplier == 0, 0.0, destination.float())
            result = result.float() * expand(alpha) + old * multiplier
        if bias is not None:
            expanded = torch.repeat_interleave(bias.float(), group_sizes, dim=0, output_size=rows)
            if bias_scale is not None:
                expanded = expanded * bias_scale.reshape(rows, 1)
            # Preserve the original rounding between the GEMM and bias addition.
            result = result.to(destination.dtype).float() + expanded
        destination.copy_(result)

    def te_general_grouped_gemm_for_discrete_in(self, *args, **kwargs):
        """Preserve the variadic TE extension ABI and bind the dense NPU arguments locally."""
        return self._grouped_gemm_for_discrete_in(*args, **kwargs)

    def _grouped_gemm_for_discrete_in(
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
        self._check_write_targets([d_data])

        alpha, beta = self._validate_dense_grouped_coefficients(
            alpha, beta, b_data.device, num_tensors
        )
        b_rows, b_cols = b_shape
        d_rows, d_cols = d_shape
        bias_data = self._validate_grouped_bias(
            bias, bias_scale, num_tensors, d_shape, d_data.device, d_data.dtype
        )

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
            if not b_data.numel() or not d_data.numel():
                product = torch.zeros_like(d_data)
            elif num_tensors == 1:
                weight = A[0].transpose(0, 1) if layout == "TN" else A[0]
                product = torch.matmul(b_data, weight)
            else:
                weights = [tensor.transpose(0, 1) for tensor in A] if layout == "TN" else A
                product = _get_torch_npu().npu_grouped_matmul(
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
            if not b_data.numel() or not d_data.numel():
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
                _get_torch_npu().npu_grouped_matmul_add_(
                    product,
                    b_data,
                    packed_a,
                    torch.cumsum(a_group_sizes, dim=0),
                )
            product = product.view(d_shape)

        self._write_packed_grouped_output(
            d_data, product, d_group_sizes, alpha, beta, bias_data, bias_scale
        )
        return D

    def te_general_grouped_gemm_for_discrete_out(self, *args, **kwargs):
        """Preserve the variadic TE extension ABI and bind the dense NPU arguments locally."""
        return self._grouped_gemm_for_discrete_out(*args, **kwargs)

    def _grouped_gemm_for_discrete_out(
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
        self._check_write_targets(D, read_only=(alpha, beta))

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
            if not b_data.numel() or expected_d_cols == 0:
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
                    packed_product = _get_torch_npu().npu_grouped_matmul(
                        [b_data],
                        [weight],
                        group_list=b_group_sizes,
                        output_dtype=output_dtype,
                        group_type=0,
                        group_list_type=1,
                        split_item=3,
                    )[0]
            if packed_product.shape != (b_rows, expected_d_cols):
                raise RuntimeError(f"Unexpected discrete-output GEMM shape: {packed_product.shape}")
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
            if not a_data.numel() or not b_data.numel():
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
                _get_torch_npu().npu_grouped_matmul_add_(
                    packed_product,
                    b_data,
                    a_data,
                    torch.cumsum(a_group_sizes, dim=0),
                )
            products = packed_product.unbind(0)

        for index, (destination, product) in enumerate(zip(D, products)):
            alpha_i = alpha[0] if alpha.numel() == 1 else alpha[index]
            beta_i = beta[0] if beta.numel() == 1 else beta[index]
            self._write_packed_grouped_output(destination, product, None, alpha_i, beta_i)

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

        device = B[0].device

        def check_tensor(tensor, name, dtype=None):
            if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
                raise TypeError(f"{name} must be a dense tensor")
            if tensor.device != device:
                raise ValueError(f"{name} must be on {device}")
            if not tensor.is_floating_point() or (dtype is not None and tensor.dtype != dtype):
                raise TypeError(f"Invalid {name} dtype: {tensor.dtype}")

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
            if isinstance(a_tensor, torch.Tensor) and isinstance(b_tensor, torch.Tensor):
                check_tensor(a_tensor, f"A[{index}]")
                check_tensor(b_tensor, f"B[{index}]", a_tensor.dtype)
            a_rows, a_cols = op_shape(a_tensor, transa)
            b_rows, b_cols = op_shape(b_tensor, transb)
            if b_cols != a_rows:
                raise ValueError(
                    f"Incompatible shapes for group {index}: "
                    f"op(B)=({b_rows}, {b_cols}), op(A)=({a_rows}, {a_cols})"
                )
            output_shapes.append((b_rows, a_cols))

        split_sizes = [int(tensor.shape[0]) for tensor in B]
        if m_splits is not None and len(m_splits) and list(m_splits) != split_sizes:
            raise ValueError(f"m_splits must equal the original B row counts: {split_sizes}")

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
                if accumulate:
                    raise ValueError("accumulate=True requires initialized output tensors")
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

        # The per-group path can write D, BGRAD and pre-GELU before reaching
        # later groups. Validate all three sets of buffers before the first write.
        for i, destination in enumerate(D):
            check_tensor(destination, f"D[{i}]", out_dtype)
        if single_output and pre_gelu_out is not None and len(pre_gelu_out) == 1:
            if has_tensor(pre_gelu_out, 0):
                if pre_gelu_out[0].shape != D[0].shape:
                    raise ValueError("Packed pre_gelu_out must match D")
                pre_gelu_out = pre_gelu_out[0].split([shape[0] for shape in output_shapes])
            else:
                pre_gelu_out = []
        for name, buffers in (("bias", bias), ("pre_gelu_out", pre_gelu_out)):
            if buffers is not None and len(buffers) not in (0, num_gemms):
                raise ValueError(f"Expected {num_gemms} {name} tensors")
        bias_flags = [has_tensor(bias, i) for i in range(num_gemms)]
        gelu_flags = [has_tensor(pre_gelu_out, i) for i in range(num_gemms)]
        empty_groups = [0 in a.shape or 0 in b.shape for a, b in zip(A, B)]
        targets = list(D)
        epilogue_inputs = []
        for i, shape in enumerate(output_shapes):
            if bias_flags[i]:
                check_tensor(bias[i], f"bias[{i}]", _to_torch_dtype(bias_type))
                width = B[i].shape[1] if grad else shape[1]
                if bias[i].shape != (width,):
                    raise ValueError(f"bias[{i}] must have shape ({width},)")
                if grad:
                    targets.append(bias[i])
                else:
                    epilogue_inputs.append(bias[i])
            if gelu_flags[i]:
                check_tensor(pre_gelu_out[i], f"pre_gelu_out[{i}]")
                if pre_gelu_out[i].shape != shape:
                    raise ValueError(f"pre_gelu_out[{i}] must have shape {shape}")
                if not grad or empty_groups[i]:
                    targets.append(pre_gelu_out[i])
                else:
                    epilogue_inputs.append(pre_gelu_out[i])

        # 2. Decide whether the official native wrapper can represent this call.
        if not transb:
            native_mode = "m_split"
        elif not transa:
            native_mode = "k_split"
        else:
            native_mode = None

        dense_tensors = all(isinstance(tensor, torch.Tensor) for tensor in (*A, *B))
        dtype_ok = False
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
            and shape_ok
            and epilogue_ok
            and not all(empty_groups)
        )
        if not use_native and dense_tensors and num_gemms > 1:
            self._check_write_targets(targets, read_only=(*A, *B, *epilogue_inputs))
        else:
            self._check_write_targets(targets)

        # 3. Native M-split/K-split path.
        if use_native:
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

            # A zero K split has a nonempty output. Some kernels leave it
            # uninitialized. Do not accumulate that storage into a gradient.
            if native_mode == "k_split" and any(empty_groups):
                products = packed_output.view(num_gemms, *output_shapes[0])
                for index, empty in enumerate(empty_groups):
                    if empty:
                        products[index].zero_()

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

            if empty_groups[index]:
                if not accumulate and destination.numel():
                    destination.zero_()
                if grad and bias_flags[index]:
                    bias[index].zero_()
                if gelu_flags[index]:
                    pre_gelu_out[index].zero_()
                continue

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
                # TE allocates fresh BGRAD buffers even when D accumulates.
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

    def te_general_grouped_gemm_for_grouped_tensor(self, *args, **kwargs):
        """Preserve the variadic TE extension ABI and bind the dense NPU arguments locally."""
        return self._grouped_gemm_for_grouped_tensor(*args, **kwargs)

    def _grouped_gemm_for_grouped_tensor(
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

        num_tensors = getattr(A, "num_tensors", None)
        if not isinstance(num_tensors, int) or num_tensors <= 0:
            raise ValueError("NPU grouped-tensor GEMM requires a positive integer A.num_tensors")
        if num_tensors > 128:
            raise ValueError(
                f"torch_npu.npu_grouped_matmul supports at most 128 groups, got {num_tensors}"
            )

        allocate_output = D.rowwise_data is None
        identity_epilogue = alpha is None and beta is None
        if allocate_output and getattr(D, "columnwise_data", None) is not None:
            raise ValueError("Cannot replace an existing columnwise output")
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

            if getattr(grouped_tensor, "last_dims", None) is not None:
                raise NotImplementedError(f"NPU grouped GEMM requires a uniform last dimension for {name}")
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
            if min(logical_shape) < 0:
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
                if first_dims.dtype != torch.int64 or first_dims.shape != (num_tensors,):
                    raise ValueError(
                        f"{name}.first_dims must be an int64 tensor with {num_tensors} elements"
                    )
                if first_dims.device != data.device:
                    raise ValueError(
                        f"{name}.first_dims and rowwise_data must be on the same device"
                    )
                if self._empty_grouped_rows(grouped_tensor):
                    data = data.view(-1)[:0]
                    logical_shape = (0, logical_shape[1])

            rowwise_data[name] = data
            logical_shapes[name] = logical_shape

        data_device = rowwise_data["A"].device
        input_dtype = rowwise_data["A"].dtype
        if not allocate_output:
            self._check_write_targets([rowwise_data["D"]])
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
            alpha, beta = self._validate_dense_grouped_coefficients(
                alpha, beta, data_device, num_tensors
            )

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
                return first_dims.contiguous()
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
            weight = rowwise_data["A"].view(num_tensors, weight_rows, a_cols).transpose(1, 2)
            from transformer_engine import te_platform

            # On 910C the grouped kernel accepts the last-two-axis transpose
            # directly. Keep the packed copy for other formats and devices.
            if not (
                allocate_output
                and input_dtype in (torch.float16, torch.bfloat16)
                and num_tensors > 1
                and te_platform().get_device_name(data_device.index).startswith(
                    ("Ascend910_93", "Ascend910C")
                )
                and _get_torch_npu().get_npu_format(rowwise_data["A"]) == 2
            ):
                weight = weight.contiguous()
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

        bias_data = self._validate_grouped_bias(
            bias, bias_scale, num_tensors, (d_rows, d_cols), data_device, input_dtype
        )
        # A scalar or identity epilogue needs no per-row expansion. In
        # particular, do not launch a fill for every dense NT weight gradient.
        output_group_sizes = None
        if bias_data is not None or (alpha is not None and alpha.numel() > 1):
            output_group_sizes = group_sizes("D")
        elif getattr(D, "first_dims", None) is None:
            require_uniform_first_dim("D")

        if not x.numel() or not weight.numel():
            product = torch.zeros((d_rows, d_cols), dtype=input_dtype, device=data_device)
        elif num_tensors == 1:
            # Some torch_npu versions reject a one-group group_list_type=1 call.
            if layout == "NT":
                product = torch.matmul(x.transpose(0, 1), weight)
            else:
                product = torch.matmul(x, weight[0])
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

        if not allocate_output or bias_data is not None:
            self._write_packed_grouped_output(
                destination_2d, product_2d, output_group_sizes, alpha, beta, bias_data, bias_scale
            )
        if allocate_output:
            if d_rows == 0 and D.logical_shape[0]:
                # Preserve the declared capacity of an all-padding output.
                D.rowwise_data = destination_2d.new_zeros(D.logical_shape[0] * d_cols)
            else:
                D.rowwise_data = destination_2d.reshape(-1)
        return D
