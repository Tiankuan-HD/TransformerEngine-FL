"""Sequence-parallel scheduling and generic checkpoint regression tests."""

import os
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

import transformer_engine as te
from transformer_engine.plugin.core.backends.vendor.npu import npu
from transformer_engine.pytorch import distributed as td
from transformer_engine.pytorch import quantization
from transformer_engine.pytorch.module import linear


def _sp_config():
    return SimpleNamespace(
        experimental_attention_variant="gated_delta_net",
        num_moe_experts=None,
        tensor_model_parallel_size=4,
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=2,
        context_parallel_size=1,
        hidden_size=8,
        ffn_hidden_size=32,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        fp8=False,
        fp4=False,
        cpu_offloading=False,
        delay_wgrad_compute=False,
        gradient_accumulation_fusion=False,
        add_bias_linear=False,
        tp_comm_overlap=False,
    )


@pytest.fixture
def checkpoint_cpu(monkeypatch):
    # Test CUDA semantics on CPU without depending on CUDA or NPU initialization.
    monkeypatch.setattr(td, "te_device_type", lambda: "cuda")
    monkeypatch.setattr(td, "_get_cuda_rng_state", lambda **kw: None)
    monkeypatch.setattr(td, "_set_cuda_rng_state", lambda *a, **kw: None)
    monkeypatch.setattr(
        td, "_get_active_autocast_contexts", lambda: (nullcontext(), nullcontext())
    )
    monkeypatch.setattr(quantization, "get_device_compute_capability", lambda: (9, 0))
    monkeypatch.setattr(quantization, "_MXFP8_SUPPORT", (False, ""))
    fp8 = td.FP8GlobalStateManager
    monkeypatch.setattr(fp8, "is_fp8_available", lambda: (True, ""))
    state = fp8.quantization_state
    monkeypatch.setattr(state, "is_first_fp8_module", True)
    queue = []
    monkeypatch.setattr(td.activation_recompute_forward, "_is_first_fp8_module", queue)
    return state, queue


@pytest.mark.parametrize("mode", ["noop", "custom", "same", "inner_fp8"])
def test_ordinary_reentrant_context_keeps_first_module_state(checkpoint_cpu, mode):
    state, queue = checkpoint_cpu
    fp8 = td.FP8GlobalStateManager
    context = nullcontext()
    kwargs = {}
    if mode != "noop":
        kwargs["context_fn"] = lambda: (
            context,
            context if mode == "same" else nullcontext(),
        )
    observations = []

    def run(inp):
        observations.append(
            (state.is_first_fp8_module, td.in_fp8_activation_recompute_phase())
        )
        if mode == "inner_fp8":
            with td.autocast(enabled=True):
                assert fp8.is_fp8_enabled()
                return inp.sin()
        return inp.sin()

    x = torch.randn(8, requires_grad=True)
    y = td.checkpoint(run, x, **kwargs)
    assert queue == [True] and not fp8.is_fp8_enabled()
    state.is_first_fp8_module = False
    y.sum().backward()
    torch.testing.assert_close(x.grad, x.cos())
    assert observations == [(True, False), (True, True)]
    assert not queue and td._checkpoint_context.get() is None


def test_no_training_metadata_or_cuda_skips_manager(monkeypatch):
    monkeypatch.setattr(linear, "tex", SimpleNamespace(_manager=Mock()))
    module = SimpleNamespace(sequence_parallel=True)
    assert linear._sequence_parallel_linear(module, None, False, False) is None
    module.pg_collection = object()
    monkeypatch.setattr(linear, "te_device_type", lambda: "cuda")
    assert linear._sequence_parallel_linear(module, None, False, False) is None
    linear.tex._manager.resolve.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_optional_dispatch_rejection_or_execution_error(monkeypatch, enabled):
    module = SimpleNamespace(sequence_parallel=True, pg_collection=object())
    prepare = Mock(return_value=object() if enabled else None)
    fn = SimpleNamespace(_sp_device="privateuseone", _sp_prepare=prepare)
    manager = Mock()
    manager.registry.get_implementations.return_value = [SimpleNamespace(fn=fn)]
    manager.resolve.return_value = fn
    if not enabled:
        manager.resolve.side_effect = RuntimeError("disabled")
    op = Mock(side_effect=RuntimeError("already dispatched"))
    monkeypatch.setattr(linear, "te_device_type", lambda: "privateuseone")
    monkeypatch.setattr(
        linear, "tex", SimpleNamespace(_manager=manager, sequence_parallel_linear=op)
    )
    if enabled:
        with pytest.raises(RuntimeError, match="already dispatched"):
            linear._sequence_parallel_linear(module, None, False, False)
        op.assert_called_once()
    else:
        assert linear._sequence_parallel_linear(module, None, False, False) is None
        op.assert_not_called()
    prepare.assert_called_once_with(module, None, None, enabled)


@pytest.mark.parametrize(
    "hits,errors,local",
    [(4, 0, "hit"), (3, 0, "hit"), (3, 0, "missing"), (0, 1, "invalid")],
)
def test_fc2_all_members_vote_once(monkeypatch, hits, errors, local):
    group = object()
    cached = torch.ones(4) if local == "hit" else None
    recording = None if local == "missing" else Mock()
    if recording is not None:
        recording.take_row.return_value = cached, local == "invalid"
    local_flags = []

    def vote(flags, **kwargs):
        assert kwargs["group"] is group
        local_flags.append(flags.tolist())
        flags.copy_(torch.tensor([hits, errors]))

    monkeypatch.setattr(npu.dist, "all_reduce", vote)
    monkeypatch.setattr(npu.dist, "get_world_size", lambda pg: 4)
    if errors:
        with pytest.raises(RuntimeError, match="FC2 replay"):
            npu._agreed_fc2_output(recording, None, group, "cpu")
    else:
        out = npu._agreed_fc2_output(recording, None, group, "cpu")
        assert out is (cached if hits == 4 else None)
    assert local_flags == [[int(cached is not None), int(local == "invalid")]]


@pytest.mark.parametrize("first_name", ["cold", None])
def test_mc2_rechecks_live_name_and_policy_on_the_real_group(monkeypatch, first_name):
    class Group:
        pass

    group = Group()
    module = SimpleNamespace(
        tp_group=group,
        weight=torch.nn.Parameter(torch.ones(1)),
        in_features=5120,
        out_features=3584,
    )
    x = torch.ones(512, 1, requires_grad=True)
    device = torch.device("cpu", 0)
    calls = []

    def vote(flags, **kwargs):
        assert kwargs["group"] is module.tp_group
        calls.append(flags.tolist())
        flags.mul_(4)

    get_name = Mock(
        side_effect=[first_name, "hot", RuntimeError("lost"), "restored", "fresh"]
    )
    monkeypatch.setattr(
        te, "TE_PLATFORM", SimpleNamespace(get_device_name=lambda i: "910")
    )
    monkeypatch.setattr(dist, "get_world_size", lambda pg: 4)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda pg: [0, 1, 2, 3])
    monkeypatch.setattr(dist, "all_reduce", vote)
    monkeypatch.setattr(npu, "_communicator", get_name)
    monkeypatch.setattr(
        npu, "_get_torch_npu", lambda: SimpleNamespace(npu_all_gather_base_mm=Mock())
    )
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "0")
    for key in ("HCCL_BUFFSIZE", "HCCL_ALGO", "HCCL_DETERMINISTIC"):
        monkeypatch.delenv(key, raising=False)

    def prepare(enabled=True):
        calls.clear()
        return npu._prepare_sp_mc2(module, x, device, enabled)

    assert prepare().comm == first_name and len(calls) == 2
    assert prepare().comm == "hot" and len(calls) == 1
    assert prepare(False) is None and len(calls) == 1
    assert prepare().comm is None and len(calls) == 1
    assert prepare().comm == "restored" and len(calls) == 1
    monkeypatch.setenv("LOCAL_RANK", "invalid")
    assert prepare().comm is None and len(calls) == 1
    monkeypatch.setenv("LOCAL_RANK", "0")
    module.tp_group = Group()
    assert prepare().comm == "fresh" and len(calls) == 2
    get_name.assert_called_with(module.tp_group, device)


def test_sp_capture_skips_device_lookup_and_vote(monkeypatch):
    platform = SimpleNamespace(
        is_current_stream_capturing=lambda: True, current_device=Mock()
    )
    monkeypatch.setattr(te, "TE_PLATFORM", platform)
    monkeypatch.setattr(dist, "get_world_size", lambda pg: 4)
    monkeypatch.setattr(
        dist, "all_reduce", Mock(side_effect=AssertionError("unexpected collective"))
    )
    module = SimpleNamespace(
        tp_group=object(), sequence_parallel=True, parallel_mode="column"
    )
    assert npu._prepare_sp_projection(module, None, None, True) is None
    platform.current_device.assert_not_called()


@pytest.mark.parametrize(
    "case",
    [
        "tp1",
        "no_sp",
        "other_model",
        "moe",
        "pp",
        "vpp",
        "cp",
        "fp8",
        "fp4",
        "overlap",
        "backend",
    ],
)
def test_non_target_projection_does_not_vote(monkeypatch, case):
    cfg = _sp_config()
    platform = SimpleNamespace(
        is_current_stream_capturing=lambda: False, current_device=Mock()
    )
    monkeypatch.setattr(te, "TE_PLATFORM", platform)
    monkeypatch.setattr(dist, "get_world_size", lambda pg: 1 if case == "tp1" else 4)
    monkeypatch.setattr(
        dist,
        "get_backend_config",
        lambda pg: "npu:hccl" if case == "backend" else "npu:flagcx",
    )
    monkeypatch.setattr(dist, "get_backend", lambda pg: "hccl")
    monkeypatch.setattr(
        dist, "all_reduce", Mock(side_effect=AssertionError("unexpected vote"))
    )
    for name, field, value in (
        ("other_model", "experimental_attention_variant", "dsv4_hybrid"),
        ("moe", "num_moe_experts", 8),
        ("pp", "pipeline_model_parallel_size", 1),
        ("vpp", "virtual_pipeline_model_parallel_size", None),
        ("cp", "context_parallel_size", 8),
        ("fp8", "fp8", "hybrid"),
        ("fp4", "fp4", True),
        ("overlap", "tp_comm_overlap", True),
    ):
        if case == name:
            setattr(cfg, field, value)
    module = SimpleNamespace(
        tp_group=object(), sequence_parallel=case != "no_sp", config=cfg, training=True
    )
    for module.parallel_mode in ("column", "row"):
        assert npu._prepare_sp_projection(module, None, None, True) is None
    platform.current_device.assert_not_called()


def test_ordinary_checkpoint_does_not_expose_an_attention_cache():
    # A public context_fn may return the same object twice and implement apply.
    # That is not sufficient to opt in to BF16 replay.
    state = SimpleNamespace(apply=Mock(), replaying=False)
    ctx = SimpleNamespace(
        tp_group=object(),
        recompute_ctx=state,
        distribute_saved_activations=False,
    )
    with td._checkpoint_scope(ctx, state):
        assert npu._replay_recording(td._checkpoint_context.get()) is None
        assert not hasattr(ctx, "reusable")
        with td._checkpoint_scope(None, None):
            assert npu._replay_recording(td._checkpoint_context.get()) is None
        assert td._checkpoint_context.get() == (ctx, state)
    assert td._checkpoint_context.get() is None


def test_flash_replay_failure_is_not_retried(monkeypatch):
    cls = npu._ReplayableNPUFlashAttention
    attention = cls.__new__(cls)
    torch.nn.Module.__init__(attention)
    attention.attention_dropout = 0.0
    attention._manager = Mock()
    attention._manager.resolve.return_value = lambda: cls
    failure = Mock(side_effect=RuntimeError("modified activation"))
    monkeypatch.setattr(npu.NPUFlashAttention, "_forward_impl", failure)
    with pytest.raises(RuntimeError, match="modified activation"), cls.replay_context(
        Mock()
    ):
        attention(torch.ones(1), torch.ones(1), torch.ones(1), qkv_layout="thd_thd_thd")
    failure.assert_called_once()
    attention._manager.call_with_custom_impl.assert_not_called()
    assert npu._FLASH_REPLAY.get() is None


@pytest.mark.parametrize("enabled", [False, True])
def test_fc2_cold_recompute_without_te_scope(monkeypatch, enabled):
    """A peer may be replaying even when this rank took the native checkpoint."""
    from torch.utils.checkpoint import checkpoint

    group = dist.ProcessGroup(0, 4)
    one = dist.ProcessGroup(0, 1)
    module = SimpleNamespace(
        config=_sp_config(),
        tp_size=4,
        pg_collection=SimpleNamespace(tp=group, pp=group, cp=one, dp=one),
        te_quant_params=None,
        te_return_bias=False,
        tp_group=group,
        training=True,
        sequence_parallel=True,
        parallel_mode="row",
        in_features=8,
        out_features=8,
        weight=torch.nn.Parameter(torch.ones(8, 8)),
    )
    backend_torch = Mock(wraps=torch)
    backend_torch._C = torch._C
    platform = SimpleNamespace(
        is_current_stream_capturing=lambda: False, current_device=lambda: 0
    )
    monkeypatch.setattr(te, "TE_PLATFORM", platform)
    backend_torch.device = lambda *args: torch.device("cpu")
    backend_torch.int32 = torch.int32
    monkeypatch.setattr(npu, "torch", backend_torch)
    monkeypatch.setattr(
        npu.dist, "get_world_size", lambda pg=None: 4 if pg is group else 16
    )
    monkeypatch.setattr(npu.dist, "get_backend_config", lambda pg: "npu:flagcx")
    monkeypatch.setattr(npu, "_supports_sp_linear", lambda *a: True)
    votes = []

    def vote(flags, **kwargs):
        assert kwargs["group"] is group
        votes.append(flags.tolist())
        flags[0] = 3

    monkeypatch.setattr(npu.dist, "all_reduce", vote)

    def run(x):
        assert td._checkpoint_context.get() is None
        plan = npu._prepare_sp_projection(module, x, None, enabled)
        if torch._C._current_graph_task_id() >= 0:
            assert plan is None
        else:
            assert (plan is not None) == enabled
        return x.sin()

    x = torch.ones(8, 8, requires_grad=True)
    run(x)
    y = checkpoint(run, x, use_reentrant=True)
    assert not votes
    y.sum().backward()
    assert votes == [[0, 0]]
    torch.testing.assert_close(x.grad, x.cos())


@pytest.mark.parametrize("use_context", [False, True])
def test_repeated_backward_without_a_backend_op_preserves_pending_state(
    checkpoint_cpu, use_context
):
    state, queue = checkpoint_cpu
    seen = []
    ctx = nullcontext()
    kwargs = {"context_fn": lambda: (ctx, ctx)} if use_context else {}

    def run(x):
        seen.append((state.is_first_fp8_module, td.in_fp8_activation_recompute_phase()))
        return x.sin()

    x = torch.randn(8, requires_grad=True)
    y = td.checkpoint(run, x, use_reentrant=True, **kwargs)
    y.sum().backward(retain_graph=True)
    assert not queue
    state.is_first_fp8_module = False
    other = td.checkpoint(lambda t: t.cos(), x, use_reentrant=True)
    assert queue == [False]
    y.sum().backward(retain_graph=True)
    assert queue == [False]
    other.sum().backward()
    assert not queue
    y.sum().backward()
    assert seen == [(True, False), (True, True), (True, True), (True, True)]
    assert not queue and td._checkpoint_context.get() is None
    torch.testing.assert_close(x.grad, 3 * x.cos() - x.sin())


def test_repeated_replay_preserves_another_checkpoints_fp8_entry(checkpoint_cpu):
    _, queue = checkpoint_cpu

    class Recording:
        replaying = False
        apply = save_row = take_row = record_row_result = Mock()

        def __enter__(self):
            if self.replaying:
                return None
            self.replaying = torch.is_grad_enabled()
            return self

        def __exit__(self, *args):
            pass

    recording = Recording()
    group = object()
    seen = []

    def run(x):
        seen.append(npu._replay_recording(td._checkpoint_context.get(), group))
        return x.sin()

    x = torch.randn(8, requires_grad=True)
    y = td.checkpoint(run, x, tp_group=group, context_fn=lambda: (recording, recording))
    y.sum().backward(retain_graph=True)
    assert not queue
    second = td.checkpoint(lambda t: t.cos(), x)
    pending = list(queue)
    assert len(pending) == 1
    y.sum().backward()
    assert seen == [recording, recording, None] and queue == pending
    second.sum().backward()
    assert not queue and td._checkpoint_context.get() is None
    torch.testing.assert_close(x.grad, 2 * x.cos() - x.sin())


def test_mc2_tp4_gloo(monkeypatch, checkpoint_cpu):
    """Run with torchrun --standalone --nproc-per-node=4 on a CPU-only host."""
    if (
        os.environ.get("WORLD_SIZE") != "4"
        or not dist.is_gloo_available()
        or dist.is_initialized()
    ):
        pytest.skip("requires a dedicated four-process Gloo launch")
    dist.init_process_group("gloo", timeout=timedelta(seconds=30))
    try:
        group = dist.new_group(
            list(range(4)), backend="gloo", timeout=timedelta(seconds=30)
        )
        _exercise_mc2_group(monkeypatch, group)
    finally:
        dist.destroy_process_group()


def _exercise_mc2_group(monkeypatch, group):
    # Run real TE autograd and real collectives with small CPU products. The
    # mock fused kernel also gathers, so a mixed dispatch is caught by traces.
    rank = dist.get_rank(group)
    trace = []
    main, side = Mock(), Mock()
    platform = SimpleNamespace(
        is_available=lambda: True,
        get_device_name=lambda i: "910",
        current_device=lambda: rank,
        is_current_stream_capturing=lambda: False,
        current_stream=lambda device: main,
        Stream=lambda device: side,
        stream=lambda stream: nullcontext(),
        Event=Mock,
    )
    monkeypatch.setattr(te, "TE_PLATFORM", platform)
    monkeypatch.setattr(te, "TE_DEVICE_TYPE", "cpu")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: None)
    monkeypatch.setattr(npu, "_SP_COMM_STREAMS", {})
    monkeypatch.setattr(npu, "torch", SimpleNamespace(**vars(torch)))
    npu.torch.device = lambda *args: torch.device("cpu")
    monkeypatch.setattr(dist, "get_backend_config", lambda pg: "npu:flagcx")
    # Keep the real TP group and production eligibility checks. Only the
    # other parallel axes and the accelerator are simulated on this host.
    world_size = dist.get_world_size
    monkeypatch.setattr(
        dist,
        "get_world_size",
        lambda group=None: 16 if group is None else world_size(group),
    )
    one = dist.ProcessGroup(0, 1)
    full = SimpleNamespace(tp=group, pp=group, cp=one, dp=one)
    partial = SimpleNamespace(tp=group)
    monkeypatch.setattr(npu, "_supports_sp_linear", lambda m, x, w: True)
    capable = npu._sp_mc2_capable
    monkeypatch.setattr(
        npu,
        "_sp_mc2_capable",
        lambda pg, device: capable(pg, torch.device("cpu", rank)),
    )
    for key in ("HCCL_BUFFSIZE", "HCCL_ALGO", "HCCL_DETERMINISTIC"):
        monkeypatch.delenv(key, raising=False)

    def traced(fn, tag):
        def call(*args, **kwargs):
            assert kwargs["group"] is group
            trace.append(tag)
            return fn(*args, **kwargs)

        return call

    for op, tag in [
        ("all_reduce", "vote"),
        ("all_gather_into_tensor", "AG"),
        ("reduce_scatter_tensor", "RS"),
    ]:
        monkeypatch.setattr(dist, op, traced(getattr(dist, op), tag))

    def name(pg, device):
        assert pg is group
        if mode == "lost" and rank == 1:
            raise RuntimeError("lost communicator")
        return f"comm-{rank}"

    def fused(x, wt, comm, size, **kwargs):
        assert comm == f"comm-{rank}" and size == 4
        trace.append("fused")
        full, _ = td.gather_along_first_dim(x, group)
        return full @ wt, None

    def gemm(a, b, layout="TN", **kwargs):
        a, b = a.flatten(0, -2), b.flatten(0, -2)
        out = (b.t() if layout[1] == "T" else b) @ (a.t() if layout[0] == "T" else a)
        return out, None, None, None

    def sp_gemm(a, b, left, right):
        a, b = a.flatten(0, -2), b.flatten(0, -2)
        return (a.t() if left == "LT" else a) @ (b.t() if right == "RT" else b)

    monkeypatch.setattr(npu, "_communicator", name)
    monkeypatch.setattr(
        npu, "_get_torch_npu", lambda: SimpleNamespace(npu_all_gather_base_mm=fused)
    )
    monkeypatch.setattr(npu, "_sp_gemm", sp_gemm)
    monkeypatch.setattr(linear, "general_gemm", gemm)
    backend = npu.NPUBackend()
    fn = backend.sequence_parallel_linear

    def resolve(op):
        if mode in ("disabled", "incompatible", "short_incompatible") and rank == 2:
            raise RuntimeError("policy rejected SP")
        return fn

    registry = SimpleNamespace(get_implementations=lambda op: [SimpleNamespace(fn=fn)])
    manager = SimpleNamespace(resolve=resolve, registry=registry)
    monkeypatch.setattr(
        linear, "tex", SimpleNamespace(_manager=manager, sequence_parallel_linear=fn)
    )
    monkeypatch.setattr(linear, "te_device_type", lambda: "npu")
    layer = linear.Linear(
        8,
        16,
        device="cpu",
        params_dtype=torch.bfloat16,
        bias=False,
        tp_group=group,
        sequence_parallel=True,
        parallel_mode="column",
    )
    layer.config = _sp_config()
    layer.te_quant_params = None
    layer.te_return_bias = False
    # Only advertise production dimensions to the dispatch gate.
    layer.in_features, layer.out_features = 5120, 3584
    all_x = (torch.arange(2048 * 8).view(2048, 8) % 7 - 3).bfloat16()
    weights = (torch.arange(4 * 4 * 8).view(4, 4, 8) % 11 - 5).bfloat16()
    grads = (torch.arange(4 * 2048 * 4).view(4, 2048, 4) % 5 - 2).bfloat16()
    with torch.no_grad():
        layer.weight.copy_(weights[rank])
    for mode in (
        "cold",
        "hot",
        "disabled",
        "lost",
        "frozen",
        "all_frozen",
        "incompatible",
        "evict",
        "restored",
        "partial",
        "partial_frozen",
        "short_frozen",
        "short_incompatible",
        "other_width_frozen",
        "short_dgrad",
    ):
        trace.clear()
        layer.pg_collection = (
            partial if mode.startswith("partial") and rank == 1 else full
        )
        layer.out_features = 4 if mode == "other_width_frozen" else 3584
        rows = 256 if mode.startswith("short") else 512
        inputs = all_x[: rows * 4]
        dy = grads[:, : rows * 4]
        if mode == "evict" and rank == 3:
            del npu._SP_MC2_COMMS[group]
        frozen = mode == "all_frozen" or (
            (mode.endswith("frozen") or mode.endswith("incompatible")) and rank == 0
        )
        layer.weight.requires_grad_(not frozen)
        layer.weight.grad = None
        x = (
            inputs.chunk(4)[rank]
            .clone()
            .requires_grad_(mode != "short_dgrad" or rank != 1)
        )
        if mode.endswith("incompatible") or mode == "partial_frozen":
            with pytest.raises(RuntimeError, match="Incompatible TP gradients"):
                layer(x)
            assert trace == ["vote"]
            if rank == 0:
                print(mode, trace, "rejected before AG", flush=True)
            continue
        y = layer(x)
        native = mode in ("disabled", "all_frozen", "partial")
        assert type(y.grad_fn).__name__ == (
            "_LinearBackward" if native else "_SequenceParallelLinearBackward"
        )
        y.backward(dy[rank])
        expected = ["vote"] * (2 if mode in ("cold", "evict") else 1)
        if mode in ("cold", "hot", "evict", "restored"):
            expected.append("fused")
        expected += ["AG", "RS"] if mode == "all_frozen" else ["AG", "AG", "RS"]
        assert trace == expected, (mode, trace)
        torch.testing.assert_close(y, inputs @ weights[rank].t(), atol=0, rtol=0)
        dx = sum(d @ w for d, w in zip(dy, weights))
        if x.requires_grad:
            torch.testing.assert_close(x.grad, dx.chunk(4)[rank], atol=0, rtol=0)
        else:
            assert x.grad is None
        if frozen:
            assert layer.weight.grad is None
        else:
            torch.testing.assert_close(
                layer.weight.grad, dy[rank].t() @ inputs, atol=0, rtol=0
            )
        if rank == 0:
            print(mode, trace, "OK", flush=True)
    side.wait_stream.assert_called_with(main)
    main.wait_event.assert_called()
    _exercise_fc2_group(group, full, partial, trace)


def _exercise_fc2_group(group, full, partial, trace):
    """One incomplete collection must force every peer to recompute FC2."""
    rank = dist.get_rank(group)

    class Recording:
        replaying = False
        apply = Mock()

        def __enter__(self):
            self.replaying = torch.is_grad_enabled()
            return self

        def __exit__(self, *args):
            pass

        def save_row(self, key, output):
            # Keep the pre-checkpoint tensor detached just like the real cache.
            self.slot = key, None if output is None else output.detach()

        def take_row(self, key):
            expected, value = self.slot
            del self.slot
            if key is None or expected is None:
                return None, False
            return value, expected != key

        def record_row_result(self, cached):
            self.hit = cached is not None

    layer = linear.Linear(
        32,
        8,
        device="cpu",
        params_dtype=torch.bfloat16,
        bias=False,
        tp_group=group,
        sequence_parallel=True,
        parallel_mode="row",
    )
    layer.config = _sp_config()
    layer.te_quant_params = None
    layer.te_return_bias = False
    inputs = (torch.arange(4 * 16 * 8).view(4, 16, 8) % 5 - 2).bfloat16()
    weights = (torch.arange(4 * 8 * 8).view(4, 8, 8) % 7 - 3).bfloat16()
    dy = (torch.arange(16 * 8).view(16, 8) % 3 - 1).bfloat16()
    expected = sum(x @ w.t() for x, w in zip(inputs, weights)).chunk(4)[rank]
    with torch.no_grad():
        layer.weight.copy_(weights[rank])
    for mode in ("hit", "partial", "partial_forward", "partial_replay"):
        trace.clear()
        layer.weight.grad = None
        x = inputs[rank].clone().requires_grad_()
        recording = Recording()
        layer.pg_collection = (
            partial if rank == 1 and mode in ("partial", "partial_forward") else full
        )
        y = td.checkpoint(
            lambda inp: layer(inp),
            x,
            tp_group=group,
            use_reentrant=True,
            context_fn=lambda: (recording, recording),
        )
        assert trace == ["RS"]
        layer.pg_collection = (
            partial if rank == 1 and mode in ("partial", "partial_replay") else full
        )
        y.backward(dy.chunk(4)[rank])
        assert recording.hit == (mode == "hit") and not hasattr(recording, "slot")
        assert trace == ["RS", "vote"] + ([] if recording.hit else ["RS"]) + ["AG"]
        torch.testing.assert_close(y, expected, atol=0, rtol=0)
        torch.testing.assert_close(x.grad, dy @ weights[rank], atol=0, rtol=0)
        torch.testing.assert_close(
            layer.weight.grad, dy.t() @ inputs[rank], atol=0, rtol=0
        )
        if rank == 0:
            print("FC2", mode, trace, "OK", flush=True)
