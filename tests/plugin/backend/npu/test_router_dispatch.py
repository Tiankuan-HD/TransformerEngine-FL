"""Failure isolation, Triton driver lifetime and public NPU router contracts."""

from contextlib import nullcontext
from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest
import torch

import transformer_engine as te
from transformer_engine.plugin.core.backends.vendor import npu
from transformer_engine.plugin.core.backends.vendor.npu import patches, register_ops
from transformer_engine.plugin.core.manager import OpManager
from transformer_engine.plugin.core.policy import SelectionPolicy, policy_context
from transformer_engine.plugin.core.registry import OpRegistry
from transformer_engine.plugin.core.types import BackendImplKind


DENSE = "te_general_grouped_gemm_for_grouped_tensor"
WRITE_OPS = (
    "multi_tensor_scale_tensor",
    "te_general_grouped_gemm",
    "te_general_grouped_gemm_for_discrete_in",
    "te_general_grouped_gemm_for_discrete_out",
    DENSE,
)
ROUTER_OPS = (
    "fused_topk_with_score_function_fwd",
    "fused_topk_with_score_function_bwd",
    "fused_score_for_moe_aux_loss_fwd",
    "fused_score_for_moe_aux_loss_bwd",
    "fused_moe_aux_loss_fwd",
    "fused_moe_aux_loss_bwd",
)


def _registry(monkeypatch):
    monkeypatch.setattr(npu.NPUBackend, "is_available", lambda self: True)
    registry = OpRegistry()
    register_ops.register_builtins(registry)
    return registry


@pytest.mark.parametrize("missing", ["triton", "triton.backends.ascend.driver"])
def test_optional_router_import_is_local(monkeypatch, missing):
    monkeypatch.delattr(npu, "triton_router", raising=False)
    monkeypatch.delitem(sys.modules, f"{npu.__name__}.triton_router", raising=False)
    monkeypatch.setitem(sys.modules, missing, None)
    registry = _registry(monkeypatch)
    assert not set(ROUTER_OPS).intersection(registry.list_operators())
    assert set(WRITE_OPS + ("layernorm_fwd", "triton_permute_with_mask_map")) <= set(
        registry.list_operators()
    )
    for name in registry.list_operators():
        fn = registry.get_implementation(name, "vendor.npu").fn
        if name == DENSE:
            assert fn._native_output_device == "npu"
            assert fn._native_output_max_groups == 128
        else:
            assert not hasattr(fn, "_native_output_device")
            assert not hasattr(fn, "_native_output_max_groups")


@pytest.mark.parametrize("warm", [False, True])
def test_no_retry_after_write_or_launch(monkeypatch, warm):
    # Use the real registration and cache logic even without a Triton installation.
    router = SimpleNamespace(**{name: lambda: None for name in ROUTER_OPS})
    monkeypatch.setattr(npu, "triton_router", router, raising=False)
    registry = _registry(monkeypatch)
    manager = OpManager()
    monkeypatch.setattr(manager, "ensure_initialized", lambda: None)
    writes = []

    def run(fail):
        if fail:
            writes.append("vendor")
            raise RuntimeError("failure after write")
        return "ok"

    with policy_context(SelectionPolicy(prefer="vendor", strict=False)):
        for name in WRITE_OPS + ROUTER_OPS:
            impl = registry.get_implementation(name, "vendor.npu")
            assert impl.kind == BackendImplKind.VENDOR and not impl.allow_fallback
            fallback = replace(
                impl,
                impl_id="reference.test",
                kind=BackendImplKind.REFERENCE,
                vendor=None,
                fn=lambda fail: writes.append("fallback"),
                allow_fallback=True,
            )
            manager.registry.register_many([replace(impl, fn=run), fallback])
            if warm:
                assert manager.call(name, False) == "ok"
                assert manager._is_cache_valid(name)
            writes.clear()
            with pytest.raises(RuntimeError, match="failure after write"):
                manager.call(name, True)
            assert writes == ["vendor"]


@pytest.mark.parametrize(
    "case",
    [
        "double",
        "failure",
        "cached",
        "unknown_layout",
        "compiled_cuda",
        "no_alias",
        "third",
        "single",
        "no_npu",
        "no_ascend",
    ],
)
def test_default_driver_only_for_transfer_to_npu_double_match(monkeypatch, case):
    platform = SimpleNamespace(is_available=lambda: True)
    mock_torch = SimpleNamespace(
        version=SimpleNamespace(cuda=None), cuda=platform, npu=platform
    )
    if case == "compiled_cuda":
        mock_torch.version.cuda = "12.0"
    if case == "no_alias":
        mock_torch.cuda = SimpleNamespace(is_available=lambda: True)
    if case == "no_npu":
        del mock_torch.npu
    monkeypatch.setattr(patches, "torch", mock_torch)

    class ReadOnlyProbe(type):
        def __setattr__(cls, name, value):
            if name == "is_active":
                pytest.fail("CUDA probe must never be replaced")
            super().__setattr__(name, value)

    class Cuda(metaclass=ReadOnlyProbe):
        @staticmethod
        def is_active():
            return case != "single"

    class Ascend:
        @staticmethod
        def is_active():
            return True

        def __init__(self):
            calls.append(Cuda.is_active())
            if case == "failure":
                raise RuntimeError("initialization failure")

    calls = []
    backends = {
        "nvidia": SimpleNamespace(driver=Cuda),
        "ascend": SimpleNamespace(driver=Ascend),
    }
    if case == "third":
        backends["other"] = SimpleNamespace(driver=Cuda)
    if case == "no_ascend":
        del backends["ascend"]
    explicit = object()
    driver = SimpleNamespace(_active=explicit)
    if case != "unknown_layout":
        driver._default = object() if case == "cached" else None
    initial = vars(driver).copy()
    monkeypatch.setitem(
        sys.modules, "triton.backends", SimpleNamespace(backends=backends)
    )
    monkeypatch.setitem(sys.modules, "triton.runtime", SimpleNamespace(driver=driver))
    if case == "failure":
        with pytest.raises(RuntimeError, match="initialization failure"):
            patches._patch_triton_cuda_probe()
    else:
        patches._patch_triton_cuda_probe()
        patches._patch_triton_cuda_probe()
    assert calls == ([True] if case in ("double", "failure") else [])
    assert driver._active is explicit
    if case == "double":
        assert isinstance(driver._default, Ascend)
    else:
        assert vars(driver) == initial


def test_cuda_platform_keeps_its_own_device_calls(monkeypatch):
    cuda = SimpleNamespace(is_available=lambda: True, device=object())
    device = cuda.device
    mock_torch = SimpleNamespace(version=SimpleNamespace(cuda="12.0"), cuda=cuda)
    mock_npu = SimpleNamespace(npu=SimpleNamespace(is_available=lambda: True))
    monkeypatch.setattr(patches, "torch", mock_torch)
    monkeypatch.setattr(patches, "torch_npu", mock_npu)
    monkeypatch.setattr(patches, "_PATCH_CALLS", [(cuda, "device", object())])
    monkeypatch.setattr(
        patches, "_patch_triton_cuda_probe", lambda: pytest.fail("probed CUDA")
    )
    patches.apply_patch()
    assert cuda.device is device


@pytest.mark.parametrize("fail", [False, True])
def test_router_temporary_driver(monkeypatch, fail):
    router = pytest.importorskip(f"{npu.__name__}.triton_router")

    class Ascend:
        @classmethod
        def is_active(cls):
            return True

    class Driver:
        selected = None
        error = "2 active drivers"

        @property
        def active(self):
            if self.selected is None:
                raise RuntimeError(self.error)
            return self.selected

        def set_active(self, driver):
            self.selected = driver
            calls.append(driver)

    calls = []
    driver = Driver()
    monkeypatch.setattr(te, "te_platform", lambda: SimpleNamespace(device=nullcontext))
    monkeypatch.setattr(router, "NPUDriver", Ascend)
    monkeypatch.setattr(
        router, "triton", SimpleNamespace(runtime=SimpleNamespace(driver=driver))
    )
    with pytest.raises(RuntimeError, match="launch failed") if fail else nullcontext():
        with router._npu_device(0), router._npu_device(0):
            assert isinstance(driver.active, Ascend)
            if fail:
                raise RuntimeError("launch failed")
    assert len(calls) == 2 and calls[-1] is None and driver.selected is None
    driver.error = "driver broke"
    with pytest.raises(RuntimeError, match="driver broke"), router._npu_device(0):
        pytest.fail("should not launch")
    driver.selected = explicit = object()
    with pytest.raises(RuntimeError, match="Ascend driver"), router._npu_device(0):
        pytest.fail("should not replace an explicitly active driver")
    assert driver.selected is explicit and len(calls) == 2


@pytest.fixture
def real_router():
    if not npu.NPUBackend().is_available():
        pytest.skip("Ascend NPU required")
    router = pytest.importorskip(f"{npu.__name__}.triton_router")
    with policy_context(SelectionPolicy(prefer="vendor", strict=True)):
        yield router


@pytest.mark.parametrize("topk,scale", [(1, None), (2, 0.0), (6, 1.5)])
def test_public_topk_and_backward(real_router, topk, scale):
    from transformer_engine.pytorch.router import fused_topk_with_score_function

    # Include padding between rows and a ranking bias that changes the winners.
    padded = torch.linspace(-4, 4, 257).repeat(5, 1)
    x = padded[:, :256]
    bias = torch.zeros(256)
    bias[1] = 3
    grad = torch.linspace(-1, 1, x.numel()).reshape_as(x)
    logits = padded.to("npu")[:, :256].requires_grad_()
    assert logits.stride() == (257, 1)
    probs, mask = fused_topk_with_score_function(
        logits, topk, False, None, None, scale, "sqrtsoftplus", bias.to("npu")
    )
    (dx,) = torch.autograd.grad(probs, logits, grad.to("npu"))
    ref = x.detach().requires_grad_()
    scores = torch.nn.functional.softplus(ref).sqrt()
    ids = (scores + bias).topk(topk, dim=1).indices
    expected_mask = torch.zeros_like(x, dtype=torch.bool).scatter_(1, ids, True)
    values = scores * expected_mask
    if topk > 1:
        values = values / (values.sum(1, keepdim=True) + 1e-20)
    expected = values * (1.0 if scale is None else scale)
    (expected_dx,) = torch.autograd.grad(expected, ref, grad)
    torch.testing.assert_close(mask.cpu(), expected_mask)
    torch.testing.assert_close(probs.cpu(), expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(dx.cpu(), expected_dx, atol=2e-6, rtol=2e-5)
    if scale == 0:
        assert not probs.cpu().count_nonzero() and not dx.cpu().count_nonzero()


def test_public_aux_score_and_loss_backward(real_router):
    from transformer_engine.pytorch.router import (
        fused_compute_score_for_moe_aux_loss,
        fused_moe_aux_loss,
    )

    x = torch.linspace(-6, 4, 256).repeat(5, 1).requires_grad_()
    logits = x.detach().to("npu").requires_grad_()
    mask, scores = fused_compute_score_for_moe_aux_loss(logits, 6, "sqrtsoftplus")
    counts = mask.sum(0)
    loss = fused_moe_aux_loss(scores, counts, 5, 256, 6, 0.1)
    (dx,) = torch.autograd.grad(loss * 2, logits)
    ref = torch.nn.functional.softplus(x).sqrt()
    ref = ref / (ref.sum(1, keepdim=True) + 1e-20)
    expected_mask = torch.zeros_like(x, dtype=torch.bool)
    expected_mask[:, -6:] = True
    expected = (ref.sum(0) * expected_mask.sum(0)).sum() * (256 * 0.1 / (6 * 25))
    (expected_dx,) = torch.autograd.grad(expected * 2, x)
    torch.testing.assert_close(mask.cpu(), expected_mask)
    torch.testing.assert_close(scores.cpu(), ref, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(loss.cpu(), expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(dx.cpu(), expected_dx, atol=2e-6, rtol=2e-5)


def test_router_empty_and_bad_gradient_inputs(real_router):
    x = torch.empty((0, 16), device="npu")
    probs, mask, saved = real_router.fused_topk_with_score_function_fwd(
        x, 2, False, None, None, 0.0, "sqrtsoftplus", None
    )
    assert probs.shape == x.shape == mask.shape
    assert (
        real_router.fused_topk_with_score_function_bwd(
            mask, saved, probs, torch.empty_like(x), 2, False, 0.0, "sqrtsoftplus"
        )
        is None
    )
    x = torch.ones(3, 16, device="npu")
    result = torch.full_like(x, 42)
    for bad_map in (x, x.bool()[:1], x.bool().t().contiguous().t(), x.bool().cpu()):
        with pytest.raises(ValueError, match="routing map"):
            real_router.fused_topk_with_score_function_bwd(
                bad_map, x, x, result, 2, False, None, "sqrtsoftplus"
            )
    assert torch.all(result.cpu() == 42)
