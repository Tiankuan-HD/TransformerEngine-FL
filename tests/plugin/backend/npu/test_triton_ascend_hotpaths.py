# Copyright (c) 2026, BAAI. All rights reserved.
# See LICENSE for license information.
"""Exercise the guarded 910C tiles and the existing dispatch and writeback contracts."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


@pytest.fixture
def kernels():
    pytest.importorskip("triton")
    from transformer_engine.plugin.core.backends.vendor.npu import (
        triton_mla_rope,
        triton_moe_activation,
    )

    return triton_mla_rope, triton_moe_activation


@pytest.fixture
def platform():
    pytest.importorskip("torch_npu")
    from transformer_engine import te_platform

    if (
        not torch.npu.is_available()
        or te_platform().get_device_name(0) != "Ascend910_9382"
    ):
        pytest.skip("requires Ascend 910C")
    return te_platform()


def test_capability_guards(kernels):
    rope, act = kernels
    platform = SimpleNamespace(
        get_device_name=lambda i: "Ascend910_9382" if i else "other"
    )
    tl = SimpleNamespace(
        minimum=min,
        clamp=max,
        extract_slice=slice,
        insert_slice=slice,
        gather=list,
        PropagateNan=SimpleNamespace(ALL=1),
    )
    for supported in (rope._supports_full_heads, act._supports_native_clamp):
        assert supported(platform, 1, tl)
        assert not supported(platform, 0, tl)
        assert not supported(None, 1, tl)
    del tl.PropagateNan, tl.insert_slice
    assert not rope._supports_full_heads(platform, 1, tl)
    assert not act._supports_native_clamp(platform, 1, tl)


@pytest.mark.parametrize("source", ["x", "grad", "scales"])
@pytest.mark.parametrize("stride", [1, 2])
def test_writeback_checks_original_storage(kernels, source, stride):
    _, act = kernels
    buf = torch.full((128,), -17, dtype=torch.bfloat16, device="cpu")
    args = dict(
        x=buf.new_zeros(3, 8), grad=buf.new_zeros(3, 4), scales=buf.new_ones(3).float()
    )
    target = args[source]
    args[source] = buf.view(target.dtype)[::stride][: target.numel()].reshape_as(target)
    with pytest.raises(ValueError, match="overlaps an input"):
        act.clamped_swiglu(**args, limit=10.0, grad_out=buf[2:26].view(3, 8))
    assert (buf == -17).all()
    assert not act._overlaps(args[source], buf[-24:].view(3, 8))


def test_invalid_input_and_buffer(kernels):
    _, act = kernels
    x = torch.zeros(3, 8, dtype=torch.bfloat16, device="cpu")
    grad, scales = x[:, :4], x.new_ones(3).float()
    with pytest.raises(ValueError):
        act.clamped_swiglu(x[0], scales, 10)
    with pytest.raises(ValueError):
        act.clamped_swiglu(x, scales, 10, grad, grad_out=x)
    for dst in (
        x.T.contiguous().T,
        x.float(),
        x[:2],
        torch.empty_like(x, device="meta"),
    ):
        with pytest.raises(ValueError, match="buffer matching x"):
            act.clamped_swiglu(x, scales, 10, grad, grad_out=dst)


@pytest.mark.parametrize("rows", [0, 7, 385])
def test_clamped_expert_rows(kernels, platform, rows):
    from transformer_engine.plugin.core.backends.vendor.npu.moe_overlap import (
        _activation,
    )

    _, act = kernels
    prev = platform.current_device()
    i = (prev + 1) % platform.device_count()
    if not act._supports_native_clamp(platform, i, act.tl):
        pytest.skip("native NaN propagation unavailable")
    x = torch.randn(rows, 4096, device=f"npu:{i}", dtype=torch.bfloat16) * 6
    grad = torch.randn_like(x[:, :2048])
    scales = torch.randn(rows, device=x.device, dtype=torch.float32)
    if rows:
        scales[::3] = 0
        x[:, :6] = x.new_tensor([-10.0625, -10, -9.9375, 9.9375, 10, 10.0625])
        x[:, 2048:2054] = x[:, :6]
    with patch.object(act, "_supports_native_clamp", return_value=False):
        ref_y = _activation(x, scales, 10)
        ref_x, ref_p = _activation(x, scales, 10, grad)
    dst = x.new_full((x.numel() + 4,), -77)
    buf = dst[2:-2].view_as(x)
    with patch.object(
        act._scaled_swiglu, "run", wraps=act._scaled_swiglu.run
    ) as launch:
        y = _activation(x, scales, 10)
        dx, dp = _activation(x, scales, 10, grad, grad_out=buf)
    assert launch.call_count == (2 if rows else 0)
    if rows:
        assert all(call.args[-1] is True for call in launch.call_args_list)
        assert not torch.count_nonzero(dx[::3]) and torch.count_nonzero(dp[::3])
    assert dx is buf and platform.current_device() == prev
    assert dst[0] == dst[-1] == -77
    for actual, expected in ((y, ref_y), (dx, ref_x), (dp, ref_p)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "length,dim,width,strided",
    [
        (4096, 512, 64, False),
        (4103, 128, 64, True),
        (256, 128, 64, False),
        (4096, 128, 128, False),
    ],
)
def test_rope_full_heads(kernels, platform, length, dim, width, strided):
    from transformer_engine.plugin.core.backends.vendor.npu import (
        triton_mla_rope_kernels as jit,
    )
    from transformer_engine.plugin.core.policy import with_preference
    from transformer_engine.pytorch.attention.rope import apply_dsa_rope

    rope, _ = kernels
    prev = platform.current_device()
    i = (prev + 1) % platform.device_count()
    if not rope._supports_full_heads(platform, i, jit.tl):
        pytest.skip("CANN slicing extensions unavailable")
    x = torch.randn(
        1, length, 64, dim, device=f"npu:{i}", dtype=torch.bfloat16, requires_grad=True
    )
    cos = torch.randn(1, length, 1, width, device=x.device, dtype=x.dtype)
    sin = torch.randn_like(cos)
    dy = torch.randn_like(x)
    if strided:
        dy = dy.transpose(1, 2).contiguous().transpose(1, 2)
    with with_preference("vendor"):
        with patch.object(rope, "_supports_full_heads", return_value=False):
            ref = apply_dsa_rope(x, cos, sin)
            ref_dx = torch.autograd.grad(ref, x, dy)[0]
        tile = jit._mla_rope_full_heads_kernel
        with patch.object(tile, "run", wraps=tile.run) as launch:
            y = apply_dsa_rope(x, cos, sin)
            dx = torch.autograd.grad(y, x, dy)[0]
    assert launch.call_count == (
        (1 if strided else 2) if length >= 4096 and width == 64 else 0
    )
    assert platform.current_device() == prev
    assert y.data_ptr() != x.data_ptr() and dx.data_ptr() != dy.data_ptr()
    torch.testing.assert_close(y, ref, atol=0, rtol=0)
    torch.testing.assert_close(dx, ref_dx, atol=0, rtol=0)


@pytest.mark.parametrize("guard", ["compiler", "capture"])
def test_compile_and_capture_keep_original_tiles(kernels, platform, guard):
    from transformer_engine.plugin.core.backends.vendor.npu import (
        triton_mla_rope_kernels as jit,
    )

    rope, act = kernels
    i = platform.current_device()
    x = torch.zeros(8, 4096, device=f"npu:{i}", dtype=torch.bfloat16)
    scales = x.new_ones(8, dtype=torch.float32)
    q = x.new_empty(4096, 64, 128)
    cos = x.new_empty(4096, 1, 64)
    scope = (
        (torch.compiler, "is_compiling")
        if guard == "compiler"
        else (platform, "is_current_stream_capturing")
    )
    with patch.object(*scope, return_value=True), patch.object(
        act._scaled_swiglu, "run"
    ) as launch:
        act.clamped_swiglu(x, scales, 10.0)
        assert launch.call_count == 1 and launch.call_args.args[-1] is False
        with patch.object(jit._mla_rope_kernel, "run") as original:
            rope.mla_interleaved_rope(q, cos, cos)
            assert original.call_count == 1
            assert not original.call_args.kwargs["SHARE_FREQ"]
