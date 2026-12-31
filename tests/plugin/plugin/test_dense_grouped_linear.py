# Copyright (c) 2026, BAAI. All rights reserved.
# See LICENSE for license information.

"""Public dense grouped dispatch and grouped MLP fusion boundaries."""

from types import SimpleNamespace

import pytest
import torch

from transformer_engine.pytorch import ops
from transformer_engine.pytorch.ops.basic import grouped_linear
from transformer_engine.pytorch.ops.fused.grouped_mlp import fuse_grouped_mlp_ops


def _linear(inputs, outputs, *, alignment=1, device="cpu", dtype=torch.bfloat16):
    op = ops.GroupedLinear(
        3,
        inputs,
        outputs,
        bias=False,
        device="meta",
        dtype=dtype,
        single_grouped_weight=True,
        split_alignment=alignment,
    )
    if device != "meta":
        op.weight = torch.nn.Parameter(
            torch.randn(3, outputs, inputs, dtype=dtype, device=device)
        )
    return op


@pytest.mark.parametrize(
    "option", ["plain", "clamp", "scales", "aligned_fc1", "aligned_fc2"]
)
def test_quantized_matcher_preserves_dense_contract(option):
    """Check pattern selection without requiring a CUDA kernel or a quantized launch."""
    fc1 = _linear(
        64, 128, alignment=1 if option == "aligned_fc1" else None, device="meta"
    )
    fc2 = _linear(
        64, 64, alignment=1 if option == "aligned_fc2" else None, device="meta"
    )
    activation = ops.ScaledSwiGLU(
        glu_interleave_size=32,
        clamp_value=1.0 if option == "clamp" else None,
        preserve_fp32_scales=option == "scales",
    )
    pattern = [fc1, activation, fc2]
    recipe = SimpleNamespace(mxfp8=lambda: True, nvfp4=lambda: False)

    class Fusion(SimpleNamespace):
        @staticmethod
        def is_supported():
            return True

    result = fuse_grouped_mlp_ops(pattern, recipe=recipe, fused_op_cls=Fusion)
    if option == "plain":
        assert len(result) == 1 and result[0].activation is activation
    else:
        assert result == pattern


@pytest.mark.parametrize(
    "counts,alignment,rows", [([1, 0, 2], 4, 8), ([0, 0, 0], 1, 1)]
)
def test_padding_and_sentinel_skip_native_allocation(
    monkeypatch, counts, alignment, rows
):
    def forbidden(*args):
        pytest.fail("padded or sentinel rows must never reach a packed grouped GEMM")

    monkeypatch.setattr(grouped_linear, "_dense_grouped_gemm", forbidden)
    linear = _linear(64, 128, alignment=alignment)
    x = torch.randn(rows, 64, dtype=linear.weight.dtype, requires_grad=True)
    actual = linear(x, torch.tensor(counts, dtype=torch.int32))
    expected = torch.zeros_like(actual)
    if alignment == 4:
        expected[:1] = x[:1] @ linear.weight[0].T
        expected[4:6] = x[4:6] @ linear.weight[2].T
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert not linear.weight.grad[1].count_nonzero()
    assert not x.grad[1:4].count_nonzero() and not x.grad[6:].count_nonzero()
    if not sum(counts):
        assert not x.grad.count_nonzero() and not linear.weight.grad.count_nonzero()


@pytest.mark.parametrize("splits", [[-1, 1, 2], [1, 1, 1], [1, 1], [0.0, 1.0, 1.0]])
def test_invalid_counts_fail_before_dispatch(monkeypatch, splits):
    def forbidden(*args):
        pytest.fail("invalid expert counts reached dispatch")

    monkeypatch.setattr(grouped_linear, "_supports_native_grouped_output", forbidden)
    with pytest.raises(ValueError):
        _linear(64, 128)(torch.zeros(2, 64, dtype=torch.bfloat16), torch.tensor(splits))


@pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(), reason="requires NPU"
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dx,dw", [(True, False), (False, True), (True, True)])
def test_native_gemm_in_sequential(monkeypatch, dtype, dx, dw):
    calls = []
    launch = grouped_linear.general_grouped_gemm_for_grouped_tensor

    def record(*args, **kwargs):
        assert args[2].rowwise_data is None
        result = launch(*args, **kwargs)
        assert args[2].rowwise_data is not None
        calls.append(kwargs["layout"])
        return result

    monkeypatch.setattr(
        grouped_linear, "general_grouped_gemm_for_grouped_tensor", record
    )
    op = _linear(64, 128, device="npu", dtype=dtype)
    sequence = ops.Sequential(op)
    x = torch.randn(5, 64, dtype=dtype, device="npu", requires_grad=dx)
    counts = [3, 0, 2]
    for device in ("cpu", "npu"):
        calls.clear()
        op.weight = torch.nn.Parameter(torch.randn_like(op.weight), requires_grad=dw)
        out = sequence(x, torch.tensor(counts, device=device))
        ref = torch.cat(
            [a.float() @ w.float().T for a, w in zip(x.split(counts), op.weight)]
        )
        grad = torch.randn_like(out)
        inputs = tuple(t for t in (x, op.weight) if t.requires_grad)
        expected = torch.autograd.grad(ref, inputs, grad.float())
        for retain in (True, False):
            actual = torch.autograd.grad(out, inputs, grad, retain_graph=retain)
            for a, b in zip((out, *actual), (ref, *expected)):
                torch.testing.assert_close(a.float(), b.float(), atol=0.04, rtol=0.005)
        assert calls == ["TN"] + 2 * (["NN"] * dx + ["NT"] * dw)
