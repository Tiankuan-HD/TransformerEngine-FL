# Copyright (c) 2026, BAAI. All rights reserved.
# See LICENSE for license information.

"""Check routing gradients separately from the native MC2 matrix multiplications."""

import pytest
import torch

from transformer_engine.plugin.core.backends.vendor.npu import moe_overlap
from transformer_engine.pytorch.ep import EpBuffer, EpConfig


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("alignment", [1, 256])
@pytest.mark.parametrize("clamp", [None, 0.5])
def test_zero_weight_route_gradients(monkeypatch, dtype, alignment, clamp):
    """A selected zero weight can have either a zero or a nonzero derivative."""
    indices = torch.tensor([[1, 0], [0, 1]])
    weights = torch.tensor([[0.0, 0.5], [0.0, 1.0]], requires_grad=True)
    route = moe_overlap._Route(torch.tensor([[2, 2]]), 0, indices, alignment)
    config = EpConfig(
        ep_group=object(),
        num_local_experts=2,
        hidden_dim=2,
        top_k=2,
        alignment=alignment,
        payload_dtype=dtype,
        ffn_dim=2,
        clamp_value=clamp,
    )
    state = EpBuffer.from_config(config).new_state(indices.device, indices.dtype)
    state.route, state.ffn_dim = route, config.ffn_dim
    # Stable expert order corresponds to original slots 1, 2, 0, 3.
    slots = torch.tensor([1, 2, 0, 3])
    scales = weights.flatten()[slots]
    z = torch.tensor([[1.0, 1.0, 1.0, 1.0]] * 4, dtype=dtype, requires_grad=True)
    dy = torch.tensor([[1, 0], [1, -1], [1, 1], [0, 0]], dtype=dtype)
    gate, up = z.float().chunk(2, dim=-1)
    if clamp is not None:
        gate, up = gate.clamp_max(clamp), up.clamp(-clamp, clamp)
    activation = torch.nn.functional.silu(gate) * up
    # Forward rounds before scaling. Keep the SwiGLU derivative in FP32.
    activation = activation + (activation.to(dtype).float() - activation).detach()
    output = (activation * scales[:, None]).to(dtype)
    extra = torch.tensor([0.25, 0.0, 0.0, 0.0])
    dz_ref, dp_ref = torch.autograd.grad((output, scales), (z, weights), (dy, extra))

    monkeypatch.setattr(moe_overlap, "_dispatch_gemm", lambda *a, **kw: (dy, None))
    monkeypatch.setattr(moe_overlap, "_return_gemm", lambda *a, **kw: None)

    def loopback(result, values, recv, send, *, group):
        assert group is config.ep_group and recv == send == [4]
        result.copy_(values)

    monkeypatch.setattr(moe_overlap.dist, "all_to_all_single", loopback)
    offsets = torch.cat((route.offsets, torch.tensor([route.rows])))
    dx = torch.empty(2, 2, dtype=dtype)
    dz = torch.empty(route.rows, 4, dtype=dtype)
    dp = torch.empty_like(weights)
    dscales = route.pad(extra).clone()
    with state.bind():
        moe_overlap.ep_combine_gemm_bwd(
            state.handle_mem,
            dx,
            route.pad(z.detach()),
            route.pad(scales.detach()),
            offsets,
            torch.empty(2, 2, 2, dtype=dtype),
            None,
            dz,
            dscales,
            2,
            alignment,
            indices.dtype,
            glu_gate_then_up=True,
        )
        moe_overlap.ep_dispatch_gemm_bwd(
            state.handle_mem,
            dz,
            dscales,
            offsets,
            torch.empty(2, 4, 2, dtype=dtype),
            None,
            dx,
            dp,
            2,
            alignment,
            indices.dtype,
        )
    torch.testing.assert_close(dz, route.pad(dz_ref))
    torch.testing.assert_close(dp, dp_ref, rtol=0, atol=0)
    assert dp[0, 0] != 0 and dp[1, 0] == 0 and dp[1, 1] == 0
    assert not route.compact(dz)[scales == 0].any()


@pytest.mark.parametrize("alignment", [1, 256])
@pytest.mark.parametrize("empty", [False, True])
def test_receive_block_order(alignment, empty):
    """The count table is source-major, but MC2 visits local experts first."""
    counts = torch.tensor([[1, 1, 0, 1, 0, 2], [3, 1, 0, 1, 0, 2]])
    if empty:
        counts[:, 3:] = 0
    indices = torch.tensor([[0], [0], [0], [1], [3], [5], [5]])
    route = moe_overlap._Route(counts, 1, indices[: counts[1].sum()], alignment)
    assert route.send == counts[1].tolist()
    assert route.recv == counts[:, 3:].flatten().tolist()
    assert route.send_splits == [4, 0 if empty else 3]
    assert route.recv_splits == ([0, 0] if empty else [3, 3])
    assert route.empty_experts == ([0, 1, 2] if empty else [1])
    sizes = [0, 0, 0] if empty else [2, 0, 4]
    padded = [max(alignment, n) if n else 0 for n in sizes]
    assert route.sizes.tolist() == sizes
    assert route.offsets.tolist() == [0, padded[0], padded[0]]
    assert route.rows == sum(padded)
    assert route.recv_order.dtype == route.recv_inverse.dtype == torch.int32
    assert route.recv_order.tolist() == ([] if empty else [0, 3, 1, 2, 4, 5])
    data = torch.arange(sum(sizes))
    compact = data[route.recv_order.long()]
    torch.testing.assert_close(
        route.compact(route.pad(compact))[route.recv_inverse.long()], data
    )


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "ids, valid", [([0, 3], True), ([3, 3], False), ([-1, 3], False), ([4, 0], False)]
)
def test_count_routes(dtype, ids, valid):
    indices = torch.tensor([ids], dtype=dtype)
    record, _ = moe_overlap._count_routes(indices, 4, True, indices.device)
    assert record.dtype == torch.int32
    assert record[-3:].tolist() == [2, 0, int(valid)]
    if valid:
        assert record[:-3].tolist() == [1, 0, 0, 1]
