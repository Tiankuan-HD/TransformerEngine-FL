# Copyright (c) 2026, BAAI. All rights reserved.
# See LICENSE for license information.

"""Check gather tiling through chunk autograd and sparse mask-map semantics."""

import os

import numpy as np
import pytest
import torch

pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="NPU is required")

from transformer_engine.pytorch.permutation import (
    moe_permute,
    moe_permute_and_pad_with_probs,
    moe_permute_with_probs,
    moe_sort_chunks_by_index,
    moe_sort_chunks_by_index_with_probs,
    moe_unpermute,
)
from transformer_engine.plugin.core.backends.vendor.npu.triton_permutation import (
    _compact_expert_bits,
    _launch_row_gather,
    make_row_id_map,
)
from transformer_engine.plugin.core.backends.vendor.npu.triton_permutation_kernels import (
    _chunk_sort_expand,
    _combine_mask_map_rows,
    _combine_mask_map_rows_compact,
    _gather_permutation_rows,
    _row_map_block_offsets,
    _row_map_scan_blocks,
    _row_map_write,
    _row_map_write_compact,
    _row_map_write_tiled,
    _scatter_mask_map_rows,
)


@pytest.mark.parametrize("with_probs", [False, True])
@pytest.mark.parametrize("hidden", [2048, 4096])
def test_dense_row_scatter_public_api(monkeypatch, with_probs, hidden):
    tokens, experts, routes = 1025, 19, 4
    routing = np.zeros((tokens, experts), dtype=np.bool_)
    rows = np.arange(tokens)[:, None]
    routing[rows, (rows * 3 + np.arange(routes)) % experts] = True
    expert_ids, source_rows = np.nonzero(routing.T)
    source = torch.from_numpy(source_rows).to("npu")
    expert = torch.from_numpy(expert_ids).to("npu")
    device_routing = torch.from_numpy(routing).to("npu")
    x = torch.randn((tokens, hidden + 8), device="npu", dtype=torch.bfloat16)[:, :hidden]
    expected = x.index_select(0, source)
    runs = []
    launch = _scatter_mask_map_rows.run

    def record_launch(*args, **kwargs):
        runs.append(kwargs["PACKED"])
        return launch(*args, **kwargs)

    monkeypatch.setattr(_scatter_mask_map_rows, "run", record_launch)
    if with_probs:
        probs = torch.rand((tokens, experts * 2), device="npu")[:, ::2]
        probs[:, ::3] = 0
        output, output_probs, row_map = moe_permute_with_probs(
            x, probs, device_routing, num_out_tokens=source_rows.size
        )
        expected_probs = probs[source, expert]
        torch.testing.assert_close(output_probs, expected_probs, rtol=0, atol=0)
        expected = torch.where(expected_probs[:, None] == 0, 0, expected)
    else:
        output, row_map = moe_permute(
            x, device_routing, num_out_tokens=source_rows.size, map_type="mask"
        )
    assert runs == [False]
    assert row_map.shape == (tokens, 2 * experts + 1)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)

    permuted = output.detach().requires_grad_()
    restored = moe_unpermute(permuted, row_map, restore_shape=x.shape)
    grad = torch.randn_like(restored)
    (actual_grad,) = torch.autograd.grad(restored, permuted, grad)
    assert runs == [False, False]
    torch.testing.assert_close(actual_grad, grad.index_select(0, source), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_probs", [False, True])
@pytest.mark.parametrize("strided", [False, True])
def test_chunk_gather_outputs_and_autograd(dtype, with_probs, strided):
    # Nonuniform chunks include empty chunks and a final partial row tile.
    sizes = [17, 0, 1024, 3, 2048, 0, 1005]
    order = [4, 1, 6, 0, 5, 3, 2]
    n, h = sum(sizes), 2048
    starts = np.cumsum([0] + sizes)
    source = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in order])
    source = torch.from_numpy(source).to(device="npu", dtype=torch.int64)
    values = torch.randint(-4, 5, (n, h + 8 if strided else h), device="npu")
    x = values.to(dtype)[:, :h].detach().requires_grad_()
    p = torch.rand(n * 2 if strided else n, device="npu")[:: 2 if strided else 1]
    p = p.detach().requires_grad_()
    splits = torch.tensor(sizes, device="npu", dtype=torch.int32)
    indices = torch.tensor(order, device="npu", dtype=torch.int32)
    if with_probs:
        actual, actual_p = moe_sort_chunks_by_index_with_probs(x, p, splits, indices)
        torch.testing.assert_close(actual_p, p.detach().index_select(0, source), rtol=0, atol=0)
    else:
        actual = moe_sort_chunks_by_index(x, splits, indices)
    torch.testing.assert_close(actual, x.detach().index_select(0, source), rtol=0, atol=0)
    gradient = torch.randint(-2, 3, actual.shape, device="npu").to(dtype)
    expected_dx = torch.empty_like(x)
    expected_dx.index_copy_(0, source, gradient)
    if with_probs:
        dp = torch.randn_like(actual_p)
        dx, actual_dp = torch.autograd.grad((actual, actual_p), (x, p), (gradient, dp))
        expected_dp = torch.empty_like(p)
        expected_dp.index_copy_(0, source, dp)
        torch.testing.assert_close(actual_dp, expected_dp, rtol=0, atol=0)
    else:
        dx = torch.autograd.grad(actual, x, gradient)[0]
    torch.testing.assert_close(dx, expected_dx, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_probs", [False, True])
def test_mask_gather_preserves_unmapped_rows_and_zero_probabilities(dtype, with_probs):
    t, e, n, h = 1025, 19, 8197, 2048
    x = torch.randn((t, h + 8), device="npu", dtype=dtype)[:, :h]
    source = (torch.arange(n, device="npu", dtype=torch.int32) * 37) % t
    source[::113] = -1
    expert = torch.arange(n, device="npu", dtype=torch.int32) % e
    probs = torch.rand((t, e * 2), device="npu")[:, ::2] if with_probs else None
    if with_probs:
        probs[:, ::3] = 0
    output = torch.full((n, h + 8), -37, device="npu", dtype=dtype)[:, :h]
    output_p = (
        torch.full((n * 2,), -37, device="npu", dtype=torch.float32)[::2] if with_probs else None
    )
    _launch_row_gather(x, source, expert, probs, output, output_p, n, h, mask_map=True)
    safe = source.clamp(min=0).long()
    expected = x.index_select(0, safe)
    valid = source >= 0
    if with_probs:
        expected_p = probs[safe, expert.long()]
        expected = torch.where((expected_p == 0)[:, None], torch.zeros_like(expected), expected)
        expected_p = torch.where(valid, expected_p, torch.full_like(expected_p, -37))
        torch.testing.assert_close(output_p, expected_p, rtol=0, atol=0)
    expected = torch.where(valid[:, None], expected, torch.full_like(expected, -37))
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "n,h,dtype",
    [
        (257, 2048, torch.bfloat16),
        (4097, 65, torch.float16),
        (4097, 2048, torch.float32),
    ],
)
def test_other_gather_shapes_keep_working(n, h, dtype):
    x = torch.randn((n, h), device="npu", dtype=dtype)
    source = torch.arange(n - 1, -1, -1, device="npu", dtype=torch.int32)
    actual = torch.empty_like(x)
    _launch_row_gather(x, source, None, None, actual, None, n, h, mask_map=False)
    torch.testing.assert_close(actual, x.index_select(0, source.long()), rtol=0, atol=0)


def _record_launches(request, kernel, *fields):
    # Observe real launches without replacing run or retaining device tensors.
    calls = []

    def record(*_args, **meta):
        calls.append(tuple(meta[name] for name in fields))

    kernel.add_pre_run_hook(record)
    request.addfinalizer(lambda: kernel.pre_run_hooks.remove(record))
    return calls


def _set_sum_order(monkeypatch, flag):
    key = "NVTE_NPU_MOE_ASCENDING_SUM"
    if flag is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, flag)
    # The sum order never determines whether the compact kernels should launch.
    soc = torch.npu.get_device_properties(torch.npu.current_device()).name
    return soc.startswith(("Ascend910_93", "Ascend910C")) and os.getenv(
        "NVTE_NPU_MOE_FAST_PATH", "auto"
    ) in ("auto", "1")


def _exact(actual, expected):
    torch.testing.assert_close(actual.detach().cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "flag,n,dtype,h",
    [
        pytest.param("1", 4097, torch.bfloat16, 3072, id="cold"),
        pytest.param("1", 4096, torch.bfloat16, 3072, id="threshold"),
        pytest.param("1", 4095, torch.bfloat16, 3072, id="short"),
        pytest.param("1", 4097, torch.float32, 3072, id="fp32"),
        pytest.param("1", 4097, torch.bfloat16, 6144, id="wide"),
        pytest.param("0", 4097, torch.bfloat16, 3072, id="off"),
        pytest.param(None, 4097, torch.bfloat16, 3072, id="unset"),
    ],
)
def test_moe_3072_round_trip(request, monkeypatch, flag, n, dtype, h):
    """Run [cold] alone in a fresh process, without warmup or allocator reservations."""
    fast = _set_sum_order(monkeypatch, flag) and n >= 4096 and dtype == torch.bfloat16
    expand = _record_launches(request, _chunk_sort_expand)
    scatter = _record_launches(request, _scatter_mask_map_rows, "HIDDEN", "PACKED", "WITH_PROBS")
    gather = _record_launches(
        request, _gather_permutation_rows, "MASK_MAP", "WITH_PROBS", "ROWS", "COLS"
    )

    # 8 x 32 int64 chunks. Chunk zero is live, every local expert 31 is empty.
    # Odd tokens have no routes. The last tile can contain just one live row.
    t, e = 1025, 256
    i = torch.arange(n)
    row, slot = i // 8, i % 8
    mask = torch.zeros(t, e, dtype=torch.bool)
    mask[2 * row, (row + slot) % 8 * 32 + (3 * row + slot) % 31] = True
    counts = mask.sum(0).view(8, 32)
    expert, src = mask.T.nonzero(as_tuple=True)
    assert src.numel() == n and counts[0, 0] > 0 and not counts[:, -1].any()
    order = (expert % 32).argsort(stable=True)
    idx = torch.arange(e)
    rng = torch.Generator().manual_seed(35)
    x, dy = [torch.randint(-2, 3, (t, h), generator=rng).to(dtype) for _ in range(2)]
    p = torch.randint(1, 9, (t, e), generator=rng).float() * mask / 64
    p[0, 0] = 0  # A selected zero-probability slot must clear its activation.
    signs = (1 - 2 * (idx % 2)).float()
    x_dev, p_dev = x.to("npu").requires_grad_(), p.to("npu").requires_grad_()
    a, b, mapping = moe_permute_with_probs(x_dev, p_dev, mask.to("npu"), n)
    c, d = moe_sort_chunks_by_index_with_probs(
        a, b, counts.ravel().to("npu"), idx.view(8, 32).T.ravel().to("npu")
    )
    prob = p[src, expert]
    rows = x[src].masked_fill((prob == 0)[:, None], 0)
    _exact(a, rows)
    _exact(b, prob)
    _exact(c, rows[order])
    _exact(d, prob[order])
    weighted = (c.float() * (d * signs[expert[order]].to("npu"))[:, None]).to(dtype)
    restored = moe_sort_chunks_by_index(
        weighted, counts.T.ravel().to("npu"), idx.view(32, 8).T.ravel().to("npu")
    )
    _exact(restored, (rows * (prob * signs[expert])[:, None]).to(dtype))
    y = moe_unpermute(restored, mapping, restore_shape=x.shape)
    dx, dp = torch.autograd.grad(y, (x_dev, p_dev), dy.to("npu"))
    # All products and sums of at most eight small dyadics are exact in BF16.
    scale = (p * signs).sum(1, keepdim=True)
    _exact(y, (x * scale).to(dtype))
    _exact(dx, (dy * scale).to(dtype))
    _exact(dp, (x.float() * dy).sum(1, keepdim=True) * signs * (p != 0))

    assert len(expand) == 2
    assert scatter == ([(h, False, True), (h, False, False)] if fast else [])
    tile = 16 if fast else 2
    assert [g for g in gather if not g[0]] == [
        (False, probs, tile, 1024) for probs in (True, False, False, True)
    ]
    mask_tiles = [] if fast else [(True, True, 2, 1024), (True, False, 2, 1024)]
    assert [g for g in gather if g[0]] == mask_tiles


@pytest.mark.parametrize(
    "flag,h,e,dtype,ascending",
    [
        pytest.param("1", 3072, 256, torch.bfloat16, True, id="on"),
        pytest.param("0", 3072, 256, torch.bfloat16, False, id="off"),
        pytest.param(None, 3072, 256, torch.bfloat16, False, id="unset"),
        pytest.param("1", 2048, 256, torch.bfloat16, True, id="width"),
        pytest.param("1", 3072, 128, torch.bfloat16, True, id="experts"),
        pytest.param("1", 6144, 257, torch.bfloat16, True, id="nonpower"),
        pytest.param("1", 3072, 256, torch.float16, False, id="fp16"),
    ],
)
def test_mask_map_expert_sum_order(monkeypatch, flag, h, e, dtype, ascending):
    """The opt-in changes traversal only, including permute backward with FP32 dP."""
    _set_sum_order(monkeypatch, flag)
    mask = torch.zeros(3, e, dtype=torch.bool)
    mask[0, [0, 1, e - 1]] = True
    mask[2, -1] = True
    x = torch.ones(3, h, device="npu", dtype=dtype, requires_grad=True)
    p = mask.float().to("npu").requires_grad_()
    a, b, mapping = moe_permute_with_probs(x, p, mask.to("npu"), 4)
    m = mapping.cpu()
    assert m.shape == (3, 2 * e + 1) and m.dtype == torch.int32
    assert m[:, -1].tolist() == [3, 0, 1]
    assert m[0, :3].tolist() == [2, 1, 0] and m[0, e : e + 3].tolist() == [e - 1, 1, 0]
    assert m[2, [0, e]].tolist() == [3, e - 1]

    # In FP32, (-4096 + 2**-14) rounds to -4096. Odd columns detect BF16 step rounding.
    tiny, small = 2**-14, 2**-10
    rows = torch.tensor([[4096, 1], [-4096, small], [tiny, -1], [2, 3]], dtype=dtype)
    values = rows.repeat(1, h // 2).to("npu")
    expected = torch.tensor([[tiny if ascending else 0, small], [0, 0], [2, 3]], dtype=dtype)
    expected = expected.repeat(1, h // 2)
    _exact(moe_unpermute(values, mapping, restore_shape=x.shape), expected)
    db = torch.arange(4, dtype=torch.float32) + 2**-12
    dx, dp = torch.autograd.grad((a, b), (x, p), (-values, db.to("npu")))
    expected_dp = torch.zeros_like(mask, dtype=torch.float32)
    expected_dp[0, [0, 1, e - 1]] = db[:3]
    expected_dp[2, -1] = db[3]
    _exact(dx, -expected)
    _exact(dp, expected_dp)

    if ascending:
        # Weighted merge and padded inputs retain descending order even when enabled.
        expected[0, ::2] = 0
        offsets = torch.arange(e).clamp_max(2).to("npu")
        # Align each nonempty chunk to two rows. Poison both gaps with nonzero data.
        padded = rows[[0, 3, 1, 3, 2, 3]].repeat(1, h // 2).to("npu")
        result = moe_unpermute(padded, mapping, restore_shape=x.shape, pad_offsets=offsets)
        _exact(result, expected)

        weights = mask.float()
        weights[0, -1] = 0.5
        merged = moe_unpermute(
            values, mapping, merging_probs=weights.to("npu"), restore_shape=x.shape
        )
        first = rows[2].float() * 0.5 + rows[1].float() + rows[0].float()
        expected[0] = first.to(dtype).repeat(h // 2)
        _exact(merged, expected)


@pytest.mark.parametrize(
    "flag,t,e,h,layout",
    [
        pytest.param("1", 4095, 256, 3072, "dense", id="below"),
        pytest.param("1", 4096, 256, 3072, "dense", id="lower"),
        pytest.param("1", 4097, 256, 3072, "dense", id="tail"),
        pytest.param("1", 16384, 256, 3072, "dense", id="upper"),
        pytest.param("1", 16385, 256, 3072, "dense", id="above"),
        pytest.param("1", 4097, 128, 2048, "dense", id="experts"),
        pytest.param("1", 4097, 512, 6144, "dense", id="wide"),
        pytest.param("1", 4097, 257, 4096, "dense", id="nonpower"),
        pytest.param("1", 4097, 192, 3074, "dense", id="unaligned"),
        pytest.param("1", 4097, 128, 8192, "dense", id="ub-limit"),
        pytest.param("1", 4097, 128, 8208, "dense", id="over-ub"),
        pytest.param("1", 8193, 512, 2048, "dense", id="key-overflow"),
        pytest.param("1", 4097, 256, 3072, "strided", id="strided"),
        pytest.param("1", 4097, 512, 6144, "strided", id="strided-wide"),
        pytest.param("0", 4097, 256, 3072, "strided", id="strided-off"),
        pytest.param("0", 4097, 512, 6144, "strided", id="wide-off"),
        pytest.param("0", 4097, 256, 3072, "dense", id="off"),
        pytest.param(None, 4097, 256, 3072, "dense", id="unset"),
        pytest.param("true", 4097, 256, 3072, "dense", id="invalid"),
    ],
)
def test_compact_mask_map(request, monkeypatch, flag, t, e, h, layout):
    """Check every slot, including zero fill and the last token of a partial block."""
    fast = _set_sum_order(monkeypatch, flag)
    ascending = flag == "1"
    whole_row = fast and h % 16 == 0 and h <= 8192
    compact_combine = whole_row and t >= 4096 and layout == "dense"
    bits = (e - 1).bit_length()
    compact_write = fast and t >= 4096 and layout == "dense" and t * e <= 1 << (31 - bits)
    writes = _record_launches(request, _row_map_write_compact, "EXPERT_BITS")
    combines = _record_launches(request, _combine_mask_map_rows_compact, "ASCENDING_EXPERTS")
    old_writes = _record_launches(request, _row_map_write)
    old_combines = _record_launches(request, _combine_mask_map_rows, "ASCENDING_EXPERTS")
    scatters = _record_launches(request, _scatter_mask_map_rows)
    mask = torch.zeros(t, e, dtype=torch.bool)
    mask[:, 0] = True
    mask[0, [1, e - 1]] = True
    mask[1] = False
    mask[15:17, :8] = True
    mask[127:129, -1] = True
    mask[-1] = True  # The writer must not truncate to top-8.
    expert, src = mask.T.nonzero(as_tuple=True)
    n = src.numel()
    expected_map = torch.zeros(t, 2 * e + 1, dtype=torch.int32)
    expected_map[:, -1] = mask.sum(1)
    slot = expected_map[src, -1] - mask.cumsum(1, dtype=torch.int32)[src, expert]
    expected_map[src, slot] = torch.arange(n, dtype=torch.int32)
    expected_map[src, e + slot] = expert.int()

    device_mask = mask.to("npu")
    if layout == "strided":
        device_mask = torch.stack((device_mask, device_mask), dim=2)[:, :, 0]
        assert not device_mask.is_contiguous()
    x = torch.ones((t, h), device="npu", dtype=torch.bfloat16, requires_grad=True)
    p = mask.float().to("npu").requires_grad_()
    a, b, mapping = moe_permute_with_probs(x, p, device_mask, n)
    _exact(mapping, expected_map)
    assert writes == ([(bits,)] if compact_write else [])
    assert len(old_writes) == int(not compact_write)
    assert len(scatters) == int(whole_row or h in (2048, 4096))
    _exact(a, torch.ones(n, h, dtype=x.dtype))
    _exact(b, torch.ones(n, dtype=p.dtype))

    # The two columns detect reversed order and intermediate BF16 rounding.
    tiny, small = 2**-14, 2**-10
    pairs = torch.ones(n, 2, dtype=torch.bfloat16)
    pairs[src == 0] = torch.tensor([[4096, 1], [-4096, small], [tiny, -1]], dtype=pairs.dtype)
    width = h + 8 if layout == "strided" else h
    values = pairs.repeat(1, width // 2).to("npu")[:, :h]
    expected = expected_map[:, -1:].to(pairs.dtype).repeat(1, 2)
    expected[0, 0], expected[0, 1] = tiny if ascending else 0, small
    expected = expected.repeat(1, h // 2)
    _exact(moe_unpermute(values, mapping, restore_shape=x.shape), expected)
    assert combines == ([(ascending,)] if compact_combine else [])
    assert old_combines == ([] if compact_combine else [(ascending,)])
    db = torch.arange(n, dtype=torch.float32) + 0.25
    dx, dp = torch.autograd.grad((a, b), (x, p), (-values, db.to("npu")))
    expected_dp = torch.zeros(t, e, dtype=torch.float32)
    expected_dp[src, expert] = db
    _exact(dx, -expected)
    _exact(dp, expected_dp)
    assert len(combines) == int(compact_combine)  # dP uses the general kernel.


@pytest.mark.parametrize(
    "e,bits", [(1, 0), (2, 1), (128, 7), (192, 8), (256, 8), (257, 9), (512, 9)]
)
def test_compact_key_range(e, bits):
    # The largest possible pair is (T * E - 1, E - 1). For E == 1
    # the inclusive prefix reaches the signed limit before the key does.
    last = min(torch.iinfo(torch.int32).max, 1 << (31 - bits)) // e
    assert _compact_expert_bits(last, e) == bits
    assert _compact_expert_bits(last + 1, e) is None
    assert _compact_expert_bits(0, e) is None
    assert _compact_expert_bits(last, 0) is None


@pytest.mark.parametrize("flag", ["1", "0"], ids=["on", "off"])
def test_single_expert_large_grid(request, monkeypatch, flag):
    """Cross the physical grid limit, a scan segment and the last partial block."""
    fast = _set_sum_order(monkeypatch, flag)
    scan = _record_launches(request, _row_map_scan_blocks, "TOKENS")
    offsets = _record_launches(request, _row_map_block_offsets, "WIDTH")
    writes = _record_launches(request, _row_map_write_compact, "EXPERT_BITS")
    t = 65536 * 128 + 1
    src = [0, 127, 128, 131071, 131072, t - 2, t - 1]
    mask = torch.zeros(t, 1, dtype=torch.bool)
    mask[src] = True
    actual = make_row_id_map(mask.to("npu"), t, 1)
    expected = torch.zeros(t, 3, dtype=torch.int32)
    expected[src, 0] = torch.arange(len(src), dtype=torch.int32)
    expected[src, -1] = 1
    _exact(actual, expected)
    assert scan == [(128,)] and offsets == [(1024,)]
    assert writes == ([(0,)] if fast else [])


@pytest.mark.parametrize("flag", ["1", "0"], ids=["on", "off"])
@pytest.mark.parametrize(
    "t,e,stride,dtype,width",
    [
        (4097, 1025, 2, torch.bool, 1024),
        (129, 1027, 3, torch.int32, 1024),
        (257, 8193, 1, torch.bool, 4096),
        (130, 4097, 1, torch.int32, 4096),
    ],
)
def test_wide_mask(request, monkeypatch, flag, t, e, stride, dtype, width):
    """Check both prefix carries, the expert tail and holes between active routes."""
    _set_sum_order(monkeypatch, flag)
    tiled = _record_launches(request, _row_map_write_tiled, "WIDTH")
    general = _record_launches(request, _row_map_write)
    storage = torch.ones(t, e * stride, dtype=torch.bool)  # Poison unused columns.
    mask = storage[:, ::stride]
    mask.zero_()
    mask[1:, 0] = True
    mask[1, [width - 1, width, e - 1]] = True
    mask[127:129, -1] = True
    mask[-1] = True
    actual = make_row_id_map(storage.to("npu", dtype=dtype)[:, ::stride], t, e)
    expected = torch.zeros(t, 2 * e + 1, dtype=torch.int32)
    expert, src = mask.T.nonzero(as_tuple=True)
    expected[:, -1] = mask.sum(1)
    slot = expected[src, -1] - mask.cumsum(1, dtype=torch.int32)[src, expert]
    expected[src, slot] = torch.arange(src.numel(), dtype=torch.int32)
    expected[src, e + slot] = expert.int()
    _exact(actual, expected)
    assert tiled == [(width,)] and not general


@pytest.mark.parametrize("flag", ["1"], ids=["on"])
@pytest.mark.parametrize("e,limit", [(128, 131072), (256, 32768), (512, 8192)])
def test_compact_key_boundary(request, monkeypatch, flag, e, limit):
    """A tiny allocation hint must not let an unsafe key reach the compact writer."""
    fast = _set_sum_order(monkeypatch, flag)
    writes = _record_launches(request, _row_map_write_compact, "EXPERT_BITS", "TOKENS")
    general = _record_launches(request, _row_map_write, "TOKENS")
    bits = (e - 1).bit_length()
    # The last token's first slot exercises the actual INT32_MAX key.
    mask = torch.ones(limit, e, dtype=torch.bool, device="npu")
    mapping = make_row_id_map(mask, limit, e).cpu()
    expert = torch.arange(e - 1, -1, -1, dtype=torch.int32)
    expected_rows = expert * limit + torch.arange(limit, dtype=torch.int32)[:, None]
    assert torch.equal(mapping[:, :e], expected_rows)
    assert torch.equal(mapping[:, e : 2 * e], expert.expand(limit, e))
    assert (mapping[:, -1] == e).all()
    assert (int(mapping[-1, 0]) << bits) | int(mapping[-1, e]) == torch.iinfo(torch.int32).max
    assert writes == ([(bits, min(16, 4096 // e))] if fast else [])
    assert len(general) == int(not fast)

    t = limit + 1
    mask = torch.zeros(t, e, dtype=torch.bool)
    mask[0, 0] = True
    mask[-1, [0, e - 1]] = True
    mapping = make_row_id_map(mask.to("npu"), t, e, num_out_tokens=1)
    expected = torch.zeros(t, 2 * e + 1, dtype=torch.int32)
    expected[0, -1] = 1
    expected[-1, [0, 1, e, -1]] = torch.tensor([2, 1, e - 1, 2], dtype=torch.int32)
    _exact(mapping, expected)
    assert len(writes) == int(fast) and len(general) == int(not fast) + 1
    assert all(tile * e <= 4096 for (tile,) in general)


@pytest.mark.parametrize("flag", ["1", "0"], ids=["on", "off"])
def test_padding_and_weighted_merge_gradients(request, monkeypatch, flag):
    """Check gaps and both activation and probability gradients through the public APIs."""
    _set_sum_order(monkeypatch, flag)
    compact = _record_launches(request, _combine_mask_map_rows_compact)
    scatter = _record_launches(request, _scatter_mask_map_rows)
    mask = torch.arange(5)[:, None] < torch.tensor([3, 0, 5, 4])
    expert, src = mask.T.nonzero(as_tuple=True)
    offsets = torch.tensor([0, 1, 1, 4])
    dst = torch.arange(len(src)) + offsets[expert]
    x = torch.arange(1, 6, dtype=torch.bfloat16)[:, None].repeat(1, 128)
    p = (torch.arange(1, 21).view_as(mask) * mask).float() / 32
    a = x.to("npu").requires_grad_()
    b = p.to("npu").requires_grad_()
    y, q, mapping, pad, aligned = moe_permute_and_pad_with_probs(
        a, b, mask.to("npu"), mask.sum(0).to("npu"), 4
    )
    _exact(pad, offsets)
    _exact(aligned, torch.tensor([4, 0, 8, 4]))
    rows = torch.zeros(16, x.shape[1], dtype=x.dtype)
    rows[dst] = x[src]
    expected_probs = torch.zeros(16)
    expected_probs[dst] = p[src, expert]
    _exact(y, rows)
    _exact(q, expected_probs)
    dy = torch.ones_like(y)
    dq = torch.arange(16, dtype=p.dtype)
    dx, dp = torch.autograd.grad((y, q), (a, b), (dy, dq.to("npu")))
    expected_dp = torch.zeros_like(p)
    expected_dp[src, expert] = dq[dst]
    _exact(dx, mask.sum(1, keepdim=True).to(x.dtype).expand_as(x))
    _exact(dp, expected_dp)

    values = y.detach().requires_grad_()
    weights = b.detach().requires_grad_()
    merged = moe_unpermute(values, mapping, weights, restore_shape=x.shape, pad_offsets=pad)
    _exact(merged, (x * p.sum(1, keepdim=True)).to(x.dtype))
    dv, dw = torch.autograd.grad(merged, (values, weights), torch.ones_like(merged))
    _exact(dv, expected_probs[:, None].to(x.dtype).expand_as(rows))
    _exact(dw, x.float().sum(1, keepdim=True) * mask)
    assert not compact and not scatter


@pytest.mark.parametrize(
    "sizes",
    [
        pytest.param([1], id="first"),
        pytest.param([0, 0, 256, 0, 1, 0], id="empty"),
        pytest.param([0, 1] + [0] * 249 + [257, 0, 51467, 0, 0], id="tail51725"),
    ],
)
def test_chunk_search_boundaries(request, monkeypatch, sizes):
    """The binary-search loads must be safe even with all optimizations disabled."""
    _set_sum_order(monkeypatch, None)
    launches = _record_launches(request, _chunk_sort_expand)
    n = sum(sizes)
    order = torch.arange(len(sizes) - 1, -1, -1)
    source = torch.cat(torch.arange(n).split(sizes)[::-1])
    x = (torch.arange(n) % 127).bfloat16()[:, None].repeat(1, 32)
    p = torch.arange(n, dtype=torch.float32)
    a, b = x.to("npu").requires_grad_(), p.to("npu").requires_grad_()
    y, q = moe_sort_chunks_by_index_with_probs(
        a, b, torch.tensor(sizes, device="npu", dtype=torch.int64), order.to("npu")
    )
    _exact(y, x[source])
    _exact(q, p[source])
    dx, dp = torch.autograd.grad((y, q), (a, b), (a.detach(), b.detach()))
    inverse = source.argsort()
    _exact(dx, x[inverse])
    _exact(dp, p[inverse])
    assert len(launches) == 1


@pytest.mark.parametrize("stage", ["row", "combine", "chunk"])
def test_permutation_launch_error_propagates(request, monkeypatch, stage):
    """Inject a host exception before launch. No device fault or fallback retry."""
    fast = _set_sum_order(monkeypatch, "1")
    kernel = {
        "row": _row_map_write_compact if fast else _row_map_write,
        "combine": _combine_mask_map_rows_compact if fast else _combine_mask_map_rows,
        "chunk": _chunk_sort_expand,
    }[stage]
    other_write = _record_launches(request, _row_map_write if fast else _row_map_write_compact)
    other_combine = _record_launches(
        request, _combine_mask_map_rows if fast else _combine_mask_map_rows_compact
    )
    attempts = []
    error = RuntimeError(f"injected {stage} launch failure")

    def fail(*_args, **_kwargs):
        attempts.append(stage)
        raise error

    kernel.add_pre_run_hook(fail)
    request.addfinalizer(lambda: kernel.pre_run_hooks.remove(fail))
    x = torch.ones(4096, 3072, device="npu", dtype=torch.bfloat16)
    mask = torch.zeros(4096, 256, dtype=torch.bool)
    mask[:, 0] = True
    if stage == "combine":
        values, mapping = moe_permute(x, mask.to("npu"), len(x), map_type="mask")
    with pytest.raises(RuntimeError) as caught:
        if stage == "row":
            moe_permute(x, mask.to("npu"), len(x), map_type="mask")
        elif stage == "combine":
            moe_unpermute(values, mapping, restore_shape=x.shape)
        else:
            moe_sort_chunks_by_index(
                x, torch.tensor([len(x)], device="npu"), torch.arange(1, device="npu")
            )
    assert caught.value is error and attempts == [stage]
    assert not other_write and not other_combine


@pytest.mark.parametrize("flag", ["1", "0"], ids=["on", "off"])
@pytest.mark.parametrize("experts", [1025, 4097, 8193, 65537])
def test_wide_probability_backward(monkeypatch, flag, experts):
    """A sparse row needs zero gradients even beyond the first probability tile."""
    _set_sum_order(monkeypatch, flag)
    tokens, hidden = 7, 32
    mask = torch.zeros(tokens, experts, dtype=torch.bool)
    mask[1:, [0, 1, experts // 2, experts - 1]] = True
    mask[-1, [experts // 2 - 1, experts - 2]] = True
    col, row = mask.T.nonzero(as_tuple=True)
    x = torch.arange(tokens, dtype=torch.bfloat16)[:, None].repeat(1, hidden)
    probs = torch.arange(1, 2 * experts * tokens + 1, dtype=torch.float32).view(tokens, -1)
    a = x.to("npu").requires_grad_()
    p = probs.to("npu")[:, ::2].requires_grad_()
    y, q, mapping = moe_permute_with_probs(a, p, mask.to("npu"), row.numel())
    _exact(y, x[row])
    _exact(q, probs[row, 2 * col])
    _exact(moe_unpermute(y, mapping, restore_shape=x.shape), x * mask.sum(1, keepdim=True))
    values = torch.arange(1, row.numel() + 1, dtype=torch.float32)
    dx, dp = torch.autograd.grad((y, q), (a, p), (torch.ones_like(y), values.to("npu")))
    expected = torch.zeros_like(mask, dtype=torch.float32)
    expected[row, col] = values
    _exact(dp, expected)
    _exact(dx, mask.sum(1, keepdim=True).expand_as(x).bfloat16())


@pytest.mark.parametrize("splits", [3, 1025, 8193])
def test_chunk_sort_strided_metadata_and_prefix_carry(splits):
    """Non-contiguous chunk counts and order must span every scan tile."""
    sizes = torch.zeros(splits, dtype=torch.int64)
    sizes[[0, 1, -1]] = torch.tensor([1, 1, 2])
    order = torch.arange(splits - 1, -1, -1)
    # The unused slots are valid but refer to the wrong chunk.
    metadata = torch.zeros(splits, 4, dtype=torch.int64)
    metadata[:, 0] = sizes
    metadata[:, 2] = order
    device = metadata.to("npu")
    x = torch.arange(4, dtype=torch.bfloat16)[:, None].repeat(1, 32)
    p = torch.arange(4, dtype=torch.float32)
    a, b = x.to("npu").requires_grad_(), p.to("npu").requires_grad_()
    y, q = moe_sort_chunks_by_index_with_probs(a, b, device[:, 0], device[:, 2])
    source = torch.tensor([2, 3, 1, 0])
    _exact(y, x[source])
    _exact(q, p[source])
    dx, dp = torch.autograd.grad((y, q), (a, b), (a.detach(), b.detach()))
    _exact(dx, x[source.argsort()])
    _exact(dp, p[source.argsort()])


def test_unpermute_checks_token_extent_before_launch():
    x = torch.ones(4, 32, dtype=torch.bfloat16, device="npu")
    mask = torch.ones((4, 2), dtype=torch.bool, device="npu")
    y, mapping = moe_permute(x, mask, num_out_tokens=8)
    with pytest.raises(ValueError, match="restore_shape"):
        moe_unpermute(y, mapping)
    _exact(moe_unpermute(y, mapping, restore_shape=x.shape), torch.full_like(x.cpu(), 2))
