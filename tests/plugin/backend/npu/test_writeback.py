"""NPU writeback contracts for gradient scaling and grouped GEMM."""

import pytest
import torch

from transformer_engine.plugin.core.backends.vendor.npu.npu import NPUBackend


@pytest.mark.parametrize(
    "error", ["shape", "dtype", "device", "overlap", "expanded", "empty"]
)
def test_scale_checks_all_pairs_before_writing(error, monkeypatch):
    x = torch.tensor([1.0, float("inf")])
    y = torch.full_like(x, -7)
    bad = {
        "shape": torch.empty(1),
        "dtype": torch.empty(2, dtype=torch.int32),
        "device": torch.empty(2, device="meta"),
        "overlap": y.view_as(y),
        "expanded": torch.empty(1).expand(2),
        "empty": torch.empty(0),
    }[error]
    flag = torch.zeros(1, dtype=torch.int32)
    monkeypatch.setattr(
        torch,
        "_amp_foreach_non_finite_check_and_unscale_",
        lambda *_: pytest.fail("launched before validation"),
    )
    with pytest.raises((TypeError, ValueError)):
        NPUBackend().multi_tensor_scale_tensor(
            128, flag, [[x, x], [y, bad]], torch.tensor(0.5)
        )
    assert not flag.item() and not y._version and torch.all(y == -7)


def test_scale_contiguous_inplace_one_amp_call(monkeypatch):
    storage = torch.arange(8, dtype=torch.float32)
    inputs = [storage[:4], storage[4:], storage[:0]]
    flag = torch.ones(1, dtype=torch.int32)
    scale = torch.tensor([0.25])
    amp = torch._amp_foreach_non_finite_check_and_unscale_
    calls = []

    def check(grads, found_inf, multiplier):
        calls.append([id(t) for t in grads])
        assert multiplier is scale
        return amp(grads, found_inf, multiplier)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "_amp_foreach_non_finite_check_and_unscale_", check)
        patch.setattr(
            torch.Tensor, "item", lambda *_: pytest.fail("synchronous item()")
        )
        for tensors in ([inputs, inputs], [[], []]):
            assert (
                NPUBackend().multi_tensor_scale_tensor(128, flag, tensors, scale)
                is None
            )
    assert calls == [[id(t) for t in inputs[:2]]]
    assert flag.item() == 1
    torch.testing.assert_close(storage, torch.arange(8) * 0.25)


def test_scale_cross_alias_mixed_dtype_noncontiguous_and_nonfinite():
    x = torch.tensor([2, 4], dtype=torch.float16)
    y = torch.tensor([8, -6], dtype=torch.bfloat16)
    src = torch.tensor([2.0, float("inf"), float("nan")])
    dst = torch.zeros(6)
    flag = torch.zeros(1, dtype=torch.int32)
    NPUBackend().multi_tensor_scale_tensor(
        128, flag, [[x, y, src], [y, x, dst[::2]]], torch.tensor(0.5)
    )
    assert flag.item() == 1
    torch.testing.assert_close(x.float(), torch.tensor([4.0, -3.0]))
    torch.testing.assert_close(y.float(), torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(dst[::2], src * 0.5, equal_nan=True)
    assert not dst[1::2].count_nonzero()


@pytest.mark.parametrize("invalid", ["flag", "scale", "shape", "alias"])
def test_invalid_scale_metadata_leaves_input_unchanged(invalid):
    x = torch.tensor([2.0, 3.0])
    scale = torch.tensor([0.25])
    flag = torch.zeros(1, dtype=torch.int32)
    if invalid == "flag":
        flag = flag.long()
    elif invalid == "scale":
        scale = scale.half()
    elif invalid == "shape":
        scale = scale.expand(2)
    else:
        scale = x[:1]
    with pytest.raises((TypeError, ValueError)):
        NPUBackend().multi_tensor_scale_tensor(128, flag, [[x], [x]], scale)
    assert not x._version and not flag._version


def _list_gemm(backend, a, b, d, **kwargs):
    options = dict(
        transa=False,
        transb=False,
        D_type=d[0].dtype,
        m_splits=[len(t) for t in b],
        bias=[],
        bias_type=d[0].dtype,
        single_output=False,
        pre_gelu_out=[],
        grad=False,
        workspace=[],
        workspaceSizes=0,
        accumulate=False,
        use_split_accumulator=False,
        math_sm_count=0,
    )
    options.update(kwargs)
    return backend.te_general_grouped_gemm(A=a, B=b, D=d, **options)


@pytest.mark.parametrize(
    "bad", ["bias", "gelu", "split", "output", "alias", "leaf", "input", "later_read"]
)
def test_list_gemm_checks_last_group_before_launch(monkeypatch, bad):
    backend = NPUBackend()
    a = [torch.ones(2, 3), torch.ones(2, 4)]
    b = [torch.ones(1, 2), torch.ones(1, 2)]
    d = [torch.full((1, 3), 7.0), torch.full((1, 4), 7.0)]
    bias = [torch.ones(3), torch.ones(4)]
    gelu = [torch.zeros_like(t) for t in d]
    splits = [1, 1]
    if bad == "bias":
        bias[1] = torch.ones(3)
    elif bad == "gelu":
        gelu[1] = torch.ones(1, 2)
    elif bad == "split":
        splits[1] = 3
    elif bad == "output":
        d[1] = d[1].int()
    elif bad == "alias":
        gelu[1] = d[1]
    elif bad == "leaf":
        d[1].requires_grad_()
    elif bad == "later_read":
        b[1] = d[0][:, :2]
    else:
        a[1] = a[1].bfloat16()
    monkeypatch.setattr(
        backend, "generic_gemm", lambda **kw: pytest.fail("launched GEMM")
    )
    with pytest.raises((TypeError, ValueError)):
        _list_gemm(backend, a, b, d, bias=bias, pre_gelu_out=gelu, m_splits=splits)
    assert not d[0]._version and not gelu[0]._version


@pytest.mark.parametrize("accumulate", [False, True])
def test_empty_wgrad_preserves_only_accumulated_output(accumulate):
    a = [torch.empty(0, 3), torch.empty(0, 3)]
    b = [torch.empty(0, 2), torch.empty(0, 2)]
    d = [torch.full((4, 3), 17.0)]
    bias = [torch.ones(2), torch.ones(2)]
    gelu = [torch.ones_like(d[0])]
    returned = _list_gemm(
        NPUBackend(),
        a,
        b,
        d,
        transb=True,
        grad=True,
        single_output=True,
        bias=bias,
        pre_gelu_out=gelu,
        accumulate=accumulate,
    )
    assert returned is bias
    assert torch.all(d[0] == (17 if accumulate else 0))
    assert not torch.cat(bias).count_nonzero() and not gelu[0].count_nonzero()


@pytest.fixture
def device_backend():
    backend = NPUBackend()
    if not backend.is_available():
        pytest.skip("Ascend NPU required")
    return backend


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_npu_scale_reports_nonfinite_and_scales_in_place(device_backend, dtype):
    x = torch.tensor([2.0, float("inf"), float("nan")], device="npu", dtype=dtype)
    flag = torch.zeros(1, device="npu", dtype=torch.int32)
    device_backend.multi_tensor_scale_tensor(
        128, flag, [[x], [x]], torch.tensor(0.5, device="npu")
    )
    assert flag.cpu().item() == 1
    torch.testing.assert_close(
        x.float().cpu(), torch.tensor([1.0, float("inf"), float("nan")]), equal_nan=True
    )


@pytest.mark.parametrize("accumulate", [False, True])
def test_npu_partial_empty_native_wgrad(device_backend, accumulate):
    a = [torch.ones(r, 16, dtype=torch.bfloat16, device="npu") for r in (3, 0, 5)]
    b = [torch.ones_like(t) for t in a]
    d = [torch.full((48, 16), 2.0, device="npu", dtype=torch.bfloat16)]
    _list_gemm(
        device_backend,
        a,
        b,
        d,
        transb=True,
        grad=True,
        single_output=True,
        accumulate=accumulate,
    )
    for actual, size in zip(d[0].cpu().chunk(3), (3, 0, 5)):
        assert torch.all(actual == size + 2 * accumulate)


@pytest.mark.parametrize("accumulate", [False, True])
def test_npu_wgrad_accumulate_only_reads_d(device_backend, accumulate):
    rows = (3, 0, 5)
    a = [torch.ones(r, 16, dtype=torch.bfloat16, device="npu") for r in rows]
    b = [torch.full((r, 32), 2.0, dtype=torch.bfloat16, device="npu") for r in rows]
    d = [torch.full((32, 16), 7.0, device="npu") for _ in rows]
    bias = [
        torch.full((32,), float("nan"), dtype=torch.bfloat16, device="npu")
        for _ in rows
    ]
    returned = _list_gemm(
        device_backend,
        a,
        b,
        d,
        transb=True,
        grad=True,
        bias=bias,
        bias_type=torch.bfloat16,
        accumulate=accumulate,
    )
    assert returned is bias
    for actual, bgrad, size in zip(d, bias, rows):
        assert torch.all(actual.cpu() == 2 * size + 7 * accumulate)
        assert torch.all(bgrad.cpu() == 2 * size)


def _packed(rows, cols, *, value=1.0, dtype=torch.bfloat16):
    from transformer_engine.pytorch.tensor.storage.grouped_tensor_storage import (
        GroupedTensorStorage,
    )

    shape = (sum(rows), cols)
    data = (
        None
        if value is None
        else torch.full(shape, value, device="npu", dtype=dtype).flatten()
    )
    return GroupedTensorStorage(
        shape=shape,
        dtype=dtype,
        num_tensors=len(rows),
        data=data,
        quantizer=None,
        first_dims=(
            torch.tensor(rows, dtype=torch.int64, device="npu")
            if len(set(rows)) > 1
            else None
        ),
    )


def _packed_gemm(backend, a, b, d, layout="TN", **kwargs):
    method = backend.te_general_grouped_gemm_for_grouped_tensor
    if isinstance(a, list):
        method = backend.te_general_grouped_gemm_for_discrete_in
    if isinstance(d, list):
        method = backend.te_general_grouped_gemm_for_discrete_out
    options = dict(
        bias=None,
        bias_scale=None,
        alpha=None,
        beta=None,
        workspace_setup=None,
        workspace_cublas=None,
        use_split_accumulator=False,
        math_sm_count=0,
    )
    options.update(kwargs)
    return method(a, layout[0] == "T", b, layout[1] == "T", d, **options)


@pytest.mark.parametrize("layout", ["TN", "NN", "NT"])
@pytest.mark.parametrize("splits", [(0,), (2,), (0, 0), (2, 0, 3)])
def test_native_output_storage(device_backend, monkeypatch, layout, splits):
    import torch_npu

    groups = len(splits)
    a = _packed(splits if layout == "NT" else (16,) * groups, 32)
    b = _packed(splits, 32 if layout == "TN" else 16)
    d = _packed(
        (16,) * groups if layout == "NT" else splits,
        16 if layout == "TN" else 32,
        value=None,
    )
    native = torch_npu.npu_grouped_matmul
    outputs = []

    def capture(*args, **kwargs):
        result = native(*args, **kwargs)
        outputs.extend(result)
        return result

    monkeypatch.setattr(torch_npu, "npu_grouped_matmul", capture)
    assert _packed_gemm(device_backend, a, b, d, layout) is d
    actual = d.rowwise_data.view(d.logical_shape)
    if layout == "NT":
        for result, rows in zip(actual.cpu().chunk(groups), splits):
            assert torch.all(result == rows)
    else:
        assert torch.all(actual.cpu() == b.logical_shape[1])
        if groups > 1 and sum(splits):
            assert len(outputs) == 1 and outputs[0].data_ptr() == actual.data_ptr()


@pytest.mark.parametrize("discrete", [False, True])
def test_validate_epilogue_before_gemm_and_write_once(
    device_backend, monkeypatch, discrete
):
    import torch_npu

    a = _packed((16, 16), 32)
    if discrete:
        a = list(a.rowwise_data.view(2, 16, 32).unbind(0))
    b = _packed((1, 2), 32)
    d = _packed((1, 2), 16, value=4)
    d.rowwise_data[:16].fill_(float("nan"))
    alpha = torch.tensor([0.5, 0.25], device="npu")
    beta = torch.tensor([0.0, -0.5], device="npu")
    bias = _packed((1, 1), 16, value=2)
    scale = torch.tensor([0.25, -0.5, 2.0], device="npu")
    kwargs = dict(alpha=alpha, beta=beta, bias=bias, bias_scale=scale)
    version = d.rowwise_data._version
    with monkeypatch.context() as patch:
        patch.setattr(
            torch_npu,
            "npu_grouped_matmul",
            lambda *a, **k: pytest.fail("launched GEMM"),
        )
        for invalid in (
            dict(bias_scale=scale[:1]),
            dict(bias=None),
            dict(bias=_packed((1, 1), 8)),
            dict(beta=beta[:1]),
            dict(alpha=alpha.half()),
        ):
            with pytest.raises((ValueError, TypeError)):
                _packed_gemm(device_backend, a, b, d, **(kwargs | invalid))
            assert d.rowwise_data._version == version
    assert _packed_gemm(device_backend, a, b, d, **kwargs) is d
    assert d.rowwise_data._version == version + 1
    expected = torch.tensor([16.5, 5.0, 10.0]).view(-1, 1).expand(3, 16)
    torch.testing.assert_close(d.rowwise_data.view(3, 16).float().cpu(), expected)


@pytest.mark.parametrize("rows,k,n", [(0, 8, 16), (3, 0, 16), (3, 8, 0)])
@pytest.mark.parametrize("mode", ["dense", "discrete_in", "discrete_out"])
def test_zero_dimensions_skip_kernel_and_preserve_beta(
    device_backend, mode, rows, k, n
):
    a = _packed((n, n), k)
    b = _packed((rows, rows), k)
    d = _packed((rows, rows), n, value=2)
    output = d.rowwise_data
    if mode == "discrete_in":
        a = list(a.rowwise_data.view(2, n, k).unbind(0))
    if mode == "discrete_out":
        d = list(output.view(2, rows, n).unbind(0))
    alpha = torch.ones(2, device="npu")
    beta = torch.tensor([0.0, 0.5], device="npu")
    assert _packed_gemm(device_backend, a, b, d, alpha=alpha, beta=beta) is d
    first, second = output.view(2, rows, n).cpu()
    assert torch.all(first == 0) and torch.all(second == 1)


@pytest.mark.parametrize("layout", ["TN", "NN", "NT"])
@pytest.mark.parametrize("beta", [0.0, 1.0, None])
def test_no_work_with_reserved_capacity(device_backend, monkeypatch, layout, beta):
    import torch_npu
    from transformer_engine.pytorch.tensor.storage.grouped_tensor_storage import (
        GroupedTensorStorage,
    )

    def empty_groups(cols):
        return GroupedTensorStorage.make_grouped_tensor(
            num_tensors=2,
            first_dims=torch.zeros(2, dtype=torch.int64, device="npu"),
            last_dims=None,
            logical_first_dim=16,
            logical_last_dim=cols,
            quantizer=None,
            device=torch.device("npu"),
            dtype=torch.bfloat16,
        )

    a = empty_groups(32) if layout == "NT" else _packed((16, 16), 32)
    b = empty_groups(32 if layout == "TN" else 16)
    d = (
        _packed((16, 16), 32)
        if layout == "NT"
        else empty_groups(16 if layout == "TN" else 32)
    )
    if beta is None:
        d.rowwise_data = None
        kwargs = {}
    else:
        d.rowwise_data.fill_(7)
        kwargs = dict(
            alpha=torch.ones(2, device="npu"), beta=torch.full((2,), beta, device="npu")
        )

    def unexpected(*args, **kwargs):
        pytest.fail("zero splits must not launch grouped GEMM or read device counts")

    with monkeypatch.context() as patch:
        patch.setattr(torch_npu, "npu_grouped_matmul", unexpected)
        patch.setattr(torch_npu, "npu_grouped_matmul_add_", unexpected)
        patch.setattr(torch.Tensor, "tolist", unexpected)
        patch.setattr(torch.Tensor, "item", unexpected)
        assert _packed_gemm(device_backend, a, b, d, layout, **kwargs) is d
    assert d.rowwise_data.numel() == d.logical_shape[0] * d.logical_shape[1]
    expected = 0 if beta is None or (layout == "NT" and beta == 0) else 7
    assert torch.all(d.rowwise_data.cpu() == expected)


def test_discrete_out_rejects_overlapping_destinations(device_backend):
    a = _packed((2, 2), 16)
    d = torch.ones(16, 16, device="npu", dtype=torch.float32)
    coeff = torch.ones(2, device="npu")
    with pytest.raises(ValueError, match="overlap"):
        _packed_gemm(
            device_backend, a, a, [d, d.view_as(d)], "NT", alpha=coeff, beta=coeff
        )
    with pytest.raises(ValueError, match="overlap"):
        _packed_gemm(
            device_backend, a, a, [d, d.clone()], "NT", alpha=d[0, :2], beta=coeff
        )
    assert torch.all(d.cpu() == 1)
