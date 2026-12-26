# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Helper functions used in fusible operations."""

from __future__ import annotations
import math
from typing import Optional

import torch

from transformer_engine_torch import FP8TensorMeta
from ..torch_version import torch_version
from ..quantization import FP8GlobalStateManager
from ..tensor.float8_tensor import Float8Tensor
from ..quantized_tensor import QuantizedTensorStorage
from ..utils import canonicalize_dtype


def is_quantized_tensor(tensor: torch.Tensor | QuantizedTensorStorage) -> bool:
    """Check if tensor is a quantized tensor"""
    return isinstance(tensor, QuantizedTensorStorage)


def maybe_dequantize(
    tensor: torch.Tensor | QuantizedTensorStorage, dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Dequantize tensor to given dtype or just convert if not a quantized tensor"""
    if is_quantized_tensor(tensor):
        return tensor.dequantize(dtype=dtype)
    if dtype is not None and tensor.dtype != dtype:
        tensor = tensor.to(dtype)
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor


def _swiglu_components(
    x: torch.Tensor, clamp_value: Optional[float]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split the gate and linear halves, applying the asymmetric clamp in FP32."""
    gate, up = x.float().chunk(2, dim=-1)
    if clamp_value is not None:
        gate = gate.clamp_max(clamp_value)
        up = up.clamp(-clamp_value, clamp_value)
    return gate, up


def scaled_swiglu_forward(
    x: torch.Tensor, scales: torch.Tensor, clamp_value: Optional[float]
) -> torch.Tensor:
    """SwiGLU shared by the basic op and expert-parallel kernels.

    Round the activation to the input dtype before applying the routing weights.
    """
    gate, up = _swiglu_components(x, clamp_value)
    activation = (torch.nn.functional.silu(gate) * up).to(x.dtype)
    return (activation * scales.unsqueeze(-1)).to(x.dtype)


def scaled_swiglu_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    scales: torch.Tensor,
    clamp_value: Optional[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute the input and per-row scale gradients without rounding the scaled grad."""
    gate, up = _swiglu_components(x, clamp_value)
    silu = torch.nn.functional.silu(gate)
    grad_output = grad_output.float()
    # Scale gradients use the rounded activation from the forward pass.
    grad_scales = (grad_output * (silu * up).to(x.dtype)).sum(dim=-1)
    grad = grad_output * scales.unsqueeze(-1)
    # Release full-size FP32 intermediates before constructing the derivative
    # and the clamp masks. Each can be hundreds of MiB for expert batches.
    del grad_output
    grad_up = grad * silu
    del silu
    sigmoid = gate.sigmoid()
    grad_gate = grad * sigmoid * (1 + gate * (1 - sigmoid)) * up
    del sigmoid, gate, up, grad
    if clamp_value is not None:
        raw_gate, raw_up = x.chunk(2, dim=-1)
        grad_gate.mul_(raw_gate.float() <= clamp_value)
        grad_up.mul_(raw_up.float().abs() <= clamp_value)
    return torch.cat((grad_gate.to(x.dtype), grad_up.to(x.dtype)), dim=-1), grad_scales


def maybe_autocast_dtype(
    *,
    device_type: str = "cuda",
    default_dtype: Optional[torch.dtype] = None,
) -> torch.dtype:
    """Get autocast dtype if enabled"""

    if torch_version() >= (2, 4, 3):
        if torch.is_autocast_enabled(device_type):
            return torch.get_autocast_dtype(device_type)
    else:
        if torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype()
    return canonicalize_dtype(default_dtype)


def get_fp8_meta_from_fp8_tensor(tensor: Float8Tensor) -> tuple[FP8TensorMeta, int]:
    """Get FP8TensorMeta object and index corresponding to Float8Tensor

    Constructs FP8TensorMeta if needed.

    """

    # Check if tensor already has FP8 metadata
    if tensor._fp8_meta is not None:
        key = FP8GlobalStateManager.get_meta_tensor_key(
            forward=tensor._fp8_meta_forward,
        )
        return tensor._fp8_meta[key], tensor._fp8_meta_index

    # Create FP8TensorMeta class
    fp8_meta = FP8TensorMeta()
    fp8_meta.scale = tensor._scale_inv.reciprocal()
    fp8_meta.amax_history = torch.empty(1, 1, dtype=torch.float32, device=tensor.device)
    fp8_meta.scale_inv = tensor._scale_inv
    return fp8_meta, 0


def get_main_grad_from_param(
    weight_param: torch.nn.Parameter,
    *,
    op_label: str = "",
) -> torch.Tensor:
    """Refresh ``main_grad`` from FSDP (if applicable) and return it.
    Used by Megatron-LM-style wgrad fusion paths
    (``accumulate_into_main_grad=True``) to obtain the buffer the wgrad GEMM
    will write into.
    Raises if the parameter does not have a ``main_grad`` attribute or if it
    is ``None``.
    """
    if hasattr(weight_param, "__fsdp_param__"):
        weight_param.main_grad = weight_param.get_main_grad()
    if not hasattr(weight_param, "main_grad") or weight_param.main_grad is None:
        prefix = f"{op_label} " if op_label else ""
        raise RuntimeError(
            f"{prefix}operation is configured with accumulate_into_main_grad=True, "
            "but weight parameter does not have a valid main_grad attribute"
        )
    return weight_param.main_grad


def get_accumulate_flag_in_param(weight_param: torch.nn.Parameter) -> bool:
    """Return whether the wgrad GEMM should accumulate into ``main_grad``.

    Returns ``False`` (i.e. overwrite) when the parameter has
    ``overwrite_main_grad=True`` (used in Megatron-FSDP), and ``True``
    otherwise.
    """
    return not getattr(weight_param, "overwrite_main_grad", False)


def view_main_grad_as_grouped_buffer(
    main_grad: torch.Tensor,
    num_groups: int,
    weight_shape: tuple[int, ...],
    *,
    label: str = "",
) -> torch.Tensor:
    """Return ``main_grad`` viewed as ``(num_groups, *weight_shape)`` without copy.
    Raises if the numel doesn't match or if the existing stride pattern does
    not allow a zero-copy view to the grouped layout.
    """
    grouped_shape = (num_groups, *weight_shape)
    if tuple(main_grad.shape) == grouped_shape:
        return main_grad
    prefix = f"{label} " if label else "Grouped weight "
    if main_grad.numel() != math.prod(grouped_shape):
        raise RuntimeError(
            f"{prefix}main_grad expected shape {grouped_shape} or matching numel, "
            f"but got shape {tuple(main_grad.shape)}"
        )
    try:
        return main_grad.view(grouped_shape)
    except RuntimeError as e:
        raise RuntimeError(
            f"{prefix}main_grad must be viewable as {grouped_shape} without copy, "
            f"but got shape {tuple(main_grad.shape)} and stride "
            f"{tuple(main_grad.stride())}"
        ) from e


def get_dummy_wgrads_for_params(
    weight_params: list[torch.nn.Parameter],
) -> list[Optional[torch.Tensor]]:
    """Build dummy ``.grad`` placeholders for Megatron-LM wgrad-fusion params.

    For each parameter that exposes ``grad_added_to_main_grad``, set the flag
    to ``True`` and return a dummy wgrad tensor (zeroed if
    ``zero_out_wgrad`` is also set on the parameter). For parameters without
    the flag, the corresponding entry is ``None``.

    The returned list has the same length and order as ``weight_params``.
    """
    from ..module.base import get_dummy_wgrad  # pylint: disable=import-outside-toplevel

    out: list[Optional[torch.Tensor]] = []
    for wp in weight_params:
        if hasattr(wp, "grad_added_to_main_grad"):
            wp.grad_added_to_main_grad = True
            out.append(
                get_dummy_wgrad(
                    list(wp.size()),
                    wp.dtype,
                    zero=getattr(wp, "zero_out_wgrad", False),
                )
            )
        else:
            out.append(None)
    return out
