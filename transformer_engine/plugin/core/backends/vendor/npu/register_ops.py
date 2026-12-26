# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""
NPU backend operator registrations.

This module registers all Ascend NPU PyTorch implementations into the
TE-FL plugin registry.
"""

from __future__ import annotations

import functools

from transformer_engine.plugin.core.types import BackendImplKind, OpImpl


def _bind_is_available(fn, is_available_fn):
    """Wrap a function and bind _is_available attribute for OpImpl.is_available() check."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    wrapper._is_available = is_available_fn
    return wrapper


def register_builtins(registry) -> None:
    """
    Register all NPU operator implementations.

    Args:
        registry: Registry to register into
    """
    from . import npu
    from .npu import NPUBackend, is_moe_available, supports_moe_group

    backend = NPUBackend()

    if not backend.is_available():
        return

    from transformer_engine.plugin.core.moe import MoeBackend

    from . import moe_capabilities, moe_overlap, triton_mla_rope, triton_router

    moe_backend = MoeBackend(
        device_type="npu",
        enabled=moe_capabilities.enabled,
        supports_group=supports_moe_group,
        local_capabilities=moe_capabilities.local_capabilities,
    )

    is_avail = backend.is_available

    def bind_moe_group(fn):
        wrapped = _bind_is_available(fn, is_moe_available)
        wrapped._moe_backend = moe_backend
        return wrapped

    impls = [
        OpImpl(
            op_name="hadamard_transform",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.hadamard_transform, is_avail),
            vendor="NPU",
            priority=100,
        ),
        OpImpl(
            op_name="sequence_parallel_linear",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.sequence_parallel_linear, is_avail),
            vendor="NPU",
            priority=100,
            allow_fallback=False,
        ),
        # FlashAttention class getter
        OpImpl(
            op_name="get_flash_attention_class",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.get_flash_attention_class, is_avail),
            vendor="NPU",
            priority=100,
        ),
        OpImpl(
            op_name="packed_csa_attention",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(npu.packed_csa_attention, is_avail),
            vendor="NPU",
            priority=100,
        ),
        OpImpl(
            op_name="packed_csa_indexer_topk",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(npu.packed_csa_indexer_topk, is_avail),
            vendor="NPU",
            priority=100,
        ),
        OpImpl(
            op_name="packed_csa_attention_with_loss",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(npu.packed_csa_attention_with_loss, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # LayerNorm forward
        OpImpl(
            op_name="layernorm_fwd",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.layernorm_fwd, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # LayerNorm backward
        OpImpl(
            op_name="layernorm_bwd",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.layernorm_bwd, is_avail),
            vendor="NPU",
            priority=100,
        ),
        OpImpl(
            op_name="mla_interleaved_rope",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.mla_interleaved_rope, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # RMSNorm forward
        OpImpl(
            op_name="rmsnorm_fwd",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.rmsnorm_fwd, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # RMSNorm backward
        OpImpl(
            op_name="rmsnorm_bwd",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.rmsnorm_bwd, is_avail),
            vendor="NPU",
            priority=100,
        ),
        OpImpl(
            op_name="triton_mla_interleaved_rope",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(triton_mla_rope.mla_interleaved_rope, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # Multi-tensor scale
        OpImpl(
            op_name="multi_tensor_scale",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.multi_tensor_scale, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # Multi-tensor scale with a device-resident scale tensor
        OpImpl(
            op_name="multi_tensor_scale_tensor",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.multi_tensor_scale_tensor, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # Multi-tensor L2 norm
        OpImpl(
            op_name="multi_tensor_l2norm",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.multi_tensor_l2norm, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # Multi-tensor Adam/AdamW
        OpImpl(
            op_name="multi_tensor_adam",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.multi_tensor_adam, is_avail),
            vendor="NPU",
            priority=100,
        ),
        OpImpl(
            op_name="multi_tensor_adam_param_remainder",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.multi_tensor_adam_param_remainder, is_avail),
            vendor="NPU",
            priority=100,
            allow_fallback=False,
        ),
        # Multi-tensor compute scale and scale_inv
        OpImpl(
            op_name="multi_tensor_compute_scale_and_scale_inv",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.multi_tensor_compute_scale_and_scale_inv, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # Multi-tensor compute scale_inv E8M0
        OpImpl(
            op_name="multi_tensor_compute_scale_inv_e8m0",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.multi_tensor_compute_scale_inv_e8m0, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # cublas streams will not use on Ascend NPU
        OpImpl(
            op_name="get_num_cublas_streams",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.get_num_cublas_streams, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # cuDNN is not available on Ascend NPU.
        OpImpl(
            op_name="get_cudnn_version",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.get_cudnn_version, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # Attention backend selector
        OpImpl(
            op_name="get_attention_backend",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.get_attention_backend, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # Multi-tensor: unscale + L2 norm
        OpImpl(
            op_name="multi_tensor_unscale_l2norm",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.multi_tensor_unscale_l2norm, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # ===================== Discrete GroupedTensor GEMM adaptation =====================
        OpImpl(
            op_name="te_general_grouped_gemm_for_discrete_in",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.te_general_grouped_gemm_for_discrete_in, is_avail),
            vendor="NPU",
            priority=100,
        ),
        OpImpl(
            op_name="te_general_grouped_gemm_for_discrete_out",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.te_general_grouped_gemm_for_discrete_out, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # Generic GEMM
        OpImpl(
            op_name="generic_gemm",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.generic_gemm, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # ===================== splits_to_offsets adaptation =====================
        OpImpl(
            op_name="splits_to_offsets",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.splits_to_offsets, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # Grouped GEMM
        OpImpl(
            op_name="te_general_grouped_gemm",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.te_general_grouped_gemm, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # MoE Top-K routing
        OpImpl(
            op_name="fused_topk_with_score_function_fwd",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                triton_router.fused_topk_with_score_function_fwd, is_avail
            ),
            vendor="NPU",
            priority=100,
        ),
        OpImpl(
            op_name="fused_topk_with_score_function_bwd",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                triton_router.fused_topk_with_score_function_bwd, is_avail
            ),
            vendor="NPU",
            priority=100,
        ),
        # MoE auxiliary scoring
        OpImpl(
            op_name="fused_score_for_moe_aux_loss_fwd",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                triton_router.fused_score_for_moe_aux_loss_fwd, is_avail
            ),
            vendor="NPU",
            priority=100,
        ),
        OpImpl(
            op_name="fused_score_for_moe_aux_loss_bwd",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                triton_router.fused_score_for_moe_aux_loss_bwd, is_avail
            ),
            vendor="NPU",
            priority=100,
        ),
        # MoE auxiliary loss
        OpImpl(
            op_name="fused_moe_aux_loss_fwd",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                triton_router.fused_moe_aux_loss_fwd, is_avail
            ),
            vendor="NPU",
            priority=100,
        ),
        OpImpl(
            op_name="fused_moe_aux_loss_bwd",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(
                triton_router.fused_moe_aux_loss_bwd, is_avail
            ),
            vendor="NPU",
            priority=100,
        ),
        # Dense GroupedTensor GEMM adaptation
        OpImpl(
            op_name="te_general_grouped_gemm_for_grouped_tensor",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.te_general_grouped_gemm_for_grouped_tensor, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # NPU grouped matmul does not require CUDA pointer-setup workspace.
        OpImpl(
            op_name="get_grouped_gemm_setup_workspace_size",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(backend.get_grouped_gemm_setup_workspace_size, is_avail),
            vendor="NPU",
            priority=100,
        ),
        # ===================== MoE EP overlap =====================
        # Once EP communication starts, no rank may retry a failed operation
        # using a different backend.
        OpImpl(
            op_name="ep_prepare",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=bind_moe_group(moe_overlap.ep_prepare),
            vendor="NPU",
            priority=100,
            allow_fallback=False,
        ),
        OpImpl(
            op_name="ep_dispatch_gemm_fwd",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=bind_moe_group(moe_overlap.ep_dispatch_gemm_fwd),
            vendor="NPU",
            priority=100,
            allow_fallback=False,
        ),
        OpImpl(
            op_name="ep_combine_gemm_fwd",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=bind_moe_group(moe_overlap.ep_combine_gemm_fwd),
            vendor="NPU",
            priority=100,
            allow_fallback=False,
        ),
        OpImpl(
            op_name="ep_combine_gemm_bwd",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=bind_moe_group(moe_overlap.ep_combine_gemm_bwd),
            vendor="NPU",
            priority=100,
            allow_fallback=False,
        ),
        OpImpl(
            op_name="ep_dispatch_gemm_bwd",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=bind_moe_group(moe_overlap.ep_dispatch_gemm_bwd),
            vendor="NPU",
            priority=100,
            allow_fallback=False,
        ),
    ]

    impls.extend(_triton_permutation_impls(is_avail))

    registry.register_many(impls)


# Triton APIs claimed by NPU, named after the TE function each replaces.
# Dispatch selects per operator, so this list grows one entry at a time;
# anything left out stays on te.native.
#
# Register only APIs implemented by the NPU backend.
#
# One caveat when editing: entries are independent only while they stay
# equivalent to native. An implementation that encodes row_id_map its own way
# has to cover the APIs on both ends of that map (see triton_permutation.py).
_TRITON_PERMUTATION_APIS = (
    "make_row_id_map",
    "permute_with_mask_map",
    "unpermute_with_mask_map",
    # "unpermute_with_mask_map_bwd_with_merging_probs",
    "make_chunk_sort_map",
    "sort_chunks_by_map",
)


def _triton_permutation_impls(is_available_fn) -> list:
    """Build OpImpls for the Triton permutation APIs claimed by NPU."""
    from . import triton_permutation

    return [
        OpImpl(
            op_name=f"triton_{api_name}",
            impl_id="vendor.npu",
            kind=BackendImplKind.VENDOR,
            fn=_bind_is_available(getattr(triton_permutation, api_name), is_available_fn),
            vendor="NPU",
            priority=100,
        )
        for api_name in _TRITON_PERMUTATION_APIS
    ]
