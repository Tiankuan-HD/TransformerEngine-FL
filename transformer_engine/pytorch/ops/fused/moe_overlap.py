# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Joint forward/backward fusion of expert dispatch, grouped MLP and combine."""

from __future__ import annotations

from contextlib import contextmanager

import torch
import transformer_engine_torch as tex

from ...cpu_offload import is_cpu_offload_enabled
from ..basic import GroupedLinear, MoeCombine, MoeDispatch, ScaledSwiGLU
from ..fuser import register_forward_backward_fusion
from ..op import FusedOperation, FusibleOperation, OperationContext

_WINDOW = (MoeDispatch, GroupedLinear, ScaledSwiGLU, GroupedLinear, MoeCombine)


def _supported_linear(op, groups, features_in, features_out, alignment):
    weight = getattr(op, "weight", None)
    return (
        op.single_grouped_weight
        and not op.has_bias
        and not op.need_backward_dw()
        and not op._accumulate_into_main_grad
        and op.split_alignment == alignment
        and op.num_groups == groups
        and op.in_features == features_in
        and op.out_features == features_out
        and isinstance(weight, torch.nn.Parameter)
        and weight.shape == (groups, features_out, features_in)
        and weight.is_contiguous()
        and getattr(weight, "quantizer", None) is None
    )


def _matches(dispatch, fc1, activation, fc2, combine):
    """Check the channel graph as well as the mathematical operation."""
    from ...ep import supports_moe_spec

    config = dispatch.config
    counts, weights = dispatch._extra_output_channels
    hidden, ffn = config.hidden_dim, fc2.in_features
    local, alignment = config.num_local_experts, config.alignment
    return (
        combine.config == config
        and dispatch.buffer is combine.buffer
        and getattr(dispatch.buffer, "config", None) == config
        and not any(dispatch._extra_output_to_caller)
        and dispatch._extra_input_channels == [None, None]
        and combine._extra_input_channels == [None]
        and counts is not None
        and weights is not None
        and counts != weights
        and fc1._extra_input_channels == fc2._extra_input_channels == [counts]
        and activation._extra_input_channels == [weights]
        and activation.glu_interleave_size is None
        and not activation.activation_recompute_in_mlp
        and activation.clamp_value == config.clamp_value
        and activation.preserve_fp32_scales
        and supports_moe_spec(config, ffn)
        and _supported_linear(fc1, local, hidden, 2 * ffn, alignment)
        and _supported_linear(fc2, local, ffn, hidden, alignment)
        and fc1.weight.device == fc2.weight.device
        and fc1.weight.dtype == fc2.weight.dtype
        and fc1.weight.dtype == config.payload_dtype
    )


def _supported_input(config, tokens, topk_idx, topk_weights, combine_idx):
    return (
        tokens.ndim == 2
        and tokens.size(1) == config.hidden_dim
        and tokens.dtype == config.payload_dtype
        and tokens.is_contiguous()
        and isinstance(topk_idx, torch.Tensor)
        and isinstance(topk_weights, torch.Tensor)
        and topk_idx is combine_idx
        and topk_idx.shape == topk_weights.shape == (tokens.size(0), config.top_k)
        and topk_idx.device == topk_weights.device == tokens.device
        and topk_idx.dtype in (torch.int32, torch.int64)
        and topk_weights.dtype == torch.float32
        and topk_idx.is_contiguous()
        and topk_weights.is_contiguous()
    )


@contextmanager
def _ep_stage(buffer, name):
    """Preserve backend failures, including their original types and tracebacks."""
    from ...ep import MoeOverlapUnsupported

    try:
        yield
    except MoeOverlapUnsupported as exc:
        if name == "ep_prepare" and not buffer.payload_started:
            raise
        # Switching paths after the first payload can deadlock the EP group.
        raise RuntimeError(
            f"{name} cannot fall back after ep_prepare on EP rank {buffer.config.ep_group.rank()}"
        ) from exc
    except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
        if hasattr(exc, "add_note"):
            exc.add_note(f"FusedMoE {name}, EP rank {buffer.config.ep_group.rank()}")
        raise


class FusedMoE(FusedOperation):
    """Run a BF16/FP16 expert-parallel MLP using the five TE EP operations.

    Construct a Sequential of MoeDispatch, GroupedLinear, ScaledSwiGLU,
    GroupedLinear and MoeCombine. The operation fuser selects this implementation
    for compatible sequences on an enabled EP backend.
    """

    @classmethod
    def is_supported(cls, device=None) -> bool:
        """Check the process-local bindings without contacting the EP group."""
        from ...ep import is_moe_overlap_available

        return is_moe_overlap_available(device=device, require_enabled=True)

    def __init__(self, *, dispatch, fc1, activation, fc2, combine):
        super().__init__((dispatch, fc1, activation, fc2, combine))

    def fuser_preflight(self, input_, *, first, backward, basic_op_extra_inputs, basic_op_kwargs):
        """Validate the leading expert window before executing the pipeline."""
        from ...ep import _agree_moe_overlap, _agreement_device, query_moe_capabilities

        dispatch, fc1, _, fc2, _ = self.basic_ops
        config = dispatch.config
        device = _agreement_device(config.ep_group, getattr(input_, "device", None))
        limits = binding = None
        reason = "invalid_operands_or_channels"
        ffn_dim = getattr(fc2, "in_features", config.ffn_dim)
        try:
            (topk_idx, topk_weights), _, _, _, (combine_idx,) = basic_op_extra_inputs
            # Recheck inputs, parameter storage and the policy on cached sequences.
            # MoeDispatch performs this same vote if the pattern failed on a peer.
            supported = (
                first
                and _matches(*self.basic_ops)
                and fc1.weight.device == input_.device
                and _supported_input(config, input_, topk_idx, topk_weights, combine_idx)
                and not any(basic_op_kwargs)
                and not is_cpu_offload_enabled()
            )
            if supported:
                caps = query_moe_capabilities(
                    config, ffn_dim, device, tensors=(input_, fc1.weight, fc2.weight)
                )
                limits, binding = caps.native_limits, caps.binding
                supported = caps.operations_available and caps.native and binding is not None
                reason = "unsupported_native"
        except (
            ImportError,
            RuntimeError,
            ValueError,
            TypeError,
            AttributeError,
            IndexError,
            OSError,
            KeyError,
        ):
            # Local metadata failures still join the common vote. Communication
            # errors occur only after the vote and are allowed to propagate.
            supported = False
            limits = None
            reason = "local_metadata_error"
        _agree_moe_overlap(
            config,
            device,
            matched=supported,
            ffn_dim=ffn_dim,
            backward=backward,
            limits=limits,
            reason=reason,
            impl_id=binding.impl_id if supported else "",
        )
        return {"limits": limits, "binding": binding}

    def fuser_forward(
        self,
        basic_op_ctxs: list[OperationContext],
        input_: torch.Tensor,
        *,
        basic_op_extra_inputs,
        basic_op_kwargs,
        **_unused,
    ):
        dispatch, fc1, _, fc2, _ = self.basic_ops
        config = dispatch.config
        topk_idx, topk_weights = basic_op_extra_inputs[0]
        backward = any(ctx.requires_grad for ctx in basic_op_ctxs)
        prepared = basic_op_kwargs[0]
        buffer = dispatch.buffer.new_state(
            input_.device, topk_idx.dtype, binding=prepared["binding"]
        )
        buffer.limits = prepared["limits"]
        # A checkpoint's first pass has no backward. MC2 can omit permute_out
        # on every rank; the recomputed forward will request it again.
        buffer.save_input = backward
        tokens_per_expert = input_.new_empty(config.num_local_experts, dtype=torch.int64)
        # Leave a word of front padding to align the vector of expert row ends.
        expert_token_offsets = input_.new_empty(config.num_local_experts + 2, dtype=torch.int64)[1:]
        fc1_weight, fc2_weight = fc1.weight, fc2.weight
        with buffer.bind():
            with _ep_stage(buffer, "ep_prepare"):
                tex.ep_prepare(
                    buffer.handle_mem, topk_idx, tokens_per_expert, buffer.top_k, buffer.alignment,
                    buffer.total_recv_tokens, expert_token_offsets[:-1],
                )  # fmt: skip
            buffer.payload_started = True
            with _ep_stage(buffer, "ep_dispatch_gemm_fwd"):
                recv_tokens, recv_topk_weights, gemm_out, act_out = tex.ep_dispatch_gemm_fwd(
                    buffer.handle_mem, topk_idx, input_, topk_weights, fc1_weight,
                    tokens_per_expert, expert_token_offsets, buffer.top_k,
                    buffer.alignment, buffer.total_recv_tokens, glu_gate_then_up=True,
                )  # fmt: skip
            result = torch.empty_like(input_)
            with _ep_stage(buffer, "ep_combine_gemm_fwd"):
                tex.ep_combine_gemm_fwd(
                    buffer.handle_mem, act_out, expert_token_offsets, fc2_weight,
                    None, result, buffer.top_k, buffer.alignment, buffer.topk_idx_dtype,
                )  # fmt: skip

        if backward:
            ctx = basic_op_ctxs[0]
            ctx.buffer = buffer
            ctx.save_for_backward(
                recv_tokens if fc1_weight.requires_grad else None,
                recv_topk_weights,
                gemm_out,
                act_out if fc2_weight.requires_grad else None,
                expert_token_offsets,
                fc1_weight,
                fc2_weight,
            )
        return result, [(tokens_per_expert, recv_topk_weights), (), (), (), ()]

    def fuser_backward(
        self,
        basic_op_ctxs: list[OperationContext],
        grad_output: torch.Tensor,
        *,
        basic_op_grad_extra_outputs,
        **_unused,
    ):
        ctx = basic_op_ctxs[0]
        buffer = ctx.buffer
        recv_tokens, recv_weights, gemm_out, act_out, offsets, w1, w2 = ctx.saved_tensors
        rows, hidden = gemm_out.size(0), buffer.config.hidden_dim
        grad_result = grad_output.to(buffer.payload_dtype).contiguous()
        compact = buffer.alignment == 1 and buffer.binding.backend.compact_backward
        grad_expert_out = None if compact else grad_result.new_empty(rows, hidden)
        grad_gemm_out = torch.empty_like(gemm_out)
        # A downstream operation may also consume the routing channel. The
        # backend adds its own contribution in-place, so give it private storage.
        extra_grad = basic_op_grad_extra_outputs[0][1]
        if extra_grad is None:
            grad_recv_weights = torch.zeros_like(recv_weights)
        else:
            grad_recv_weights = extra_grad.to(
                torch.float32, memory_format=torch.contiguous_format, copy=True
            )
        dw2 = torch.empty_like(w2) if act_out is not None and not compact else None
        with buffer.bind():
            with _ep_stage(buffer, "ep_combine_gemm_bwd"):
                product = tex.ep_combine_gemm_bwd(
                    buffer.handle_mem, grad_result, gemm_out, recv_weights, offsets, w2,
                    grad_expert_out, grad_gemm_out, grad_recv_weights, buffer.top_k,
                    buffer.alignment, buffer.topk_idx_dtype, glu_gate_then_up=True,
                    wgrad_input=act_out, weight_grad=dw2, accumulate_weight_grad=False,
                )  # fmt: skip
                if compact:
                    dw2 = product
            del grad_expert_out
            dw1 = torch.empty_like(w1) if recv_tokens is not None and not compact else None
            grad_tokens = torch.empty_like(grad_result)
            grad_topk_weights = recv_weights.new_empty(grad_result.size(0), buffer.top_k)
            with _ep_stage(buffer, "ep_dispatch_gemm_bwd"):
                product = tex.ep_dispatch_gemm_bwd(
                    buffer.handle_mem, grad_gemm_out, grad_recv_weights, offsets, w1,
                    None, grad_tokens, grad_topk_weights, buffer.top_k,
                    buffer.alignment, buffer.topk_idx_dtype, wgrad_input=recv_tokens,
                    weight_grad=dw1, accumulate_weight_grad=False,
                )  # fmt: skip
                if compact:
                    dw1 = product
        if not ctx.requires_grad:
            grad_tokens = grad_topk_weights = None
        return (
            grad_tokens,
            [(), (dw1,), (), (dw2,), ()],
            [(None, grad_topk_weights), (None,), (None,), (None,), (None,)],
        )


def fuse_moe_overlap_ops(
    ops: list[FusibleOperation], *, recipe=None, **_unused
) -> list[FusibleOperation]:
    """Give the complete EP sequence priority over the grouped MLP fusion."""
    if recipe is not None:
        return ops
    out = []
    index = 0
    while index < len(ops):
        window = ops[index : index + len(_WINDOW)]
        try:
            matched = (
                len(window) == len(_WINDOW)
                and all(type(op) is expected for op, expected in zip(window, _WINDOW))
                and _matches(*window)
                and FusedMoE.is_supported(window[1].weight.device)
            )
        except (
            ImportError,
            RuntimeError,
            ValueError,
            TypeError,
            AttributeError,
            IndexError,
            OSError,
            KeyError,
        ):
            matched = False
        if matched:
            out.append(FusedMoE(
                dispatch=window[0], fc1=window[1], activation=window[2],
                fc2=window[3], combine=window[4],
            ))  # fmt: skip
            index += len(_WINDOW)
        else:
            out.append(ops[index])
            index += 1
    return out


register_forward_backward_fusion(fuse_moe_overlap_ops, prepend=True)
