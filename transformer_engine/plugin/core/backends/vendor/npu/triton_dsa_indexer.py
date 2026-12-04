# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Ascend Triton KL for packed DeepSeek V4 sparse Indexer loss."""

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


@triton.jit
def _kl_rows(
    Score, Mass, Keys, Loss, Grad,
    rows: tl.constexpr, width: tl.constexpr,
    score_stride: tl.constexpr, mass_stride: tl.constexpr, key_stride: tl.constexpr,
    block_rows: tl.constexpr, block_cols: tl.constexpr,
):
    row = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    col = tl.arange(0, block_cols)
    mask = (row[:, None] < rows) & (col[None, :] < width)
    valid = tl.load(Keys + row[:, None] * key_stride + col[None, :], mask, other=-1) >= 0
    mass = tl.load(Mass + row[:, None] * mass_stride + col[None, :], valid, other=0.0)
    score = tl.load(Score + row[:, None] * score_stride + col[None, :], valid, other=-float("inf"))
    total = tl.sum(mass, axis=1)
    max_score = tl.max(score, axis=1)
    nan_count = tl.sum((score != score).to(tl.int32), axis=1)
    row_valid = (total > 1.0e-10) & (tl.abs(max_score) < float("inf")) & (nan_count == 0)
    active = valid & row_valid[:, None]
    target = tl.where(active, mass / tl.where(row_valid, total, 1.0)[:, None], 0.0)

    centered = tl.where(active, score - tl.where(row_valid, max_score, 0.0)[:, None], -float("inf"))
    sum_exp = tl.sum(tl.exp(centered), axis=1)
    log_prob = centered - tl.log(tl.where(row_valid, sum_exp, 1.0))[:, None]
    safe_log_prob = tl.maximum(log_prob, -87.3365447505531)
    log_target = tl.log(tl.maximum(target, 1.1754943508222875e-38))
    row_loss = tl.sum(target * (log_target - safe_log_prob), axis=1)

    # Differentiate the reference surrogate, including the -100 log-probability clamp.
    min_grad_target = tl.full((), 27, tl.uint32).to(tl.float32, bitcast=True)  # round(exp(-100))
    grad_target = tl.where(active & (log_prob >= -100.0), tl.maximum(target, min_grad_target), 0.0)
    grad = tl.exp(log_prob) * tl.sum(grad_target, axis=1)[:, None] - grad_target
    tl.store(Loss + row, row_loss, row < rows)
    tl.store(Grad + row[:, None] * width + col[None, :], grad, mask)


def kl_rows(score, mass, keys):
    """Return the FP32 per-query KL and its gradient with respect to the student scores."""
    rows, width = score.shape
    block_cols = triton.next_power_of_2(width)
    block_rows = max(1, min(8, 4096 // block_cols))
    loss = torch.empty(rows, dtype=torch.float32, device=score.device)
    grad = torch.empty(score.shape, dtype=torch.float32, device=score.device)
    with torch.npu.device(score.device):
        _kl_rows[(triton.cdiv(rows, block_rows),)](
            score, mass, keys, loss, grad, rows, width,
            score.stride(0), mass.stride(0), keys.stride(0), block_rows, block_cols,
        )
    return loss, grad


class SparseIndexerKLLoss(torch.autograd.Function):
    """Backpropagate the KL score gradient through the selected Indexer keys."""

    @staticmethod
    def forward(ctx, loss, score_grad, query, key, weights, indices):
        ctx.save_for_backward(score_grad, query, key, weights, indices)
        return loss

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss):
        import torch_npu

        score_grad, query, key, weights, indices = ctx.saved_tensors
        # Mode 0 trusts every index, including padded slots. Give those
        # slots an in-range zero key and zero score gradient.
        key_rows = key.size(0)
        padding = indices < 0
        safe_indices = indices.masked_fill(padding, key_rows).to(torch.int32).contiguous()
        safe_key = torch.cat((key, key.new_zeros((1, key.size(1)))), dim=0)
        dy = (score_grad * grad_loss).masked_fill(padding, 0.0).to(query.dtype)
        dq, dk, dw = torch_npu.npu_lightning_indexer_grad(
            query.contiguous()[None],
            safe_key[None, :, None],
            dy[None, :, None],
            safe_indices[None, :, None],
            weights.contiguous()[None],
            layout="BSND",
            sparse_mode=0,
        )
        return None, None, dq[0], dk[0, :key_rows, 0], dw[0], None
