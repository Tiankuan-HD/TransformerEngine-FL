# Copyright (c) 2026, BAAI. All rights reserved.
#
# See LICENSE for license information.

"""Out-of-place interleaved MLA rotation for Ascend."""

import triton
import triton.language as tl


@triton.jit
def _mla_rope_kernel(
    X,
    Cos,
    Sin,
    Out,
    rows,
    seq,
    stride_b,
    stride_s,
    stride_h,
    stride_d,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    WIDTH: tl.constexpr,
    PREFIX_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
    BACKWARD: tl.constexpr,
    SHARE_FREQ: tl.constexpr = False,
    PREFIX_BITS: tl.constexpr = 0,
):
    PREFIX: tl.constexpr = DIM - WIDTH
    for tile in range(tl.program_id(0), tl.cdiv(rows, BLOCK), tl.num_programs(0)):
        row = tile * BLOCK + tl.arange(0, BLOCK)
        valid = row[:, None] < rows
        dst = row.to(tl.int64) * DIM
        d = tl.arange(0, WIDTH)
        if SHARE_FREQ:
            # Full contiguous head blocks. The frequency table broadcasts over batch.
            pos = (tile // (HEADS // BLOCK)) % seq
            freq = pos.to(tl.int64) * WIDTH + d
            c = tl.load(Cos + freq)
            s = tl.load(Sin + freq)
            # Copy the identity prefix in disjoint power-of-two vectors without padding.
            for bit in tl.static_range(PREFIX_BITS):
                if (PREFIX >> bit) & 1:
                    offset = (PREFIX >> (bit + 1)) << (bit + 1)
                    idx = dst[:, None] + offset + tl.arange(0, 1 << bit)[None, :]
                    tl.store(Out + idx, tl.load(X + idx))
            values = tl.load(X + dst[:, None] + PREFIX + d[None, :])
        else:
            token = row // HEADS
            pos = token % seq
            src = (token // seq).to(tl.int64) * stride_b + pos.to(tl.int64) * stride_s
            src += (row % HEADS) * stride_h

            if PREFIX > 0:
                col = tl.arange(0, PREFIX_BLOCK)
                mask = valid & (col[None, :] < PREFIX)
                prefix = tl.load(X + src[:, None] + col[None, :] * stride_d, mask, other=0)
                tl.store(Out + dst[:, None] + col[None, :], prefix, mask)

            values = tl.load(X + src[:, None] + (PREFIX + d[None, :]) * stride_d, valid, other=0)
            freq = pos[:, None] * WIDTH + d[None, :]
            c = tl.load(Cos + freq, valid, other=0)
            s = tl.load(Sin + freq, valid, other=0)
        FREQ_ROWS: tl.constexpr = 1 if SHARE_FREQ else BLOCK
        even, odd = tl.split(tl.reshape(values.to(tl.float32), (BLOCK, WIDTH // 2, 2)))
        ce, co = tl.split(tl.reshape(c.to(tl.float32), (FREQ_ROWS, WIDTH // 2, 2)))
        se, so = tl.split(tl.reshape(s.to(tl.float32), (FREQ_ROWS, WIDTH // 2, 2)))
        if BACKWARD:
            left = even * ce + odd * so
            right = odd * co - even * se
        else:
            left = even * ce - odd * se
            right = odd * co + even * so
        rotated = tl.reshape(tl.join(left, right), (BLOCK, WIDTH))
        tl.store(Out + dst[:, None] + PREFIX + d[None, :], rotated, valid)
