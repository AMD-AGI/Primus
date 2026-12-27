# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the Apache License, Version 2.0.

"""Triton kernels for the output layer's rowwise FP8 dgrad (``turbo_fp8_output_layer_bwd_rowwise``).

``cast_rows_top_out``: each row of the logits gradient [T, V] to FP8 with one scale per row, its
largest-magnitude entry taken out (set to 0 in the FP8 row, returned as an index and an FP32 value)
so the scale follows the rest of the row. In softmax - onehot that entry is the label's, ~T times the
others; ``add_top_rows`` adds it back exactly after the GEMM: ``dX[t] += value[t] * W[index[t]]``.

For the hipBLASLt route (``turbo_fp8_output_layer_bwd_impl``): ``transpose_2d`` (the FP8 logits gradient
to [V, T] for the weight-gradient GEMM) and ``cast_cols_t`` (a [R, C] tensor, optionally scaled per row,
cast to FP8 with one scale per column and written transposed, the layout hipBLASLt takes as B).

``ce_backward_top_out`` (``turbo_fp8_output_layer_ce_fused_topout``): the cross-entropy
backward and that cast in one pass over the logits. From the BF16 logits and the forward's softmax
statistics it builds each gradient entry as TE's ``cross_entropy_backward_kernel`` does
(``(softmax - onehot) * grad_output[t]`` in FP32, rounded once to BF16) and writes the FP8 rows, their
transpose [V, T] for the wgrad, the scale and the taken-out entry, without the BF16 gradient. The
outputs are bitwise ``cast_rows_top_out`` of TE's gradient and ``transpose_2d`` of its rows.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _cast_rows_top_out_kernel(
    x_ptr,
    q_ptr,
    scale_inv_ptr,
    idx_ptr,
    val_ptr,
    V,
    stride_x,
    stride_q,
    FP8_MAX: tl.constexpr,
    TAKE_TOP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = x_ptr + row.to(tl.int64) * stride_x
    q_row = q_ptr + row.to(tl.int64) * stride_q
    offs = tl.arange(0, BLOCK)
    m1 = tl.zeros([], dtype=tl.float32)
    m2 = tl.zeros([], dtype=tl.float32)
    i1 = tl.zeros([], dtype=tl.int32)
    for start in range(0, V, BLOCK):
        cols = start + offs
        a = tl.abs(tl.load(x_row + cols, mask=cols < V, other=0.0).to(tl.float32))
        b1 = tl.max(a, axis=0)
        if TAKE_TOP:
            bi = tl.argmax(a, axis=0).to(tl.int32) + start
            b2 = tl.max(tl.where(cols == bi, 0.0, a), axis=0)
            new_i1 = tl.where(b1 > m1, bi, i1)
            m2 = tl.maximum(tl.minimum(m1, b1), tl.maximum(m2, b2))
            m1 = tl.maximum(m1, b1)
            i1 = new_i1
        else:
            m1 = tl.maximum(m1, b1)
    amax = m2 if TAKE_TOP else m1
    scale = tl.where(amax > 0, FP8_MAX / amax, 1.0)
    for start in range(0, V, BLOCK):
        cols = start + offs
        x = tl.load(x_row + cols, mask=cols < V, other=0.0).to(tl.float32)
        if TAKE_TOP:
            x = tl.where(cols == i1, 0.0, x)
        y = tl.minimum(tl.maximum(x * scale, -FP8_MAX), FP8_MAX)
        tl.store(q_row + cols, y.to(q_ptr.dtype.element_ty), mask=cols < V)
    tl.store(scale_inv_ptr + row, 1.0 / scale)
    if TAKE_TOP:
        tl.store(idx_ptr + row, i1)
        tl.store(val_ptr + row, tl.load(x_row + i1).to(tl.float32))


def cast_rows_top_out(x: torch.Tensor, fp8_dtype: torch.dtype, take_top: bool = True, block: int = 4096):
    """x [T, V] (BF16, rows contiguous) -> (FP8 [T, V], scale_inv FP32 [T], index int32 [T], value FP32 [T]).
    With ``take_top`` False it is a plain per-row cast (index and value are None)."""
    T, V = x.shape
    assert x.stride(1) == 1
    q = torch.empty((T, V), device=x.device, dtype=fp8_dtype)
    scale_inv = torch.empty(T, device=x.device, dtype=torch.float32)
    idx = torch.empty(T, device=x.device, dtype=torch.int32) if take_top else scale_inv
    val = torch.empty(T, device=x.device, dtype=torch.float32) if take_top else scale_inv
    _cast_rows_top_out_kernel[(T,)](
        x,
        q,
        scale_inv,
        idx,
        val,
        V,
        x.stride(0),
        q.stride(0),
        FP8_MAX=float(torch.finfo(fp8_dtype).max),
        TAKE_TOP=take_top,
        BLOCK=block,
        num_warps=8,
    )
    return q, scale_inv, (idx if take_top else None), (val if take_top else None)


@triton.jit
def _add_top_rows_kernel(out_ptr, w_ptr, idx_ptr, val_ptr, H, stride_o, stride_w, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.load(idx_ptr + row).to(tl.int64)
    v = tl.load(val_ptr + row)
    offs = tl.arange(0, BLOCK)
    o_row = out_ptr + row.to(tl.int64) * stride_o
    for start in range(0, H, BLOCK):
        cols = start + offs
        m = cols < H
        o = tl.load(o_row + cols, mask=m, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + i * stride_w + cols, mask=m, other=0.0).to(tl.float32)
        tl.store(o_row + cols, (o + v * w).to(out_ptr.dtype.element_ty), mask=m)


def add_top_rows(out: torch.Tensor, weight: torch.Tensor, idx: torch.Tensor, val: torch.Tensor):
    """In place: ``out[t] += val[t] * weight[idx[t]]`` (FP32 sum, one rounding to out's dtype)."""
    T, H = out.shape
    _add_top_rows_kernel[(T,)](
        out, weight, idx, val, H, out.stride(0), weight.stride(0), BLOCK=1024, num_warps=4
    )
    return out


@triton.jit
def _transpose_kernel(x_ptr, y_ptr, R, C, BR: tl.constexpr, BC: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = (pid_r * BR + tl.arange(0, BR)).to(tl.int64)
    cols = (pid_c * BC + tl.arange(0, BC)).to(tl.int64)
    m = (rows[:, None] < R) & (cols[None, :] < C)
    t = tl.load(x_ptr + rows[:, None] * C + cols[None, :], mask=m)
    tl.store(y_ptr + cols[:, None] * R + rows[None, :], tl.trans(t), mask=tl.trans(m))


def transpose_2d(x: torch.Tensor, block_r: int = 64, block_c: int = 64):
    """x [R, C] contiguous (any 1-byte or wider dtype) -> x^T [C, R] contiguous. FP8 goes through uint8."""
    assert x.is_contiguous()
    R, C = x.shape
    xv = x.view(torch.uint8) if x.element_size() == 1 else x
    y = torch.empty((C, R), device=x.device, dtype=xv.dtype)
    _transpose_kernel[(triton.cdiv(R, block_r), triton.cdiv(C, block_c))](xv, y, R, C, BR=block_r, BC=block_c)
    return y.view(x.dtype)


@triton.jit
def _col_amax_kernel(x_ptr, rs_ptr, part_ptr, R, C, HAS_RS: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = (pid_r * BR + tl.arange(0, BR)).to(tl.int64)
    cols = pid_c * BC + tl.arange(0, BC)
    m = (rows[:, None] < R) & (cols[None, :] < C)
    x = tl.load(x_ptr + rows[:, None] * C + cols[None, :], mask=m, other=0.0).to(tl.float32)
    if HAS_RS:
        x = x * tl.load(rs_ptr + rows, mask=rows < R, other=0.0)[:, None]
    tl.store(part_ptr + pid_r * C + cols, tl.max(tl.abs(x), axis=0), mask=cols < C)


@triton.jit
def _cast_cols_t_kernel(
    x_ptr,
    rs_ptr,
    scale_ptr,
    y_ptr,
    R,
    C,
    FP8_MAX: tl.constexpr,
    HAS_RS: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = (pid_r * BR + tl.arange(0, BR)).to(tl.int64)
    cols = (pid_c * BC + tl.arange(0, BC)).to(tl.int64)
    m = (rows[:, None] < R) & (cols[None, :] < C)
    x = tl.load(x_ptr + rows[:, None] * C + cols[None, :], mask=m, other=0.0).to(tl.float32)
    if HAS_RS:
        x = x * tl.load(rs_ptr + rows, mask=rows < R, other=0.0)[:, None]
    x = x * tl.load(scale_ptr + cols, mask=cols < C, other=1.0)[None, :]
    y = tl.minimum(tl.maximum(x, -FP8_MAX), FP8_MAX).to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + cols[:, None] * R + rows[None, :], tl.trans(y), mask=tl.trans(m))


def cast_cols_t(
    x: torch.Tensor,
    fp8_dtype: torch.dtype,
    row_scale: torch.Tensor = None,
    block_r: int = 64,
    block_c: int = 64,
):
    """x [R, C] (BF16, contiguous), optionally times ``row_scale`` [R] (FP32) per row, cast to FP8 with one
    scale per column -> (x'^T [C, R] FP8 contiguous, scale_inv [C] FP32). ``x'^T.t()`` is the column-major
    [R, C] operand hipBLASLt's scaled GEMM takes as B, with ``scale_inv.view(1, C)`` as its scale."""
    assert x.is_contiguous()
    R, C = x.shape
    has_rs = row_scale is not None
    rs = row_scale if has_rs else x
    nr = triton.cdiv(R, block_r)
    part = torch.empty((nr, C), device=x.device, dtype=torch.float32)
    _col_amax_kernel[(nr, triton.cdiv(C, block_c))](x, rs, part, R, C, HAS_RS=has_rs, BR=block_r, BC=block_c)
    amax = part.amax(0)
    fp8_max = float(torch.finfo(fp8_dtype).max)
    scale = torch.where(amax > 0, fp8_max / amax, torch.ones_like(amax))
    y = torch.empty((C, R), device=x.device, dtype=fp8_dtype)
    _cast_cols_t_kernel[(nr, triton.cdiv(C, block_c))](
        x, rs, scale, y, R, C, FP8_MAX=fp8_max, HAS_RS=has_rs, BR=block_r, BC=block_c
    )
    return y, 1.0 / scale


@triton.jit
def _ce_grad(x_ptr, y, m, d, up, rows, cols, mask, stride_x, IGNORE: tl.constexpr):
    """The cross-entropy gradient tile for logits ``rows`` x ``cols``, rounded once to BF16 (returned as
    FP32): ``(exp(x - max) / denom - onehot(label)) * grad_output``, 0 on ignored rows. This is the
    arithmetic of TE's ``cross_entropy_backward_kernel`` (and of the deferred cross entropy's round-once
    path); the unit tests hold it bitwise to them."""
    x = tl.load(
        x_ptr + rows.to(tl.int64)[:, None] * stride_x + cols[None, :], mask=mask, other=float("-inf")
    ).to(tl.float32)
    p = tl.exp(x - m[:, None]) / d[:, None]
    g = tl.where(cols[None, :] == y[:, None], p - 1.0, p)
    # TE writes +0 on ignored rows, whatever the sign of grad_output
    g = tl.where(y[:, None] == IGNORE, 0.0, g * up[:, None])
    return g.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _ce_row_inputs(y_ptr, m_ptr, d_ptr, up_ptr, rows, rmask, stride_m, stride_d, IGNORE: tl.constexpr):
    y = tl.load(y_ptr + rows, mask=rmask, other=IGNORE).to(tl.int32)
    m = tl.load(m_ptr + rows * stride_m, mask=rmask, other=0.0)
    d = tl.load(d_ptr + rows * stride_d, mask=rmask, other=1.0)
    up = tl.load(up_ptr + rows, mask=rmask, other=0.0)
    return y, m, d, up


@triton.jit
def _ce_top_stats(
    x_ptr,
    y,
    m,
    d,
    up,
    rows,
    rmask,
    V,
    stride_x,
    scale_ptr,
    scale_inv_ptr,
    idx_ptr,
    val_ptr,
    FP8_MAX: tl.constexpr,
    IGNORE: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
):
    """Pass 1 over the rows: the largest |g| (its first index) and the largest of the rest, with
    cast_rows_top_out's update rule; stores scale_inv, idx, val and returns (scale, idx)."""
    offs = tl.arange(0, BV)
    m1 = tl.zeros([BT], dtype=tl.float32)
    m2 = tl.zeros([BT], dtype=tl.float32)
    i1 = tl.zeros([BT], dtype=tl.int32)
    for start in range(0, V, BV):
        cols = start + offs
        mask = rmask[:, None] & (cols < V)[None, :]
        a = tl.where(mask, tl.abs(_ce_grad(x_ptr, y, m, d, up, rows, cols, mask, stride_x, IGNORE)), 0.0)
        b1 = tl.max(a, axis=1)
        bi = tl.argmax(a, axis=1).to(tl.int32) + start
        b2 = tl.max(tl.where(cols[None, :] == bi[:, None], 0.0, a), axis=1)
        new_i1 = tl.where(b1 > m1, bi, i1)
        m2 = tl.maximum(tl.minimum(m1, b1), tl.maximum(m2, b2))
        m1 = tl.maximum(m1, b1)
        i1 = new_i1
    scale = tl.where(m2 > 0, FP8_MAX / m2, 1.0)
    tl.store(scale_ptr + rows, scale, mask=rmask)
    tl.store(scale_inv_ptr + rows, 1.0 / scale, mask=rmask)
    tl.store(idx_ptr + rows, i1, mask=rmask)
    xt = tl.load(x_ptr + rows.to(tl.int64) * stride_x + i1, mask=rmask, other=float("-inf")).to(tl.float32)
    pt = tl.exp(xt - m) / d
    gt = tl.where(y == IGNORE, 0.0, tl.where(i1 == y, pt - 1.0, pt) * up)
    tl.store(val_ptr + rows, gt.to(tl.bfloat16).to(tl.float32), mask=rmask)
    return scale, i1


@triton.jit
def _ce_top_write(
    x_ptr,
    q_ptr,
    qt_ptr,
    y,
    m,
    d,
    up,
    scale,
    i1,
    rows,
    rmask,
    cols,
    T,
    V,
    stride_x,
    FP8_MAX: tl.constexpr,
    IGNORE: tl.constexpr,
    TRANSPOSE: tl.constexpr,
):
    cmask = cols < V
    mask = rmask[:, None] & cmask[None, :]
    g = _ce_grad(x_ptr, y, m, d, up, rows, cols, mask, stride_x, IGNORE)
    g = tl.where(cols[None, :] == i1[:, None], 0.0, g)
    q = tl.minimum(tl.maximum(g * scale[:, None], -FP8_MAX), FP8_MAX).to(q_ptr.dtype.element_ty)
    tl.store(q_ptr + rows.to(tl.int64)[:, None] * V + cols[None, :], q, mask=mask)
    if TRANSPOSE:  # q^T is passed as bytes; the transpose of FP8 values goes through their bits
        tl.store(
            qt_ptr + cols.to(tl.int64)[:, None] * T + rows[None, :],
            tl.trans(q.to(tl.uint8, bitcast=True)),
            mask=cmask[:, None] & rmask[None, :],
        )


@triton.jit
def _ce_top_fast(
    x_ptr,
    y,
    m,
    d,
    up,
    rows,
    rmask,
    stride_x,
    scale_ptr,
    scale_inv_ptr,
    idx_ptr,
    val_ptr,
    FP8_MAX: tl.constexpr,
    IGNORE: tl.constexpr,
):
    """Rows whose top entry is known without reading them; stores their outputs and returns the mask of the
    others. If the label's logit is below the row max, some other entry holds the max, so the largest
    non-label |g| is that entry's |g| (|g| grows with x off the label; the BF16 rounding keeps the order). If the label's |g| is strictly larger,
    it is the row's unique largest: idx = label, amax = that g. Ignored rows are all zero (idx 0, scale 1)."""
    valid = (y >= 0) & (y != IGNORE)
    xl = tl.load(x_ptr + rows.to(tl.int64) * stride_x + y, mask=rmask & valid, other=float("-inf")).to(
        tl.float32
    )
    pl = tl.exp(xl - m) / d
    gl = ((pl - 1.0) * up).to(tl.bfloat16).to(tl.float32)
    pm = tl.exp(m - m) / d
    gm = tl.abs((pm * up).to(tl.bfloat16).to(tl.float32))
    label_top = valid & (xl < m) & (tl.abs(gl) > gm)
    ignored = y == IGNORE
    fast = rmask & (label_top | ignored)
    amax = tl.where(ignored, 0.0, gm)
    scale = tl.where(amax > 0, FP8_MAX / amax, 1.0)
    tl.store(scale_ptr + rows, scale, mask=fast)
    tl.store(scale_inv_ptr + rows, 1.0 / scale, mask=fast)
    tl.store(idx_ptr + rows, tl.where(ignored, 0, y), mask=fast)
    tl.store(val_ptr + rows, tl.where(ignored, 0.0, gl), mask=fast)
    return rmask & ~fast


@triton.jit
def _ce_backward_top_out_kernel(
    x_ptr,
    y_ptr,
    m_ptr,
    d_ptr,
    up_ptr,
    q_ptr,
    qt_ptr,
    scale_ptr,
    scale_inv_ptr,
    idx_ptr,
    val_ptr,
    T,
    V,
    stride_x,
    stride_m,
    stride_d,
    FP8_MAX: tl.constexpr,
    IGNORE: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    FAST: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
):
    """One kernel: BT rows per program, the statistics pass (for the rows that need it), then the write."""
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    rmask = rows < T
    y, m, d, up = _ce_row_inputs(y_ptr, m_ptr, d_ptr, up_ptr, rows, rmask, stride_m, stride_d, IGNORE)
    slow = rmask
    if FAST:
        slow = _ce_top_fast(
            x_ptr,
            y,
            m,
            d,
            up,
            rows,
            rmask,
            stride_x,
            scale_ptr,
            scale_inv_ptr,
            idx_ptr,
            val_ptr,
            FP8_MAX,
            IGNORE,
        )
    if tl.sum(slow.to(tl.int32), axis=0) > 0:
        _ce_top_stats(
            x_ptr,
            y,
            m,
            d,
            up,
            rows,
            slow,
            V,
            stride_x,
            scale_ptr,
            scale_inv_ptr,
            idx_ptr,
            val_ptr,
            FP8_MAX,
            IGNORE,
            BT,
            BV,
        )
    tl.debug_barrier()
    scale = tl.load(scale_ptr + rows, mask=rmask, other=1.0)
    i1 = tl.load(idx_ptr + rows, mask=rmask, other=-1)
    for start in range(0, V, BV):
        _ce_top_write(
            x_ptr,
            q_ptr,
            qt_ptr,
            y,
            m,
            d,
            up,
            scale,
            i1,
            rows,
            rmask,
            start + tl.arange(0, BV),
            T,
            V,
            stride_x,
            FP8_MAX,
            IGNORE,
            TRANSPOSE,
        )


@triton.jit
def _ce_top_stats_kernel(
    x_ptr,
    y_ptr,
    m_ptr,
    d_ptr,
    up_ptr,
    scale_ptr,
    scale_inv_ptr,
    idx_ptr,
    val_ptr,
    T,
    V,
    stride_x,
    stride_m,
    stride_d,
    FP8_MAX: tl.constexpr,
    IGNORE: tl.constexpr,
    FAST: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
):
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    rmask = rows < T
    y, m, d, up = _ce_row_inputs(y_ptr, m_ptr, d_ptr, up_ptr, rows, rmask, stride_m, stride_d, IGNORE)
    if FAST:
        rmask = _ce_top_fast(
            x_ptr,
            y,
            m,
            d,
            up,
            rows,
            rmask,
            stride_x,
            scale_ptr,
            scale_inv_ptr,
            idx_ptr,
            val_ptr,
            FP8_MAX,
            IGNORE,
        )
    if tl.sum(rmask.to(tl.int32), axis=0) > 0:
        _ce_top_stats(
            x_ptr,
            y,
            m,
            d,
            up,
            rows,
            rmask,
            V,
            stride_x,
            scale_ptr,
            scale_inv_ptr,
            idx_ptr,
            val_ptr,
            FP8_MAX,
            IGNORE,
            BT,
            BV,
        )


@triton.jit
def _ce_top_write_kernel(
    x_ptr,
    y_ptr,
    m_ptr,
    d_ptr,
    up_ptr,
    q_ptr,
    qt_ptr,
    scale_ptr,
    idx_ptr,
    T,
    V,
    stride_x,
    stride_m,
    stride_d,
    FP8_MAX: tl.constexpr,
    IGNORE: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
):
    """Pass 2 as its own 2D-tiled kernel (BT x BV tiles), for coalesced q and q^T writes."""
    rows = tl.program_id(1) * BT + tl.arange(0, BT)
    rmask = rows < T
    y, m, d, up = _ce_row_inputs(y_ptr, m_ptr, d_ptr, up_ptr, rows, rmask, stride_m, stride_d, IGNORE)
    scale = tl.load(scale_ptr + rows, mask=rmask, other=1.0)
    i1 = tl.load(idx_ptr + rows, mask=rmask, other=-1)
    _ce_top_write(
        x_ptr,
        q_ptr,
        qt_ptr,
        y,
        m,
        d,
        up,
        scale,
        i1,
        rows,
        rmask,
        tl.program_id(0) * BV + tl.arange(0, BV),
        T,
        V,
        stride_x,
        FP8_MAX,
        IGNORE,
        TRANSPOSE,
    )


def ce_backward_top_out(
    logits: torch.Tensor,
    labels: torch.Tensor,
    row_max: torch.Tensor,
    row_denom: torch.Tensor,
    grad_output: torch.Tensor,
    fp8_dtype: torch.dtype,
    transpose: bool = True,
    ignore_index: int = -100,
    split: bool = True,
    fast: bool = True,
    stats_cfg=(4, 1024, 8),
    write_cfg=(128, 128, 8),
    fused_cfg=(16, 256, 8),
):
    """logits [T, V] BF16 (rows contiguous), labels [T], the forward's FP32 row max and softmax denominator
    [T] (any stride) and grad_output [T] -> (q FP8 [T, V], q^T FP8 [V, T] or None, scale_inv FP32 [T],
    index int32 [T], value FP32 [T]): ``cast_rows_top_out`` of the cross-entropy gradient, which is never
    written in BF16. ``split``: a row-statistics kernel, then a 2D-tiled write kernel (each cfg is rows,
    columns, warps); otherwise one kernel does both per row block (``fused_cfg``). ``fast``: rows whose
    label is provably the largest entry skip the statistics read (``_ce_top_fast``)."""
    T, V = logits.shape
    assert logits.stride(1) == 1
    dev = logits.device
    q = torch.empty((T, V), device=dev, dtype=fp8_dtype)
    qt = torch.empty((V, T), device=dev, dtype=fp8_dtype) if transpose else q
    qt_bytes = qt.view(torch.uint8)
    scale = torch.empty(T, device=dev, dtype=torch.float32)
    scale_inv = torch.empty(T, device=dev, dtype=torch.float32)
    idx = torch.empty(T, device=dev, dtype=torch.int32)
    val = torch.empty(T, device=dev, dtype=torch.float32)
    labels = labels.reshape(T)
    up = grad_output.reshape(T).float().contiguous()
    common = dict(FP8_MAX=float(torch.finfo(fp8_dtype).max), IGNORE=ignore_index)
    if split:
        bt, bv, w = stats_cfg
        _ce_top_stats_kernel[(triton.cdiv(T, bt),)](
            logits,
            labels,
            row_max,
            row_denom,
            up,
            scale,
            scale_inv,
            idx,
            val,
            T,
            V,
            logits.stride(0),
            row_max.stride(0),
            row_denom.stride(0),
            FAST=fast,
            BT=bt,
            BV=bv,
            num_warps=w,
            **common,
        )
        bt, bv, w = write_cfg
        _ce_top_write_kernel[(triton.cdiv(V, bv), triton.cdiv(T, bt))](
            logits,
            labels,
            row_max,
            row_denom,
            up,
            q,
            qt_bytes,
            scale,
            idx,
            T,
            V,
            logits.stride(0),
            row_max.stride(0),
            row_denom.stride(0),
            TRANSPOSE=transpose,
            BT=bt,
            BV=bv,
            num_warps=w,
            **common,
        )
    else:
        bt, bv, w = fused_cfg
        _ce_backward_top_out_kernel[(triton.cdiv(T, bt),)](
            logits,
            labels,
            row_max,
            row_denom,
            up,
            q,
            qt_bytes,
            scale,
            scale_inv,
            idx,
            val,
            T,
            V,
            logits.stride(0),
            row_max.stride(0),
            row_denom.stride(0),
            TRANSPOSE=transpose,
            FAST=fast,
            BT=bt,
            BV=bv,
            num_warps=w,
            **common,
        )
    return q, (qt if transpose else None), scale_inv, idx, val
