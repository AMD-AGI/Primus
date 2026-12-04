###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""K2 v0, written new: the launch layout of the four staged code objects, as the wrapper packs it. No import.

Each kernel: its staged file, its symbol, its block (threads per workgroup), and its arguments IN ORDER. A
tensor argument is two entries of the object's argument block: an 8-byte global pointer, then a 4-byte word,
the flat tensor's element count (the kernel language passes every tensor's size at launch). A scalar is one
4-byte entry. BUILD.sh holds this table to each built object's own notes (check_abi.py) and stops on a
difference.
"""

T = "tensor"  # 8-byte pointer + 4-byte element count
I = "i32"  # 4-byte scalar

KERNELS = {
    "mask": dict(file="k2v0_mask.co", symbol="k2v0_mask_kernel", block=256,
                 args=[("idx", T), ("mask", T), ("seq_len", I)]),
    "fwd": dict(file="k2v0_fwd.co", symbol="flash_attn_dualwave_swp_gfx950_kernel", block=256,
                args=[("q", T), ("k", T), ("v", T), ("o", T), ("lse", T),
                      ("unused_cu_q", T), ("unused_cu_kv", T), ("unused_block_table", T), ("unused_sink", T),
                      ("unused_score_bound", T), ("mask", T), ("nl2", T),
                      ("seq_len", I), ("seq_len_kv", I), ("stride_q_n", I), ("stride_kv_n", I),
                      ("head_dim", I), ("block_table_stride", I)]),
    "delta": dict(file="k2v0_delta.co", symbol="flash_attn_bwd_odo_kernel", block=256,
                  args=[("o", T), ("do", T), ("delta", T), ("unused_img", T), ("batch", I), ("seq_len", I)]),
    # ONE launch, two roles (k2v0_kvqo.py): the key-outer body (dk, dv) and the query-outer body (dq)
    "kvqo": dict(file="k2v0_kvqo.co", symbol="k2v0_kvqo_kernel", block=256,
                 args=[("q", T), ("k", T), ("v", T), ("do", T), ("nl2", T), ("delta", T), ("dk", T), ("dv", T),
                       ("unused_cu_q", T), ("unused_cu_kv", T), ("mask", T), ("dq", T),
                       ("seq_len", I), ("seq_len_kv", I), ("total_kv", I),
                       ("stride_q_n", I), ("stride_kv_n", I), ("head_dim", I)]),
}


def entries(name):
    """The argument block as (offset, size) pairs, as this table implies it."""
    out, off = [], 0
    for _, kind in KERNELS[name]["args"]:
        if kind == T:
            off = (off + 7) // 8 * 8
            out.append((off, 8)); off += 8
            out.append((off, 4)); off += 4
        else:
            out.append((off, 4)); off += 4
    return out, off
