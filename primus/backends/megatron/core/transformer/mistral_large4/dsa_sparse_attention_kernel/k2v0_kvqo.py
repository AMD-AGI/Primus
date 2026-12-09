###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""K2 v0, the two-role backward kernel. Written for this work; no third party's text. It holds NO kernel body of its
own: it calls, inside ONE kernel function, the key-outer kernel's body (k2v0_bwd.py: dk, dv) and the query-outer
kernel's body (k2v0_qo.py: dq), each exactly as its own file defines it, under ONE branch on the workgroup's index
that is the same for every wave and lane of the workgroup.

WHY: as two launches, one after the other on one stream, each of 256 workgroups whose chains run from long to short,
each launch would last its longest chain while the units that held the short chains stand idle. Neither kernel reads
what the other writes (both read q, k, v, the output gradient, the kept -(m + log2 l), the row product and the mask;
one writes dk and dv, the other dq). As ONE launch of twice the workgroups the device starts a waiting workgroup
where one has ended.

THE ROLES, by the workgroup's index g (a 1-D grid of 2 * n workgroups, n = key blocks of 128 * heads):
  g <  n : the KEY-OUTER role: its body reads the index itself, as in its own launch (the same g, the same order);
  g >= n : the QUERY-OUTER role: item g - n: head (g - n) mod H, block index (g - n) div H in the tile pieces'
           own order (the pieces walk the query blocks from the last, the longest chain, first).
The two roles never run in one workgroup, so they SHARE the workgroup's LDS: the kernel's one LDS object is the
key-outer body's static block (the larger); the query-outer role allocates nothing and works in it from address 0.
The register counts are the allocator's over one function whose two branches are never live together.
"""
import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.compiler.kernel_function import CompilationContext
from flydsl.expr import gpu

import k2v0_bwd
import k2v0_qo


def build_k2v0_kvqo_module(num_heads, head_dim, kv_knobs):
    # The two builders run as they stand; each leaves its kernel function (and the key-outer its LDS allocator)
    # in its module's _K2_EXPORT. A kernel function's traced body is its `_func`.
    k2v0_bwd._K2_EXPORT.clear()
    k2v0_bwd.build_flash_attn_bwd_dkdv_module(num_heads, head_dim, **kv_knobs)
    kv = dict(k2v0_bwd._K2_EXPORT)
    k2v0_qo._K2_EXPORT.clear()
    k2v0_qo.build_k2v0_qo_module(num_heads, head_dim)
    qo = dict(k2v0_qo._K2_EXPORT)
    kv_body, qo_body, allocator = kv["kernel"]._func, qo["kernel"]._func, kv["allocator"]
    BLOCK = int(kv["block_size"])
    BLOCK_KV = int(kv["block_kv"])
    H = int(num_heads)
    assert BLOCK == qo["traits"].BLOCK_SIZE == 256, "both roles are workgroups of 256 threads"
    assert int(kv["heads"]) == H and int(kv["nqsp"]) == 1 and qo["traits"].BLOCK_M == BLOCK_KV == 128
    # the query-outer role's LDS (bf16 elements) lies inside the shared block (bytes)
    assert qo["traits"].LDS_KV_TOTAL_SIZE * 2 <= allocator.ptr

    @flyc.kernel(name="k2v0_kvqo_kernel", known_block_size=[BLOCK, 1, 1])
    def k2v0_kvqo_kernel(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        DO: fx.Tensor,
        NL2: fx.Tensor,
        DELTA: fx.Tensor,
        DK: fx.Tensor,
        DV: fx.Tensor,
        U0: fx.Tensor,  # the key-outer body's two unused placeholder slots
        U1: fx.Tensor,
        MASK: fx.Tensor,
        DQ: fx.Tensor,
        seq_len: fx.Int32,
        seq_len_kv: fx.Int32,
        total_kv: fx.Int32,
        stride_q_n: fx.Int32,
        stride_kv_n: fx.Int32,
        head_dim_runtime: fx.Int32,
    ):
        g = fx.Index(gpu.block_idx.x)
        n_kv = (fx.Index(seq_len_kv) + fx.Index(BLOCK_KV - 1)) // fx.Index(BLOCK_KV) * fx.Index(H)
        if g < n_kv:
            kv_body(Q, K, V, DO, NL2, DELTA, DK, DV, U0, U1, MASK, seq_len, seq_len_kv, total_kv)
        else:
            item = g - n_kv
            k2v0_qo._K2_ROLE["role"] = {
                "h": item % fx.Index(H),
                "y": item // fx.Index(H),
                "lds_base": fx.Index(0),  # the kernel's one LDS object (the key-outer body's block) starts at 0
            }
            qo_body(Q, K, V, DO, DQ, NL2, DELTA, MASK, seq_len, seq_len_kv, stride_q_n, stride_kv_n, head_dim_runtime)
            k2v0_qo._K2_ROLE.clear()

    @flyc.jit
    def launch_k2v0_kvqo(
        Q: fx.Tensor,
        K: fx.Tensor,
        V: fx.Tensor,
        DO: fx.Tensor,
        NL2: fx.Tensor,
        DELTA: fx.Tensor,
        DK: fx.Tensor,
        DV: fx.Tensor,
        U0: fx.Tensor,
        U1: fx.Tensor,
        MASK: fx.Tensor,
        DQ: fx.Tensor,
        seq_len: fx.Int32,
        seq_len_kv: fx.Int32,
        total_kv: fx.Int32,
        stride_q_n: fx.Int32,
        stride_kv_n: fx.Int32,
        head_dim_runtime: fx.Int32,
        stream: fx.Stream,
    ):
        # Not used by the wrapper (kernel.py launches the built object itself); the build compiles this.
        allocator.finalized = False
        ctx = CompilationContext.get_current()
        with ir.InsertionPoint(ctx.gpu_module_body):
            allocator.finalize()
        n_kv = (fx.Index(seq_len_kv) + fx.Index(BLOCK_KV - 1)) // fx.Index(BLOCK_KV) * fx.Index(H)
        k2v0_kvqo_kernel(
            Q,
            K,
            V,
            DO,
            NL2,
            DELTA,
            DK,
            DV,
            U0,
            U1,
            MASK,
            DQ,
            seq_len,
            seq_len_kv,
            total_kv,
            stride_q_n,
            stride_kv_n,
            head_dim_runtime,
            value_attrs={
                # One wave per SIMD, as both bodies have it in their own launches (each holds more than 256
                # registers a wave).
                "rocdl.waves_per_eu": 1,
                "rocdl.flat_work_group_size": f"{BLOCK},{BLOCK}",
                "llvm.passthrough": [
                    ["denormal-fp-math-f32", "preserve-sign,preserve-sign"],
                    ["no-nans-fp-math", "true"],
                    ["unsafe-fp-math", "true"],
                ],
            },
        ).launch(grid=(n_kv * fx.Index(2), 1, 1), block=(BLOCK, 1, 1), stream=stream)

    _hints = {
        "fast_fp_math": True,
        "unsafe_fp_math": True,
        "llvm_options": {"enable-post-misched": True, "lsr-drop-solution": True},
    }

    def _compile(*args):
        with CompilationContext.compile_hints(_hints):
            return flyc.compile(launch_k2v0_kvqo, *args)

    return _compile
