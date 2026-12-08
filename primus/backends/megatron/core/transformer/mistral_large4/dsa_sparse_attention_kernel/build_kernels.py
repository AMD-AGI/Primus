###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""K2 v0, written new: compiles the kernels of this directory in the compiler's compile-only mode and pulls each code
object out of the compiler's binary-stage dump. Run only by BUILD.sh (the one build command file), which sets
the environment. Nothing is launched; no tensor's value is read (the tensors here are zero-filled CPU
placeholders that give the compiler each argument's type and rank).

usage: build_kernels.py <kernel> <s> <out_dir>
"""
import hashlib
import os
import re
import sys

ARM = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ARM)
import k2v0_seedload  # noqa: E402

SEED_ROOT = k2v0_seedload.install()

import torch  # noqa: E402

if not hasattr(torch._C, "_cuda_getCurrentRawStream"):
    # CPU-only: the compiler asks the framework for the current stream when it wraps a launch; nothing is launched.
    torch._C._cuda_getCurrentRawStream = lambda idx: 0

import flydsl.expr as fx  # noqa: E402

H, D = 8, 128


def _bf(n):
    return torch.zeros(n, dtype=torch.bfloat16)


def _f32(n):
    return torch.zeros(n, dtype=torch.float32)


def _i32(n):
    return torch.zeros(n, dtype=torch.int32)


def build_fwd(s):
    import k2v0_fwd

    launch = k2v0_fwd.build_flash_attn_dualwave_swp_module(
        H, D, causal=True, dtype_str="bf16", num_kv_heads=H, waves_per_eu=2,
        dualwave_swp_enable_stagger=False, emit_lse=True, block_m=128, sbhd=True)
    n = s * H * D
    lse = _f32(s * H)
    launch.compile(_bf(n), _bf(n), _bf(n), _bf(n), 1, s, debug_counts=lse,
                   mask=_i32(s * (s // 32)), nl2=_f32(s * H))


def build_mask(s):
    import k2v0_mask

    compile_ = k2v0_mask.build_k2v0_mask_module()
    compile_(_i32(s * 2048), _i32(s * (s // 32)), s, fx.Stream(None))


def build_delta(s):
    import k2v0_bwd

    launch = k2v0_bwd.build_flash_attn_bwd_odo_module(H, D, sbhd=True)
    n = s * H * D
    d = _f32(s * H)
    launch.compile(_bf(n), _bf(n), d, d, 1, s, fx.Stream(None))


# The key-outer body's knobs (a role of the two-role kernel): ONE fixed set for every s.
# Band 128, query block 64, four waves, the query loop
# not split; the rest are the values the seed's own host derives for this head width and band (its lines
# 5300-5393 at commit d7ae81a, where these sources were first adapted; the port to badfdfae and FlyDSL 0.5 keeps
# them), which is the combination the seed runs; the dQ knobs among them are moot here.
KV_KNOBS = dict(
    sm_scale=float(D) ** -0.5, num_kv_heads=H, q_split=1, block_kv=128, batch_size=1, sbhd=True,
    waves_per_eu=1, g2d=2, dma_grp=1, pf_ring=False, varlen=False, square=True, kv_halves=1,
    wsq_pad=0, wsq_ilv=1, wsq_ring=0, wsq_pair=0, band_span=0, q_pref=True, g3_defer=True,
    mfma_tie=0, mfma_tie_cons=0, dv_pin=None, g3_dbat=2, g3_kreg=True, iglp=None, g2_fill=False,
    g2_weave=False, g2_hs=0, g2_kvfuse=False, g1_kvfuse=False, k_reg=True, g3d=None, g3_st_at=2,
    g3_st_n=2, g3_sb=1, g3_st_hs=False, g3_st_g2=False, g3_st_w=2, g1_pf=0, flat_wg=256, block_q=None,
    g2_half=None, g1_ks_outer=None, wsq_a16=False, causal=True, dtype_str="bf16", window_left=-1)


def build_kvqo(s):
    import k2v0_kvqo

    compile_ = k2v0_kvqo.build_k2v0_kvqo_module(H, D, KV_KNOBS)
    n = s * H * D
    cu = _i32(2)
    # Q, K, V, DO, NL2 (the kept -(m + log2 l)), DELTA, DK, DV, two unused placeholder slots, MASK, DQ; s_q, s_k, the
    # key total; the two row strides (elements), the head width
    compile_(_bf(n), _bf(n), _bf(n), _bf(n), _f32(s * H), _f32(s * H), _bf(n), _bf(n), cu, cu,
             _i32(s * (s // 32)), _bf(n), s, s, s, H * D, H * D, D, fx.Stream(None))


KERNELS = {"mask": build_mask, "fwd": build_fwd, "delta": build_delta, "kvqo": build_kvqo}


def extract_code_object(dump_text):
    """The code object is the string attribute `bin = "..."` of the binary op in the compiler's last MLIR dump
    (MLIR string escapes: \\\\, \\", \\n, \\t, and \\XX as two hex digits)."""
    i = dump_text.index('bin = "') + 7
    out = bytearray()
    j = i
    while dump_text[j] != '"':
        ch = dump_text[j]
        if ch == "\\":
            nx = dump_text[j + 1]
            if nx in '\\"':
                out.append(ord(nx)); j += 2; continue
            if nx == "n":
                out.append(10); j += 2; continue
            if nx == "t":
                out.append(9); j += 2; continue
            out.append(int(dump_text[j + 1:j + 3], 16)); j += 3; continue
        out.append(ord(ch)); j += 1
    return bytes(out)


_NONFINITE = re.compile(r"0x7FF0000000000000|0xFFF0000000000000|0x7FF8000000000000|0xFFF8000000000000"
                        r"|\binf\b|\bnan\b|0x7F800000|0xFF800000|0x7FC00000|0xFFC00000", re.I)


def main():
    kernel, s, out_dir = sys.argv[1], int(sys.argv[2]), os.path.abspath(sys.argv[3])
    from importlib.metadata import version
    print("K2V0_COMPILER", version("flydsl"))
    from flydsl.compiler.backends import rocm as _rocm

    # FlyDSL 0.5 links the code object in process (no ld.lld) when its build has the linker library
    print("K2V0_LINK", "in-process" if getattr(_rocm, "HAS_INPROCESS_LLD", False) else "external ld.lld")
    KERNELS[kernel](s)
    loaded = k2v0_seedload.check(SEED_ROOT)
    print("K2V0_SEED_MODULES", " ".join(loaded))
    dump_root = os.environ["FLYDSL_DUMP_DIR"]
    subdirs = [d for d in sorted(os.listdir(dump_root)) if os.path.isdir(os.path.join(dump_root, d))]
    if len(subdirs) != 1:
        raise SystemExit("K2V0_FAIL expected one kernel dump directory, found %d" % len(subdirs))
    d = os.path.join(dump_root, subdirs[0])
    names = sorted(os.listdir(d))
    # the binary stage: FlyDSL 0.5's own pass (it links in process); earlier FlyDSL ran the upstream pass
    binary = [n for n in names if n.endswith(("_fly_emit_gpu_binary.mlir", "_gpu_module_to_binary.mlir"))]
    llir = [n for n in names if n.endswith("_llvm_ir.ll")]
    if len(binary) != 1 or len(llir) != 1:
        raise SystemExit("K2V0_FAIL the binary-stage dump or the LLVM IR is missing")
    ir_text = open(os.path.join(d, llir[0])).read()
    calls = sorted(set(re.findall(r"call [^@\n]*@([A-Za-z0-9_.]+)", ir_text)))
    foreign = [c for c in calls if not c.startswith("llvm.")]
    if foreign:
        raise SystemExit("K2V0_FAIL a call outside the device's intrinsics: %s" % " ".join(foreign))
    consts = [ln for ln in ir_text.split("\n") if _NONFINITE.search(ln) and not ln.lstrip().startswith(("!", ";"))
              and "fast-math" not in ln and "no-infs" not in ln and "no-nans" not in ln]
    if consts:
        raise SystemExit("K2V0_FAIL a non-finite float constant in the IR (%d lines), first: %s"
                         % (len(consts), consts[0][:160]))
    # the two-term packs (k2v0_bwd.py, k2v0_qo.py) take value - widen(round(value)): a widening with a fast-math
    # flag lets the backend fold that difference away (FlyDSL 0.5 flags an unflagged conversion by the module's hint)
    fast_ext = re.findall(r"= fpext (?:fast|reassoc|nnan|ninf|nsz|arcp|contract|afn)\b", ir_text)
    if fast_ext:
        raise SystemExit("K2V0_FAIL %d widenings with a fast-math flag in the IR" % len(fast_ext))
    co = extract_code_object(open(os.path.join(d, binary[0])).read())
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "k2v0_%s.co" % kernel)
    with open(path, "wb") as fh:
        fh.write(co)
    print("K2V0_OBJECT %s s=%d sha256=%s bytes=%d kernel_symbol_dir=%s"
          % (kernel, s, hashlib.sha256(co).hexdigest(), len(co), subdirs[0]))


if __name__ == "__main__":
    main()
