###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A training step of a transformer decoder stack, stand-alone and in one process.

Forward, backward and a fused AdamW step of a pre-norm decoder (RMSNorm, causal attention with RoPE, SwiGLU,
cross-entropy over the vocabulary) on random tokens, in the precision and at the sizes of the model to be
trained.  It is a workload to profile with hardware counters: unlike the stand-alone layer kernels it holds the
backward kernels and the optimizer, the largest memory-bound part of a step::

    for c in FETCH_SIZE WRITE_SIZE; do
      rocprofv3 --pmc $c --kernel-trace --output-format csv -d DIR/$c -- \\
        python -m primus.core.projection.hardware_calibration.step_kernels --layers 12 --steps 3
    done

    python -m primus.core.projection.hardware_calibration.counter_bandwidth DIR --stream-gbps <STREAM of this GPU>

Keep the stack small enough to leave the profiler room (12 to 24 layers of a 4096-wide model on a 256 GB GPU);
the kernel mix of a step does not depend on the depth.

The model is built in the script: no checkpoint is read and no worker process is started.  By default the
backward pass runs on the calling thread (``--autograd-threads`` restores the framework's device threads), so
that every kernel is launched from the thread the profiler attached to.

Only ``torch`` is needed, so the file can be copied to a host and run on its own.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Dict, List


def build(torch, device, hidden: int, layers: int, heads: int, ffn: int, vocab: int, dtype):
    import torch.nn as nn
    import torch.nn.functional as F

    def weight(*shape):
        return nn.Parameter(torch.empty(*shape, device=device, dtype=dtype).normal_(0.0, 0.02))

    def rms(x, w):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype) * w

    def rotate(t, cos, sin):
        half = t.shape[-1] // 2
        rot = torch.cat((-t[..., half:], t[..., :half]), dim=-1)
        return t * cos + rot * sin

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1 = nn.Parameter(torch.ones(hidden, device=device, dtype=dtype))
            self.n2 = nn.Parameter(torch.ones(hidden, device=device, dtype=dtype))
            self.q, self.k, self.v, self.o = (weight(hidden, hidden) for _ in range(4))
            self.gate, self.up, self.down = weight(ffn, hidden), weight(ffn, hidden), weight(hidden, ffn)

        def forward(self, x, cos, sin):
            b, s, _ = x.shape
            h = rms(x, self.n1)

            def split(w):
                return F.linear(h, w).view(b, s, heads, hidden // heads).transpose(1, 2)

            q, k, v = rotate(split(self.q), cos, sin), rotate(split(self.k), cos, sin), split(self.v)
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + F.linear(a.transpose(1, 2).reshape(b, s, hidden), self.o)
            h = rms(x, self.n2)
            return x + F.linear(F.silu(F.linear(h, self.gate)) * F.linear(h, self.up), self.down)

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = weight(vocab, hidden)
            self.blocks = nn.ModuleList(Block() for _ in range(layers))
            self.norm = nn.Parameter(torch.ones(hidden, device=device, dtype=dtype))
            self.head = weight(vocab, hidden)

        def forward(self, ids):
            s = ids.shape[1]
            d = hidden // heads
            freq = 1.0 / (10000.0 ** (torch.arange(0, d, 2, device=device, dtype=torch.float32) / d))
            ang = torch.outer(torch.arange(s, device=device, dtype=torch.float32), freq)
            ang = torch.cat((ang, ang), dim=-1)
            cos, sin = ang.cos().to(dtype)[None, None], ang.sin().to(dtype)[None, None]
            x = F.embedding(ids, self.embed)
            for blk in self.blocks:
                x = blk(x, cos, sin)
            logits = F.linear(rms(x, self.norm), self.head)
            return F.cross_entropy(logits.view(-1, vocab).float(), ids.view(-1))

    return Decoder()


def run(
    hidden: int = 4096,
    layers: int = 8,
    heads: int = 32,
    ffn: int = 12288,
    vocab: int = 151936,
    batch: int = 4,
    seq: int = 2048,
    steps: int = 3,
    dtype: str = "bf16",
    device_index: int = 0,
    autograd_threads: bool = False,
) -> Dict[str, object]:
    import torch

    if not autograd_threads and hasattr(torch.autograd, "set_multithreading_enabled"):
        torch.autograd.set_multithreading_enabled(False)
    device = torch.device("cuda", device_index)
    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    model = build(torch, device, hidden, layers, heads, ffn, vocab, torch_dtype)
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=1e-6, fused=True)
    gen = torch.Generator(device=device).manual_seed(1234)
    rows: List[Dict[str, float]] = []
    for step in range(steps):
        ids = torch.randint(0, vocab, (batch, seq), device=device, generator=gen)
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        loss = model(ids)
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize(device)
        t2 = time.perf_counter()
        opt.step()
        opt.zero_grad(set_to_none=False)
        torch.cuda.synchronize(device)
        t3 = time.perf_counter()
        rows.append(
            {
                "step": step,
                "forward_s": t1 - t0,
                "backward_s": t2 - t1,
                "optimizer_s": t3 - t2,
                "loss": float(loss.detach()),
            }
        )
        print(
            f"[step_kernels] step {step}: forward {t1 - t0:.3f} s backward {t2 - t1:.3f} s "
            f"optimizer {t3 - t2:.3f} s loss {rows[-1]['loss']:.3f}",
            flush=True,
        )
    n_params = sum(p.numel() for p in params)
    return {
        "hidden": hidden,
        "layers": layers,
        "heads": heads,
        "ffn": ffn,
        "vocab": vocab,
        "batch": batch,
        "seq": seq,
        "dtype": dtype,
        "params": n_params,
        "param_bytes": n_params * torch.empty((), dtype=torch_dtype).element_size(),
        "autograd_threads": autograd_threads,
        "expected_loss": math.log(vocab),
        "steps": rows,
        "peak_mem_gib": torch.cuda.max_memory_allocated(device) / 2**30,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--hidden", type=int, default=4096)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=32)
    p.add_argument("--ffn", type=int, default=12288)
    p.add_argument("--vocab", type=int, default=151936)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    p.add_argument("--device", type=int, default=0)
    p.add_argument(
        "--autograd-threads",
        action="store_true",
        help="run the backward pass on the framework's device threads (the default keeps it on the calling thread)",
    )
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)
    doc = run(
        args.hidden,
        args.layers,
        args.heads,
        args.ffn,
        args.vocab,
        args.batch,
        args.seq,
        args.steps,
        args.dtype,
        args.device,
        args.autograd_threads,
    )
    print(
        f"[step_kernels] {doc['params'] / 1e9:.2f} B parameters, peak memory {doc['peak_mem_gib']:.1f} GiB",
        flush=True,
    )
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
