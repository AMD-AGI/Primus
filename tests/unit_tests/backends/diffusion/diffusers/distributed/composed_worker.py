###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker for the composed hook-chain test: quantization swap + LoRA + activation checkpointing + FSDP2.

CPU/gloo by default; ``device="cuda"`` (nccl) is used by the GPU variant with the real Turbo linears
(``fake_quant=False``). Context parallelism needs the Turbo attention backend and CUDA, so on CPU the CP hook is
covered by ordering and config validation only (see ``test_composed_hooks.py``).

Two modes (``spec["mode"]``):

* ``resume``: build the chain, train 2 steps, save a checkpoint, train a 3rd step (reference), rebuild the chain
  from scratch (other LoRA init), load the checkpoint, and train the 3rd step again: loss and weights must match.
* ``cpgrad``: the LoRA gradients (``full_tensor``) under the full chain with ``cp`` > 1 must equal those of the same
  chain without context parallelism and FSDP on the same global batch, before any optimizer step. This catches
  the gradient-scale bug class of the CP reduction (a missing sum over CP shards, a wrong divide factor).

Per-rank phase lines go to stderr with flush, so a hang shows where each rank stopped.
"""

import datetime
import logging
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn

from tests.unit_tests.backends.diffusion.diffusers.distributed.dist_worker import _loss
from tests.unit_tests.backends.diffusion.diffusers.distributed.dist_worker import (
    _sample as _narrow_sample,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm


def expected_order(cp, quantized=True):
    """(hook, model is already a PEFT model when the hook runs), in the order the chain applies them.

    The attention hook applies to every build: it records ``sdpa`` when it installs no Turbo kernel."""
    order = [("attention", False)]
    if quantized:
        order.append(("quantization", False))
    if cp > 1:
        order.append(("context_parallel", True))
    return order + [("activation_checkpointing", True), ("fsdp", True)]


class FakeLinear(nn.Linear):
    """Stands in for a Turbo linear on CPU: same math, counts its calls."""

    calls = 0

    def forward(self, x):
        FakeLinear.calls += 1
        return super().forward(x)


class FakeBackend:
    def check(self, p):
        pass

    def _convert(self, lin):
        lin.__class__ = FakeLinear

    def fp8(self, p):
        return self._convert

    def band_fp8(self):
        return self._convert

    def fp4(self, p):
        return self._convert


_T0 = time.time()
INIT_TIMEOUT_S = 120  # also the collective timeout: a hung collective aborts (and dumps the flight recorder)

#: attention_head_dim 64 and widths of 256 make the block linears eligible for MXFP4 (256-aligned) and MXFP8
WIDE_WAN = dict(attention_head_dim=64, text_dim=256, freq_dim=256, ffn_dim=256)


def _phase(rank, msg):
    print(f"[composed rank{rank} t={time.time() - _T0:6.1f}s] {msg}", file=sys.stderr, flush=True)


def _sample(index, device, text_dim=tm.WAN_CONFIG["text_dim"]):
    if text_dim == tm.WAN_CONFIG["text_dim"]:
        return _narrow_sample(index, device)
    g = torch.Generator().manual_seed(1000 + index)
    latents = torch.randn(1, 4, 2, 4, 4, generator=g)
    batch = {
        "noisy_latents": latents,
        "timesteps": torch.rand(1, generator=g),
        "conditioning": {"encoder_hidden_states": torch.randn(1, 5, text_dim, generator=g)},
        "target": torch.randn(latents.shape, generator=g),
    }
    return {
        k: ({a: b.to(device) for a, b in v.items()} if isinstance(v, dict) else v.to(device))
        for k, v in batch.items()
    }


def run(
    rank,
    world,
    port,
    result_dir,
    device="cpu",
    fake_quant=True,
    linear="fp8",
    heads=2,
    cp=1,
    attention="sdpa",
    **spec,
):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    if device == "cuda":
        torch.cuda.set_device(rank)
    _phase(rank, "init_process_group")
    dist.init_process_group(
        "nccl" if device == "cuda" else "gloo",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=INIT_TIMEOUT_S),
    )
    try:
        _run(rank, world, result_dir, device, fake_quant, linear, heads, cp, attention, spec)
    finally:
        dist.destroy_process_group()


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _run(rank, world, result_dir, device, fake_quant, linear, heads, cp, attention, spec):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.fsdp import FSDPModule

    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import (
        DiffusersEngine,
        EngineConfig,
        LoraConfig,
    )
    from primus.backends.diffusion.diffusers.protocols import extension_points
    from primus.backends.diffusion.diffusers.quantization.swap import MARK

    mode = spec.get("mode", "resume")
    wide = bool(spec.get("wide", False))
    deterministic = bool(spec.get("deterministic", False))
    text_dim = WIDE_WAN["text_dim"] if wide else tm.WAN_CONFIG["text_dim"]
    quantized = linear != "bf16"

    capture = _Capture()  # what the Turbo attention override reports about the calls it serves or hands back
    attn_logger = logging.getLogger("primus.backends.diffusion.diffusers.attention.diffusers_backend")
    attn_logger.setLevel(logging.INFO)
    attn_logger.addHandler(capture)

    components.load_all()
    options.load(
        {
            "primus_diffusion_parallel": {"activation_checkpointing": True},
            "primus_diffusion_attention": {"backend": attention, "deterministic": deterministic},
            "primus_diffusion_precision": {"linear": linear},
        }
    )
    hooks = {h.name: h for h in extension_points.model_build_hooks}
    if fake_quant:
        hooks["quantization"]._backend = FakeBackend()
    executed = []
    for name, hook in hooks.items():
        if getattr(hook, "_composed_wrapped", False):
            continue
        inner = hook.apply

        def apply(model, config, _inner=inner, _name=name):
            executed.append((_name, hasattr(model, "get_base_model")))
            return _inner(model, config)

        hook.apply = apply
        hook._composed_wrapped = True

    lr = 1e-3 if device == "cuda" else 1e-2

    def set_mesh(cp_degree):
        # cp_degree < 0: no device mesh, the single-device reference (the engine wants a layout on several ranks)
        if cp_degree < 0:
            set_parallel_mesh(ParallelMesh(ParallelDims(), None))
            return None
        pm = build_mesh(resolve_dims(world, cp=cp_degree), device)
        set_parallel_mesh(pm)
        return pm

    def build(lora_seed, cp_degree, perturb=False):
        torch.manual_seed(0)
        model = tm.TinyWan(**dict(tm.WAN_CONFIG, num_attention_heads=heads, **(WIDE_WAN if wide else {})))
        cfg = EngineConfig(
            lr=lr,
            device=device,
            lora=LoraConfig(rank=4),
            autocast_dtype=torch.bfloat16 if device == "cuda" else None,  # Turbo linears need bf16 inputs
        )
        engine = DiffusersEngine(model, cfg)
        torch.manual_seed(lora_seed)  # the adapter init differs, so a resume has to restore it
        executed.clear()
        engine.initialize()
        if (
            perturb
        ):  # lora_B starts at 0, which would zero every lora_A gradient: make both nonzero, identically
            from torch.distributed.tensor import DTensor, distribute_tensor

            with torch.no_grad():
                for n, p in engine.module.named_parameters():
                    if not p.requires_grad:
                        continue
                    g = torch.Generator().manual_seed(zlib_crc(_plain(n)))
                    full = 0.05 * torch.randn(tuple(p.shape), generator=g)
                    if isinstance(p, DTensor):
                        local = p.to_local()
                        shard = distribute_tensor(full.to(local.device), p.device_mesh, p.placements)
                        local.copy_(shard.to_local())
                    else:
                        p.copy_(full.to(p.device, p.dtype))
        return engine

    def step(engine, i, pm):
        engine.optimizer_zero_grad()
        dp_rank, dp_size = (pm.dp_rank, pm.dp_size) if pm is not None else (0, 1)
        out = engine.forward_backward_batch(_sample(i * dp_size + dp_rank, device, text_dim), _loss)
        engine.optimizer_step()
        return out["loss"]

    def trainable(engine):
        return {
            n: (p.full_tensor() if hasattr(p, "full_tensor") else p).detach().clone()
            for n, p in engine.module.named_parameters()
            if p.requires_grad
        }

    def structure(engine):
        mods = dict(engine.module.named_modules())
        lora_bases = [n for n in mods if n.endswith(".base_layer") and isinstance(mods[n], nn.Linear)]
        swapped = sorted(n for n, m in mods.items() if getattr(m, MARK, None) is not None)
        return mods, lora_bases, swapped

    expected = expected_order(cp, quantized)

    if mode == "cpgrad":
        _cpgrad(rank, device, cp, attention, spec, build, set_mesh, executed, expected, capture, text_dim)
        return

    pm = set_mesh(cp)
    _phase(rank, "build e1")
    e1 = build(1, cp)
    assert executed == expected, executed
    assert isinstance(e1._base_model(), FSDPModule), "FSDP hook did not wrap the model"
    mods, lora_bases, swapped = structure(e1)
    if quantized:
        assert swapped, "no linear was swapped"
        quantized_bases = [n for n in lora_bases if getattr(mods[n], MARK, None) is not None]
        assert quantized_bases, "LoRA did not wrap the swapped linears"
    assert any(
        "_checkpoint_wrapped_module" in n for n in mods
    ), "activation checkpointing did not wrap a block"
    names = [n for n, p in e1.module.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n for n in names), names[:3]  # only the adapter trains
    if fake_quant:
        assert all(isinstance(mods[n], FakeLinear) for n in swapped)
    _phase(rank, f"built e1: {len(swapped)} linears swapped")

    losses = []
    for i in (0, 1):
        _phase(rank, f"train step {i}")
        losses.append(step(e1, i, pm))
    ckpt = os.path.join(result_dir, "ckpt")
    _phase(rank, "save_checkpoint")
    e1.save_checkpoint(ckpt, global_step=2, extra_state={"rng": {"dp": pm.dp_rank}})
    _phase(rank, "train step 2 (reference)")
    ref_loss = step(e1, 2, pm)
    ref_weights = trainable(e1)
    assert all(v == v for v in losses + [ref_loss])
    dist.barrier()

    # the checkpoint holds the adapter and optimizer only: the swap itself is rebuilt by the hook, and adds no keys
    meta_keys = set(dcp.FileSystemReader(ckpt).read_metadata().state_dict_metadata)
    model_keys = {k[len("model.") :] for k in meta_keys if k.startswith("model.")}
    assert model_keys and all("lora_" in k for k in model_keys), sorted(model_keys)[:3]

    _phase(rank, "build e2")
    e2 = build(2, cp)
    assert executed == expected, executed
    _, lora_bases2, swapped2 = structure(e2)
    assert swapped2 == swapped and len(lora_bases2) == len(lora_bases)  # same swap after the rebuild
    before = trainable(e2)
    assert any(not torch.equal(before[n], ref_weights[n]) for n in before)  # the rebuild really differs
    _phase(rank, "load_checkpoint")
    meta = e2.load_checkpoint(ckpt)
    assert meta["extra"] == {"rng": {"dp": pm.dp_rank}} and meta["engine_step"] == e1.global_step - 1
    _phase(rank, "train step 2 (resumed)")
    loss2 = step(e2, 2, pm)
    w2 = trainable(e2)
    wmax = max(float((w2[n] - v).abs().max()) for n, v in ref_weights.items())
    _phase(rank, f"resume: loss {loss2!r} vs {ref_loss!r}, max weight diff {wmax:.3e} (lr {lr})")
    # CPU: the repeated step is the same computation. GPU: the loss rtol is tight; the weights are compared at
    # a fraction of one Adam step (deterministic attention) or, without it, a few lr (kernels may reorder sums).
    rtol = 1e-5 if device == "cuda" else 1e-5
    atol = (0.1 * lr if deterministic else 3 * lr) if device == "cuda" else 1e-7
    assert abs(loss2 - ref_loss) <= rtol * max(1.0, abs(ref_loss)), (loss2, ref_loss)
    assert wmax <= atol + 1e-5 * max(float(v.abs().max()) for v in ref_weights.values()), (wmax, atol)
    if fake_quant:
        assert FakeLinear.calls > 0
    _served(rank, capture, attention, cp, device)
    dist.barrier()
    set_parallel_mesh(None)
    _phase(rank, "done")


def zlib_crc(name):
    import zlib

    return zlib.crc32(name.encode())


def _plain(name):
    return name.replace("_checkpoint_wrapped_module.", "")


def lora_grads(engine):
    return {
        _plain(n): (p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad)
        .detach()
        .float()
        .clone()
        for n, p in engine.module.named_parameters()
        if p.requires_grad and p.grad is not None
    }


def _served(rank, capture, attention, cp, device):
    """The Turbo kernel must have served calls (a silent fallback would make the run a plain-SDPA run)."""
    if device != "cuda" or attention == "sdpa":
        return
    for m in capture.messages:
        _phase(rank, f"attention: {m}")
    assert (
        any("call served on backend" in m and "context-parallel" not in m for m in capture.messages) or cp > 1
    )
    if cp > 1:
        assert any("context-parallel call served" in m for m in capture.messages), capture.messages


def _cpgrad(rank, device, cp, attention, spec, build, set_mesh, executed, expected, capture, text_dim):
    """LoRA gradients under (cp, FSDP) equal the single-device chain's on the same global batch."""
    tol_rel, tol_ratio = float(spec.get("tol_rel", 1e-2)), float(spec.get("tol_ratio", 1e-2))
    expected_ref = [e for e in expected if e[0] not in ("context_parallel", "fsdp")]
    _phase(rank, "build single-device reference")
    set_mesh(-1)
    ref = build(1, 1, perturb=True)
    assert executed == expected_ref, executed
    ref.optimizer_zero_grad()
    out_ref = ref.forward_backward_batch(_sample(0, device, text_dim), _loss)
    g_ref = lora_grads(ref)
    del ref
    _phase(rank, "build cp chain")
    pm = set_mesh(cp)
    assert pm.dims.cp == cp and pm.dp_size == 1  # one global batch: every rank is a shard of the same sample
    e = build(1, cp, perturb=True)
    assert executed == expected, executed
    e.optimizer_zero_grad()
    out_cp = e.forward_backward_batch(_sample(0, device, text_dim), _loss)
    g_cp = lora_grads(e)
    assert g_ref.keys() == g_cp.keys() and g_ref, (sorted(g_ref)[:3], sorted(g_cp)[:3])
    num = sum(float((g_cp[k] - g_ref[k]).pow(2).sum()) for k in g_ref) ** 0.5
    den = sum(float(g_ref[k].pow(2).sum()) for k in g_ref) ** 0.5
    ncp = sum(float(g_cp[k].pow(2).sum()) for k in g_ref) ** 0.5
    rel, ratio = num / den, ncp / den
    worst = max((float((g_cp[k] - g_ref[k]).norm() / g_ref[k].norm().clamp_min(1e-12)), k) for k in g_ref)
    lref, lcp = out_ref["loss"], out_cp["loss"]
    _phase(
        rank,
        f"cpgrad cp={cp}: loss ref {lref!r} cp {lcp!r}; grad rel {rel:.3e} norm ratio {ratio:.4f} "
        f"worst tensor {worst[0]:.3e} ({worst[1]}); {len(g_ref)} tensors",
    )
    assert den > 0
    assert (
        abs(ratio - 1) <= tol_ratio
    ), f"gradient norm ratio {ratio} (a CP reduction scale bug is off by 1/cp or cp)"
    assert rel <= tol_rel, rel
    assert abs(lcp - lref) <= tol_rel * max(1.0, abs(lref)), (lcp, lref)
    _served(rank, capture, attention, cp, device)
    dist.barrier()
    set_mesh(-1)
    _phase(rank, "done")


def main():
    """torchrun entry: ``composed_worker.py '<json spec>' <result_dir>`` (real Turbo linears, CUDA).

    Spec keys: linear, heads, cp, attention, mode (resume|cpgrad), wide, deterministic, tol_rel, tol_ratio."""
    import faulthandler
    import json

    faulthandler.dump_traceback_later(
        600, exit=True
    )  # a hung collective shows its stacks instead of blocking CI
    spec = json.loads(sys.argv[1])
    result_dir = sys.argv[2]
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    port = int(os.environ["MASTER_PORT"])
    kw = {k: spec.pop(k) for k in ("linear", "heads", "cp", "attention") if k in spec}
    run(rank, world, port, result_dir, "cuda", False, **kw, **spec)
    if rank == 0:
        print("COMPOSED_WORKER_OK", flush=True)


if __name__ == "__main__":
    main()
