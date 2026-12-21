###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""A multi-process (gloo, CPU) run of the engine under FSDP2 / HSDP, compared with a single-process reference.

Every rank draws the samples of all data-parallel ranks, so each can build the reference locally: one AdamW
step per training step on the mean of the per-sample gradients. The sharded run must produce the same weights.
"""

import contextlib
import copy
import os

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm


def _sample(index, device="cpu", model="wan"):
    g = torch.Generator().manual_seed(1000 + index)
    latents, t, cond = {"qwen": tm.qwen_batch, "flux": tm.flux_batch}.get(model, tm.wan_batch)(
        batch_size=1, seed=index
    )
    batch = {
        "noisy_latents": latents,
        "timesteps": t,
        "conditioning": cond,
        "target": torch.randn(latents.shape, generator=g),
    }
    to = lambda b: b.to(device) if torch.is_tensor(b) else b  # noqa: E731  (img_shapes is a list)
    return {k: ({a: to(b) for a, b in v.items()} if isinstance(v, dict) else to(v)) for k, v in batch.items()}


def _loss(outputs, batch):
    loss = torch.nn.functional.mse_loss(outputs.prediction.float(), batch["target"].float())
    return loss, {}


def run(
    rank,
    world,
    dims_kw,
    port,
    steps,
    activation_checkpointing,
    result_dir,
    device="cpu",
    heads=2,
    variant="plain",
    model="wan",
):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    if device == "cuda":
        torch.cuda.set_device(rank)
    dist.init_process_group("nccl" if device == "cuda" else "gloo", rank=rank, world_size=world)
    try:
        _run(rank, world, dims_kw, steps, activation_checkpointing, result_dir, device, heads, variant, model)
    finally:
        dist.destroy_process_group()


def _run(
    rank,
    world,
    dims_kw,
    steps,
    activation_checkpointing,
    result_dir,
    device,
    heads,
    variant="plain",
    kind="wan",
):
    from diffusers import (
        FluxTransformer2DModel,
        QwenImageTransformer2DModel,
        WanTransformer3DModel,
    )

    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )

    stock_cls, fixture_cls, config = {
        "qwen": (QwenImageTransformer2DModel, tm.TinyQwenImage, tm.QWEN_CONFIG),
        "flux": (FluxTransformer2DModel, PrimusFluxTransformer, tm.FLUX_CONFIG),
    }.get(kind, (WanTransformer3DModel, tm.TinyWan, tm.WAN_CONFIG))

    from primus.backends.diffusion.diffusers import components, options, registry
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import (
        DiffusersEngine,
        EngineConfig,
        LoraConfig,
    )
    from primus.backends.diffusion.diffusers.export.names import clean_name

    components.load_all()
    options.load(
        {
            "primus_diffusion_parallel": {"activation_checkpointing": activation_checkpointing},
            "primus_diffusion_attention": {"backend": "sdpa"},
        }
    )
    dims = resolve_dims(world, **dims_kw)
    pm = build_mesh(dims, device)
    set_parallel_mesh(pm)
    try:
        registry.register_model(stock_cls, name=f"tiny-{kind}-dist")(fixture_cls)
    except Exception:  # already registered in this process
        pass
    torch.manual_seed(0)
    model = fixture_cls(**dict(config, num_attention_heads=heads))
    ref = copy.deepcopy(model).to(device)
    autocast = torch.bfloat16 if variant == "autocast" else None
    cfg = EngineConfig(
        lr=1e-2,
        max_grad_norm=0.05,  # small enough that clipping is active, so the global (sharded) norm matters
        device=device,
        autocast_dtype=autocast,
        lora=LoraConfig(rank=4) if variant == "lora" else LoraConfig(),
    )
    engine = DiffusersEngine(model, cfg)
    engine.initialize()
    from torch.distributed.fsdp import FSDPModule

    assert isinstance(engine._base_model(), FSDPModule), "FSDP hook did not wrap the model"
    if variant == "lora":
        return _check_lora(engine, rank, device, result_dir, steps, pm, dims, kind)
    if variant == "resume":
        return _check_resume(engine, rank, device, result_dir, pm, kind)

    opt = torch.optim.AdamW(ref.parameters(), lr=cfg.lr, betas=cfg.betas, eps=cfg.eps, weight_decay=0.0)
    for step in range(steps):
        engine.optimizer_zero_grad()
        out = engine.forward_backward_batch(_sample(step * dims.dp_size + pm.dp_rank, device, kind), _loss)
        engine.optimizer_step()
        opt.zero_grad()
        ref_losses = []
        ref_ctx = torch.autocast(device, dtype=autocast) if autocast else contextlib.nullcontext()
        for d in range(dims.dp_size):  # the reference sees every data-parallel rank's sample
            sample = _sample(step * dims.dp_size + d, device, kind)
            with ref_ctx:
                pred = ref.predict(sample["noisy_latents"], sample["timesteps"], sample["conditioning"])
                loss = torch.nn.functional.mse_loss(pred.float(), sample["target"]) / dims.dp_size
            loss.backward()
            ref_losses.append(float(loss.detach()) * dims.dp_size)
        torch.nn.utils.clip_grad_norm_(ref.parameters(), 0.05)  # the engine clipped its gradients too
        # gradients first: they isolate the reduction (sum over CP shards, mean over DP) from Adam's amplification
        # of tiny gradient differences, which the weight comparison below inherits
        for (name, p), (_, q) in zip(engine.module.named_parameters(), ref.named_parameters()):
            if clean_name(name).startswith(
                model.GRAD_FREE_PREFIXES
            ):  # Qwen-Image's dropped text stream: no gradient anywhere
                assert q.grad is None and (p.grad is None or float(p.grad.abs().max()) == 0.0), name
                continue
            g = p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
            err = float((g - q.grad).abs().max())
            scale = (
                max(float(r.grad.abs().max()) for r in ref.parameters())
                if autocast
                else float(q.grad.abs().max())
            )
            # bf16: judge against the largest gradient (a near-zero one, like a key bias, is all rounding noise)
            assert err <= (5e-2 if autocast else 2e-2) * scale + 1e-7, (
                step,
                name,
                err,
                float(q.grad.abs().max()),
            )
        opt.step()
        mean_ref = sum(ref_losses) / len(ref_losses)
        assert abs(out["loss"] - mean_ref) < (1e-2 if autocast else 1e-4) * max(1.0, abs(mean_ref)), (
            step,
            out["loss"],
            mean_ref,
        )  # logged loss is the dp mean

    # Adam turns tiny gradient differences into ~lr-sized steps; Ulysses all-to-all and the GPU kernels change
    # the summation order, so CP runs get a looser (still ~1% of the 4-step movement) weight tolerance
    if autocast:
        # bf16 gradients are rounding noise where they are near zero and Adam turns that into lr-sized weight
        # steps, so a weight comparison says nothing; the per-step gradient and loss checks above are the test
        rtol, atol = 1.0, 0.1
    else:
        rtol, atol = (2e-2, 5e-3) if (dims.cp > 1 and device == "cuda") else (1e-3, 1e-4)
    mismatches = []
    for (name, p), (_, q) in zip(engine.module.named_parameters(), ref.named_parameters()):
        full = p.full_tensor() if hasattr(p, "full_tensor") else p
        if not torch.allclose(full, q, rtol=rtol, atol=atol):
            mismatches.append((name, float((full - q).abs().max())))
    assert not mismatches, mismatches[:3]

    # the export gathers the full weights on rank 0 and loads in stock diffusers
    path = os.path.join(result_dir, "final")
    engine.save_pretrained(path)
    dist.barrier()
    if rank == 0:
        stock = stock_cls.from_pretrained(path)
        for (name, a), (_, b) in zip(stock.named_parameters(), ref.named_parameters()):
            assert torch.allclose(a.to(device), b, rtol=rtol, atol=atol), name
    dist.barrier()
    set_parallel_mesh(None)


def _check_lora(engine, rank, device, result_dir, steps, pm, dims, kind="wan"):
    """LoRA under FSDP2: only adapter weights train, the adapter export gathers just the adapter and loads."""
    from safetensors.torch import load_file

    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    trainable = [n for n, p in engine.module.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable), trainable[:3]
    losses = []
    for step in range(steps):
        engine.optimizer_zero_grad()
        out = engine.forward_backward_batch(_sample(step * dims.dp_size + pm.dp_rank, device, kind), _loss)
        engine.optimizer_step()
        losses.append(out["loss"])
    assert all(v == v for v in losses)
    path = os.path.join(result_dir, "lora")
    engine.save_pretrained(path)  # collective
    if rank == 0:
        files = set(os.listdir(path))
        assert {
            "adapter_model.safetensors",
            "adapter_config.json",
            "pytorch_lora_weights.safetensors",
        } <= files
        state = load_file(os.path.join(path, "adapter_model.safetensors"))
        assert state and all("lora_" in k for k in state), list(state)[:3]  # adapter only, no base weights
        assert all(v.dim() >= 1 and v.dtype == torch.float32 for v in state.values())
    dist.barrier()
    set_parallel_mesh(None)


def _check_resume(engine, rank, device, result_dir, pm, kind="wan"):
    """A sharded checkpoint restores the weights, and each data-parallel rank gets back its own provider state."""
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    path = os.path.join(result_dir, "ckpt")
    engine.optimizer_zero_grad()
    engine.forward_backward_batch(_sample(pm.dp_rank, device, kind), _loss)
    engine.optimizer_step()
    before = {
        n: (p.full_tensor() if hasattr(p, "full_tensor") else p).clone()
        for n, p in engine.module.named_parameters()
    }
    engine.save_checkpoint(path, global_step=1, extra_state={"rng": {"dp": pm.dp_rank}})
    engine.optimizer_zero_grad()
    engine.forward_backward_batch(_sample(7 + pm.dp_rank, device, kind), _loss)
    engine.optimizer_step()  # weights move on after the save
    meta = engine.load_checkpoint(path)
    assert meta["extra"] == {"rng": {"dp": pm.dp_rank}}, meta["extra"]  # not rank 0's state
    for n, p in engine.module.named_parameters():
        full = p.full_tensor() if hasattr(p, "full_tensor") else p
        assert torch.equal(full, before[n]), n
    assert os.path.exists(os.path.join(path, "COMPLETE"))
    dist.barrier()
    set_parallel_mesh(None)


def main():
    """torchrun entry: ``dist_worker.py <dims json> <steps> <heads>``; the environment names rank and world."""
    import json
    import sys

    dims_kw, steps, heads = json.loads(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    variant = sys.argv[4] if len(sys.argv) > 4 else "plain"
    kind = sys.argv[5] if len(sys.argv) > 5 else "wan"
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    port = int(os.environ.get("MASTER_PORT", "29511"))
    d = f"/tmp/dist_worker_{port}"  # one directory shared by the ranks (single node): checkpoints are collective
    os.makedirs(d, exist_ok=True)
    run(rank, world, dims_kw, port, steps, False, d, device="cuda", heads=heads, variant=variant, model=kind)
    if rank == 0:
        import shutil

        shutil.rmtree(d, ignore_errors=True)
    if rank == 0:
        print("DIST_WORKER_OK", flush=True)


if __name__ == "__main__":
    main()
