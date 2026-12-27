###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Weight export under FSDP2 / HSDP (multi-process; gloo on CPU or NCCL/RCCL on GPU).

Each rank builds the same tiny Wan, shards it through the engine, trains two steps and exports through
``engine.get_per_tensor_param``. Checks: tensors are gathered one at a time (the generator is lazy), diffusers
names equal a stock model's, the exported tensors load into an unmodified diffusers model that then reproduces
the sharded model's outputs, and LoRA runs export the adapter in diffusers LoRA naming (loads in stock) or the
unmerged base weights.
"""

import os

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm


def _sample(index, device):
    latents, t, cond = tm.wan_batch(batch_size=1, seed=index)
    g = torch.Generator().manual_seed(1000 + index)
    return {
        "noisy_latents": latents.to(device),
        "timesteps": t.to(device),
        "conditioning": {k: v.to(device) for k, v in cond.items()},
        "target": torch.randn(latents.shape, generator=g).to(device),
    }


def _loss(outputs, batch):
    return torch.nn.functional.mse_loss(outputs.prediction.float(), batch["target"].float()), {}


def run(rank, world, port, dims_kw, device, variant, result_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    if device == "cuda":
        torch.cuda.set_device(rank)
    if device == "cpu":
        # diffusers 0.43 takes ``rank % torch.accelerator.device_count()`` for its device under CP: a division by zero
        # on a CPU-only host, where all ranks share "device 0"
        torch.accelerator.device_count = lambda: 1
    dist.init_process_group("nccl" if device == "cuda" else "gloo", rank=rank, world_size=world)
    try:
        _run(rank, world, dims_kw, device, variant, result_dir)
    finally:
        dist.destroy_process_group()


def _run(rank, world, dims_kw, device, variant, result_dir):
    from diffusers import WanTransformer3DModel
    from torch.distributed.tensor import DTensor

    from primus.backends.diffusion.diffusers import components, options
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

    components.load_all()
    options.load(
        {
            "primus_diffusion_parallel": {"activation_checkpointing": variant in ("ac", "lora_ac")},
            "primus_diffusion_attention": {"backend": "sdpa"},
        }
    )
    pm = build_mesh(resolve_dims(world, **dims_kw), device)
    set_parallel_mesh(pm)
    try:
        torch.manual_seed(0)
        model = tm.TinyWan(**tm.WAN_CONFIG)
        init_state = {k: v.clone() for k, v in model.state_dict().items()}
        if variant == "fused":  # fused qkv/kv: every export path must still produce the stock names
            model.fuse_qkv_for_training()
        n_tensors = len(
            model.state_dict()
        )  # gathers: one per live tensor (a fused tensor is gathered once, then split)
        lora = variant.startswith("lora") or variant == "dpo"
        engine = DiffusersEngine(
            model, EngineConfig(lr=1e-2, device=device, lora=LoraConfig(rank=4) if lora else LoraConfig())
        )
        engine.initialize()
        from torch.distributed.fsdp import FSDPModule

        assert isinstance(engine._base_model(), FSDPModule)
        if device == "cpu" and dims_kw.get("cp", 1) > 1:
            # under CP the reduce carries a custom divide factor, which gloo cannot run (PREMUL_SUM); this check is
            # about the exported tensors, not the gradient scale (test_cp_wan_grad.py[fsdp-*] checks the scale)
            for m in engine._base_model().modules():
                if isinstance(m, FSDPModule):
                    m.set_force_sum_reduction_for_comms(True)
            from primus.backends.diffusion.diffusers.attention.cp import (
                active_cp_degree,
            )

            assert (
                active_cp_degree(engine._base_model()) == dims_kw["cp"]
            ), "context parallelism is not enabled"

        if variant == "rank0":
            _check_rank0(engine, rank, init_state)
            dist.barrier()
            return
        if variant == "dpo":
            _check_dpo(engine, rank, world, device)
            dist.barrier()
            return
        gathers = []
        orig = DTensor.full_tensor

        def counting(self, *a, **k):
            gathers.append(1)
            return orig(self, *a, **k)

        DTensor.full_tensor = counting
        try:
            if not lora:
                # before any training the export is the initial stock state, bit for bit
                gen, cfg = engine.get_per_tensor_param()
                assert cfg is None
                first = next(gen)
                assert len(gathers) == 1, "the generator must gather one tensor at a time"
                got = dict([first] + list(gen))
                assert set(got) == set(init_state), set(got) ^ set(init_state)
                assert all(torch.equal(got[k].cpu(), init_state[k]) for k in init_state)
            for step in range(2):
                engine.optimizer_zero_grad()
                engine.forward_backward_batch(_sample(step * pm.dims.dp_size + pm.dp_rank, device), _loss)
                engine.optimizer_step()
            x0, t, cond = tm.wan_batch()
            x0, t, cond = x0.to(device), t.to(device), {k: v.to(device) for k, v in cond.items()}
            with torch.no_grad():
                want = engine.module.predict(x0, t, cond).float().cpu()

            gathers.clear()
            if not lora:
                gen, _ = engine.get_per_tensor_param()
                got = {n: tensor.detach().cpu().clone() for n, tensor in gen}
                assert len(gathers) == n_tensors
                stock = WanTransformer3DModel(**tm.WAN_CONFIG).eval()
                stock.load_state_dict(got)
                with torch.no_grad():
                    have = stock(
                        hidden_states=x0.cpu(),
                        timestep=t.cpu() * 1000,
                        encoder_hidden_states=cond["encoder_hidden_states"].cpu(),
                        return_dict=False,
                    )[0]
                torch.testing.assert_close(have, want, rtol=1e-4, atol=1e-5)
                # bf16 export: the cast happens before the gather
                gen, _ = engine.get_per_tensor_param(dtype=torch.bfloat16)
                assert all(tensor.dtype == torch.bfloat16 for _, tensor in gen)
            else:
                gen, peft_cfg = engine.get_per_tensor_param()
                lora_state = {n: tensor.detach().cpu().clone() for n, tensor in gen}
                assert peft_cfg["r"] == 4 and lora_state
                assert all(n.startswith("transformer.") and "lora_" in n for n in lora_state), list(
                    lora_state
                )[:3]
                assert not any(n.startswith("base_model") or "_checkpoint_wrapped" in n for n in lora_state)
                gen, _ = engine.get_per_tensor_param(lora_only=False)
                base = {n: tensor.detach().cpu().clone() for n, tensor in gen}
                assert set(base) == set(init_state) and all(
                    torch.equal(base[k], init_state[k]) for k in init_state
                )
                if rank == 0:
                    from safetensors.torch import save_file

                    path = os.path.join(result_dir, "lora")
                    os.makedirs(path, exist_ok=True)
                    save_file(
                        {k: v.contiguous() for k, v in lora_state.items()},
                        os.path.join(path, "w.safetensors"),
                    )
                    stock = WanTransformer3DModel(**tm.WAN_CONFIG).eval()
                    stock.load_state_dict(init_state)
                    stock.load_lora_adapter(path, weight_name="w.safetensors", prefix="transformer")
                    with torch.no_grad():
                        have = stock(
                            hidden_states=x0.cpu(),
                            timestep=t.cpu() * 1000,
                            encoder_hidden_states=cond["encoder_hidden_states"].cpu(),
                            return_dict=False,
                        )[0]
                    torch.testing.assert_close(have, want, rtol=1e-4, atol=1e-5)
        finally:
            DTensor.full_tensor = orig
            if variant == "fused":
                _check_fused_save(engine, rank, result_dir, want, x0, t, cond)
        dist.barrier()
    finally:
        set_parallel_mesh(None)


def _check_fused_save(engine, rank, result_dir, want, x0, t, cond):
    """``engine.save_pretrained`` of a sharded fused model (a collective) loads in stock diffusers, same outputs."""
    from diffusers import WanTransformer3DModel

    path = os.path.join(result_dir, "final")
    engine.save_pretrained(path)
    if rank == 0:
        stock = WanTransformer3DModel.from_pretrained(path).eval()
        assert not any("to_qkv" in k or "to_kv" in k for k in stock.state_dict())
        with torch.no_grad():
            have = stock(
                hidden_states=x0.cpu(), timestep=t.cpu() * 1000,
                encoder_hidden_states=cond["encoder_hidden_states"].cpu(), return_dict=False,
            )[0]  # fmt: skip
        torch.testing.assert_close(have, want, rtol=1e-4, atol=1e-5)


def _check_rank0(engine, rank, init_state):
    """rank0_only: every rank gathers every tensor (a collective), only rank 0 receives them."""
    from torch.distributed.tensor import DTensor

    gathers = []
    orig = DTensor.full_tensor

    def counting(self, *a, **k):
        gathers.append(1)
        return orig(self, *a, **k)

    DTensor.full_tensor = counting
    try:
        gen, _ = engine.get_per_tensor_param(rank0_only=True)
        got = dict(gen)
    finally:
        DTensor.full_tensor = orig
    assert len(gathers) == len(init_state)  # no rank skipped a collective
    if rank == 0:
        assert set(got) == set(init_state) and all(
            torch.equal(got[k].cpu(), init_state[k]) for k in init_state
        )
    else:
        assert not got


def _check_dpo(engine, rank, world, device):
    """DPO under FSDP2 + LoRA with the adapter-off reference: starts at log 2 (B = 0), then the margin grows."""
    import math

    from primus.backends.diffusion.diffusers.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.dpo import DPOObjective
    from primus.backends.diffusion.diffusers.objectives.timesteps import TimestepSampler

    obj = DPOObjective.from_engine(engine, beta=2000.0, sampler=TimestepSampler(scheme="uniform"))
    x0, _, cond = tm.wan_batch(batch_size=2, seed=rank)
    batch = {
        "latents": x0, "rejected_latents": torch.randn_like(x0), "conditioning": cond,
    }  # fmt: skip
    losses, margins = [], []
    for _ in range(12):
        gen = torch.Generator().manual_seed(0)  # the same noise and sigma every step: a clean descent
        metrics = engine.train_batch(batch, objective_loss(obj, gen))
        losses.append(metrics["loss"])
        margins.append(metrics["metrics"]["reward_margin"])
    assert abs(losses[0] - math.log(2)) < 1e-4, losses[0]
    assert losses[-1] < losses[0] - 0.02 and margins[-1] > margins[0], (losses, margins)


def main():
    """torchrun entry: ``export_worker.py <dims json> <variant>``."""
    import json
    import shutil
    import sys

    dims_kw, variant = json.loads(sys.argv[1]), sys.argv[2]
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    port = int(os.environ.get("MASTER_PORT", "29521"))
    d = f"/tmp/export_worker_{port}"
    os.makedirs(d, exist_ok=True)
    run(rank, world, port, dims_kw, "cuda", variant, d)
    if rank == 0:
        shutil.rmtree(d, ignore_errors=True)
        print("EXPORT_WORKER_OK", flush=True)


if __name__ == "__main__":
    main()
