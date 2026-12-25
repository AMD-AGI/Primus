###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_flux_fused_fsdp_cpu.py``: the tiny Flux with ``fused_qkv`` and the three Turbo-op keys under FSDP2 on 2
gloo ranks (a fake Primus-Turbo with plain-torch ops, the per-call device guard and the operand rule's BF16 test lifted as in
``test_flux_fused_ops``; the FP32-master-weights-under-autocast operand rule under FSDP2 is ``flux_fused_fsdp_autocast_worker.py``).

Checks, in one process group:
  * the fused ops ran under FSDP2 (eager call counts) and the model is FSDP-wrapped;
  * a checkpoint saved fused and loaded fused is bitwise (weights right after the load, and steps 3-4 of the resumed run
    equal the uninterrupted run's, i.e. the optimizer state is bitwise too);
  * fused <-> unfused loads are refused before any state is applied, with a message naming the key, in both directions;
  * the op keys do not change the checkpoint: a run with the ops off loads a checkpoint written with them on, bitwise;
  * the HF / diffusers export: ``get_per_tensor_param`` and ``save_pretrained`` carry the stock names, load in an unmodified
    ``FluxTransformer2DModel`` and reproduce the sharded fused model's output."""

import os

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

CFG = {**tm.FLUX_CONFIG, "num_layers": 2, "num_single_layers": 2}
STEPS = 4
SAVE = 2


def run(rank, world, port, root):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    from _pytest.monkeypatch import MonkeyPatch

    patch = MonkeyPatch()
    try:
        _run(rank, world, root, patch)
    finally:
        patch.undo()
        dist.destroy_process_group()


def _run(rank, world, root, patch):
    from diffusers import FluxTransformer2DModel

    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig
    from primus.backends.diffusion.diffusers.models.flux import fused_forwards
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
        flux_ids,
    )
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )
    from primus.backends.diffusion.diffusers.trainer import CallableSource, TrainerLoop
    from tests.unit_tests.backends.diffusion.diffusers.models.flux import (
        test_flux_fused_ops as ops_test,
    )

    ops_test.fake_turbo(patch)
    patch.setattr(fused_forwards, "_is_cuda", lambda x: True)
    patch.setattr(
        fused_forwards, "_bf16_cuda", lambda x: True
    )  # FP32 operands pass: this test is about the checkpoint
    components.load_all()
    options.load(
        {
            "primus_diffusion_parallel": {"activation_checkpointing": False},
            "primus_diffusion_attention": {"backend": "sdpa"},
        }
    )
    set_parallel_mesh(build_mesh(resolve_dims(world), "cpu"))
    try:

        def build(fused, ops):
            torch.manual_seed(11)
            model = PrimusFluxTransformer(**CFG)
            if fused:
                model.fuse_qkv_for_training()
            if ops:
                model.use_fused_ops(gelu=True, adaln=True, adaln_dual=True)
            eng = DiffusersEngine(model, EngineConfig(lr=3e-3, device="cpu"))
            eng.initialize()
            assert eng._is_fsdp(), "the model must be FSDP-wrapped on 2 ranks"
            return eng

        def batch(i):
            latents, _, cond = tm.flux_batch(seed=(i * world + rank) % 8)
            return {"latents": latents, "conditioning": cond}

        def loop(
            eng, steps, out=None, save_steps=0
        ):  # final_save=False: only the periodic checkpoint is written
            return TrainerLoop(
                eng, FlowMatchingObjective(), CallableSource(batch), steps=steps, save_steps=save_steps,
                output_dir=out, seed=7, final_save=False,
            ).run(resume=True)  # fmt: skip

        def export(eng):  # a collective: every rank gathers every tensor; stock names, full tensors
            gen, _ = eng.get_per_tensor_param()
            return {name: t.detach().cpu().clone() for name, t in gen}

        def same(a, b):
            return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)

        # 1. the uninterrupted run: fused qkv + the three ops, the ops ran under FSDP2
        fused_forwards.reset_counts()
        straight_eng = build(True, True)
        straight = loop(straight_eng, STEPS)
        counts = fused_forwards.call_counts()
        assert all(
            counts.get(k, 0) > 0 for k in ("linear_gelu", "adaln_modulate", "gated_residual_adaln")
        ), counts
        final = export(straight_eng)
        assert not any(
            "to_qkv" in k or "to_added_qkv" in k for k in final
        ), "the export must carry stock names"

        # 2. saved fused, loaded fused: bitwise
        ckpt = os.path.join(root, "ckpt_fused")
        first = build(True, True)
        initial = export(first)
        loop(first, SAVE, out=ckpt, save_steps=SAVE)
        saved = export(first)
        assert not same(
            initial, saved
        ), "the two steps did not change the weights: the bitwise checks below would be vacuous"
        dist.barrier()
        again = build(True, True)
        assert loop(again, SAVE, out=ckpt) == [], "resuming at the final step must not train"
        assert same(export(again), saved), "weights right after the load differ from the saved ones"
        tail = loop(build(True, True), STEPS, out=ckpt)
        assert len(straight) == STEPS and len(tail) == STEPS - SAVE, (len(straight), len(tail))
        assert [m["loss"] for m in tail] == [m["loss"] for m in straight[SAVE:]], "resumed losses differ"
        dist.barrier()

        # 3. the op keys do not change the checkpoint: fused qkv without the ops loads the one written with them
        no_ops = build(True, False)
        assert loop(no_ops, SAVE, out=ckpt) == []
        assert same(export(no_ops), saved), "a run without the ops did not load the checkpoint bitwise"

        # 4. fused <-> unfused loads are refused, naming the key, before any state is applied
        def refusal(fn):
            try:
                fn()
            except ValueError as exc:
                return str(exc)
            return ""

        msg = refusal(lambda: loop(build(False, False), STEPS, out=ckpt))  # saved fused, loaded unfused
        assert "fused_qkv=true, this run has false" in msg, msg
        plain_ckpt = os.path.join(root, "ckpt_plain")
        loop(build(False, False), SAVE, out=plain_ckpt, save_steps=SAVE)
        dist.barrier()
        msg = refusal(lambda: loop(build(True, True), STEPS, out=plain_ckpt))  # saved unfused, loaded fused
        assert "fused_qkv=false, this run has true" in msg, msg

        # 5. HF / diffusers export of the sharded fused model
        path = os.path.join(root, "hf")
        straight_eng.save_pretrained(path)  # a collective
        latents, t, cond = tm.flux_batch()
        with torch.no_grad():
            want = straight_eng.module.predict(latents, t, cond).float().cpu()  # a collective forward
        dist.barrier()
        if rank == 0:
            stock = FluxTransformer2DModel.from_pretrained(path).eval()
            sd = stock.state_dict()
            assert set(sd) == set(final) and not any("to_qkv" in k for k in sd)
            assert all(
                torch.equal(sd[k].float(), final[k].float()) for k in sd
            ), "save_pretrained != get_per_tensor_param"
            img_ids, txt_ids = flux_ids(4, 4, 6, "cpu")
            with torch.no_grad():
                have = stock(
                    hidden_states=latents, timestep=t, pooled_projections=cond["pooled_projections"],
                    encoder_hidden_states=cond["encoder_hidden_states"], img_ids=img_ids, txt_ids=txt_ids,
                    return_dict=False,
                )[0]  # fmt: skip
            torch.testing.assert_close(have, want, rtol=1e-4, atol=1e-5)
        dist.barrier()
    finally:
        set_parallel_mesh(None)
