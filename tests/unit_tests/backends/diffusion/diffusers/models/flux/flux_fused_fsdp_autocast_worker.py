###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_flux_fused_fsdp_cpu.py::test_fp32_master_weights_under_autocast_reach_their_gradients_under_fsdp2``:
the tiny Flux with the three Turbo-op keys under FSDP2 on 2 gloo ranks, FP32 master weights under BF16 autocast (the
trainer's default), the strict fake Turbo (Turbo's all-BF16 operand contract) and CUDA autocast's FP32 LayerNorm.

Two gather modes, each against the unfused model built the same way (same seed, same FSDP2 mode, same data):
  * ``bf16_all_gather: false``: FSDP2 gathers the FP32 parameters, so the fused forwards cast them to BF16 at the op
    boundary (the cast path under FSDP2);
  * ``bf16_all_gather: blocks``: the wrap units gather in BF16, so the ops take the parameters as they are.

Per mode, checked on both ranks: the ops ran (exact eager counts; the unfused model makes none), the weights reached the ops
in the dtype the mode says and left in BF16, every parameter of both models has a gradient, the masters and their gradients
stay FP32, no parameter's full gradient differs from the unfused model's by ``TOL`` or more, and the weights of the fused
MLP up-projections have a non-zero gradient (the cast must not cut the graph to the master)."""

import os

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

CFG = {**tm.FLUX_CONFIG, "num_layers": 2, "num_single_layers": 2}
# fused_gelu: 2 dual blocks x (ff, ff_context) + 2 single blocks; fused_adaln: 2 single blocks; fused_adaln_dual: 2 dual blocks
EXPECTED_CALLS = {"linear_gelu": 6, "adaln_modulate": 2, "gated_residual_adaln": 2}
GATHER_MODES = {"false": False, "blocks": "blocks"}


def run(rank, world, port):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    from _pytest.monkeypatch import MonkeyPatch

    patch = MonkeyPatch()
    try:
        _run(rank, world, patch)
    finally:
        patch.undo()
        dist.destroy_process_group()


def _run(rank, world, patch):
    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.distributed.fsdp import apply_fsdp
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.models.flux import fused_forwards
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )
    from tests.unit_tests.backends.diffusion.diffusers.models.flux import (
        test_flux_fused_ops as ops_test,
    )

    calls = ops_test.strict_turbo_on_cpu(patch)
    seen = []  # (operand name, dtype handed in, dtype handed to the op) of every ``op_operands`` call
    real_op_operands = fused_forwards.op_operands

    def spy(key, ref, **operands):
        handed = real_op_operands(key, ref, **operands)
        seen.extend((name, t.dtype, h.dtype) for (name, t), h in zip(operands.items(), handed))
        return handed

    patch.setattr(fused_forwards, "op_operands", spy)
    components.load_all()
    options.load({})
    pmesh = build_mesh(resolve_dims(world), "cpu")
    # collected over both modes and raised at the end: a rank that stopped early would leave the other in a collective
    problems = []

    def one(gather, fused):
        torch.manual_seed(5)
        model = PrimusFluxTransformer(**CFG)
        names = {id(m): n for n, m in model.named_modules()}
        mlp_weights = (
            [  # what the fused up-projections read, by module identity (before FSDP2 wraps the model)
                names[id(m)] + ".weight"
                for block in model.transformer_blocks
                for m in (block.ff.net[0].proj, block.ff_context.net[0].proj)
            ]
            + [names[id(block.proj_mlp)] + ".weight" for block in model.single_transformer_blocks]
        )
        if fused:
            model.use_fused_ops(gelu=True, adaln=True, adaln_dual=True)
        apply_fsdp(model, pmesh, autocast_dtype=torch.bfloat16, bf16_all_gather=GATHER_MODES[gather])
        latents, t, cond = tm.flux_batch(seed=rank)
        calls.clear()
        seen.clear()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = model.predict(latents, t, cond)
        out.float().pow(2).mean().backward()
        grads, dtypes, missing = {}, {}, []
        for name, p in model.named_parameters():
            if p.grad is None:
                missing.append(name)
                continue
            full = p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad  # a collective
            grads[name] = full.detach().clone()
            dtypes[name] = (p.dtype, p.grad.dtype)
        return dict(calls), list(seen), grads, dtypes, missing, mlp_weights

    for gather in GATHER_MODES:
        tag = f"rank {rank}, bf16_all_gather={gather}"
        c_fused, seen_fused, g_fused, dtypes, missing_fused, mlp_weights = one(gather, True)
        c_plain, _, g_plain, _, missing_plain, _ = one(gather, False)
        if c_fused != EXPECTED_CALLS:
            problems.append(f"{tag}: fused op calls {c_fused}, expected {EXPECTED_CALLS}")
        if c_plain:
            problems.append(f"{tag}: the unfused model called Turbo ops {c_plain}")
        if missing_fused or missing_plain:
            problems.append(
                f"{tag}: parameters without a gradient: fused {missing_fused}, unfused {missing_plain}"
            )
        if set(g_fused) != set(g_plain):
            problems.append(f"{tag}: gradient names differ between the fused and the unfused model")
        not_fp32 = [n for n, (pd, gd) in dtypes.items() if pd != torch.float32 or gd != torch.float32]
        if not_fp32:
            problems.append(f"{tag}: master or gradient not FP32: {not_fp32[:3]}")
        bad = [
            n for n in g_plain if n in g_fused and ops_test.rel_err(g_fused[n], g_plain[n]) >= ops_test.TOL
        ]
        if bad:
            problems.append(f"{tag}: gradients differ from the unfused model by >= {ops_test.TOL}: {bad[:3]}")
        if len(mlp_weights) != 6:
            problems.append(f"{tag}: expected 6 fused MLP up-projection weights, found {mlp_weights}")
        zero = [n for n in mlp_weights if n in g_fused and g_fused[n].abs().sum() == 0]
        absent = [n for n in mlp_weights if n not in g_fused]
        if zero or absent:
            problems.append(
                f"{tag}: fused MLP weights with a zero or missing gradient: zero {zero}, absent {absent}"
            )
        weights = [(i, h) for name, i, h in seen_fused if name == "weight"]
        gathered = torch.float32 if gather == "false" else torch.bfloat16
        if len(weights) != 6 or any(i != gathered or h != torch.bfloat16 for i, h in weights):
            problems.append(
                f"{tag}: the MLP weights should reach op_operands as {gathered} (cast path: FP32 -> BF16; BF16 passes "
                f"through) and leave as BF16, got (in, out) {weights}"
            )
    assert not problems, "\n".join(problems)
