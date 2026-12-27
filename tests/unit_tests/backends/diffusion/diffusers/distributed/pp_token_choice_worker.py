###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Token-choice MoE under pipeline parallelism on the tiny Nucleus-Image MoE (4 layers, block 0 dense, 8 experts, top-2 sigmoid router
with an aux loss and the aux-loss-free bias). Gloo / CPU / fp32.

The reference is the plain ``DiffusersEngine`` on the whole model in one process (every data-parallel rank's micro-batches, the aux-loss
scale ``1 / (dp * M)``, the counts of the whole step in the bias update). The run is ``PipelineEngine`` (FSDP2 per stage) with the
``TokenChoiceCallback`` driven by hand in the order the loop fires it. Per step it must give the same loss and global norm, every gradient
of step 0 (the router weight's gradient carries the aux-loss gradient), the per-layer expert counts (exactly), the selection bias after the
update (exactly) and the folded ``moe/*`` metrics.

The comparisons are norm-wise (max abs difference against the max abs of the reference tensor, ``rtol`` 1e-6; the weights after the updates 1e-4),
so one tiny element of a large tensor does not fail them. ``ckpt`` saves and resumes under PP2 x EP2 with token choice, bias included.

Mutants (``mutant`` in a case spec) patch one production behaviour and the case must DETECT the difference instead of passing:
``double_scale`` (the aux-loss scale back to ``1 / grad_accum``, divided again by the schedule), ``no_dp_reduce`` (the counts are not
reduced), and for the mesh cases the reduction over the context-parallel group only, the data-parallel group only, or the world.

``mesh_*`` cases check only the reduction group of the counts on a ``pp 2 x cp 2 x dp_replicate 2`` mesh (8 ranks): pipeline x context
parallelism is refused by ``validate_pp`` today, so no model runs there; the gates hold counts that differ per rank.
"""

import json
import os
import sys
import tempfile
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed import ep_worker as ew

LAYERS, LR, STEPS, SEED, CLIP = ew.LAYERS, ew.LR, 2, ew.SEED, ew.CLIP
RTOL = 1e-6
TOP_K, AUX, BIAS = 2, 0.5, 0.02

CASES = {
    "pp2_hsdp": dict(world=4, pp=2, dp_replicate=2, M=2),
    "pp2_hsdp_ac": dict(world=4, pp=2, dp_replicate=2, M=2, ac=True),
    # torch infers the stage metadata with a forward per stage (autograd on) at the first step: the gates must not count it
    "pp2_dynamic": dict(world=2, pp=2, M=2, metadata="dynamic"),
    "mutant_pp2_dynamic_counted": dict(
        world=2, pp=2, M=2, metadata="dynamic", mutant="count_metadata_probe", expect={"loads"}
    ),
    "pp2_dp2_ep2": dict(world=4, pp=2, ep=2, M=2),
    "pp4": dict(
        world=4, pp=4, M=4
    ),  # stage 0 holds the dense block only: no gate, still joins the metric fold
    "mutant_double_scale": dict(
        world=4, pp=2, dp_replicate=2, M=2, mutant="double_scale", expect={"gate_grad"}
    ),
    "mutant_no_dp_reduce": dict(
        world=4, pp=2, dp_replicate=2, M=2, mutant="no_dp_reduce", expect={"loads", "bias"}
    ),
    "trainer": dict(world=4, trainer=True),
    "ckpt": dict(world=4, ckpt=True),
    # PP4: stage 0 is the dense block only; non-default top_k (2) and no shared expert; export in bf16
    "pp4_export": dict(world=4, pp=4, export=True, shared_expert=False),
    "mutant_pp4_export_fallback": dict(
        world=4, pp=4, export=True, shared_expert=False, mutant="marker_fallback", expect={"export"}
    ),
    "mesh": dict(world=8, mesh=True),
    "mesh_mutant_cp_only": dict(world=8, mesh=True, mutant="cp_only", expect={"bias"}),
    "mesh_mutant_dp_only": dict(world=8, mesh=True, mutant="dp_only", expect={"bias"}),
    "mesh_mutant_world": dict(world=8, mesh=True, mutant="world", expect={"bias"}),
}
_DEVICE = "cpu"


def run(rank, world, init_file, case, result_dir, device="cpu"):
    global _DEVICE
    _DEVICE = ew._DEVICE = device
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=f"file://{init_file}")
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        components.load_all()
        spec = CASES[case]
        try:
            if spec.get("export"):
                found = _export_case(spec, result_dir)
            elif spec.get("trainer") or spec.get("ckpt"):
                (_trainer_case if spec.get("trainer") else _ckpt_case)(rank, world, result_dir)
                found = _Found()
            else:
                found = _mesh_case(spec) if spec.get("mesh") else _equivalence(spec)
            with open(os.path.join(result_dir, f"detected_{rank}.json"), "w") as f:
                json.dump(sorted({k for k, _, _ in found}), f)
            if not spec.get("mutant") and found:
                raise AssertionError(f"{case}: PP differs from the reference: {found[:6]}")
        except BaseException:
            import traceback

            print(
                f"[pp_token_choice_worker] rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            os._exit(1)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


# ------------------------------------------------------------------------------------------------ fixtures


def _moe_options(spec=None):
    extra = {} if spec is None or "shared_expert" not in spec else {"shared_expert": spec["shared_expert"]}
    return {
        **extra,
        "router": "token_choice",
        "router_dtype": "float32",
        "top_k": TOP_K,
        "aux_loss_coeff": AUX,
        "bias_update_factor": BIAS,
        "metrics": "brief",
    }


def _load_options(spec, pp, ep):
    from primus.backends.diffusion.diffusers import options
    from primus.backends.diffusion.diffusers.perf import policy

    parallel = {"sharding": "zero3"}
    if spec.get("ac"):
        parallel["activation_checkpointing"] = True
    sections = {
        "primus_diffusion_parallel": parallel,
        "primus_diffusion_attention": {"backend": "sdpa"},
        "primus_diffusion_moe": _moe_options(spec),
    }
    if spec.get("export"):
        sections["primus_diffusion_export"] = {"dtype": "bfloat16"}
    if pp > 1:
        sections["primus_diffusion_pp"] = {
            "schedule": "1f1b",
            "stage_metadata": spec.get("metadata", "static"),
        }
    options.load(sections)
    if pp > 1 or ep > 1:
        res = policy.resolve(
            policy.Facts(fsdp=True, pp=pp, ep=ep, has_wrap_units=True, moe_router=True, token_choice=True), {}
        )
        policy.apply(res)


def _gates(module):
    """``{block FQN: gate}`` in the order of ``token_choice_moes`` (the order of the callback's gates)."""
    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc

    return {ew._name(n): m.gate for n, m in module.named_modules() if isinstance(m, tc.TokenChoiceMoE)}


class _Found(list):
    def close(self, kind, name, got, want, rtol=RTOL):
        got, want = got.detach().double().cpu(), want.detach().double().cpu()
        err = float((got - want).abs().max()) if got.numel() else 0.0
        if got.shape != want.shape or err > rtol * float(want.abs().max()) + 1e-12:
            self.append((kind, name, err))

    def equal(self, kind, name, got, want):
        if not torch.equal(got.detach().double().cpu(), want.detach().double().cpu()):
            self.append((kind, name, float((got.double().cpu() - want.double().cpu()).abs().max())))


# ------------------------------------------------------------------------------------------------ the reference


def _reference(dp, M, spec):
    from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
        TokenChoiceCallback,
    )
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    # a one-rank layout without a device mesh: the engine wants a layout on several ranks, and no hook wraps it
    set_parallel_mesh(ParallelMesh(ParallelDims(), None))
    _load_options(dict(spec, ac=False), 1, 1)
    eng = DiffusersEngine(ew._module(), EngineConfig(lr=LR, max_grad_norm=CLIP, device=_DEVICE))
    eng.initialize()
    cb = TokenChoiceCallback()
    trainer = SimpleNamespace(engine=eng, grad_accum=dp * M, sync_free=False)
    cb.on_train_begin(trainer)
    gates = _gates(eng.module)
    assert len(gates) == LAYERS - 1 and all(
        g.cfg.top_k == TOP_K and g.cfg.score_func == "sigmoid" for g in gates.values()
    )
    obj = FlowMatchingObjective()
    gens = [torch.Generator().manual_seed(SEED + d) for d in range(dp)]
    ref = dict(losses=[], norms=[], loads=[], bias=[], metrics=[], grads0=None)
    for step in range(STEPS):
        cb.on_step_begin(trainer, step)
        eng.optimizer_zero_grad()
        mean = 0.0
        for d in range(dp):
            for j in range(M):
                out = eng.forward_backward_batch(
                    ew._batch(ew._index(step, j, d, M, dp)),
                    objective_loss(obj, gens[d]),
                    loss_scale=1.0 / (dp * M),
                )
                mean += out["loss"] / (dp * M)
        if step == 0:
            ref["grads0"] = {
                ew._name(n): p.grad.detach().clone()
                for n, p in eng.module.named_parameters()
                if p.grad is not None
            }
        ref["norms"].append(eng.optimizer_step())
        eng.lr_scheduler_step()
        cb.on_optimizer_step(trainer, step + 1)
        metrics = {}
        cb.on_step_end(trainer, step + 1, metrics)
        ref["losses"].append(mean)
        ref["loads"].append({n: cb.last_loads[i].clone() for i, n in enumerate(gates)})
        ref["bias"].append({n: g.e_score_correction_bias.clone() for n, g in gates.items()})
        ref["metrics"].append(metrics)
    ref["params"] = {ew._name(n): p.detach().clone() for n, p in eng.module.named_parameters()}
    assert ref["norms"][0] > CLIP and ref["norms"][-1] > CLIP, ref["norms"]  # the clip is active
    assert any(float(b.abs().max()) > 0 for b in ref["bias"][0].values())  # the bias moved
    assert ref["metrics"][0] and all(k.startswith("moe/") for k in ref["metrics"][0])
    return ref


# ------------------------------------------------------------------------------------------------ the pipeline run


def _mutate(spec):
    """Patch the one production behaviour the mutant breaks (after the reference was built)."""
    kind = spec.get("mutant")
    if kind == "double_scale":
        from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine

        PipelineEngine.aux_loss_scale = lambda self, grad_accum: 1.0 / max(
            1, int(grad_accum)
        )  # the pre-fix value
    elif kind == "count_metadata_probe":
        from primus.backends.diffusion.diffusers.distributed import (
            ep_token_choice as tc,
        )

        tc.in_metadata_inference = (
            lambda: False
        )  # the gate counts torch's metadata probe again (the behaviour before the fix)
    elif kind in ("no_dp_reduce", "cp_only", "dp_only", "world"):
        from primus.backends.diffusion.diffusers.distributed.mesh import ParallelMesh

        pick = {
            "no_dp_reduce": lambda pm: pm.cp_group,  # no cp here: None, nothing is reduced
            "cp_only": lambda pm: pm.cp_group,
            "dp_only": lambda pm: pm.dp_group,
            "world": lambda pm: dist.group.WORLD,
        }[kind]
        ParallelMesh.data_cp_group = property(pick)


def _equivalence(spec):
    from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
        TokenChoiceCallback,
    )
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import EngineConfig
    from primus.backends.diffusion.diffusers.engine.engine import objective_loss
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    world, pp, ep, M = dist.get_world_size(), spec["pp"], spec.get("ep", 1), spec["M"]
    pm = build_mesh(resolve_dims(world, dp_replicate=spec.get("dp_replicate", 1), pp=pp, ep=ep), _DEVICE)
    dp = pm.dp_size
    ref = _reference(dp, M, spec)
    _mutate(spec)

    set_parallel_mesh(pm)
    _load_options(spec, pp, ep)
    eng = PipelineEngine(
        ew._module(), EngineConfig(lr=LR, max_grad_norm=CLIP, device=_DEVICE, optimizer_impl="auto")
    )
    eng.initialize()
    gates = _gates(eng.module)
    kept = sorted(int(k) for k in eng.module.transformer_blocks)
    assert sorted(int(n.split(".")[1]) for n in gates) == [k for k in kept if k >= 1]  # block 0 is dense
    assert all(g.cfg.top_k == TOP_K for g in gates.values())
    cb = TokenChoiceCallback()
    trainer = SimpleNamespace(engine=eng, grad_accum=M, sync_free=False)
    cb.on_train_begin(trainer)
    assert len(cb._gates) == len(gates) and cb.mode == "brief"

    obj = FlowMatchingObjective()
    gen = torch.Generator().manual_seed(SEED + pm.dp_rank)
    eng.bind_pipeline(obj, gen, M)
    found = _Found()
    for step in range(STEPS):
        cb.on_step_begin(trainer, step)
        from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
            AuxLossAutoScaler,
        )

        # the scale the schedule's own division leaves at 1 / grad_accum: M / grad_accum (= 1 here)
        if step == 0 and spec.get("mutant") != "double_scale" and gates:
            assert AuxLossAutoScaler.scale == 1.0, AuxLossAutoScaler.scale
        eng.optimizer_zero_grad()
        total = 0.0
        for j in range(M):
            out = eng.forward_backward_batch(
                ew._batch(ew._index(step, j, pm.dp_rank, M, dp)), objective_loss(obj, gen), loss_scale=1.0 / M
            )
            total += out["loss"] / M
        if step == 0:
            grads = {
                ew._name(n): ew._full(p.grad) for n, p in eng.module.named_parameters() if p.grad is not None
            }
            for n, g in grads.items():
                found.close("gate_grad" if ".gate.weight" in n else "grad", n, g, ref["grads0"][n])
            assert any(".gate.weight" in n for n in grads) or not gates
        norm = eng.optimizer_step()
        eng.lr_scheduler_step()
        cb.on_optimizer_step(trainer, step + 1)
        metrics = {}
        cb.on_step_end(trainer, step + 1, metrics)
        found.close("loss", step, torch.tensor(total), torch.tensor(ref["losses"][step]))
        found.close("norm", step, torch.tensor(norm), torch.tensor(ref["norms"][step]))
        for i, (name, gate) in enumerate(gates.items()):
            found.equal("loads", name, cb.last_loads[i], ref["loads"][step][name])
            found.equal("bias", name, gate.e_score_correction_bias, ref["bias"][step][name])
        if set(metrics) != set(ref["metrics"][step]):
            found.append(("metrics", "keys", 0.0))
        else:
            for k, v in metrics.items():
                found.close("metrics", k, torch.tensor(v), torch.tensor(ref["metrics"][step][k]))
    for n, p in {ew._name(n): ew._full(p) for n, p in eng.module.named_parameters()}.items():
        found.close("weights", n, p, ref["params"][n], rtol=1e-4)
    return found


# ------------------------------------------------------------------------------------------------ the reduction group


def _mesh_case(spec):
    """Gates with per-rank counts on pp 2 x cp 2 x dp_replicate 2: after ``on_optimizer_step`` the bias is the update for the counts summed
    over the rank's stage (its dp_replicate x cp group) and over nothing else."""
    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    world = dist.get_world_size()
    dims = resolve_dims(world, dp_replicate=2, cp=2, pp=2)
    pm = build_mesh(dims, _DEVICE)
    set_parallel_mesh(pm)
    assert pm.data_cp_group is not None and dist.get_world_size(pm.data_cp_group) == 4
    assert dist.get_world_size(pm.cp_group) == 2 and dist.get_world_size(pm.dp_group) == 2
    stage_ranks = sorted(dist.get_process_group_ranks(pm.data_cp_group))
    assert stage_ranks == list(range(pm.pp_rank * 4, pm.pp_rank * 4 + 4))
    experts = 6
    g = torch.Generator().manual_seed(100 + dist.get_rank())
    load = torch.randint(0, 9, (experts,), generator=g)
    cfg = tc.TokenChoiceConfig(num_experts=experts, top_k=2, bias_update_factor=0.1)
    gate = tc.TokenChoiceGate(4, cfg)
    gate._cumulative_load = load.clone()
    cb = tc.TokenChoiceCallback()
    cb._gates, cb.mode = [gate], "off"
    allv = [None] * world
    dist.all_gather_object(allv, load.tolist())
    want_sum = torch.tensor([allv[r] for r in stage_ranks]).sum(dim=0).double()
    want = torch.sign(want_sum.mean() - want_sum) * 0.1
    _mutate(spec)
    cb.on_optimizer_step(SimpleNamespace(engine=SimpleNamespace(last_step_ok=None)), 1)
    found = _Found()
    found.equal("bias", "gate", gate.e_score_correction_bias, want.float())
    return found


# ------------------------------------------------------------------------------------------------ the trainer


def _trainer_case(rank, world, result_dir):
    """``DiffusersTrainer`` with ``pp_size 2``, ``ep_size 2`` and ``router: token_choice`` (brief metrics, aux loss, bias): the setup
    accepts the combination (the refusal is lifted), the three steps run, the aux scale of the pipeline engine is 1 for M = grad_accum, the
    ``moe/*`` metrics reach the step history on every rank (also on a stage the fold covers), and the bias moved.
    """
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine
    from primus.backends.diffusion.diffusers.trainer import (
        CallableSource,
        DiffusersTrainer,
        register_data_source,
    )

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world))

    def factory(model, config):
        dp = int(config["dp_size"]), int(config["dp_rank"])
        return CallableSource(lambda i: ew._batch(i * dp[0] + dp[1]))

    register_data_source("tiny_pptc", factory)
    builder = DiffusersArgBuilder()
    builder.update(
        {
            "model": {
                "name": "nucleus_moe",
                "impl": "diffusers",
                "config": {"arch": dict(ew.ARCH), "seed": 0},
            },
            "training": {
                "steps": 3,
                "gradient_accumulation_steps": 2,
                "output_dir": os.path.join(result_dir, "out"),
                "save_steps": 0,
                "seed": SEED,
            },
            "data": {"source": "tiny_pptc"},
            "parallelism": {"pp_size": 2, "ep_size": 2},
            "optimizer": {"lr": 1e-3, "max_grad_norm": CLIP},
            "primus_diffusion_objective": {"timestep_scheme": "uniform"},
            "primus_diffusion_perf": {"policy": "performance"},
            "primus_diffusion_pp": {"schedule": "1f1b"},
            "primus_diffusion_export": {},
            "primus_diffusion_moe": _moe_options(),
        }
    )
    args = builder.finalize()
    t = DiffusersTrainer.__new__(DiffusersTrainer)
    t.backend_args, t.loop, t.engine = args, None, None
    t.module_world_size = world
    t.setup()
    assert t.pmesh.dims.pp == 2 and t.pmesh.dims.ep == 2
    from primus.backends.diffusion.diffusers.perf import policy

    # token choice under PP with 1f1b: the compile default is on (each MoE layer runs eagerly)
    assert t.perf.value(policy.K_COMPILE) is True and t.perf.items[policy.K_COMPILE].source == "policy"
    t.init()
    assert isinstance(t.engine, PipelineEngine) and t.engine._microbatches == 2
    assert len(tc.token_choice_moes(t.engine.module)) >= 1
    t.train()
    assert t.loop.step == 3 and tc.AuxLossAutoScaler.scale == 1.0
    keys = {k for h in t.loop.history for k in h if k.startswith("moe/")}
    assert {"moe/load_max_over_mean", "moe/aux_loss", "moe/bias_abs_max"} <= keys, keys
    assert all(h["moe/bias_abs_max"] > 0 for h in t.loop.history), t.loop.history
    allv = [None] * world
    dist.all_gather_object(allv, [h["moe/load_max_over_mean"] for h in t.loop.history])
    assert all(v == allv[0] for v in allv)
    dist.barrier()


# ------------------------------------------------------------------------------------------------ export


def _export_case(spec, result_dir):
    """``PipelineEngine.save_pretrained`` on PP4 where stage 0 holds the dense block only (rank 0 has no MoE layer) with ``top_k`` 2 and no
    shared expert: the marker names those settings, the bias stays fp32 in a bf16 export, and Primus' ``load`` swaps the directory back.
    The ``marker_fallback`` mutant makes the marker depend on the layers the rank holds (the old behaviour): rank 0 writes no marker, so the
    export would load as the stock model; it must be detected."""
    import json

    from safetensors.torch import load_file

    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import EngineConfig
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        TC_MARKER,
        PrimusNucleusMoEImageTransformer,
    )

    world, rank = dist.get_world_size(), dist.get_rank()
    pm = build_mesh(resolve_dims(world, pp=spec["pp"]), _DEVICE)
    set_parallel_mesh(pm)
    _load_options(spec, spec["pp"], 1)
    eng = PipelineEngine(
        ew._module(), EngineConfig(lr=LR, max_grad_norm=CLIP, device=_DEVICE, optimizer_impl="auto")
    )
    eng.initialize()
    held = tc.token_choice_moes(eng.module)
    assert bool(held) == (pm.pp_rank != 0)  # stage 0: the dense block only
    if spec.get("mutant") == "marker_fallback":
        orig = PrimusNucleusMoEImageTransformer.token_choice_marker

        def layers_only(self):
            return orig(self) if any(isinstance(m, tc.TokenChoiceMoE) for m in self.modules()) else None

        PrimusNucleusMoEImageTransformer.token_choice_marker = layers_only
    with torch.no_grad():  # a visible, non-zero bias on every held gate
        for i, m in enumerate(held):
            m.gate.e_score_correction_bias.copy_(torch.linspace(-0.01, 0.01, ew.EXPERTS) * (i + 1))
    path = os.path.join(result_dir, "final")
    found = _Found()
    try:
        eng.save_pretrained(path)
    except (
        BaseException
    ) as exc:  # noqa: BLE001 - the mutant's export fails on rank 0 (strict load of the unswapped model)
        found.append(("export", repr(exc)[:80], 0.0))
    dist.barrier()
    if rank == 0 and not found:
        marker = os.path.join(path, TC_MARKER)
        if not os.path.isfile(marker):
            found.append(("export", "no marker", 0.0))
        else:
            data = json.load(open(marker))
            assert (data["router"], data["top_k"], data["shared_expert"]) == (
                "token_choice",
                TOP_K,
                False,
            ), data
            state = load_file(os.path.join(path, "diffusion_pytorch_model.safetensors"))
            biases = {k: v for k, v in state.items() if k.endswith("e_score_correction_bias")}
            assert len(biases) == LAYERS - 1 and all(v.dtype == torch.float32 for v in biases.values())
            assert not any("shared_expert" in k for k in state)
            assert all(v.dtype == torch.bfloat16 for k, v in state.items() if "gate_up_proj" in k)
            loaded = PrimusNucleusMoEImageTransformer.load({"load_from_pretrained_path": path})
            moes = tc.token_choice_moes(loaded)
            assert len(moes) == LAYERS - 1 and all(
                m.gate.cfg.top_k == TOP_K and m.shared_expert is None for m in moes
            )
            assert float(biases["transformer_blocks.1.img_mlp.gate.e_score_correction_bias"].abs().max()) > 0
    return found


# ------------------------------------------------------------------------------------------------ checkpoint resume


def _ckpt_case(rank, world, result_dir):
    """Save at step 2 from PP2 x EP2 with token choice (the real loop and callback: DCP of the stage-local names, the experts on each
    stage's expert mesh, the optimizer state and the stage-local ``e_score_correction_bias`` buffers), resume under the same layout from a
    start whose weights are shifted and whose bias is zeroed: steps 3.. equal the uninterrupted run exactly, bias included.
    """
    from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
        TokenChoiceCallback,
    )
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        build_mesh,
        resolve_dims,
    )
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh
    from primus.backends.diffusion.diffusers.engine import EngineConfig
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )
    from primus.backends.diffusion.diffusers.protocols import ExtensionPoints
    from primus.backends.diffusion.diffusers.trainer import CallableSource, TrainerLoop

    M, spec = 2, dict(pp=2, ep=2)
    pm = build_mesh(resolve_dims(world, pp=2, ep=2), _DEVICE)
    out = os.path.join(result_dir, "out")

    def make(steps, directory, save_steps=0):
        set_parallel_mesh(pm)
        _load_options(spec, 2, 2)
        eng = PipelineEngine(
            ew._module(), EngineConfig(lr=LR, max_grad_norm=CLIP, device=_DEVICE, optimizer_impl="auto")
        )
        eng.initialize()
        obj = FlowMatchingObjective()
        ext = ExtensionPoints()
        ext.step_callbacks.append(TokenChoiceCallback())
        loop = TrainerLoop(
            eng, obj, CallableSource(lambda i: ew._batch(i * pm.dp_size + pm.dp_rank)), steps=steps, grad_accum=M,
            save_steps=save_steps, output_dir=directory, seed=SEED + pm.dp_rank, final_save=False, extension_points=ext,
        )  # fmt: skip
        eng.bind_pipeline(obj, loop.generator, M)
        return loop

    def state(loop):
        tensors, _ = loop.engine.get_per_tensor_param(to_cpu=True, rank0_only=True, dtype=torch.float32)
        biases = {
            n: b.clone()
            for n, b in loop.engine.module.named_buffers()
            if n.endswith("e_score_correction_bias")
        }
        return dict(tensors), biases

    straight = make(3, None)
    straight.run(resume=False)
    sp, sb = state(straight)
    assert any(float(b.abs().max()) > 0 for b in sb.values()) or not sb  # the bias moved (stage 0 holds none)
    first = make(2, out, save_steps=2)
    first.run(resume=False)
    first.engine.wait_for_checkpoint()
    assert os.path.exists(os.path.join(out, "step_2", "COMPLETE"))
    dist.barrier()
    second = make(3, out)
    with torch.no_grad():
        for p in second.engine.module.parameters():
            p.to_local().add_(1.0)
        for n, b in second.engine.module.named_buffers():
            if n.endswith("e_score_correction_bias"):
                b.zero_()
    second.run(resume=True)
    assert [h["loss"] for h in second.history] == [h["loss"] for h in straight.history][2:]
    rp, rb = state(second)
    assert set(rb) == set(sb) and all(torch.equal(rb[n], sb[n]) for n in sb)
    if rank == 0:
        assert set(rp) == set(sp) and all(torch.equal(rp[n], sp[n]) for n in sp)
    dist.barrier()


# ------------------------------------------------------------------------------------------------ driver

SPAWN_TIMEOUT_S = 420


def spawn_case(case, root=None, timeout_s=SPAWN_TIMEOUT_S):
    """Run one case on its ranks with a deadline; returns the directory's ``{rank: [detected kinds]}`` (a case without a mutant raised in the
    worker if anything was detected)."""
    import torch.multiprocessing as mp

    if root is None:
        with tempfile.TemporaryDirectory() as d:
            return spawn_case(case, d, timeout_s)
    world = CASES[case]["world"]
    ctx = mp.spawn(run, args=(world, ew._rendezvous_file(), case, root, "cpu"), nprocs=world, join=False)
    deadline = time.monotonic() + timeout_s
    try:
        while not ctx.join(timeout=2.0):
            if time.monotonic() > deadline:
                raise TimeoutError(f"case {case!r} did not finish in {timeout_s} s (deadlock?)")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)
    out = {}
    for r in range(world):
        with open(os.path.join(root, f"detected_{r}.json")) as f:
            out[r] = json.load(f)
    return out
