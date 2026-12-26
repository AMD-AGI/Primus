###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The trainer's slice run on CPU: ``DiffusersTrainer`` with ``primus_diffusion_pp.virtual`` against the trainer's real pipeline.

Phases per case, each a set of gloo processes with a trainer of its own (the trainer, not hand-built engines):

* ``real``: ``pp_size 2`` x ``dp_shard 2`` (world 4), the trainer's ``PipelineEngine``. It records, per rank ``(k, s)`` (pipeline
  stage ``k``, data-parallel index ``s``) and for every step, what the rank received and the global gradient norm
  (``primus_diffusion_pp.record_pipeline``, ``record_warmup_steps: 0``), and saves what it measured of every step.
* ``real_act`` (cases of more than one step): the same real run with ``record_actions`` instead (the two keys are refused together:
  the recording copies tensors inside the timed calls).
* ``slice``, once per ``k`` in ``{0, 1}``: ``pp_size 1`` x ``dp_shard 2`` (world 2) with ``primus_diffusion_pp.virtual: {pp: 2, V: 1,
  rank: k, schedule: 1f1b, neighbours: {mode: replay, path: <the recordings of (k, s), one per step>}}``. Process ``s`` of the pair is
  rank ``(k, s)``: same data stream, same objective draws, same seeded weights. Its step ``n`` replays the real step ``n``.

Criteria, fixed before the build (every step; each is a bitwise comparison of what rank ``(k, s)`` of the slice holds with what rank
``(k, s)`` of the real run held at the same step):

* the local gradient shard of every parameter of stage ``k`` before the optimizer step: same name set, equal, not vacuous (finite,
  at least half non-zero, the clip active in the real run);
* the last stage's losses, one per step (the slice that does not own the last stage reports ``nan``, not 0);
* a token-choice MoE: the gates' accumulated expert loads and aux values before the update, the reduced loads of the step, and the
  gate bias after ``update_bias`` (it moved);
* every parameter after the optimizer step, a bare ``nn.Parameter`` of the model included (it changed in the step);
* the squared global gradient norm the slice clipped with is the recorded one of its step, and the slice's own local norm is smaller
  (the clip with the local norm would be a different update);
* the data: the values of the step's micro-batches and the loop generator's state;
* structure that values alone do not show: the number of FSDP2 units and of activation-checkpoint wrappers of the stage, and how many
  times every block ran its forward in the step (with activation checkpointing twice per micro-batch);
* at rest ``model.named_parameters()`` and the runner's ``named_parameters()`` yield the same objects, and the optimizer holds them;
* the recordings of different steps differ (a slice that replayed one step at every step could not pass).

The ``*cp2*`` cases run the real pipeline as ``pp 2`` x ``sp 2`` (context parallelism, world 4: rank ``k * 2 + c`` is stage ``k``, CP rank
``c``, one data-parallel index) and each slice as ``sp 2`` (world 2, ``virtual.cp 2``, process ``c`` is CP rank ``c``); the record paths
carry ``{cp_rank}``. The same criteria hold per rank ``(k, c)``; the recordings say they were taken at CP 2 and their carry signature is
``nucleus_cp_carry_meta`` (image ``S/cp``, the text at its full length, ``temb`` unsplit).

The ``p2*`` cases (three steps on both sides) add the per-action records: only the steps after the warm-up, every step the same action
sequence as the real stage's, the memory fields present (``null`` on the CPU), and the stages of the slice keep no state of the
previous step. ``p2_missing``: a slice run longer than the recording is refused at the first step without one. ``syn`` (rank 0,
synthetic neighbours): the slice runs and clips with its local norm. ``traffic`` (rank 0, ``neighbours: traffic``): the same, and the
pair of the slice's world moved the real rank's tensors at every step. ``p2_dp2*`` (``dp_replicas`` 2 and 4): the replicate buffers are
all-reduced at every step through a scratch that is not kept (nothing resident), and every value is still bitwise the real pipeline's.
"""

import json
import os
import sys
import tempfile
import time

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed import ep_worker as ew
from tests.unit_tests.backends.diffusion.diffusers.distributed import slice_worker as sw
from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

SEED = 7
M = 4
LAYERS = 4
LR = 1e-3
CLIPS = {"wan": 0.02, "nucleus": 0.05}  #: below the global gradient norm of the case (asserted)
TOP_K, AUX, BIAS = 2, 0.5, 0.02
WORLD_REAL, WORLD_SLICE = 4, 2
CASES = {
    # tiny Wan (a bare scale_shift_table at the epilogue)
    "wan_r0": dict(model="wan", reshard=False),
    "wan_r1": dict(model="wan", reshard=True),
    "wan_ac_r0": dict(model="wan", reshard=False, ac=True),
    "wan_ac_r1": dict(model="wan", reshard=True, ac=True),
    # token-choice Nucleus without and with expert parallelism (the expert fold is the shard group of 2)
    "nuc_ep1_r0": dict(model="nucleus", ep=1, reshard=False),
    "nuc_ep1_r1": dict(model="nucleus", ep=1, reshard=True),
    "nuc_ep2_r0": dict(model="nucleus", ep=2, reshard=False),
    "nuc_ep2_r1": dict(model="nucleus", ep=2, reshard=True),
    "nuc_ep2_ac_r0": dict(model="nucleus", ep=2, reshard=False, ac=True),
    "nuc_ep2_ac_r1": dict(model="nucleus", ep=2, reshard=True, ac=True),
    # context parallelism: the real pipeline is pp 2 x sp 2, each slice sp 2 (the stage forward runs under the CP plan's hooks)
    "nuc_cp2_ep2_r0": dict(model="nucleus", ep=2, cp=2, reshard=False),
    "nuc_cp2_ep1_r1": dict(model="nucleus", ep=1, cp=2, reshard=True),
    "p2_nuc_cp2_ep2": dict(model="nucleus", ep=2, cp=2, reshard=False, steps=2),
    # three steps on both sides: every step bitwise, and the records
    "p2": dict(model="wan", reshard=False, steps=3),
    "p2_ac_r1": dict(model="wan", reshard=True, ac=True, steps=3),
    "p2_nuc_ep2": dict(model="nucleus", ep=2, reshard=False, steps=3),
    "p2_nuc_ep2_ac": dict(model="nucleus", ep=2, reshard=True, ac=True, steps=3),
    # timing: replay (step 1 is the warm-up, step 2 measures the costs, step 3 waits the simulator's gaps): the same bits as the real pipeline
    "p2_timing": dict(model="wan", reshard=False, steps=3, timing="replay"),
    "p2_timing_nuc_ep2": dict(model="nucleus", ep=2, reshard=True, steps=3, timing="replay"),
    # dp_replicas: the end-of-step replicate all-reduce next to the replayed step: the same bits as the real pipeline
    "p2_dp2": dict(model="wan", reshard=False, steps=3, dp_replicas=2),
    "p2_dp2_nuc_ep2": dict(model="nucleus", ep=2, reshard=True, steps=3, dp_replicas=4),
    # a slice run longer than the recording: refused at the step that has none
    "p2_missing": dict(
        model="wan",
        reshard=False,
        steps=2,
        slice_steps=3,
        expect_refusal="no recording for step 3",
        slice_ranks=(1,),
    ),
    # the default path: no record key, no wrapper (real pipeline only)
    "default": dict(model="wan", reshard=False, real_only=True, no_records=True),
    # synthetic neighbours (rank 0 only)
    "syn": dict(model="wan", reshard=False, synthetic=True, steps=2, slice_ranks=(0,)),
    # neighbours: traffic (rank 0 only, as synthetic): the pair of the slice's world exchanges the pipeline's messages for real
    "traffic": dict(model="wan", reshard=False, synthetic=True, traffic=True, steps=2, slice_ranks=(0,)),
}


def _spec(case):
    spec = dict(CASES[case])
    spec.setdefault("steps", 1)
    spec.setdefault("ep", 1)
    spec.setdefault("cp", 1)
    spec.setdefault("ac", False)
    spec.setdefault("slice_ranks", (0, 1))
    return spec


def _tag(spec, c):
    """The file-name part of the CP rank (empty without context parallelism: the names of the other cases are unchanged)."""
    return f"_cp{c}" if spec["cp"] > 1 else ""


def _real_ids(spec, rank):
    """``(k, s, c)`` of rank ``rank`` of the real world 4: pipeline stage, data-parallel index, CP rank."""
    return (rank // 2, 0, rank % 2) if spec["cp"] > 1 else (rank // 2, rank % 2, 0)


def _slice_ids(spec, rank):
    """``(s, c)`` of rank ``rank`` of a slice world 2: data-parallel index, CP rank."""
    return (0, rank) if spec["cp"] > 1 else (rank, 0)


def _gloo_sum(engine, spec):
    """gloo has no PREMUL_SUM, which FSDP2 uses once a divide factor is set (the dense units under CP: ``apply_fsdp`` divides by the
    data-parallel size, not by the shard group's dp x cp): force the plain sum, as the expert units do themselves (``apply_expert_fsdp``)
    and ``nucleus_cp_worker`` does for the dense ones. Covers the chunks of a slice engine, which the model holds in an attribute.
    """
    if spec["cp"] == 1:
        return
    from torch.distributed.fsdp import FSDPModule

    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc
    from primus.backends.diffusion.diffusers.distributed.slice_engine import CHUNKS_ATTR

    seen = set()
    for root in [engine.module, *(getattr(engine.module, CHUNKS_ATTR, None) or [])]:
        for m in root.modules():
            if id(m) not in seen and isinstance(m, FSDPModule) and not isinstance(m, tc.TokenChoiceExperts):
                seen.add(id(m))
                m.set_force_sum_reduction_for_comms(True)
    assert seen, "no dense FSDP unit found"


def _rendezvous_file():
    """A fresh, empty file for ``init_method="file://..."``. The ranks meet through it, so no TCP port is chosen in
    advance: a port taken with bind(0) and closed again can be claimed by a test running in parallel before rank 0
    binds it."""
    fd, path = tempfile.mkstemp(prefix="pg_rendezvous_")
    os.close(fd)
    return path


# ------------------------------------------------------------------------------------------------ the trainer


def _batch(spec, index):
    if spec["model"] == "wan":
        x0, _, cond = tm.wan_batch(batch_size=1, seed=index)
        return {"latents": x0, "conditioning": cond}
    return ew._batch(index)


def _args(spec, root, phase, k=None):
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder

    pp_section = {"schedule": "1f1b"}
    cp_tok = (
        "_cp{cp_rank}" if spec["cp"] > 1 else ""
    )  # a path shared by the CP ranks is refused: each writes and reads its own
    if phase in ("real", "real_act"):
        if phase == "real" and not spec.get("no_records"):
            pp_section.update(
                record_pipeline=os.path.join(root, f"rec_pp{{pp_rank}}_dp{{dp_rank}}{cp_tok}_s{{step}}.pt"),
                record_warmup_steps=0,
            )
        if phase == "real_act":
            pp_section.update(
                record_actions=os.path.join(root, f"real_actions_pp{{pp_rank}}_dp{{dp_rank}}{cp_tok}.jsonl"),
                record_warmup_steps=1,
            )
        parallelism = {"pp_size": 2, "ep_size": spec["ep"]}
        if spec["cp"] > 1:
            parallelism["sp_size"] = spec["cp"]
    else:
        neighbours = (
            ("traffic" if spec.get("traffic") else "synthetic")
            if spec.get("synthetic")
            else {
                "mode": "replay",
                "path": os.path.join(root, f"rec_pp{{pp_rank}}_dp{{dp_rank}}{cp_tok}_s{{step}}.pt"),
            }
        )
        pp_section.update(
            virtual=dict(
                pp=2,
                V=1,
                rank=k,
                schedule="1f1b",
                microbatches=M,
                neighbours=neighbours,
                timing=spec.get("timing", "free"),
                dp_replicas=spec.get("dp_replicas", 1),
                **({"cp": spec["cp"]} if spec["cp"] > 1 else {}),
            ),
            record_actions=os.path.join(root, f"slice_actions_pp{{pp_rank}}_dp{{dp_rank}}{cp_tok}.jsonl"),
            record_warmup_steps=1,
        )
        parallelism = {"pp_size": 1, "ep_size": spec["ep"]}
        if spec["cp"] > 1:
            parallelism["sp_size"] = spec["cp"]
    if spec["model"] == "wan":
        model = {
            "name": "tiny-wan",
            "impl": "diffusers",
            "config": {"load_from_pretrained_path": os.path.join(root, "model")},
        }
    else:
        model = {"name": "nucleus_moe", "impl": "diffusers", "config": {"arch": dict(ew.ARCH), "seed": 0}}
    cfg = {
        "model": model,
        "training": {
            "steps": spec["steps"] if phase != "slice" else spec.get("slice_steps", spec["steps"]),
            "gradient_accumulation_steps": M,
            "save_steps": 0,
            "seed": SEED,
        },
        "data": {"source": "tiny_slice"},
        "parallelism": parallelism,
        "optimizer": {"lr": LR, "max_grad_norm": CLIPS[spec["model"]], "impl": "torch"},
        "primus_diffusion_objective": {"timestep_scheme": "uniform"},
        "primus_diffusion_perf": {"policy": "performance"},
        "primus_diffusion_pp": pp_section,
        "primus_diffusion_parallel": {
            "reshard_after_forward": bool(spec["reshard"]),
            "activation_checkpointing": bool(spec["ac"]),
        },
    }
    if spec["model"] == "nucleus":
        cfg["primus_diffusion_moe"] = {
            "router": "token_choice",
            "router_dtype": "float32",
            "top_k": TOP_K,
            "aux_loss_coeff": AUX,
            "bias_update_factor": BIAS,
            "metrics": "brief",
        }
    builder = DiffusersArgBuilder()
    builder.update(cfg)
    return builder.finalize()


def _trainer(spec, root, phase, world, rank, k=None):
    from diffusers import WanTransformer3DModel

    from primus.backends.diffusion.diffusers import registry
    from primus.backends.diffusion.diffusers.trainer import (
        CallableSource,
        DiffusersTrainer,
        register_data_source,
    )

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world))
    if spec["model"] == "wan":
        try:
            registry.register_model(WanTransformer3DModel, name="tiny-wan")(tm.TinyWan)
        except Exception:  # noqa: BLE001 - already registered in this process
            pass

    def factory(model, config):
        dp = int(config["dp_size"]), int(config["dp_rank"])
        return CallableSource(lambda i: _batch(spec, i * dp[0] + dp[1]))

    register_data_source("tiny_slice", factory)
    t = DiffusersTrainer.__new__(DiffusersTrainer)
    t.backend_args, t.loop, t.engine = _args(spec, root, phase, k), None, None
    t.module_world_size = world
    return t


# ------------------------------------------------------------------------------------------------ what is measured


def _clean(name):
    """A parameter or module name without the activation-checkpoint wrapper's own path component."""
    return name.replace("._checkpoint_wrapped_module", "").replace("_checkpoint_wrapped_module.", "")


def _fingerprint(obj):
    """The values of a micro-batch (tensors summed in float64, containers walked): equal batches have equal fingerprints."""
    if isinstance(obj, torch.Tensor):
        return float(obj.double().sum())
    if isinstance(obj, dict):
        return {k: _fingerprint(v) for k, v in sorted(obj.items())}
    if isinstance(obj, (list, tuple)):
        return [_fingerprint(v) for v in obj]
    return obj


def _local(t):
    return (t.to_local() if hasattr(t, "to_local") else t).detach().clone()


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)


def _count_block_forwards(module):
    """``{block name: calls}`` of the block forwards (a pre-hook on every block that is not an activation-checkpoint wrapper)."""
    import re

    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointWrapper,
    )

    counts = {}

    def make(name):
        def hook(mod, args, kwargs):
            if torch.is_grad_enabled():  # the no-grad dry runs of the stage metadata are not the step's work
                counts[name] = counts.get(name, 0) + 1

        return hook

    for name, m in module.named_modules():
        clean = _clean(name)
        if re.fullmatch(r"(transformer_)?blocks\.\d+", clean) and not isinstance(m, CheckpointWrapper):
            m.register_forward_pre_hook(make(clean), with_kwargs=True)
    return counts


def _structure(engine, sliced):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointWrapper,
    )
    from torch.distributed.fsdp import FSDPModule

    roots = list(engine._runner.chunks.values()) if sliced else [engine.module]
    mods = [m for r in roots for m in r.modules()]
    return dict(
        fsdp_units=sum(isinstance(m, FSDPModule) for m in mods),
        ac_wrappers=sum(isinstance(m, CheckpointWrapper) for m in mods),
    )


def _params(engine, sliced):
    """``((name, parameter) pairs, at_rest)``: the model's parameters, or the runner's when the model's are not the runner's (a stale
    parameter of the model may have lost its storage: nothing is read from it then)."""
    mine = [(_clean(n), p) for n, p in engine.module.named_parameters()]
    if not sliced:
        return mine, True
    runner = [(_clean(n), p) for n, p in engine._runner.named_parameters()]
    same = {n: id(p) for n, p in mine} == {n: id(p) for n, p in runner}
    return (mine if same else runner), same


def _loads_and_bias(engine):
    from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
        TokenChoiceCallback,
    )
    from primus.backends.diffusion.diffusers.protocols import extension_points

    cb = next((c for c in extension_points.step_callbacks if isinstance(c, TokenChoiceCallback)), None)
    loads = None if cb is None or cb.last_loads is None else cb.last_loads.detach().clone()
    bias = {
        _clean(n): m.e_score_correction_bias.detach().clone()
        for n, m in engine.module.named_modules()
        if hasattr(m, "e_score_correction_bias") and hasattr(m, "apply_bias_update")
    }
    return loads, bias


def _install(engine, store, sliced, loop):
    """Capture, for every step, what the stage holds before and after the optimizer step (wrapping ``engine.optimizer_step`` of this
    instance). ``store["steps"][i]`` is step ``i + 1``; the reduced loads and the bias after ``update_bias`` are read when the next step
    starts (the callbacks run after the optimizer step) and by :func:`_after` for the last."""
    store["fwd"] = _count_block_forwards(engine.module)
    store["steps"] = []
    seen = {}
    orig = engine.optimizer_step

    def finish_previous():
        if store["steps"] and "loads" not in store["steps"][-1]:
            store["steps"][-1]["loads"], store["steps"][-1]["bias"] = _loads_and_bias(engine)

    store["finish"] = finish_previous

    def wrapped():
        finish_previous()
        entry = {}
        pairs, entry["at_rest_before"] = _params(engine, sliced)
        store.setdefault("names", sorted(n for n, _ in pairs))
        entry["grads"] = {n: _local(p.grad) for n, p in pairs if p.grad is not None}
        entry["params_before"] = {n: _local(p) for n, p in pairs}
        entry["gates"] = {_clean(n): v for n, v in sw._gate_stats(engine.module).items()}
        entry["fwd"] = {n: c - seen.get(n, 0) for n, c in store["fwd"].items()}
        seen.update(store["fwd"])
        entry["batches"] = [_fingerprint(b) for b in loop.step_batches]
        entry["generator_state"] = loop.generator.get_state().clone()
        params = [p for g in engine.optimizer.param_groups for p in g["params"]]
        entry["local_sq"] = float(engine.grad_norm_sq_by_mesh(params))
        store["steps"].append(entry)
        gn = orig()
        pairs, entry["at_rest_after"] = _params(engine, sliced)
        entry["params_after"] = {n: _local(p) for n, p in pairs}
        entry["grad_norm"], entry["norm_sq"] = float(gn), float(engine.last_grad_norm_sq)
        return gn

    engine.optimizer_step = wrapped
    if sliced:
        # every step's SliceResult (the runner is made at the first step): the idle gaps of ``timing: replay`` and the like
        store["results"] = []
        build = engine._build_runner

        def building(recording):
            runner = build(recording)
            step = runner.step

            def stepping(*args, **kwargs):
                store["results"].append(step(*args, **kwargs))
                return store["results"][-1]

            runner.step = stepping
            return runner

        engine._build_runner = building


def _after(engine, t, store, sliced):
    store.pop("finish")()
    store["losses"] = [float(h["loss"]) for h in t.loop.history]
    store["generator_state"] = t.loop.generator.get_state().clone()
    store["structure"] = _structure(engine, sliced)
    if sliced:
        runner_ids = {id(p) for _, p in engine._runner.named_parameters()}
        store["optimizer_is_runners"] = {
            id(p) for g in engine.optimizer.param_groups for p in g["params"]
        } == runner_ids


# ------------------------------------------------------------------------------------------------ phases


def _read_records(path):
    from primus.backends.diffusion.diffusers.distributed.action_record import (
        read_action_record,
    )

    return read_action_record(path)


def _real(rank, world, root, spec, phase="real"):
    """The real pipeline of the trainer: world 4 = pp 2 x shard 2; rank = k * 2 + s. ``phase`` ``real``: the replay recordings and
    what every step held; ``real_act``: the per-action record only."""
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine

    k, s, c = _real_ids(spec, rank)
    t = _trainer(spec, root, phase, world, rank)
    try:
        t.setup()
        assert t.pmesh.dims.pp == 2 and t.pmesh.pp_rank == k and t.pmesh.dp_rank == s
        assert t.pmesh.dims.cp == spec["cp"] and t.pmesh.cp_rank == c
        t.init()
        engine = t.engine
        _gloo_sum(engine, spec)
        assert isinstance(engine, PipelineEngine) and engine._microbatches == M
        if phase == "real_act":
            t.train()
            return dict(problems=[])
        if spec.get("no_records"):
            # the default path: no key, no wrapper, no file
            assert engine._records is None
            stage_methods = (
                "forward_one_chunk",
                "backward_one_chunk",
                "start_gradient_reduction",
                "wait_for_gradient_reduction",
            )
            t.train()
            stage = engine._schedule._stage
            wrapped = [m for m in stage_methods if m in vars(stage)]
            assert not wrapped, f"stage methods replaced without a record key: {wrapped}"
            assert not any(f.startswith(("rec_", "real_actions_")) for f in os.listdir(root))
            return dict(problems=[])
        store = {}
        _install(engine, store, False, t.loop)
        t.train()
        _after(engine, t, store, False)
        assert t.loop.step == spec["steps"]
        clip = CLIPS[spec["model"]]
        problems = []
        for i, entry in enumerate(store["steps"], start=1):
            if not entry["grad_norm"] > clip:
                problems.append(
                    f"the clip is not active in step {i} of the real run (norm {entry['grad_norm']} <= {clip})"
                )
        if not engine._records.recorder.rec.forward == {} == engine._records.recorder.rec.backward:
            problems.append("the real stage still holds the recorded tensors after the run")
        for i in range(1, spec["steps"] + 1):
            if not os.path.exists(os.path.join(root, f"rec_pp{k}_dp{s}{_tag(spec, c)}_s{i}.pt")):
                problems.append(f"no recording of step {i}")
        torch.save(store, os.path.join(root, f"ref_pp{k}_dp{s}{_tag(spec, c)}.pt"))
        return dict(problems=problems)
    finally:
        t.cleanup()


def _step_problems(entry, ref, i, owns_last, loss, ref_loss, k, spec, problems):
    """Step ``i`` (1-based) of the slice against the real stage's."""

    def bad(what):
        problems.append(f"step {i}: {what}")

    names_s, names_r = set(entry["grads"]), set(ref["grads"])
    if names_s != names_r:
        bad(f"gradient name sets differ: {sorted(names_s ^ names_r)[:4]}")
    wrong = [n for n in sorted(names_s & names_r) if not _same(entry["grads"][n], ref["grads"][n])]
    if wrong:
        worst = [
            (n, float((entry["grads"][n].double() - ref["grads"][n].double()).abs().max()))
            for n in wrong[:3]
            if entry["grads"][n].shape == ref["grads"][n].shape
        ]
        bad(f"{len(wrong)} gradient shards differ, e.g. {wrong[:3]} {worst}")
    nonzero = sum(int(bool((g != 0).any())) for g in ref["grads"].values())
    finite = all(bool(torch.isfinite(g).all()) for g in ref["grads"].values())
    if not (finite and nonzero >= max(1, len(ref["grads"]) // 2)):
        bad(f"vacuous gradients: finite {finite}, non-zero {nonzero} of {len(ref['grads'])}")
    after_bad = [
        n
        for n in sorted(set(entry["params_after"]) & set(ref["params_after"]))
        if not _same(entry["params_after"][n], ref["params_after"][n])
    ]
    if after_bad or set(entry["params_after"]) != set(ref["params_after"]):
        bad(f"{len(after_bad)} parameters differ after the optimizer step, e.g. {after_bad[:3]}")
    if spec["model"] == "wan" and k == 1:
        table = "scale_shift_table"
        if table not in entry["params_after"]:
            bad("the bare parameter scale_shift_table is not among the stage's parameters")
        elif entry["params_before"][table].numel() and _same(
            entry["params_before"][table], entry["params_after"][table]
        ):
            # (a shard can be empty: the table has one row, shared by two shard ranks)
            bad("scale_shift_table did not change in the step (not covered by the optimizer)")
    # data and objective draws: rank (k, s) of the slice sees the micro-batches and advances the generator as the real rank (k, s) does
    if entry["batches"] != ref["batches"] or len(entry["batches"]) != M:
        bad(f"micro-batches differ: {entry['batches']} vs {ref['batches']}")
    if len({str(b) for b in ref["batches"]}) != M:
        bad("vacuous: the micro-batches of a step are not distinct")
    if not torch.equal(entry["generator_state"], ref["generator_state"]):
        bad("the loop generator is in another state than the real rank's")
    # losses: the slice of the last stage reports them, any other slice reports nan (not 0)
    if owns_last:
        if loss != ref_loss:
            bad(f"loss {loss} vs the real run's {ref_loss}")
        if not (loss == loss and loss > 0):
            bad(f"vacuous loss {loss}")
    elif loss == loss:
        bad(f"a slice that does not own the last stage logged a loss: {loss}")
    # the squared norm the clip used is the recorded one of the step; the stage's local part is smaller
    if entry["norm_sq"] != ref["norm_sq"]:
        bad(f"the clip used {entry['norm_sq']}, the real run's global value is {ref['norm_sq']}")
    if not entry["local_sq"] < ref["norm_sq"]:
        bad(
            f"local norm^2 {entry['local_sq']} is not below the global {ref['norm_sq']}: the check cannot tell them apart"
        )
    # token-choice statistics
    if spec["model"] == "nucleus":
        if set(entry["gates"]) != set(ref["gates"]) or not entry["gates"]:
            bad(f"gate sets differ: {sorted(entry['gates'])} vs {sorted(ref['gates'])}")
        for n in sorted(set(entry["gates"]) & set(ref["gates"])):
            for what, a, b in zip(("load", "aux"), entry["gates"][n], ref["gates"][n]):
                if (a is None) != (b is None) or (a is not None and not _same(a, b)):
                    bad(f"gate {n} {what} differs")
        if entry["loads"] is None or ref["loads"] is None or not _same(entry["loads"], ref["loads"]):
            bad("the reduced expert loads of the step differ")
        for n in sorted(set(entry["bias"]) | set(ref["bias"])):
            if n not in entry["bias"] or n not in ref["bias"] or not _same(entry["bias"][n], ref["bias"][n]):
                bad(f"gate bias {n} after update_bias differs")
        if i == 1 and not any(bool((b != 0).any()) for b in ref["bias"].values()):
            bad("vacuous: the gate bias did not move")
    # how often every block ran its forward in the step
    if entry["fwd"] != ref["fwd"]:
        bad(f"block forward counts differ: slice {entry['fwd']} vs real {ref['fwd']}")
    if spec.get("ac") and not (ref["fwd"] and all(v > M for v in ref["fwd"].values())):
        bad(f"vacuous: with checkpointing every block should run again in the backward: {ref['fwd']}")
    if not spec.get("ac") and not (ref["fwd"] and all(v == M for v in ref["fwd"].values())):
        bad(f"vacuous: without checkpointing every block runs once per micro-batch: {ref['fwd']}")
    # at rest the model's parameters are the runner's
    if not (entry["at_rest_before"] and entry["at_rest_after"]):
        bad("model.named_parameters() and SliceRunner.named_parameters() are not the same objects at rest")


def _compare(store, ref, k, owns_last, spec, problems, steps_run):
    """The slice against the real stage, every step the slice ran (``steps_run``)."""
    if len(store["steps"]) != steps_run or len(ref["steps"]) < steps_run:
        problems.append(
            f"the slice captured {len(store['steps'])} steps, expected {steps_run} (the real run has {len(ref['steps'])})"
        )
        return
    if store["names"] != ref["names"]:
        problems.append(f"parameter name sets differ: {sorted(set(store['names']) ^ set(ref['names']))[:4]}")
    if len(store["losses"]) != steps_run or len(ref["losses"]) < steps_run:
        problems.append(
            f"loss lists of length {len(store['losses'])} and {len(ref['losses'])}, expected {steps_run}"
        )
        return
    for i in range(1, steps_run + 1):
        _step_problems(
            store["steps"][i - 1],
            ref["steps"][i - 1],
            i,
            owns_last,
            store["losses"][i - 1],
            ref["losses"][i - 1],
            k,
            spec,
            problems,
        )
    if not spec.get("expect_refusal") and not torch.equal(store["generator_state"], ref["generator_state"]):
        problems.append("the loop generator is in another state than the real rank's after the run")
    if store["structure"] != ref["structure"]:
        problems.append(f"structure differs: slice {store['structure']} vs real {ref['structure']}")
    if spec.get("ac") and not ref["structure"]["ac_wrappers"]:
        problems.append("vacuous: no activation-checkpoint wrapper in the real stage")
    if not store["optimizer_is_runners"]:
        problems.append("the optimizer does not hold the runner's parameters")
    # a slice that replayed one step at every step could not pass: the steps differ (the parameters moved, so did the carries)
    if steps_run > 1:
        first, second = ref["steps"][0], ref["steps"][1]
        if all(_same(first["grads"][n], second["grads"][n]) for n in first["grads"] if n in second["grads"]):
            problems.append("vacuous: the gradients of steps 1 and 2 are equal")


def _compare_recordings(root, k, s, c, spec, steps_run, problems):
    """The recordings of different steps differ (tensors and norm): replaying step 1 at every step would show. Their data layout is the
    real run's (data-parallel and context-parallel size) and, under CP, the carry is the CP-local one of ``nucleus_cp_carry_meta``.
    """
    from primus.backends.diffusion.diffusers.distributed.slice_runner import Recording

    recs = [
        Recording.load(os.path.join(root, f"rec_pp{k}_dp{s}{_tag(spec, c)}_s{i}.pt"))
        for i in range(1, steps_run + 1)
    ]
    for i, rec in enumerate(recs, start=1):
        if (
            rec.step != i
            or rec.dp_size != WORLD_SLICE // spec["cp"]
            or rec.cp != spec["cp"]
            or rec.grad_norm_sq is None
        ):
            problems.append(
                f"recording {i} says step {rec.step}, dp_size {rec.dp_size}, cp {rec.cp}, norm {rec.grad_norm_sq}"
            )
    if spec["cp"] > 1:
        from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
            PrimusNucleusMoEImageTransformer,
            nucleus_cp_carry_meta,
        )

        model = PrimusNucleusMoEImageTransformer.load(
            {"arch": dict(ew.ARCH), "seed": 0}, torch.float32, meta=True
        )
        want = nucleus_cp_carry_meta(
            model, ew._batch(0)["conditioning"]["img_shapes"], 6, spec["cp"], torch.float32
        )
        got = recs[0].carry_meta()
        # the shapes; the dtypes are the real run's under its autocast (the hidden state bfloat16, the text and ``temb`` float32), where
        # ``nucleus_cp_carry_meta`` states one dtype for the three
        if got is None or tuple(shape for shape, _ in got) != tuple(shape for shape, _ in want):
            problems.append(f"the recorded carry is {got}, nucleus_cp_carry_meta says {want}")
    if steps_run > 1:
        a, b = recs[0], recs[1]
        table = a.forward if a.forward else a.backward
        key = next(iter(table))
        other = b.forward if a.forward else b.backward
        if all(torch.equal(x, y) for x, y in zip(table[key], other[key]) if x is not None):
            problems.append("vacuous: the carry of steps 1 and 2 is equal")
        if a.grad_norm_sq == b.grad_norm_sq:
            problems.append("vacuous: the global norm of steps 1 and 2 is equal")


def _compare_records(engine, store, real_header, real_steps, spec, problems):
    """P2: the per-action records of the slice against the real stage's."""
    header, steps = store["header"], store["actions"]
    want = spec["steps"] - 1  # warm-up 1
    if [r["step"] for r in steps] != list(range(2, spec["steps"] + 1)) or len(steps) != want:
        problems.append(
            f"the slice recorded the steps {[r['step'] for r in steps]}, want {list(range(2, spec['steps'] + 1))}"
        )
    if [r["step"] for r in real_steps] != [r["step"] for r in steps]:
        problems.append("the real record and the slice record are not of the same steps")
    for a, b in zip(real_steps, steps):
        sa = [(x[0], x[1], x[2]) for x in a["actions"]]
        sb = [(x[0], x[1], x[2]) for x in b["actions"]]
        if sa != sb:
            problems.append(f"step {b['step']}: action sequences differ: real {sa[:6]}... slice {sb[:6]}...")
        if any(x[3] < 0 for x in b["actions"]):
            problems.append("negative time")
        for r in (a, b):
            if set(r) != {"step", "actions", "peak_allocated", "peak_reserved"}:
                problems.append(f"record fields {sorted(r)}")
            if r["peak_allocated"] is not None or r["peak_reserved"] is not None:
                problems.append("memory fields are not null on the CPU")
    kinds = {x[0] for r in steps for x in r["actions"]}
    if not {"F", "B", "REDUCE_GRAD", "WAIT_REDUCE_GRAD"} <= kinds:
        problems.append(f"vacuous: action kinds {sorted(kinds)}")
    if len({tuple((x[0], x[1], x[2]) for x in r["actions"]) for r in steps}) != 1:
        problems.append("the action sequence changes between steps")
    if header["source"] != "slice" or real_header["source"] != "engine":
        problems.append(f"headers: {header['source']}, {real_header['source']}")
    for key in ("pp", "pp_rank", "dp_rank", "schedule", "microbatches", "warmup_steps"):
        if header[key] != real_header[key]:
            problems.append(f"header {key}: slice {header[key]} vs real {real_header[key]}")
    # timing: replay really ran: step 1 (the warm-up) and step 2 (the costs) ran without gaps; every later step waited a gap before a
    # receive, and each wait lasted at least the time the simulator asked for
    if spec.get("timing") == "replay":
        results = store["results"]
        if engine._runner.replay is None or engine._runner.replay.warmup_steps != 1:
            problems.append("timing: replay: the runner was not given the real run's warm-up")
        if [r.replayed for r in results] != [False, False] + [True] * (spec["steps"] - 2):
            problems.append(f"timing: replay: steps replayed {[r.replayed for r in results]}")
        for i, r in enumerate(results, start=1):
            if not r.replayed and r.gaps:
                problems.append(f"step {i}: gaps recorded before the costs were measured")
            if r.replayed and not r.gaps:
                problems.append(f"step {i}: timing: replay waited no idle gap")
            for action, want, got in r.gaps:
                if not want > 0 or got + 1e-4 < want:
                    problems.append(
                        f"step {i}: {action}: asked for a wait of {want} s, the wait took {got} s"
                    )
        if not engine._gap_note_logged:
            problems.append("no step of the run replayed the gaps")
    for key in ("cp", "cp_rank"):  # present under context parallelism only
        if header.get(key) != real_header.get(key) or (spec["cp"] > 1 and key not in header):
            problems.append(f"header {key}: slice {header.get(key)} vs real {real_header.get(key)}")
    if spec["cp"] > 1 and header.get("cp") != spec["cp"]:
        problems.append(f"header cp {header.get('cp')}, want {spec['cp']}")
    # no state of a previous step stays in the stages
    for s_idx, stage in engine._runner.stages.items():
        if len(stage.output_chunks) > M:
            problems.append(f"stage {s_idx} output_chunks grew to {len(stage.output_chunks)}")
        if len(stage._forward_chunk_states) > M:
            problems.append(f"stage {s_idx} keeps {len(stage._forward_chunk_states)} forward chunk states")
    if engine._runner.stages and any(
        len(st.output_chunks) not in (0, M) for st in engine._runner.stages.values()
    ):
        problems.append("output_chunks is neither empty nor one step's worth")


def _slice(rank, world, root, spec, k):
    """The slice of pipeline rank ``k``: world 2, process ``rank`` is data-parallel index ``s``."""
    from primus.backends.diffusion.diffusers.distributed.slice_engine import SliceEngine

    s, c = _slice_ids(spec, rank)
    t = _trainer(spec, root, "slice", world, rank, k)
    try:
        t.setup()
        assert t.pmesh.dims.pp == 1 and t.pmesh.dp_rank == s
        assert t.pmesh.dims.cp == spec["cp"] and t.pmesh.cp_rank == c
        t.init()
        engine = t.engine
        _gloo_sum(engine, spec)
        assert isinstance(engine, SliceEngine) and engine._microbatches == M
        store = {}
        _install(engine, store, True, t.loop)
        problems = []
        refusal = spec.get("expect_refusal")
        steps_run = spec.get("slice_steps", spec["steps"])
        if refusal:
            try:
                t.train()
            except ValueError as exc:
                if refusal not in str(exc):
                    raise
                steps_run = spec["steps"]  # the steps that had a recording ran; the next was refused
            else:
                problems.append(f"the slice run did not refuse: no recording for step {steps_run}")
        else:
            t.train()
            assert t.loop.step == spec["steps"]
        _after(engine, t, store, True)
        owns_last = k == 1
        if spec.get("dp_replicas", 1) > 1:
            replicate = engine._runner._replicate
            reports = [r.replicate for r in store["results"]]
            if (
                replicate is None
                or replicate.replicas != spec["dp_replicas"]
                or len(reports) != spec["steps"]
            ):
                problems.append(
                    "dp_replicas: the runner does not all-reduce the replicate buffers at every step"
                )
            elif not all(
                r["groups"] > 0 and r["bytes"] > 0 and r["replicas"] == spec["dp_replicas"] for r in reports
            ):
                problems.append(f"dp_replicas: vacuous or wrong replicate records {reports}")
            elif any(r["resident_bytes"] != 0 or r["scratch_bytes"] <= 0 for r in reports):
                problems.append(f"dp_replicas: the all-reduce holds memory between steps: {reports}")
            elif len(
                {(r["groups"], r["ops"], r["bytes"], r["scratch_bytes"]) for r in reports}
            ) != 1 or replicate.moved != {
                "ops": sum(r["ops"] for r in reports),
                "bytes": sum(r["bytes"] for r in reports),
            }:
                problems.append(
                    f"dp_replicas: the steps all-reduced different payloads {reports}, moved {replicate.moved}"
                )
            if not engine._replicate_note_logged:
                problems.append("dp_replicas: the first step was not said in the log")
        if spec.get("synthetic"):
            if not engine._norm_note_logged:
                problems.append("the synthetic slice did not say that it clips with the local norm")
            for i, entry in enumerate(store["steps"], start=1):
                if not (entry["grad_norm"] == entry["grad_norm"] and entry["grad_norm"] > 0):
                    problems.append(f"step {i}: vacuous gradient norm {entry['grad_norm']}")
                if entry["norm_sq"] != entry["local_sq"]:
                    problems.append(f"step {i}: synthetic neighbours: the clip did not use the local norm")
            if len(store["losses"]) != spec["steps"] or not all(v != v for v in store["losses"]):
                problems.append(f"a slice of rank 0 logged a loss: {store['losses']}")
            if spec.get("traffic"):
                # the pair moved the real rank's messages at every step: M activations forward, M gradients back, a tensor per carry slot
                nb = engine._runner.neighbours
                slots = len(engine._runner._carry_meta)
                want = spec["steps"] * M * slots
                if [nb.moved["send"][0], nb.moved["recv"][0]] != [want, want]:
                    problems.append(f"traffic: the rank moved {nb.moved}, want {want} tensors each way")
                if nb.moved["send"][1] != nb.moved["recv"][1] or nb.moved["send"][1] == 0:
                    problems.append(f"traffic: unequal or no bytes {nb.moved}")
            return dict(problems=problems)
        ref = torch.load(os.path.join(root, f"ref_pp{k}_dp{s}{_tag(spec, c)}.pt"), weights_only=False)
        _compare(store, ref, k, owns_last, spec, problems, steps_run)
        _compare_recordings(root, k, s, c, spec, min(steps_run, spec["steps"]), problems)
        if spec["steps"] > 1 and not refusal:
            real_header, real_steps = _read_records(
                os.path.join(root, f"real_actions_pp{k}_dp{s}{_tag(spec, c)}.jsonl")
            )
            store["header"], store["actions"] = _read_records(
                os.path.join(root, f"slice_actions_pp{k}_dp{s}{_tag(spec, c)}.jsonl")
            )
            _compare_records(engine, store, real_header, real_steps, spec, problems)
        return dict(problems=problems)
    finally:
        t.cleanup()


# ------------------------------------------------------------------------------------------------ spawning


def run(rank, world, init_file, phase, case, root, k):
    if (
        _spec(case)["cp"] > 1
    ):  # CPU: diffusers' enable_parallelism picks a device index with it (as nucleus_cp_worker does)
        torch.accelerator.device_count = lambda: 1
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=f"file://{init_file}")
    out = os.path.join(root, f"res_{phase}_k{k}_r{rank}.json")
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        components.load_all()
        spec = _spec(case)
        try:
            result = (
                _slice(rank, world, root, spec, k)
                if phase == "slice"
                else _real(rank, world, root, spec, phase)
            )
        except BaseException:
            import traceback

            msg = traceback.format_exc()
            print(
                f"[slice_trainer_worker] {phase} rank {rank} k {k} case {case!r} failed:\n{msg}",
                file=sys.stderr,
                flush=True,
            )
            with open(out, "w") as f:
                json.dump(dict(problems=[f"exception: {msg[-1500:]}"]), f)
            os._exit(1)
        finally:
            set_parallel_mesh(None)
        with open(out, "w") as f:
            json.dump(result, f)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def spawn(phase, case, root, k=0, timeout_s=600):
    import torch.multiprocessing as mp

    world = WORLD_SLICE if phase == "slice" else WORLD_REAL
    ctx = mp.spawn(run, args=(world, _rendezvous_file(), phase, case, root, k), nprocs=world, join=False)
    deadline = time.monotonic() + timeout_s
    try:
        while not ctx.join(timeout=2.0):
            if time.monotonic() > deadline:
                raise TimeoutError(f"{phase} phase of {case!r} did not finish in {timeout_s} s (deadlock?)")
    finally:
        for proc in ctx.processes:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)


def prepare(case, root):
    """The model directory the tiny Wan loads from."""
    if _spec(case)["model"] == "wan":
        tm.TinyWan(**dict(tm.WAN_CONFIG, num_layers=LAYERS)).save_pretrained(os.path.join(root, "model"))


def run_case(case, root):
    """Every phase of ``case``; the problems of every process (empty: the case passed)."""
    spec = _spec(case)
    prepare(case, root)
    problems = []
    phases = []
    if not spec.get("synthetic"):  # synthetic neighbours need no recording of a real run
        phases.append(("real", 0))
        if spec["steps"] > 1 and not spec.get("expect_refusal"):
            phases.append(("real_act", 0))
    if not spec.get("real_only"):
        phases += [("slice", k) for k in spec["slice_ranks"]]
    for phase, k in phases:
        spawn(phase, case, root, k)
        n = WORLD_SLICE if phase == "slice" else WORLD_REAL
        for r in range(n):
            path = os.path.join(root, f"res_{phase}_k{k}_r{r}.json")
            if not os.path.exists(path):
                problems.append(f"{phase} k {k} rank {r}: no result")
                continue
            with open(path) as f:
                problems += [f"{phase} k {k} rank {r}: {p}" for p in json.load(f)["problems"]]
    return problems
