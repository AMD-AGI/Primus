###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The trainer's slice run on CPU: ``DiffusersTrainer`` with ``primus_diffusion_pp.virtual`` against the trainer's real pipeline.

Two phases per case, each a set of gloo processes with a trainer of its own (the trainer, not hand-built engines):

* ``real``: ``pp_size 2`` x ``dp_shard 2`` (world 4), the trainer's ``PipelineEngine``. It records, per rank ``(k, s)`` (pipeline
  stage ``k``, data-parallel index ``s``), what the rank received in step 1 and the global gradient norm
  (``primus_diffusion_pp.record_pipeline``), and the per-action record (``record_actions``); it saves what it measured of step 1.
* ``slice``, once per ``k`` in ``{0, 1}``: ``pp_size 1`` x ``dp_shard 2`` (world 2) with ``primus_diffusion_pp.virtual: {pp: 2, V: 1,
  rank: k, schedule: 1f1b, neighbours: {mode: replay, path: <the recording of (k, s)>}}``. Process ``s`` of the pair is rank
  ``(k, s)``: same data stream, same objective draws, same seeded weights.

Criteria, fixed before the build (step 1; each is a bitwise comparison of what rank ``(k, s)`` of the slice holds with what rank
``(k, s)`` of the real run held):

* the local gradient shard of every parameter of stage ``k`` before the optimizer step: same name set, equal, not vacuous (finite,
  at least half non-zero, the clip active in the real run);
* the last stage's losses (the slice that does not own the last stage reports ``nan``, not 0);
* a token-choice MoE: the gates' accumulated expert loads and aux values before the update, the reduced loads of the step, and the
  gate bias after ``update_bias`` (it moved);
* every parameter after the optimizer step, a bare ``nn.Parameter`` of the model included (it changed in the step);
* the squared global gradient norm the slice clipped with is the recorded one, and the slice's own local norm is smaller (the clip with
  the local norm would be a different update);
* structure that values alone do not show: the number of FSDP2 units and of activation-checkpoint wrappers of the stage, and how many
  times every block ran its forward in the step (with activation checkpointing twice per micro-batch);
* at rest ``model.named_parameters()`` and the runner's ``named_parameters()`` yield the same objects.

``p2`` (three steps on both sides): the per-action records hold only the steps after the warm-up, every step the same action
sequence as the real stage's, the memory fields are present (``null`` on the CPU), and the stages of the slice keep no state of the
previous step. ``syn`` (rank 0, synthetic neighbours): the slice runs and clips with its local norm.
"""

import json
import os
import socket
import sys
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
    # three steps on both sides: the records
    "p2": dict(model="wan", reshard=False, steps=3),
    "p2_nuc_ep2_ac": dict(model="nucleus", ep=2, reshard=True, ac=True, steps=3),
    # the default path: no record key, no wrapper (real pipeline only)
    "default": dict(model="wan", reshard=False, real_only=True, no_records=True),
    # synthetic neighbours (rank 0 only)
    "syn": dict(model="wan", reshard=False, synthetic=True, steps=2, slice_ranks=(0,)),
}


def _spec(case):
    spec = dict(CASES[case])
    spec.setdefault("steps", 1)
    spec.setdefault("ep", 1)
    spec.setdefault("ac", False)
    spec.setdefault("slice_ranks", (0, 1))
    return spec


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# ------------------------------------------------------------------------------------------------ the trainer


def _batch(spec, index):
    if spec["model"] == "wan":
        x0, _, cond = tm.wan_batch(batch_size=1, seed=index)
        return {"latents": x0, "conditioning": cond}
    return ew._batch(index)


def _args(spec, root, phase, k=None):
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder

    pp_section = {"schedule": "1f1b"}
    if phase == "real":
        if not spec.get("no_records"):
            pp_section.update(
                record_pipeline=os.path.join(root, "rec_pp{pp_rank}_dp{dp_rank}.pt"),
                record_pipeline_step=1,
                record_actions=os.path.join(root, "real_actions_pp{pp_rank}_dp{dp_rank}.jsonl"),
                record_warmup_steps=1,
            )
        parallelism = {"pp_size": 2, "ep_size": spec["ep"]}
    else:
        neighbours = (
            "synthetic"
            if spec.get("synthetic")
            else {"mode": "replay", "path": os.path.join(root, "rec_pp{pp_rank}_dp{dp_rank}.pt")}
        )
        pp_section.update(
            virtual=dict(
                pp=2, V=1, rank=k, schedule="1f1b", microbatches=M, neighbours=neighbours, timing="free"
            ),
            record_actions=os.path.join(root, "slice_actions_pp{pp_rank}_dp{dp_rank}.jsonl"),
            record_warmup_steps=1,
        )
        parallelism = {"pp_size": 1, "ep_size": spec["ep"]}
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
        "training": {"steps": spec["steps"], "gradient_accumulation_steps": M, "save_steps": 0, "seed": SEED},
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


def _install(engine, store, sliced, loop):
    """Capture what step 1 holds before and after the optimizer step (wrapping ``engine.optimizer_step`` of this instance)."""
    store["fwd"] = _count_block_forwards(engine.module)
    orig = engine.optimizer_step

    def named():
        return [(_clean(n), p) for n, p in engine.module.named_parameters()]

    def wrapped():
        if "grads" not in store:
            pairs = named()
            store["names"] = sorted(n for n, _ in pairs)
            store["grads"] = {n: _local(p.grad) for n, p in pairs if p.grad is not None}
            store["params_before"] = {n: _local(p) for n, p in pairs}
            store["gates"] = {_clean(n): v for n, v in sw._gate_stats(engine.module).items()}
            store["fwd_step1"] = dict(store["fwd"])
            store["batches_step1"] = [_fingerprint(b) for b in loop.step_batches]
            params = [p for g in engine.optimizer.param_groups for p in g["params"]]
            store["local_sq"] = float(engine.grad_norm_sq_by_mesh(params))
            if sliced:
                store["identity"] = {n: id(p) for n, p in pairs}
                store["runner_identity"] = {n: id(p) for n, p in engine._runner.named_parameters()}
        gn = orig()
        if "params_after" not in store:
            store["params_after"] = {n: _local(p) for n, p in named()}
            store["grad_norm"] = float(gn)
            store["norm_sq"] = float(engine.last_grad_norm_sq)
        return gn

    engine.optimizer_step = wrapped


def _after(engine, t, store, sliced):
    from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
        TokenChoiceCallback,
    )
    from primus.backends.diffusion.diffusers.protocols import extension_points

    store["losses"] = [float(h["loss"]) for h in t.loop.history]
    store["batches_last"] = [_fingerprint(b) for b in t.loop.step_batches]
    store["generator_state"] = t.loop.generator.get_state().clone()
    store["structure"] = _structure(engine, sliced)
    cb = next((c for c in extension_points.step_callbacks if isinstance(c, TokenChoiceCallback)), None)
    store["last_loads"] = None if cb is None or cb.last_loads is None else cb.last_loads.detach().clone()
    store["bias"] = {
        _clean(n): m.e_score_correction_bias.detach().clone()
        for n, m in engine.module.named_modules()
        if hasattr(m, "e_score_correction_bias") and hasattr(m, "apply_bias_update")
    }
    if sliced:
        store["identity_after"] = {_clean(n): id(p) for n, p in engine.module.named_parameters()}
        store["runner_identity_after"] = {n: id(p) for n, p in engine._runner.named_parameters()}


# ------------------------------------------------------------------------------------------------ phases


def _read_records(path):
    from primus.backends.diffusion.diffusers.distributed.action_record import (
        read_action_record,
    )

    return read_action_record(path)


def _real(rank, world, root, spec):
    """The real pipeline of the trainer: world 4 = pp 2 x shard 2; rank = k * 2 + s."""
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine

    k, s = rank // 2, rank % 2
    t = _trainer(spec, root, "real", world, rank)
    try:
        t.setup()
        assert t.pmesh.dims.pp == 2 and t.pmesh.pp_rank == k and t.pmesh.dp_rank == s
        t.init()
        engine = t.engine
        assert isinstance(engine, PipelineEngine) and engine._microbatches == M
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
        if not store["grad_norm"] > clip:
            problems.append(f"the clip is not active in the real run (norm {store['grad_norm']} <= {clip})")
        store["actions_file"] = os.path.join(root, f"real_actions_pp{k}_dp{s}.jsonl")
        header, steps = _read_records(store["actions_file"])
        store["actions"] = steps
        store["header"] = header
        torch.save(store, os.path.join(root, f"ref_pp{k}_dp{s}.pt"))
        return dict(problems=problems)
    finally:
        t.cleanup()


def _compare(store, ref, k, owns_last, spec, problems):
    names_s, names_r = set(store["grads"]), set(ref["grads"])
    if names_s != names_r:
        problems.append(f"gradient name sets differ: {sorted(names_s ^ names_r)[:4]}")
    bad = [n for n in sorted(names_s & names_r) if not _same(store["grads"][n], ref["grads"][n])]
    if bad:
        worst = [
            (n, float((store["grads"][n].double() - ref["grads"][n].double()).abs().max()))
            for n in bad[:3]
            if store["grads"][n].shape == ref["grads"][n].shape
        ]
        problems.append(f"{len(bad)} gradient shards differ, e.g. {bad[:3]} {worst}")
    nonzero = sum(int(bool((g != 0).any())) for g in ref["grads"].values())
    finite = all(bool(torch.isfinite(g).all()) for g in ref["grads"].values())
    if not (finite and nonzero >= max(1, len(ref["grads"]) // 2)):
        problems.append(f"vacuous gradients: finite {finite}, non-zero {nonzero} of {len(ref['grads'])}")
    if store["names"] != ref["names"]:
        problems.append(f"parameter name sets differ: {sorted(set(store['names']) ^ set(ref['names']))[:4]}")
    after_bad = [
        n
        for n in sorted(set(store["params_after"]) & set(ref["params_after"]))
        if not _same(store["params_after"][n], ref["params_after"][n])
    ]
    if after_bad or set(store["params_after"]) != set(ref["params_after"]):
        problems.append(f"{len(after_bad)} parameters differ after the optimizer step, e.g. {after_bad[:3]}")
    if spec["model"] == "wan":
        bare = "scale_shift_table"
        if k == 1:
            if bare not in store["params_after"]:
                problems.append("the bare parameter scale_shift_table is not among the stage's parameters")
            elif store["params_before"][bare].numel() and _same(
                store["params_before"][bare], store["params_after"][bare]
            ):
                # (a shard can be empty: the table has one row, shared by two shard ranks)
                problems.append("scale_shift_table did not change in the step (not covered by the optimizer)")
    # data and objective draws: rank (k, s) of the slice sees the micro-batches and advances the generator as the real rank (k, s) does
    if store["batches_step1"] != ref["batches_step1"] or not store["batches_step1"]:
        problems.append(f"step 1 micro-batches differ: {store['batches_step1']} vs {ref['batches_step1']}")
    if store["batches_last"] != ref["batches_last"] or len(store["batches_last"]) != M:
        problems.append(
            f"the last step's micro-batches differ: {store['batches_last']} vs {ref['batches_last']}"
        )
    if len({str(b) for b in ref["batches_last"]}) != M:
        problems.append("vacuous: the micro-batches of a step are not distinct")
    if not torch.equal(store["generator_state"], ref["generator_state"]):
        problems.append(
            "the loop generator is in another state than the real rank's after the same number of steps"
        )
    # losses: the slice of the last stage reports them, any other slice reports nan (not 0). The replay's boundary tensors
    # are the recorded step 1's in every step, so only step 1 equals the real pipeline's (the later steps are P2's records)
    first = spec["steps"] == 1
    if owns_last:
        if store["losses"][:1] != ref["losses"][:1] or (first and store["losses"] != ref["losses"]):
            problems.append(f"losses differ: {store['losses']} vs {ref['losses']}")
        if not all(v == v and v > 0 for v in store["losses"]):
            problems.append(f"vacuous losses {store['losses']}")
    elif not all(v != v for v in store["losses"]):
        problems.append(f"a slice that does not own the last stage logged a loss: {store['losses']}")
    # the squared norm the clip used is the recorded one; the stage's local part is smaller
    if store["norm_sq"] != ref["norm_sq"]:
        problems.append(f"the clip used {store['norm_sq']}, the real run's global value is {ref['norm_sq']}")
    if not store["local_sq"] < ref["norm_sq"]:
        problems.append(
            f"local norm^2 {store['local_sq']} is not below the global {ref['norm_sq']}: the check cannot tell them apart"
        )
    # token-choice statistics
    if spec["model"] == "nucleus":
        if set(store["gates"]) != set(ref["gates"]) or not store["gates"]:
            problems.append(f"gate sets differ: {sorted(store['gates'])} vs {sorted(ref['gates'])}")
        for n in sorted(set(store["gates"]) & set(ref["gates"])):
            for what, a, b in zip(("load", "aux"), store["gates"][n], ref["gates"][n]):
                if (a is None) != (b is None) or (a is not None and not _same(a, b)):
                    problems.append(f"gate {n} {what} differs")
        if first:  # (the loads and the bias are read after the last step)
            if (
                store["last_loads"] is None
                or ref["last_loads"] is None
                or not _same(store["last_loads"], ref["last_loads"])
            ):
                problems.append("the reduced expert loads of the step differ")
            for n in sorted(set(store["bias"]) | set(ref["bias"])):
                if (
                    n not in store["bias"]
                    or n not in ref["bias"]
                    or not _same(store["bias"][n], ref["bias"][n])
                ):
                    problems.append(f"gate bias {n} after update_bias differs")
            if not any(bool((b != 0).any()) for b in ref["bias"].values()):
                problems.append("vacuous: the gate bias did not move")
    # structure
    if store["structure"] != ref["structure"]:
        problems.append(f"structure differs: slice {store['structure']} vs real {ref['structure']}")
    if spec.get("ac") and not ref["structure"]["ac_wrappers"]:
        problems.append("vacuous: no activation-checkpoint wrapper in the real stage")
    if store["fwd_step1"] != ref["fwd_step1"]:
        problems.append(f"block forward counts differ: slice {store['fwd_step1']} vs real {ref['fwd_step1']}")
    if spec.get("ac") and not (ref["fwd_step1"] and all(v > M for v in ref["fwd_step1"].values())):
        problems.append(
            f"vacuous: with checkpointing every block should run again in the backward: {ref['fwd_step1']}"
        )
    if not spec.get("ac") and not (ref["fwd_step1"] and all(v == M for v in ref["fwd_step1"].values())):
        problems.append(
            f"vacuous: without checkpointing every block runs once per micro-batch: {ref['fwd_step1']}"
        )
    # at rest the model's parameters are the runner's
    if (
        store["identity"] != store["runner_identity"]
        or store["identity_after"] != store["runner_identity_after"]
    ):
        problems.append(
            "model.named_parameters() and SliceRunner.named_parameters() are not the same objects at rest"
        )


def _compare_records(engine, store, ref, spec, problems):
    """P2: the per-action records of the slice against the real stage's."""
    header, steps = store["header"], store["actions"]
    want = spec["steps"] - 1  # warm-up 1
    if [r["step"] for r in steps] != list(range(2, spec["steps"] + 1)) or len(steps) != want:
        problems.append(
            f"the slice recorded the steps {[r['step'] for r in steps]}, want {list(range(2, spec['steps'] + 1))}"
        )
    if [r["step"] for r in ref["actions"]] != [r["step"] for r in steps]:
        problems.append("the real record and the slice record are not of the same steps")
    for a, b in zip(ref["actions"], steps):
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
    if header["source"] != "slice" or ref["header"]["source"] != "engine":
        problems.append(f"headers: {header['source']}, {ref['header']['source']}")
    for key in ("pp", "pp_rank", "dp_rank", "schedule", "microbatches", "warmup_steps"):
        if header[key] != ref["header"][key]:
            problems.append(f"header {key}: slice {header[key]} vs real {ref['header'][key]}")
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

    s = rank
    t = _trainer(spec, root, "slice", world, rank, k)
    try:
        t.setup()
        assert t.pmesh.dims.pp == 1 and t.pmesh.dp_rank == s
        t.init()
        engine = t.engine
        assert isinstance(engine, SliceEngine) and engine._microbatches == M
        store = {}
        _install(engine, store, True, t.loop)
        t.train()
        _after(engine, t, store, True)
        assert t.loop.step == spec["steps"]
        problems = []
        owns_last = k == 1
        store["actions_file"] = os.path.join(root, f"slice_actions_pp{k}_dp{s}.jsonl")
        header, steps = _read_records(store["actions_file"])
        store["header"], store["actions"] = header, steps
        if spec.get("synthetic"):
            if not engine._norm_note_logged:
                problems.append("the synthetic slice did not say that it clips with the local norm")
            if not (store["grad_norm"] == store["grad_norm"] and store["grad_norm"] > 0):
                problems.append(f"vacuous gradient norm {store['grad_norm']}")
            if store["norm_sq"] != store["local_sq"]:
                problems.append("synthetic neighbours: the clip did not use the local norm")
            if not all(v != v for v in store["losses"]):
                problems.append(f"a slice of rank 0 logged a loss: {store['losses']}")
            return dict(problems=problems)
        ref = torch.load(os.path.join(root, f"ref_pp{k}_dp{s}.pt"), weights_only=False)
        _compare(store, ref, k, owns_last, spec, problems)
        if spec["steps"] > 1:
            _compare_records(engine, store, ref, spec, problems)
        return dict(problems=problems)
    finally:
        t.cleanup()


# ------------------------------------------------------------------------------------------------ spawning


def run(rank, world, port, phase, case, root, k):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    out = os.path.join(root, f"res_{phase}_k{k}_r{rank}.json")
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        components.load_all()
        spec = _spec(case)
        try:
            result = _real(rank, world, root, spec) if phase == "real" else _slice(rank, world, root, spec, k)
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

    world = WORLD_REAL if phase == "real" else WORLD_SLICE
    ctx = mp.spawn(run, args=(world, _free_port(), phase, case, root, k), nprocs=world, join=False)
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
    if not spec.get("real_only"):
        phases += [("slice", k) for k in spec["slice_ranks"]]
    for phase, k in phases:
        spawn(phase, case, root, k)
        n = WORLD_REAL if phase == "real" else WORLD_SLICE
        for r in range(n):
            path = os.path.join(root, f"res_{phase}_k{k}_r{r}.json")
            if not os.path.exists(path):
                problems.append(f"{phase} k {k} rank {r}: no result")
                continue
            with open(path) as f:
                problems += [f"{phase} k {k} rank {r}: {p}" for p in json.load(f)["problems"]]
    return problems
