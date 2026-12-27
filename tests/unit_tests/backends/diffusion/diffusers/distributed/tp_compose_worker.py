###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Worker of ``test_tp_compose_cpu.py``: TP composition on gloo, fp32, on the head-sharded tiny Wan (4 heads x 16).

Cases (``run(rank, world, port, case, result_dir)``; the mesh is ``tp = world`` unless the case says otherwise):

* ``ckpt_save`` (world 2, tp 2): 3 engine steps, a DCP checkpoint, then the full logical weights, the full logical Adam
  state and the losses of steps 3 and 4 go to ``ref.pt`` (rank 0). ``ckpt_load`` (world 1 = tp 1, world 4 = tp 4, same
  directory): every weight and every Adam state tensor (``exp_avg``, ``exp_avg_sq``, ``step``) restored from the tp-2
  checkpoint is bit-identical to the saved logical one, and the next two steps reproduce the tp-2 losses.
* ``export_tp2`` / ``export_tp4``: the engine export of the TP model has the names, order, shapes and dtypes of the
  non-TP export and is bit-identical at init; after 3 steps it equals the non-TP export (rtol 1e-4, atol 1e-5: Adam).
* ``hsdp_probe`` (world 4: dp_replicate 2 x tp 2): the replicated gradients are bit-identical on the TP peers before
  the sync (the pre-sync peer-difference check reads 0), ``tp_replica_max_diff`` reads 0 after the steps, and the
  gradient probe (head-sharded ``to_q`` / ``norm_q`` weights, replicated ``to_out.0.bias``) matches the single-process run.
"""

import json
import os

import torch
import torch.distributed as dist

from tests.unit_tests.backends.diffusion.diffusers.distributed.tp_worker import (
    RTOL,
    _engine,
    _full,
    _grad_probe_module,
    _loss,
    _name,
    _params,
    _sample,
    _train,
)

_WORLD_TP = {"ckpt_save": 2, "ckpt_load": None, "export_tp2": 2, "export_tp4": 4, "hsdp_probe": 2}


def run(rank, world, port, case, result_dir):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from primus.backends.diffusion.diffusers import components
        from primus.backends.diffusion.diffusers.distributed.mesh import (
            build_mesh,
            resolve_dims,
        )
        from primus.backends.diffusion.diffusers.distributed.state import (
            set_parallel_mesh,
        )

        components.load_all()
        tp = _WORLD_TP[case] or world
        pm = build_mesh(resolve_dims(world, dp_replicate=2 if case == "hsdp_probe" else 1, tp=tp), "cpu")
        try:
            _CASES[case](rank, world, pm, result_dir)
        finally:
            set_parallel_mesh(None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _opt_state(engine):
    """``{parameter name: {state key: full logical tensor}}`` of the Adam state (``exp_avg``, ``exp_avg_sq``, ``step``),
    gathered over the mesh: the layout-free view two different tp degrees can be compared in. A collective."""
    state = {}
    for n, p in engine.module.named_parameters():
        state[_name(n)] = {
            k: _full(v) for k, v in engine.optimizer.state.get(p, {}).items() if torch.is_tensor(v)
        }
    return state


def _ckpt_save(rank, world, pm, result_dir):
    engine = _engine(pm)
    assert pm.dims.tp == 2
    _train(engine, pm, 0, 3)
    path = os.path.join(result_dir, "ckpt")
    engine.save_checkpoint(path, global_step=3)
    engine.wait_for_checkpoint()
    params = _params(engine)
    opt = _opt_state(engine)  # the Adam state at the checkpoint, before the two further steps change it
    losses = _train(engine, pm, 3, 5)
    if rank == 0:
        torch.save({"params": params, "opt": opt, "losses": losses}, os.path.join(result_dir, "ref.pt"))


def _ckpt_load(rank, world, pm, result_dir):
    from torch.distributed.tensor import DTensor

    ref = torch.load(os.path.join(result_dir, "ref.pt"), weights_only=False)
    engine = _engine(pm)
    tp_sharded = [
        n
        for n, p in engine.module.named_parameters()
        if isinstance(p, DTensor) and "tp" in (p.device_mesh.mesh_dim_names or ())
    ]
    assert (len(tp_sharded) > 0) == (pm.dims.tp > 1), (pm.dims.tp, tp_sharded[:3])
    with torch.no_grad():  # a different starting point: the load must restore every weight
        for p in engine.module.parameters():
            (p.to_local() if hasattr(p, "to_local") else p).add_(1.0)
    meta = engine.load_checkpoint(os.path.join(result_dir, "ckpt"))
    assert meta["global_step"] == 3
    got = _params(engine)
    assert set(got) == set(ref["params"])
    bad = [n for n in got if not torch.equal(got[n], ref["params"][n])]
    assert not bad, bad[:3]  # resharded tp 2 -> tp {1, 4}: bit-identical logical weights
    opt = _opt_state(engine)  # the Adam state itself, not only its effect on the next steps
    assert set(opt) == set(ref["opt"])
    nonzero = [float(s["exp_avg"].abs().max()) > 0.0 for s in ref["opt"].values() if "exp_avg" in s]
    assert any(nonzero), "the saved Adam state is empty"
    bad = [
        (n, k)
        for n, s in ref["opt"].items()
        for k in set(s) | set(opt[n])
        if k not in s or k not in opt[n] or not torch.equal(opt[n][k], s[k])
    ]
    assert not bad, bad[:3]  # resharded tp 2 -> tp {1, 4}: bit-identical logical Adam state
    losses = _train(engine, pm, 3, 5)  # the Adam moments were resharded as well: the next steps agree
    for a, b in zip(losses, ref["losses"]):
        assert abs(a - b) <= RTOL * abs(b), (pm.dims.tp, losses, ref["losses"])


def _export(engine):
    return list(engine.get_per_tensor_param(to_cpu=True, rank0_only=False, dtype=torch.float32)[0])


def _export_case(rank, world, pm, result_dir):
    ref = _engine(pm, tp_on=False)
    tp_engine = _engine(pm)
    assert pm.dims.tp == world
    a0, b0 = _export(ref), _export(tp_engine)
    assert [n for n, _ in a0] == [n for n, _ in b0]  # names and order
    for (n, x), (_, y) in zip(a0, b0):
        assert x.shape == y.shape and x.dtype == y.dtype, n
        assert torch.equal(x, y), ("export differs at init", n)  # bit-identical right after init
    for step in range(3):
        for e in (ref, tp_engine):
            e.optimizer_zero_grad()
            e.forward_backward_batch(_sample(step), _loss)
            e.optimizer_step()
    a1, b1 = dict(_export(ref)), dict(_export(tp_engine))
    assert list(a1) == list(b1)
    for n, x in a1.items():
        # Adam's early steps are sign-like: a near-zero gradient entry may flip with the reduction order, so the
        # trained weights use the engine tests' tolerance (rtol 1e-4, atol 1e-5); the init export is bit-exact above
        assert torch.allclose(b1[n], x, rtol=1e-4, atol=1e-5), ("export differs after training", n)
    # a TP checkpoint exports no head count of its own: the config the exporter reads is the model's, untouched
    assert tp_engine._base_model().config.num_attention_heads == ref._base_model().config.num_attention_heads


def _hsdp_probe(rank, world, pm, result_dir):
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.distributed import tp as tpmod

    assert world == 4 and pm.dims.dp_replicate == 2 and pm.dims.tp == 2
    engine = _engine(pm)
    reps = tpmod._tp_replicated_params(engine.module)
    assert any("attn1.to_out.0.bias" in n for n in reps)
    assert not any("attn1.to_q" in n or "attn1.norm_q" in n or "attn2.norm_k" in n for n in reps), sorted(
        reps
    )
    for step in range(3):
        engine.optimizer_zero_grad()
        engine.forward_backward_batch(_sample(step * pm.dp_size + pm.dp_rank), _loss)
        checked = 0
        for n, p in tpmod._tp_replicated_params(engine.module).items():
            if p.grad is None:
                continue
            loc = tpmod._local(p.grad).contiguous()
            peers = [torch.zeros_like(loc) for _ in range(pm.dims.tp)]
            dist.all_gather(peers, loc, group=pm.tp_group)
            assert all(torch.equal(peers[0], q) for q in peers), ("pre-sync peer difference", n, step)
            checked += 1
        assert checked > 0
        engine.optimizer_step()
        assert tpmod.tp_replica_max_diff(engine.module, pm.tp_group) == 0.0, step
    # the gradient probe on the HSDP x TP mesh, against the single-process run on the same sample
    gp = _grad_probe_module()
    names = ("blocks.0.attn1.to_q.weight", "blocks.0.attn1.norm_q.weight", "blocks.0.attn1.to_out.0.bias")

    def one(tp_on, sub):
        e = _engine(pm, tp_on=tp_on)
        out = os.path.join(result_dir, sub)
        cb = gp.GradProbeCallback(names, (), 1)
        trainer = SimpleNamespace(engine=e, output_dir=out)
        cb.on_train_begin(trainer)
        e.optimizer_zero_grad()
        e.forward_backward_batch(_sample(0), _loss)
        e.optimizer_step()
        cb.on_step_end(trainer, 1, {})
        cb.on_train_end(trainer)
        with open(os.path.join(out, f"grad_probe_rank{dist.get_rank()}.json")) as f:
            return json.load(f)

    r, t = one(False, "ref"), one(True, "tp")
    for n in names:
        a, b = r["post_sync"]["params"][n]["norm"], t["post_sync"]["params"][n]["norm"]
        assert abs(a - b) <= RTOL * a, (n, a, b)
    a, b = r["post_sync"]["groups"]["total_norm"], t["post_sync"]["groups"]["total_norm"]
    assert abs(a - b) <= RTOL * a, (a, b)


_CASES = {
    "ckpt_save": _ckpt_save,
    "ckpt_load": _ckpt_load,
    "export_tp2": _export_case,
    "export_tp4": _export_case,
    "hsdp_probe": _hsdp_probe,
}
