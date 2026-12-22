###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Trainer-level end-to-end run (gloo / CPU) of a tiny TOKEN-CHOICE MoE model : registry -> ``setup`` (refusals, policy) ->
``init`` (build hooks: expert backend, ``EpBuildHook``, activation checkpointing, expert FSDP, FSDP2) -> ``TrainerLoop`` with the
``TokenChoiceCallback`` (aux-loss scale, bias update after the optimizer step, load-balance metrics).

The model is the tiny Nucleus-Image transformer whose expert-choice MoE blocks are replaced by token-choice blocks (a toy; it declares
``Capabilities(ep=True, ep_routers=("token_choice",))``). Nothing is compared with a reference here (that is ``ep_token_choice_worker``):
this checks that the pieces are wired in the order the trainer builds them and that a few real steps run, on one rank and on EP2.
"""

import os
import sys
import tempfile
import time

import torch
import torch.distributed as dist
from torch import nn

from tests.unit_tests.backends.diffusion.diffusers.distributed import ep_worker

CASES = {
    "ep1": dict(world=1, ep=1),
    "ep2": dict(world=2, ep=2),
    "ep2_nobias": dict(world=2, ep=2, bias=0.0, aux=0.0, metrics="off"),
}
TC_EXPERTS = ep_worker.EXPERTS


class TcMlp(nn.Module):
    """Adapter with the call signature of the Nucleus MoE layer, around a ``TokenChoiceMoE``."""

    def __init__(self, hidden, inter, cfg):
        super().__init__()
        from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
            TokenChoiceMoE,
        )

        self.moe = TokenChoiceMoE(hidden, inter, cfg)

    def forward(self, hidden_states, hidden_states_unmodulated, timestep=None):
        b, s, h = hidden_states_unmodulated.shape
        y, _ = self.moe(hidden_states_unmodulated.reshape(b * s, h))
        return y.reshape(b, s, h)


def _register():
    from diffusers.models.transformers.transformer_nucleusmoe_image import (
        NucleusMoEImageTransformer2DModel,
        NucleusMoELayer,
    )

    from primus.backends.diffusion.diffusers import registry
    from primus.backends.diffusion.diffusers.interface import Capabilities
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer,
    )

    class TinyTokenChoiceModel(PrimusNucleusMoEImageTransformer):
        capabilities = Capabilities(ep=True, ep_routers=("token_choice",))

        @classmethod
        def load(cls, config, torch_dtype=None, ep_slice=None):
            from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
                TokenChoiceConfig,
            )

            model = super().load(
                config, torch_dtype, ep_slice=None
            )  # the full model; apply_token_choice_ep slices the experts
            cfg = TokenChoiceConfig(num_experts=TC_EXPERTS, top_k=2)
            torch.manual_seed(5)
            for block in model.transformer_blocks:
                if isinstance(block.img_mlp, NucleusMoELayer):
                    block.img_mlp = TcMlp(
                        model.config.num_attention_heads * model.config.attention_head_dim, 32, cfg
                    )
            return model

        def ep_plan(self):
            return []

    registry.register_model(NucleusMoEImageTransformer2DModel, name="tiny_token_choice")(TinyTokenChoiceModel)


def run(rank, world, init_file, case, result_dir):
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=f"file://{init_file}")
    try:
        try:
            _case(rank, world, result_dir, CASES[case])
        except BaseException:
            import traceback

            print(
                f"[tc_trainer] rank {rank} case {case!r} failed:\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            os._exit(1)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _case(rank, world, result_dir, spec):
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointWrapper,
    )
    from torch.distributed.tensor import DTensor

    from primus.backends.diffusion.diffusers import components, models
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc
    from primus.backends.diffusion.diffusers.trainer import (
        CallableSource,
        DiffusersTrainer,
        register_data_source,
    )

    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world))
    models.load_all()
    components.load_all()
    _register()
    bias, aux, metrics = spec.get("bias", 0.05), spec.get("aux", 0.1), spec.get("metrics", "detailed")

    def factory(model, config):
        dp = int(config["dp_size"]), int(config["dp_rank"])
        return CallableSource(lambda i: ep_worker._batch(i * dp[0] + dp[1]))

    register_data_source("tiny_tc", factory)
    moe = {"router": "token_choice", "metrics": metrics, "metrics_interval": 1}
    if aux:
        moe["aux_loss_coeff"] = aux
    if bias:
        moe["bias_update_factor"] = bias
    builder = DiffusersArgBuilder()
    builder.update(
        {
            "model": {
                "name": "tiny_token_choice",
                "impl": "diffusers",
                "config": {"arch": dict(ep_worker.ARCH), "seed": 0},
            },
            "training": {
                "steps": 3,
                "gradient_accumulation_steps": 2,
                "output_dir": os.path.join(result_dir, "out"),
                "save_steps": 3,  # one periodic DCP save (the bias buffer and the expert DTensors go through it)
                "seed": ep_worker.SEED,
            },
            "data": {"source": "tiny_tc"},
            "parallelism": {"ep_size": spec["ep"]},
            "optimizer": {"lr": 1e-3},
            "primus_diffusion_objective": {"timestep_scheme": "uniform"},
            "primus_diffusion_perf": {"policy": "performance"},
            "primus_diffusion_parallel": {"activation_checkpointing": True},
            "primus_diffusion_moe": moe,
            "checkpoint": {
                "final_save": False
            },  # the toy is not a diffusers config model: no stock ``from_config`` export
        }
    )
    t = DiffusersTrainer.__new__(DiffusersTrainer)
    t.backend_args, t.loop, t.engine = builder.finalize(), None, None
    t.module_world_size = world
    try:
        t.setup()  # the registry accepts the router; the policy pins sync-free / compile / fold off for token-choice
        from primus.backends.diffusion.diffusers.perf import policy

        assert t.perf.value(policy.K_SYNC) is False and t.perf.value(policy.K_COMPILE) is False
        t.init()
        module = t.engine.module
        blocks = tc.token_choice_moes(module)
        assert len(blocks) == 3 and all(m.experts.backend == "loop" for m in blocks)  # applied at any ep_size
        assert all(
            m.gate.cfg.aux_loss_coeff == aux and m.gate.cfg.bias_update_factor == bias for m in blocks
        )  # from the YAML
        if spec["ep"] > 1:
            assert all(
                isinstance(m.experts.gate_up_proj, DTensor) and m.experts._ep_size == spec["ep"]
                for m in blocks
            )
        wrapped = [m for m in module.modules() if isinstance(m, CheckpointWrapper)]
        routed = [w for w in wrapped if tc.has_token_choice_gate(w)]
        assert len(routed) == 3 and all(
            (w.checkpoint_fn.func is tc.routed_checkpoint) == (w in routed) for w in wrapped
        )  # the blocks with a router save their top-k, the dense first block does not
        before = [m.gate.e_score_correction_bias.detach().clone() for m in blocks]
        t.train()
        assert t.loop.step == 3 and len(t.loop.history) == 3
        losses = [h["loss"] for h in t.loop.history]
        assert all(v == v and v > 0 for v in losses), losses
        assert os.path.isdir(os.path.join(result_dir, "out", "step_3"))
        cb = [c for c in t.loop.ext.step_callbacks if isinstance(c, tc.TokenChoiceCallback)][0]
        assert len(cb._gates) == 3  # discovered after the experts were wrapped by EP / FSDP
        after = [m.gate.e_score_correction_bias.detach().clone() for m in blocks]
        moved = any(not torch.equal(a, b) for a, b in zip(before, after))
        assert moved == bool(bias)  # the aux-loss-free bias moved (once per optimizer step, accumulation 2)
        if bias:
            assert all(
                float(a.abs().max()) <= 3 * bias + 1e-6 for a in after
            )  # at most one +-factor step per optimizer step
        hist = t.loop.history
        if metrics != "off":
            for h in hist:
                assert h["moe/cv_mean"] >= 0 and 0 <= h["moe/dead_expert_frac_mean"] <= 1
                # tokens x top-k of the step, summed over micro-batches (2) and the dp x cp group
                assert h["moe/layer_0/tokens"] == 2 * 2 * ep_worker.N_TOKENS * world, h["moe/layer_0/tokens"]
                assert h["moe/layer_0/top0_tokens"] >= h["moe/layer_0/bottom0_tokens"]
            if aux:
                assert all("moe/aux_loss" in h for h in hist)
        else:
            assert not any(k.startswith("moe_") for h in hist for k in h)
        allv = [None] * world
        dist.all_gather_object(allv, (losses, [a.tolist() for a in after]))
        assert all(v == allv[0] for v in allv)  # identical loss and identical gate bias on every rank
        dist.barrier()
    finally:
        t.cleanup()


def _rendezvous_file():
    """A fresh, empty file for ``init_method="file://..."``. The ranks meet through it, so no TCP port is chosen in
    advance: a port taken with bind(0) and closed again can be claimed by a test running in parallel before rank 0
    binds it."""
    fd, path = tempfile.mkstemp(prefix="pg_rendezvous_")
    os.close(fd)
    return path


def spawn_case(case, timeout_s=600):
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as d:
        world = CASES[case]["world"]
        ctx = mp.spawn(run, args=(world, _rendezvous_file(), case, d), nprocs=world, join=False)
        deadline = time.monotonic() + timeout_s
        try:
            while not ctx.join(timeout=2.0):
                if time.monotonic() > deadline:
                    raise TimeoutError(f"token-choice trainer case {case!r} did not finish in {timeout_s} s")
        finally:
            for proc in ctx.processes:
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=10)
