###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Engine and trainer loop on the tiny fixtures (CPU)."""


import os

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
    LoraConfig,
    objective_loss,
)
from primus.backends.diffusion.diffusers.objectives.flow_matching import (  # noqa: E402
    FlowMatchingObjective,
)
from primus.backends.diffusion.diffusers.protocols import (  # noqa: E402
    BaseStepCallback,
    Engine,
    ExtensionPoints,
    Trajectory,
)
from primus.backends.diffusion.diffusers.trainer import (  # noqa: E402
    CallableSource,
    TrainerLoop,
    latest_checkpoint,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def make_batch(i):
    x0, _, cond = tm.wan_batch(seed=i % 4)
    return {"latents": x0, "conditioning": cond}


def build(lora_rank=0, ext=None, lr=3e-3, seed=0, impl="torch"):
    ext = ext or ExtensionPoints()
    eng = DiffusersEngine(
        tm.tiny_wan(seed),
        EngineConfig(lr=lr, lora=LoraConfig(rank=lora_rank), optimizer_impl=impl),
        extension_points=ext,
    )
    eng.initialize()
    return eng


def run_loop(eng, steps, out=None, save_steps=0, resume=True, seed=7, **kw):
    loop = TrainerLoop(
        eng,
        FlowMatchingObjective(),
        CallableSource(make_batch),
        steps=steps,
        save_steps=save_steps,
        output_dir=out,
        seed=seed,
        **kw,
    )
    return loop, loop.run(resume=resume)


def test_engine_matches_protocol():
    assert isinstance(build(), Engine)


def test_loss_falls_20_steps():
    eng = build(lr=3e-3)
    obj = FlowMatchingObjective()
    batch = make_batch(0)
    losses = []
    for _ in range(20):  # same noise every step -> deterministic loss, must fall
        out = eng.train_batch(batch, objective_loss(obj, torch.Generator().manual_seed(0)))
        losses.append(out["loss"])
    assert losses[-1] < 0.8 * losses[0]
    assert out["metrics"]["grad_norm"] > 0 and out["metrics"]["lr"] == pytest.approx(3e-3)


def test_resume_matches_uninterrupted(tmp_path):
    _, full = run_loop(build(), 20)
    out = str(tmp_path / "ckpt")
    run_loop(build(), 10, out=out, save_steps=10, resume=False)
    assert latest_checkpoint(out).endswith("step_10")
    loop, tail = run_loop(build(), 20, out=out, save_steps=0, resume=True)
    assert loop.step == 20 and len(tail) == 10
    assert [m["loss"] for m in tail] == [m["loss"] for m in full[10:]]  # bit-exact on CPU


def test_incomplete_checkpoint_is_ignored(tmp_path):
    out = tmp_path / "c"
    (out / "step_5").mkdir(parents=True)  # no COMPLETE marker: a crashed write
    assert latest_checkpoint(str(out)) is None


def test_extension_points_called():
    calls = []

    class Hook:
        name, order = "probe", 100

        def applies(self, model, config):
            return True

        def apply(self, model, config):
            calls.append("build")
            return model

    class CB(BaseStepCallback):
        def on_train_begin(self, t):
            calls.append("begin")

        def on_step_end(self, t, step, m):
            calls.append(f"step{step}")

        def on_checkpoint(self, t, step, path):
            calls.append("ckpt")

        def on_train_end(self, t):
            calls.append("end")

    ext = ExtensionPoints()
    ext.add_model_build_hook(Hook())
    ext.add_step_callback(CB())
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        run_loop(build(ext=ext), 2, out=d, save_steps=2, resume=False)
    assert calls == ["build", "begin", "step1", "step2", "ckpt", "end"]


def test_state_provider_restored_on_resume(tmp_path):
    class P:
        name = "counter"
        value = 0

        def state_dict(self):
            return {"v": self.value}

        def load_state_dict(self, s):
            self.value = s["v"]

    out = str(tmp_path / "c")
    ext = ExtensionPoints()
    p = P()
    ext.add_state_provider(p)
    p.value = 41
    run_loop(build(ext=ext), 2, out=out, save_steps=2, resume=False)
    ext2, p2 = ExtensionPoints(), P()
    ext2.add_state_provider(p2)
    run_loop(build(ext=ext2), 2, out=out, resume=True)
    assert p2.value == 41


def test_full_checkpoint_loads_in_stock_diffusers(tmp_path):
    from diffusers import WanTransformer3DModel

    eng = build()
    run_loop(eng, 2)
    eng.save_pretrained(str(tmp_path))
    stock = WanTransformer3DModel.from_pretrained(tmp_path)
    x0, t, cond = tm.wan_batch()
    with torch.no_grad():
        a = eng.module.predict(x0, t, cond)
        b = stock(
            hidden_states=x0,
            timestep=t * 1000,
            encoder_hidden_states=cond["encoder_hidden_states"],
            return_dict=False,
        )[0]
    torch.testing.assert_close(a, b)


@pytest.mark.parametrize("dtype", [None, torch.bfloat16])  # None: saved by the module; bf16: the cast copy
def test_saved_config_names_the_stock_class_and_automodel_loads_it(tmp_path, dtype):
    import json

    from diffusers import AutoModel, WanTransformer3DModel

    eng = build()
    run_loop(eng, 2)
    eng.save_pretrained(str(tmp_path), dtype=dtype)
    with open(tmp_path / "config.json") as f:
        assert json.load(f)["_class_name"] == "WanTransformer3DModel"  # not the Primus subclass
    assert (tmp_path / "primus_wan.json").exists()  # the Primus runtime settings are still saved
    loaded = AutoModel.from_pretrained(str(tmp_path))
    assert type(loaded) is WanTransformer3DModel
    for name, p in loaded.state_dict().items():
        assert torch.equal(p.float(), eng.module.state_dict()[name].to(dtype or p.dtype).float())


def test_lora_trains_and_adapter_loads_in_stock(tmp_path):
    from peft import PeftModel

    eng = build(lora_rank=4)
    base_before = {n: p.clone() for n, p in eng.module.named_parameters() if "lora" not in n}
    _, hist = run_loop(eng, 15)
    assert all(torch.isfinite(torch.tensor(m["loss"])) for m in hist)
    for n, p in eng.module.named_parameters():
        if "lora" not in n:
            assert torch.equal(p, base_before[n]), n  # base frozen
    assert any(p.requires_grad for n, p in eng.module.named_parameters() if "lora" in n)
    eng.save_pretrained(str(tmp_path))
    stock = tm.tiny_wan(0)  # same base weights (seed 0)
    loaded = PeftModel.from_pretrained(stock, str(tmp_path))
    x0, t, cond = tm.wan_batch()
    with torch.no_grad():
        torch.testing.assert_close(eng.module.predict(x0, t, cond), loaded.predict(x0, t, cond))


def test_lora_checkpoint_loads_in_stock_diffusers(tmp_path):
    """The task card's check: the LoRA file loads in an unmodified diffusers model."""
    from diffusers import WanTransformer3DModel

    eng = build(lora_rank=4)
    run_loop(eng, 10)
    eng.save_pretrained(str(tmp_path))
    assert (tmp_path / "pytorch_lora_weights.safetensors").exists()
    stock = WanTransformer3DModel(**tm.WAN_CONFIG)
    stock.load_state_dict(tm.tiny_wan(0).state_dict())
    stock.load_lora_adapter(
        str(tmp_path), weight_name="pytorch_lora_weights.safetensors", prefix="transformer"
    )
    x0, t, cond = tm.wan_batch()
    with torch.no_grad():
        policy = eng.module.predict(x0, t, cond)
        got = stock(
            hidden_states=x0,
            timestep=t * 1000,
            encoder_hidden_states=cond["encoder_hidden_states"],
            return_dict=False,
        )[0]
    torch.testing.assert_close(policy, got, rtol=1e-4, atol=1e-5)


def test_lora_export_uses_diffusers_names():
    tensors, cfg = build(lora_rank=4).get_per_tensor_param()
    names = [n for n, _ in tensors]
    assert (
        cfg["r"] == 4
        and names
        and all(n.startswith("transformer.blocks.") or n.startswith("transformer.") for n in names)
    )
    assert not any(n.startswith("base_model") for n in names)


def test_lora_off_reference_differs_from_policy():
    eng = build(lora_rank=4)
    run_loop(eng, 5)
    x0, t, cond = tm.wan_batch()
    with torch.no_grad():
        policy = eng.module.predict(x0, t, cond)
        with eng.disable_adapter():
            ref = eng.module.predict(x0, t, cond)
    assert not torch.allclose(policy, ref)
    with build().disable_adapter():  # full-weight: no-op
        pass


def test_lora_checkpoint_resume(tmp_path):
    out = str(tmp_path / "c")
    _, full = run_loop(build(lora_rank=4), 6)
    run_loop(build(lora_rank=4), 3, out=out, save_steps=3, resume=False)
    _, tail = run_loop(build(lora_rank=4), 6, out=out, resume=True)
    assert [m["loss"] for m in tail] == [m["loss"] for m in full[3:]]


def test_frozen_reference_role():
    eng = build()
    ref = eng.add_frozen_role("ref")
    run_loop(eng, 3)
    assert all(not p.requires_grad for p in ref.parameters())
    x0, t, cond = tm.wan_batch()
    with torch.no_grad():
        assert not torch.allclose(eng.module.predict(x0, t, cond), ref.predict(x0, t, cond))
    with pytest.raises(ValueError):
        eng.add_frozen_role("ref")


class GaussianEulerSampler:
    """A dummy SDE sampler for the FlowGRPO-style step: x' = x + v*dt + s*eps, log p under N(x + v*dt, s^2)."""

    s = 0.1

    def sample(self, predict, noise, cond, num_steps=3, generator=None):
        xs, ts = [noise], []
        x = noise
        for i in range(num_steps):
            t = torch.full((x.shape[0],), 1.0 - i / num_steps)
            with torch.no_grad():
                v = predict(x, t, cond)
            x = x + v * (-1.0 / num_steps) + self.s * torch.randn(x.shape, generator=generator)
            xs.append(x)
            ts.append(t)
        return Trajectory(latents=xs, timesteps=ts)

    def replay_log_probs(self, predict, traj, cond):
        lps = []
        for i, t in enumerate(traj.timesteps):
            x, nxt = traj.latents[i], traj.latents[i + 1]
            mean = x + predict(x, t, cond) * (-1.0 / len(traj.timesteps))
            lps.append((-0.5 * ((nxt - mean) / self.s) ** 2).flatten(1).sum(1))
        return torch.stack(lps, 1)


def test_one_engine_flow_matching_then_flowgrpo_with_export():
    """The landing check: flow-matching step, weight export, FlowGRPO-style step with a dummy reward."""
    from diffusers import WanTransformer3DModel

    eng = DiffusersEngine(tm.tiny_wan(), EngineConfig(lr=1e-3), sampler=GaussianEulerSampler())
    eng.initialize()
    x0, _, cond = tm.wan_batch()
    fm = eng.train_batch(
        {"latents": x0, "conditioning": cond},
        objective_loss(FlowMatchingObjective(), torch.Generator().manual_seed(0)),
    )
    assert fm["loss"] > 0

    # weight export in between: full tensors with diffusers names load into a stock model, identical output
    tensors, peft_cfg = eng.get_per_tensor_param()
    assert peft_cfg is None
    stock = WanTransformer3DModel(**tm.WAN_CONFIG)
    missing = stock.load_state_dict(dict(tensors), strict=False)
    assert not missing.missing_keys
    t = torch.rand(2)
    with torch.no_grad():
        torch.testing.assert_close(
            eng.module.predict(x0, t, cond),
            stock(
                hidden_states=x0,
                timestep=t * 1000,
                encoder_hidden_states=cond["encoder_hidden_states"],
                return_dict=False,
            )[0],
        )

    # FlowGRPO-style step: rollout, dummy reward -> advantage, recomputed log-probs, policy-gradient loss
    traj = eng.sampler.sample(
        eng.module.predict, torch.randn_like(x0), cond, generator=torch.Generator().manual_seed(1)
    )
    reward = torch.tensor([1.0, -1.0])
    adv = reward - reward.mean()
    before = [p.detach().clone() for p in eng.module.parameters()]

    def pg_loss(outputs, batch):
        lp = eng.compute_log_probs(batch["trajectory"], batch["conditioning"])
        return -(lp.sum(1) * batch["advantage"]).mean() * 1e-3, {"reward": float(reward.mean())}

    out = eng.train_batch({"trajectory": traj, "conditioning": cond, "advantage": adv}, pg_loss)
    assert out["metrics"]["grad_norm"] > 0
    assert any(not torch.equal(b, p) for b, p in zip(before, eng.module.parameters()))


class _RecordingSampler:
    """A sampler that only records where its inputs are."""

    def __init__(self):
        self.seen = {}

    def sample(self, predict, noise, conditioning, **kwargs):
        self.seen = {"noise": noise, "conditioning": conditioning, "kwargs": kwargs}
        return "sampled"


def test_sample_with_moves_the_negative_conditioning_with_the_rest_of_the_batch():
    """The negative branch of classifier-free guidance is read from a file on the host; the sampler concatenates it with
    the positive conditioning, so it must be on the engine's device too. The engine runs on the meta device here, which a
    CPU tensor is not on."""
    eng = build()
    eng.config.device = "meta"
    x0, _, cond = tm.wan_batch(batch_size=1)
    negative = {"encoder_hidden_states": torch.zeros_like(cond["encoder_hidden_states"]), "note": "text"}
    sampler = _RecordingSampler()
    assert eng.sample_with(sampler, x0, cond, negative_conditioning=negative, guidance_scale=4.0) == "sampled"
    seen = sampler.seen
    assert seen["noise"].device.type == "meta"
    assert seen["conditioning"]["encoder_hidden_states"].device.type == "meta"
    moved = seen["kwargs"]["negative_conditioning"]
    assert moved["encoder_hidden_states"].device.type == "meta" and moved["note"] == "text"
    assert seen["kwargs"]["guidance_scale"] == 4.0
    eng.sample_with(sampler, x0, cond)  # no negative branch: none is passed on
    assert "negative_conditioning" not in sampler.seen["kwargs"]


def test_compute_log_probs_needs_sampler():
    with pytest.raises(NotImplementedError, match="Sampler"):
        build().compute_log_probs(Trajectory(latents=[], timesteps=[]), {})


def test_offload_roundtrip_and_grad_rule():
    eng = build()
    run_loop(eng, 2)
    eng.to("meta") if False else None  # CPU-only run: device moves are exercised on GPU in the platform PRs
    before = [p.detach().clone() for p in eng.module.parameters()]
    eng.to("cpu")
    eng.to("cpu", model=False, optimizer=True, grad=False)
    assert all(torch.equal(b, p) for b, p in zip(before, eng.module.parameters()))
    assert not eng.is_param_offload_enabled  # config.device is cpu, so cpu is not an offload
    with pytest.raises(ValueError, match="together with the model"):
        eng.to("cpu", model=False, grad=True)


def test_nonfinite_grad_skips_update():
    eng = build()
    x0, _, cond = tm.wan_batch()
    eng.optimizer_zero_grad()
    before = [p.detach().clone() for p in eng.module.parameters()]
    eng.forward_backward_batch(
        {"latents": x0, "conditioning": cond},
        objective_loss(FlowMatchingObjective(), torch.Generator().manual_seed(0)),
    )
    next(eng.module.parameters()).grad.fill_(float("nan"))
    gn = eng.optimizer_step()
    assert gn != gn
    assert all(torch.equal(b, p) for b, p in zip(before, eng.module.parameters()))


def test_nonfinite_grad_raises_when_the_skip_is_off():
    eng = build()
    eng.config.skip_nonfinite_grad = False
    x0, _, cond = tm.wan_batch()
    eng.optimizer_zero_grad()
    before = [p.detach().clone() for p in eng.module.parameters()]
    eng.forward_backward_batch(
        {"latents": x0, "conditioning": cond},
        objective_loss(FlowMatchingObjective(), torch.Generator().manual_seed(0)),
    )
    next(eng.module.parameters()).grad.fill_(float("nan"))
    with pytest.raises(FloatingPointError, match="non-finite gradient norm"):
        eng.optimizer_step()
    assert all(torch.equal(b, p) for b, p in zip(before, eng.module.parameters()))  # no update
    assert eng.global_step == 0


def test_fp32_master_weights_learn_at_small_lr_with_autocast():
    """bf16 parameters round a 1e-5 AdamW update away; fp32 masters + bf16 autocast do not."""

    def trained_delta(master_fp32):
        model = tm.tiny_wan()
        model = model.to(torch.float32 if master_fp32 else torch.bfloat16)
        model.blocks[0].attn1.to_q.weight.data.fill_(1.0)  # bf16 resolution at 1.0 is 2**-7
        cfg = EngineConfig(lr=1e-5, autocast_dtype=torch.bfloat16 if master_fp32 else None)
        eng = DiffusersEngine(model, cfg, extension_points=ExtensionPoints())
        eng.initialize()
        w0 = eng.module.blocks[0].attn1.to_q.weight.detach().clone()
        for i in range(3):
            eng.train_batch(
                make_batch(i), objective_loss(FlowMatchingObjective(), torch.Generator().manual_seed(i))
            )
        return (eng.module.blocks[0].attn1.to_q.weight.detach() - w0).abs().max().item()

    assert trained_delta(True) > 0
    assert trained_delta(False) == 0  # documents the failure mode the default avoids


def test_grad_accumulation_equals_one_big_step():
    obj = FlowMatchingObjective()

    def fixed_loss(outputs, batch):
        res = obj.compute_loss(outputs.model, batch, generator=torch.Generator().manual_seed(0))
        return res.loss, {}

    def grads(engine):
        return {n: p.grad.detach().clone() for n, p in engine.module.named_parameters() if p.grad is not None}

    a, b = build(lr=1e-3), build(lr=1e-3)
    batch = make_batch(0)
    a.optimizer_zero_grad()
    a.forward_backward_batch(batch, fixed_loss, loss_scale=1.0)
    grads_a = grads(a)
    a.optimizer_step()
    b.optimizer_zero_grad()
    for _ in range(2):  # two identical micro-batches, each scaled 1/2
        b.forward_backward_batch(batch, fixed_loss, loss_scale=0.5)
    grads_b = grads(b)
    b.optimizer_step()
    # the gradients themselves, before the step: Adam divides the scale out of every update whose gradient is well above
    # its epsilon and the clip rescales the rest, so the parameters after the step show a wrong loss scale only through
    # the elements with the tiniest gradients
    assert grads_a and grads_a.keys() == grads_b.keys()
    for n in grads_a:
        torch.testing.assert_close(grads_b[n], grads_a[n], rtol=1e-4, atol=1e-9)
    for pa, pb in zip(a.module.parameters(), b.module.parameters()):
        torch.testing.assert_close(pa, pb, rtol=1e-5, atol=1e-6)


def test_warmup_scheduler_resumes(tmp_path):
    out = str(tmp_path / "c")
    cfg = lambda: EngineConfig(lr=1e-3, warmup_steps=4, lr_scheduler="linear_warmup")  # noqa: E731

    def mk():
        e = DiffusersEngine(tm.tiny_wan(), cfg(), extension_points=ExtensionPoints())
        e.initialize()
        return e

    _, full = run_loop(mk(), 6)
    run_loop(mk(), 2, out=out, save_steps=2, resume=False)
    _, tail = run_loop(mk(), 6, out=out)
    assert [m["lr"] for m in tail] == [m["lr"] for m in full[2:]]
    assert full[0]["lr"] < full[3]["lr"]


def test_skipped_step_does_not_advance_schedule_or_count():
    eng = build()
    x0, _, cond = tm.wan_batch()
    eng.optimizer_zero_grad()
    eng.forward_backward_batch(
        {"latents": x0, "conditioning": cond},
        objective_loss(FlowMatchingObjective(), torch.Generator().manual_seed(0)),
    )
    next(eng.module.parameters()).grad.fill_(float("nan"))
    lr_before = eng.lr_scheduler.last_epoch
    eng.optimizer_step()
    eng.lr_scheduler_step()
    assert eng.global_step == 0 and eng.lr_scheduler.last_epoch == lr_before


def test_lora_applied_between_build_hook_groups():
    seen = {}

    def hook(name, order):
        class H:
            def applies(self, m, c):
                return True

            def apply(self, m, c):
                seen[name] = type(m).__name__
                return m

        h = H()
        h.name, h.order = name, order
        return h

    ext = ExtensionPoints()
    for n, o in (("quant", 200), ("fsdp", 400)):
        ext.add_model_build_hook(hook(n, o))
    eng = DiffusersEngine(tm.tiny_wan(), EngineConfig(lora=LoraConfig(rank=2)), extension_points=ext)
    eng.initialize()
    assert seen == {
        "quant": "TinyWan",
        "fsdp": "PeftModel",
    }  # swap sees the plain model, wrapping the PEFT one


def test_final_checkpoint_and_pretrained_written(tmp_path):
    out = str(tmp_path / "c")
    run_loop(build(), 5, out=out, save_steps=2, resume=False)
    assert latest_checkpoint(out).endswith("step_5")  # 5 is not a multiple of 2
    assert os.path.exists(os.path.join(out, "final", "config.json"))


def test_loop_does_not_displace_foreign_provider():
    class Foreign:
        name = "data"

        def state_dict(self):
            return {}

        def load_state_dict(self, s):
            pass

    ext = ExtensionPoints()
    foreign = Foreign()
    ext.add_state_provider(foreign)
    TrainerLoop(
        build(ext=ext), FlowMatchingObjective(), CallableSource(make_batch), steps=1, extension_points=ext
    )
    assert ext.state_providers["data"] is foreign


def _flags(eng):
    return {(g["fused"], g["foreach"]) for g in eng.optimizer.param_groups}


@pytest.mark.parametrize(
    "saved,loaded,flags",
    [("torch", "local_shard", (True, None)), ("local_shard", "torch", (None, None))],
    ids=["torch->local_shard", "local_shard->torch"],
)
def test_optimizer_impl_is_honoured_after_resume(tmp_path, saved, loaded, flags):
    """``Optimizer.load_state_dict`` replaces the param groups with the saved ones; the configured impl must win."""
    out = str(tmp_path / "ckpt")
    run_loop(build(impl=saved), 4, out=out, save_steps=4, resume=False)
    eng = build(impl=loaded)
    assert _flags(eng) == {flags}
    loop, tail = run_loop(eng, 8, out=out, save_steps=0, resume=True)
    assert loop.step == 8 and len(tail) == 4
    assert _flags(eng) == {flags}
    assert type(eng.optimizer).__name__ == ("LocalShardAdamW" if loaded == "local_shard" else "AdamW")


@pytest.mark.parametrize("saved,loaded", [("torch", "local_shard"), ("local_shard", "torch")])
def test_cross_impl_resume_is_close_to_staying_in_one_impl(tmp_path, saved, loaded):
    """The Adam state is interchangeable between the impls: after a cross-impl resume the losses stay within fused
    versus foreach rounding (about 1e-8 per step) of a run that never switched."""
    out = str(tmp_path / "ckpt")
    run_loop(build(impl=saved), 4, out=out, save_steps=4, resume=False)
    _, tail = run_loop(build(impl=loaded), 8, out=out, save_steps=0, resume=True)
    _, stay = run_loop(build(impl=saved), 8, out=None, save_steps=0, resume=False)
    for a, b in zip(tail, stay[4:]):
        assert a["loss"] == pytest.approx(b["loss"], rel=1e-4)


# ---- fused qkv (primus_diffusion_wan.fused_qkv): save_pretrained writes stock names, resume needs the same value ----
def build_fused(fused=True, seed=0, lr=3e-3, ext=None):
    model = tm.tiny_wan(seed)
    if fused:
        model.fuse_qkv_for_training()
    eng = DiffusersEngine(model, EngineConfig(lr=lr), extension_points=ext or ExtensionPoints())
    eng.initialize()
    return eng


@pytest.mark.parametrize("dtype", [None, torch.bfloat16], ids=["no_dtype", "bf16"])
def test_fused_full_checkpoint_loads_in_stock_diffusers(tmp_path, dtype):
    """Even without a dtype cast and without sharding (the branch that would call the model's own save) the files carry
    the stock names."""
    from diffusers import WanTransformer3DModel

    eng = build_fused()
    run_loop(eng, 3)
    eng.save_pretrained(str(tmp_path), dtype=dtype)
    stock = WanTransformer3DModel.from_pretrained(tmp_path, torch_dtype=dtype or torch.float32)
    state = stock.state_dict()
    assert not any("to_qkv" in k or "to_kv" in k for k in state)
    live = eng.module.stock_state_dict(eng.module.state_dict())
    assert set(state) == set(live)
    for k, v in live.items():
        assert torch.equal(state[k], v.to(dtype or torch.float32)), k
    assert (tmp_path / "primus_wan.json").exists()


def test_fused_save_pretrained_does_not_depend_on_the_models_own_save(tmp_path):
    """The engine always writes through an unfused meta copy for a fused model: a model whose ``save_pretrained`` is the
    stock one (fused-unaware) must still produce stock names."""
    from diffusers import WanTransformer3DModel

    class RawSave(tm.TinyWan):
        def save_pretrained(self, save_directory, *args, **kwargs):
            return WanTransformer3DModel.save_pretrained(self, save_directory, *args, **kwargs)

    torch.manual_seed(0)
    model = RawSave(**tm.WAN_CONFIG)
    model.fuse_qkv_for_training()
    eng = DiffusersEngine(model, EngineConfig(lr=3e-3), extension_points=ExtensionPoints())
    eng.initialize()
    eng.save_pretrained(str(tmp_path))
    from safetensors.torch import load_file

    files = sorted(tmp_path.glob("*.safetensors"))
    saved = {k: v for f in files for k, v in load_file(str(f)).items()}
    live = eng.module.stock_state_dict(eng.module.state_dict())
    assert set(saved) == set(live) and not any("to_qkv" in k or "to_kv" in k for k in saved)  # names on disk
    assert all(torch.equal(saved[k], live[k]) for k in live)


def test_fused_resume_matches_uninterrupted_and_mismatch_is_refused(tmp_path):
    def loop(eng, steps, out=None, save_steps=0, resume=True):
        return run_loop(eng, steps, out=out, save_steps=save_steps, resume=resume)

    _, full = loop(build_fused(), 6)
    out = str(tmp_path / "ckpt")
    loop(build_fused(), 3, out=out, save_steps=3, resume=False)
    _, tail = loop(build_fused(), 6, out=out, resume=True)
    assert [m["loss"] for m in tail] == [m["loss"] for m in full[3:]]  # fused -> fused: bit-exact on CPU
    with pytest.raises(ValueError, match="fused_qkv=true, this run has false"):
        loop(build_fused(fused=False), 6, out=out, resume=True)
    out2 = str(tmp_path / "plain")
    loop(build_fused(fused=False), 3, out=out2, save_steps=3, resume=False)
    with pytest.raises(ValueError, match="fused_qkv=false, this run has true"):
        loop(build_fused(), 6, out=out2, resume=True)


def test_an_rl_sampler_refuses_the_forward_switch_instead_of_ignoring_it(fresh_options):
    """``fprop_switch_step`` is a step callback of the trainer loop; an engine built with ``sampler=`` (an RL driver) does not run it."""
    fresh_options.load({"primus_diffusion_precision": {"fprop_switch_step": 3}})
    eng = DiffusersEngine(tm.tiny_wan(), EngineConfig(lr=1e-3), sampler=object())
    with pytest.raises(ValueError, match=r"fprop_switch_step is refused with an RL sampler.*trainer loop"):
        eng.initialize()
    fresh_options.load({"primus_diffusion_precision": {"fprop_switch_step": 0}})
    DiffusersEngine(
        tm.tiny_wan(), EngineConfig(lr=1e-3), sampler=object()
    ).initialize()  # the key off: the plain RL engine
