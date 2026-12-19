###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Pipeline parallelism of the Nucleus-Image MoE, single process: the stage glue against the stock forward (bit for bit,
with and without the text mask), the stage trim, the per-micro-batch ``stage_kwargs`` hook, the expert FSDP on a dense-only
stage and the EP x PP refusals. The multi-process cases are ``test_ppep_cpu.py``."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from diffusers import NucleusMoEImageTransformer2DModel  # noqa: E402

from primus.backends.diffusion.diffusers.distributed import ep  # noqa: E402
from primus.backends.diffusion.diffusers.distributed.pp import (  # noqa: E402
    split_blocks,
    trim_to_stage,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_worker,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def _model(seed=0):
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer,
    )

    return PrimusNucleusMoEImageTransformer.load({"arch": dict(ep_worker.ARCH), "seed": seed}).eval()


def _inputs(mask=False, batch=2, seed=1):
    b = ep_worker._batch(seed, bsz=batch)
    latents, cond = b["latents"], dict(b["conditioning"])
    sigma = torch.rand(batch, generator=torch.Generator().manual_seed(seed))
    if mask:  # right-padded text: the last two tokens of sample 1 are padding
        m = torch.ones(batch, cond["encoder_hidden_states"].shape[1], dtype=torch.bool)
        m[-1, -2:] = False
        cond["encoder_hidden_states_mask"] = m
    return latents, sigma, cond


def _stock(model, latents, sigma, cond):
    return NucleusMoEImageTransformer2DModel.forward(
        model,
        hidden_states=latents,
        timestep=sigma,
        encoder_hidden_states=cond["encoder_hidden_states"],
        encoder_hidden_states_mask=cond.get("encoder_hidden_states_mask"),
        img_shapes=cond["img_shapes"],
        return_dict=False,
    )[0]


def _composed(model, latents, sigma, cond, pp):
    plan = model.pp_plan()
    carry = plan.first_args(model, latents, sigma, cond)
    extra = plan.stage_kwargs(
        model, latents, sigma, cond
    )  # what every stage computes from its own micro-batch
    for k, ids in enumerate(split_blocks(len(model.transformer_blocks), pp)):
        carry = plan.forward(
            model,
            [model.transformer_blocks[i] for i in ids],
            carry,
            tuple(latents.shape),
            k == 0,
            k == pp - 1,
            **extra,
        )
        assert isinstance(carry, tuple) == (
            k < pp - 1
        )  # a non-last stage returns the carry, the last the prediction
    return carry


@pytest.mark.parametrize("mask", [False, True], ids=["no_mask", "text_mask"])
@pytest.mark.parametrize("pp", [1, 2, 3, 4])
def test_composed_stage_forwards_equal_the_stock_forward_bit_for_bit(pp, mask):
    """The guard of the mirrored glue: any diffusers change to the Nucleus preamble / epilogue fails here."""
    model = _model()
    latents, sigma, cond = _inputs(mask)
    with torch.no_grad():
        want = _stock(model, latents, sigma, cond)
        got = _composed(model, latents, sigma, cond, pp)
    assert got.shape == want.shape and got.dtype == want.dtype
    assert torch.equal(got, want)


def test_the_glue_covers_the_primus_predict_path():
    model = _model()
    latents, sigma, cond = _inputs(mask=True)
    with torch.no_grad():
        assert torch.equal(_composed(model, latents, sigma, cond, 2), model.predict(latents, sigma, cond))


def test_gradients_through_the_composed_stages_equal_the_stock_ones():
    model, ref = _model(), _model()
    latents, sigma, cond = _inputs(mask=True)
    target = torch.randn_like(_stock(ref, latents, sigma, cond).detach())
    torch.nn.functional.mse_loss(_stock(ref, latents, sigma, cond), target).backward()
    torch.nn.functional.mse_loss(_composed(model, latents, sigma, cond, 4), target).backward()
    n_checked = 0
    for (n, p), (_, q) in zip(model.named_parameters(), ref.named_parameters()):
        assert (p.grad is None) == (q.grad is None), n
        if q.grad is not None:
            assert torch.equal(p.grad, q.grad), n
            n_checked += 1
    assert n_checked > 20


def test_the_rotary_inputs_are_needed_on_a_later_stage():
    """Without ``stage_kwargs`` a later stage cannot rebuild the rotary table (the packed shape does not give H and W)."""
    model = _model()
    latents, sigma, cond = _inputs()
    plan = model.pp_plan()
    carry = plan.first_args(model, latents, sigma, cond)
    carry = plan.forward(
        model,
        [model.transformer_blocks[0]],
        carry,
        tuple(latents.shape),
        True,
        False,
        **plan.stage_kwargs(model, latents, sigma, cond),
    )
    with pytest.raises(TypeError):
        plan.forward(model, [model.transformer_blocks[1]], carry, tuple(latents.shape), False, True)


class _CountingRope(torch.nn.Module):
    """A stand-in of the diffusers rotary module that counts its calls and returns fresh tensors each time."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, video_fhw, device=None, max_txt_seq_len=None):
        self.calls += 1
        return torch.zeros(2), torch.zeros(3)


def test_the_rotary_tables_are_built_once_per_image_shapes_text_length_and_device():
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        _rotary_for,
    )

    rope = _CountingRope()
    shapes = [[(1, 4, 4)], [(1, 4, 4)]]
    first = _rotary_for(rope, shapes, 7, torch.device("cpu"))
    assert rope.calls == 1
    again = _rotary_for(
        rope, [[(1, 4, 4)], [(1, 4, 4)]], 7, torch.device("cpu")
    )  # equal, not identical, shapes
    assert rope.calls == 1 and again[0] is first[0] and again[1] is first[1]
    for args in ([[(1, 4, 8)]], 7, "cpu"), (shapes, 8, "cpu"), (shapes, 7, "meta"):
        calls = rope.calls
        _rotary_for(rope, args[0], args[1], torch.device(args[2]))
        assert rope.calls == calls + 1, args  # each of the three inputs is part of the key
    assert _rotary_for(_CountingRope(), shapes, 7, torch.device("cpu")) is not first  # one cache per module


class _Recording(torch.Tensor):
    """A tensor that records the streams it is told about (``record_stream`` needs a CUDA tensor, which a CPU test does not have)."""

    streams = None

    def record_stream(self, stream):
        type(self).streams.append(stream)


class _FakeStream:
    def __init__(self, name):
        self.name = name
        self.waited = []

    def wait_event(self, event):
        self.waited.append(event)


class _FakeEvent:
    stream = None

    def record(self, stream):
        self.stream = stream


class _FakeCuda:
    """The part of ``torch.cuda`` that ``_rotary_for`` uses: a settable current stream and events that remember their stream."""

    def __init__(self):
        self.current = _FakeStream("a")
        self.events = []

    def current_stream(self, device):
        return self.current

    def Event(self):
        self.events.append(_FakeEvent())
        return self.events[-1]


class _RecordingRope(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, video_fhw, device=None, max_txt_seq_len=None):
        self.calls += 1
        return torch.zeros(2).as_subclass(_Recording), (torch.zeros(3).as_subclass(_Recording),)


def test_the_cached_rotary_tables_are_ordered_after_their_build_from_every_stream(monkeypatch):
    """CPU-only check of the event and stream bookkeeping with a fake ``torch.cuda`` (the real wait is for a GPU launch to show)."""
    from primus.backends.diffusion.diffusers.models.nucleus_image import model as nm

    fake = _FakeCuda()
    monkeypatch.setattr(nm, "_cuda_for", lambda device: fake)
    _Recording.streams = []
    rope = _RecordingRope()
    producer, other = fake.current, _FakeStream("b")
    cpu = torch.device("cpu")
    first = nm._rotary_for(rope, [(1, 4, 4)], 7, cpu)
    assert rope.calls == 1 and len(fake.events) == 1 and fake.events[0].stream is producer
    assert producer.waited == [] and _Recording.streams == []  # a miss waits for nothing and records nothing
    again = nm._rotary_for(rope, [(1, 4, 4)], 7, cpu)
    assert again is first and producer.waited == [
        fake.events[0]
    ]  # a hit on the producing stream: ordered, no allocator call
    assert _Recording.streams == []
    fake.current = other
    again = nm._rotary_for(rope, [(1, 4, 4)], 7, cpu)
    assert (
        again is first and rope.calls == 1 and other.waited == [fake.events[0]]
    )  # the other stream waits for the same event
    assert _Recording.streams == [
        other,
        other,
    ]  # and every table tensor, nested ones included, is recorded on it
    nm._rotary_for(
        rope, [(1, 4, 8)], 7, cpu
    )  # a new key is a new build with its own event, recorded on the current stream
    assert rope.calls == 2 and len(fake.events) == 2 and fake.events[1].stream is other


def test_off_an_accelerator_the_rotary_cache_touches_no_stream(monkeypatch):
    from primus.backends.diffusion.diffusers.models.nucleus_image import model as nm

    assert nm._cuda_for(torch.device("cpu")) is None and nm._cuda_for(torch.device("meta")) is None
    rope = _CountingRope()
    nm._rotary_for(rope, [(1, 4, 4)], 7, torch.device("cpu"))
    nm._rotary_for(rope, [(1, 4, 4)], 7, torch.device("cpu"))
    assert rope.calls == 1


def test_the_rotary_cache_is_bounded_and_an_unhashable_input_takes_the_uncached_call():
    from primus.backends.diffusion.diffusers.models.nucleus_image import model as nm

    rope = _CountingRope()
    for n in range(nm._ROTARY_ENTRIES + 1):
        nm._rotary_for(rope, [(1, 4, 4 + n)], 7, torch.device("cpu"))
    assert rope.calls == nm._ROTARY_ENTRIES + 1
    nm._rotary_for(rope, [(1, 4, 4)], 7, torch.device("cpu"))  # the oldest entry was dropped
    assert rope.calls == nm._ROTARY_ENTRIES + 2
    calls = rope.calls
    nm._rotary_for(rope, {"a": 1}, 7, torch.device("cpu"))
    nm._rotary_for(rope, {"a": 1}, 7, torch.device("cpu"))
    assert rope.calls == calls + 2


@pytest.mark.parametrize("mask", [False, True], ids=["no_mask", "text_mask"])
def test_a_repeat_stage_forward_makes_no_device_scalar_and_still_equals_the_stock_forward(mask, monkeypatch):
    """The cost this removes: the stock rotary module calls ``torch.tensor(<int>, device=...)`` twice per call (a blocking
    host-to-device copy on an accelerator), and every stage calls it at the start of every micro-batch forward.
    """
    model = _model()
    latents, sigma, cond = _inputs(mask)
    with torch.no_grad():
        want = _stock(model, latents, sigma, cond)
    made = []
    real = torch.tensor

    def counting(*args, **kwargs):
        if kwargs.get("device") is not None:
            made.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "tensor", counting)
    with torch.no_grad():
        first = _composed(model, latents, sigma, cond, 2)
        built = len(made)
        second = _composed(model, latents, sigma, cond, 2)
    assert built >= 2, "the first micro-batch builds the tables (once for both stages)"
    assert len(made) == built, "a repeat micro-batch makes no device scalar"
    assert torch.equal(first, want) and torch.equal(second, want)


@pytest.mark.parametrize("pp_rank", [0, 1, 2, 3])
def test_trim_keeps_the_full_model_names_and_the_stage_owns_only_its_parts(pp_rank):
    names = set(_model().state_dict())
    model = _model()
    trim_to_stage(model, pp_rank, 4)
    stage = set(model.state_dict())
    assert stage <= names
    assert list(model.transformer_blocks) == [
        str(pp_rank)
    ]  # an nn.ModuleDict keyed by the original block index
    first, last = pp_rank == 0, pp_rank == 3
    for prefix, owned in [
        ("img_in", first),
        ("txt_norm", first),
        ("time_text_embed", first),
        ("proj_out", last),
    ]:
        assert any(n.startswith(prefix) for n in stage) == owned, prefix
    assert hasattr(model, "pos_embed")  # parameter-free: every stage keeps it
    union = set()
    for k in range(4):
        m = _model()
        trim_to_stage(m, k, 4)
        union |= set(m.state_dict())
    assert union == names


def test_fsdp_wrap_units_are_modules_on_a_stage():
    """On an nn.ModuleDict ``list(self.transformer_blocks)`` is the keys: ``fsdp_wrap_units()`` must not be."""
    model = _model()
    trim_to_stage(model, 1, 2)
    units = model.fsdp_wrap_units()
    assert len(units) == 2 and all(isinstance(u, torch.nn.Module) for u in units)
    assert all(u is b for u, b in zip(units, model.transformer_blocks.values()))
    assert all(
        isinstance(u, torch.nn.Module) for u in _model().fsdp_wrap_units()
    )  # the ModuleList path is unchanged


def test_a_stage_cannot_predict_on_its_own():
    model = _model()
    latents, sigma, cond = _inputs()
    trim_to_stage(model, 1, 2)
    with pytest.raises(RuntimeError, match="pipeline stage 1 of 2"):
        model.predict(latents, sigma, cond)


def test_the_stage_forward_passes_stage_kwargs_through_to_the_glue():
    """``trim_to_stage`` installs a forward that hands the per-micro-batch kwargs to ``plan.forward``."""
    model = _model()
    latents, sigma, cond = _inputs(mask=True)
    plan = model.pp_plan()
    extra = plan.stage_kwargs(model, latents, sigma, cond)
    assert set(extra) == {"img_shapes", "encoder_hidden_states_mask"}
    stages = []
    for k in range(2):
        m = _model()
        trim_to_stage(m, k, 2)
        stages.append(m)
    with torch.no_grad():
        carry = stages[0].forward(
            *plan.first_args(stages[0], latents, sigma, cond), shape=tuple(latents.shape), **extra
        )
        got = stages[1].forward(*carry, shape=tuple(latents.shape), **extra)
        want = _stock(_model(), latents, sigma, cond)
    assert torch.equal(got, want)


def test_the_engine_computes_the_stage_kwargs_from_the_micro_batch():
    from primus.backends.diffusion.diffusers.distributed.pp import PipelineEngine

    model = _model()
    latents, sigma, cond = _inputs(mask=True)
    micro = SimpleNamespace(xt=latents, sigma=sigma, batch={"conditioning": cond})
    got = PipelineEngine._stage_extra(SimpleNamespace(module=model), micro)
    assert got["img_shapes"] == cond["img_shapes"]
    assert got["encoder_hidden_states_mask"] is cond["encoder_hidden_states_mask"]
    wan = tm.tiny_wan()
    assert wan.pp_plan().stage_kwargs is None  # Wan sets none: its stages take only the latent shape
    assert (
        PipelineEngine._stage_extra(
            SimpleNamespace(module=wan), SimpleNamespace(xt=latents, sigma=sigma, batch={"conditioning": {}})
        )
        == {}
    )


def test_split_gives_a_dense_only_stage_at_pp4():
    """Block 0 is dense under ``leave_first_block_dense``: at one block per stage, stage 0 has no MoE layer."""
    per_stage = []
    for k in range(4):
        m = _model()
        trim_to_stage(m, k, 4)
        per_stage.append(len(m.ep_plan()))
    assert per_stage == [0, 1, 1, 1]


def test_the_expert_fsdp_skips_a_dense_only_stage_under_pp_and_raises_without_pp():
    dense_only = _model()
    trim_to_stage(dense_only, 0, 4)
    under_pp = SimpleNamespace(dims=SimpleNamespace(pp=4), ep_shard_mesh=None, dp_size=2)
    assert ep.apply_expert_fsdp(dense_only, under_pp) is dense_only  # nothing to wrap, and no mesh is touched
    without_pp = SimpleNamespace(dims=SimpleNamespace(pp=1), ep_shard_mesh=None, dp_size=2)
    with pytest.raises(RuntimeError, match="found no expert-parallel experts"):
        ep.apply_expert_fsdp(_model(), without_pp)
    stage_with_moe = _model()
    trim_to_stage(stage_with_moe, 1, 4)  # a MoE stage that was never EP-wrapped is still an error under PP
    with pytest.raises(RuntimeError, match="found no expert-parallel experts"):
        ep.apply_expert_fsdp(stage_with_moe, under_pp)


# ---------------------------------------------------------------- registry and validators


def test_nucleus_declares_ep_and_pp_and_the_other_models_do_not_gain_either():
    from primus.backends.diffusion.diffusers import registry
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer,
    )

    registry.validate_requests(PrimusNucleusMoEImageTransformer, {"ep": 2, "pp": 2})
    with pytest.raises(registry.RegistryError, match="tp"):
        registry.validate_requests(PrimusNucleusMoEImageTransformer, {"tp": 2})
    assert PrimusNucleusMoEImageTransformer.capabilities.pp is True


def _validate(**kw):
    base = dict(ep=2, sharding="zero3", dp_replicate=1, cp=1, lora=False, quantized=False)
    base.update(kw)
    ep.validate_ep(**base)


def test_validate_ep_accepts_pp_with_expert_choice(fresh_options):
    from primus.backends.diffusion.diffusers import components, options

    components.load_all()
    options.load({})
    options.validate()
    _validate(pp=2, world_size=4)
    _validate(pp=4, world_size=2)
    with pytest.raises(
        ValueError, match="folded rank count .* = 4"
    ):  # pp2 x dp4: ep 8 does not divide the fold
        _validate(ep=8, pp=2, world_size=4)
    _validate(ep=4, pp=2, world_size=4)
    with pytest.raises(ValueError, match="tensor parallelism"):
        _validate(pp=2, tp=2)


@pytest.mark.parametrize("ep_size", [1, 2])
def test_token_choice_with_pp_is_accepted_but_not_with_detailed_metrics(fresh_options, ep_size):
    """Token choice with pipeline parallelism is accepted; the per-layer metric keys of ``detailed`` would collide across stages."""
    from primus.backends.diffusion.diffusers import components, options

    components.load_all()
    options.load({"primus_diffusion_moe": {"router": "token_choice"}})
    options.validate()
    _validate(ep=ep_size, pp=2)
    _validate(ep=ep_size, pp=1)
    options.load({"primus_diffusion_moe": {"router": "token_choice", "metrics": "brief"}})
    _validate(ep=ep_size, pp=2)
    options.load({"primus_diffusion_moe": {"router": "token_choice", "metrics": "detailed"}})
    with pytest.raises(
        ValueError, match=r"metrics: detailed is refused with pipeline parallelism.*pp_size 2"
    ):
        _validate(ep=ep_size, pp=2)
    _validate(ep=ep_size, pp=1)  # detailed without PP stays allowed


# ---------------------------------------------------------------- the example pair


def test_the_pp_x_ep_example_pair_differs_only_in_the_pipeline_and_resolves_to_the_documented_layouts():
    from pathlib import Path

    import yaml

    from primus.backends.diffusion.diffusers.distributed.mesh import resolve_dims

    root = Path(__file__).resolve().parents[6] / "examples/diffusion/configs/MI355X"

    def overrides(name):
        modules = yaml.safe_load((root / name).read_text())["modules"]
        return modules["pre_trainer"]["overrides"]

    pp = overrides("nucleus_moe_reduced_diffusers-pp2_ep2_dp2_m2.yaml")
    ref = overrides("nucleus_moe_reduced_diffusers-ref_ep2_dp2_m2.yaml")
    assert pp["parallelism"] == {"sp_size": 1, "pp_size": 2, "ep_size": 2}
    assert ref["parallelism"] == {"sp_size": 1, "ep_size": 2}
    # the same build: the pipeline build seeds every module by name, the default build without a pipeline does not (the
    # weights of the two runs would differ outside the experts), so the reference asks for the meta build too
    assert pp["primus_diffusion_pp"] == {"schedule": "1f1b", "build": "meta"}
    assert ref["primus_diffusion_pp"] == {"build": "meta"}
    strip = lambda o: {  # noqa: E731
        k: v
        for k, v in o.items()
        if k not in ("parallelism", "primus_diffusion_pp") and not (k == "training" and "output_dir" in v)
    }
    assert strip(pp) == strip(ref)  # the data, seed, precision and policy are the same
    assert (
        pp["training"]["gradient_accumulation_steps"] == ref["training"]["gradient_accumulation_steps"] == 2
    )
    assert pp["primus_diffusion_moe"]["router_dtype"] == "model"
    dims = resolve_dims(4, pp=2, ep=2)  # 4 GPUs: two stages of two ranks, ep_shard 1
    assert (dims.dp_size, dims.stage_size, dims.ep_fold_size) == (2, 2, 2)
    assert resolve_dims(2, ep=2).dp_size == dims.dp_size  # the reference: the same data-parallel size


def test_the_pp_x_ep_examples_pass_the_ep_and_pp_refusals_at_setup(fresh_options, monkeypatch):
    """The example pair through ``DiffusersArgBuilder`` and the trainer's setup-time checks, on the world each one is launched on."""
    import re
    from pathlib import Path

    import yaml

    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer,
    )
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    root = Path(__file__).resolve().parents[6]
    preset = yaml.safe_load(
        (root / "primus/configs/models/diffusion/nucleus_moe_reduced_diffusers.yaml").read_text()
    )["model"]

    def res(o):
        if isinstance(o, str):
            return re.sub(r"\$\{[A-Z_0-9]+:([^}]*)\}", r"\1", o)
        if isinstance(o, dict):
            return {k: res(v) for k, v in o.items()}
        return o

    builds = {}
    for name, world, pp in [("pp2_ep2_dp2_m2", 4, 2), ("ref_ep2_dp2_m2", 2, 1)]:
        path = root / f"examples/diffusion/configs/MI355X/nucleus_moe_reduced_diffusers-{name}.yaml"
        ov = res(yaml.safe_load(path.read_text())["modules"]["pre_trainer"]["overrides"])
        for k in ("steps", "gradient_accumulation_steps", "save_steps", "seed"):
            ov["training"][k] = int(ov["training"][k])
        builder = DiffusersArgBuilder()
        builder.update({**ov, "model": preset})
        args = builder.finalize()
        components.load_all()
        options.validate()
        monkeypatch.setenv("WORLD_SIZE", str(world))
        trainer = DiffusersTrainer.__new__(DiffusersTrainer)
        trainer._validate_ep(args)
        trainer._validate_pp(
            args
        )  # at pp_size 1 this is where ``build: meta`` is checked against the rest of the config
        DiffusersTrainer._validate_run_options(args)
        assert args.sections["parallelism"].get("pp_size", 1) == pp
        trainer.pmesh = SimpleNamespace(dims=SimpleNamespace(pp=pp))
        trainer.registration = SimpleNamespace(primus_cls=PrimusNucleusMoEImageTransformer)
        builds[name] = trainer._meta_build_mode()
    assert builds == {
        "pp2_ep2_dp2_m2": "meta",
        "ref_ep2_dp2_m2": "meta",
    }  # both runs start from the same weights
