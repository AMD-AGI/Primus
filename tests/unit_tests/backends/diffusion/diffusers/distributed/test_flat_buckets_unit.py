###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``sharding: zero1_flat`` without spawning: the bucket planner, the option rules, the hook wiring and the
manager on a one-rank gloo group (layout, gradient copy-in, accumulation, unused parameters, the all-gather
wait)."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

import torch.distributed as dist  # noqa: E402

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ddp,
    flat_buckets,
    fsdp,
)
from primus.backends.diffusion.diffusers.distributed.flat_buckets import (  # noqa: E402
    ParamSpec,
    apply_flat,
    ensure_optimizer_state,
    flat_of,
    plan_buckets,
)
from primus.backends.diffusion.diffusers.perf import policy as pp  # noqa: E402

P = ParamSpec


@pytest.fixture(autouse=True)
def _declared(fresh_options):
    components.load_all()
    yield


def _load(**parallel):
    options.load({"primus_diffusion_parallel": parallel} if parallel else {})
    options.validate()


# ------------------------------------------------------------------------------------------------ planner
def _specs():
    specs = [P("x.w", 100, "module:x"), P("x.b", 7, "module:x")]
    for u in range(3):
        specs += [P(f"blocks.{u}.a", 1000, f"unit:{u}"), P(f"blocks.{u}.b", 30, f"unit:{u}")]
    return specs + [P("proj.w", 200, "module:proj")]


def test_the_planner_covers_every_parameter_once_aligned_and_padded_to_the_group_size():
    plans = plan_buckets(_specs(), dp=4, cap_elems=2200)
    names = [n for pl in plans for n, _o, _k in pl.members]
    assert sorted(names) == sorted(s.name for s in _specs())
    for pl in plans:
        assert pl.padded % (4 * flat_buckets.PARAM_ALIGN) == 0 and pl.shard * 4 == pl.padded
        offsets = [(o, k) for _n, o, k in pl.members]
        assert all(o % flat_buckets.PARAM_ALIGN == 0 for o, _k in offsets)
        assert all(offsets[i][0] + offsets[i][1] <= offsets[i + 1][0] for i in range(len(offsets) - 1))
        assert offsets[-1][0] + offsets[-1][1] <= pl.padded


def test_bucket_zero_holds_the_last_forward_parameters_and_a_unit_is_never_split():
    plans = plan_buckets(_specs(), dp=4, cap_elems=2200)
    assert plans[0].members[-1][0] == "proj.w" and plans[-1].members[0][0] == "x.w"
    for u in range(3):
        where = {i for i, pl in enumerate(plans) for n, _o, _k in pl.members if n.startswith(f"blocks.{u}.")}
        assert len(where) == 1


def test_a_run_larger_than_the_cap_is_a_bucket_of_its_own_and_one_rank_is_one_shard():
    big = plan_buckets([P("a", 10, "g1"), P("b", 5000, "g2"), P("c", 10, "g3")], dp=2, cap_elems=100)
    assert [[n for n, _o, _k in pl.members] for pl in big] == [["c"], ["b"], ["a"]]
    one = plan_buckets(_specs(), dp=1, cap_elems=10**9)
    assert len(one) == 1 and one[0].shard == one[0].padded


@pytest.mark.parametrize("bad", [0, -1.0])
def test_a_non_positive_bucket_size_is_refused(bad):
    _load(sharding="zero1_flat", flat_bucket_size_mb=bad)
    with pytest.raises(ValueError, match="flat_bucket_size_mb"):
        flat_buckets.bucket_mb_from_options()


# ------------------------------------------------------------------------------------------- option rules
PMESH = SimpleNamespace(fsdp_mesh="m", mesh="m", dims=SimpleNamespace(cp=1, dp_replicate=1))


@pytest.mark.parametrize(
    "sharding,applies",
    [
        ("zero3", (True, False, False)),
        ("zero2", (True, False, False)),
        ("zero1", (False, True, False)),
        ("ddp", (False, True, False)),
        ("zero1_flat", (False, False, True)),
    ],
)
def test_zero1_flat_and_the_other_wrapping_hooks_are_mutually_exclusive(monkeypatch, sharding, applies):
    for module in (fsdp, ddp, flat_buckets):
        monkeypatch.setattr(module, "get_parallel_mesh", lambda: PMESH)
    _load(sharding=sharding)
    assert ddp.sharding_from_options() == sharding
    got = (
        fsdp.FsdpBuildHook().applies(None, None),
        ddp.DdpBuildHook().applies(None, None),
        flat_buckets.FlatBuildHook().applies(None, None),
    )
    assert got == applies
    assert flat_buckets.FlatBuildHook.order == fsdp.FsdpBuildHook.order == ddp.DdpBuildHook.order == 400


def test_a_single_process_applies_no_flat_hook():
    _load(sharding="zero1_flat")
    assert flat_buckets.FlatBuildHook().applies(None, None) is False


def _validate(world=2, dp_replicate=1, cp=1, async_checkpoint=False):
    ddp.validate_sharding("zero1_flat", world, dp_replicate, cp, async_checkpoint)


def test_zero1_flat_accepts_its_own_options_an_async_checkpoint_and_compile():
    options.load(
        {
            "primus_diffusion_parallel": {
                "sharding": "zero1_flat",
                "flat_bucket_size_mb": 64,
                "reduce_dtype": "bfloat16",
            },
            "primus_diffusion_compile": {"enable": True},
        }
    )
    options.validate()
    _validate(async_checkpoint=True)


@pytest.mark.parametrize(
    "extra,kwargs,match",
    [
        ({}, {"dp_replicate": 2, "world": 4}, "dp_replicate > 1"),
        ({}, {"cp": 2}, "sp_size > 1"),
        ({"all_gather_backend": "rccl_sdma"}, {}, "rccl_sdma needs primus_diffusion_parallel.sdma_modules"),
        ({"sdma_modules": ["blocks"]}, {}, "would be ignored"),
        ({"param_dtype": "bfloat16"}, {}, "param_dtype"),
        ({"reduce_dtype": "float32"}, {}, "reduce_dtype"),
    ],
)
def test_zero1_flat_refusals(extra, kwargs, match):
    _load(sharding="zero1_flat", **extra)
    with pytest.raises(ValueError, match=match):
        _validate(**kwargs)


def _load_prequant(**precision):
    recipe = {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_backend": "flydsl_hybrid", **precision}
    options.load(
        {
            "primus_diffusion_parallel": {"sharding": "zero1_flat"},
            "primus_diffusion_precision": {"mxfp6_prequant_gather": True, **recipe},
        }
    )


def test_zero1_flat_takes_the_prequantized_gather_with_its_recipe():
    # the flat-bucket gather (``flat_prequant``) has no FSDP2 shard to pack: the key's recipe rules are the precision section's
    _load_prequant()
    options.validate()
    _validate()


@pytest.mark.parametrize(
    "precision,match",
    [
        ({"mxfp6_backend": "flydsl"}, "flydsl_hybrid"),
        ({"mxfp6_backward": "mxfp6"}, "mxfp6_backward: mxfp4"),
        ({"eval_precision": "bf16"}, "eval_precision: bf16 cannot run"),
        ({"linear": "bf16"}, "no linear runs mxfp6"),
    ],
)
def test_zero1_flat_refuses_the_prequantized_gather_without_its_recipe(precision, match):
    _load_prequant(**precision)
    with pytest.raises(ValueError, match=match):
        options.validate()
        _validate()


def test_the_fsdp_prequantized_gather_hook_does_not_apply_to_zero1_flat(monkeypatch):
    from primus.backends.diffusion.diffusers.distributed import mx6_prequant_gather

    for module in (fsdp, ddp, flat_buckets):
        monkeypatch.setattr(module, "get_parallel_mesh", lambda: PMESH)
    _load_prequant()
    assert mx6_prequant_gather.MXFP6PrequantGatherBuildHook().applies(None, None) is False
    options.reset_for_tests()
    options.load(
        {
            "primus_diffusion_parallel": {"sharding": "zero3"},
            "primus_diffusion_precision": {
                "linear": "mxfp6",
                "mxfp6_backward": "mxfp4",
                "mxfp6_backend": "flydsl_hybrid",
                "mxfp6_prequant_gather": True,
            },
        }
    )
    assert mx6_prequant_gather.MXFP6PrequantGatherBuildHook().applies(None, None) is True


def test_zero1_flat_refuses_lora():
    options.load(
        {"primus_diffusion_parallel": {"sharding": "zero1_flat"}, "primus_diffusion_lora": {"rank": 4}}
    )
    options.validate()
    with pytest.raises(ValueError, match="LoRA"):
        _validate()


# ------------------------------------------------------------- zero1_flat with the keys of the full FSDP2 recipe
#: the full FSDP2 recipe (FSDP2, the copy-engine all-gather, the pre-quantized MXFP6 gather, the Flux keys),
#: key for key.
RECIPE_SDMA = {
    "all_gather_backend": "rccl_sdma",
    "sdma_modules": ["single_transformer_blocks", "transformer_blocks"],
}
RECIPE_FLUX = {
    "fused_qkv": True,
    "fused_adaln_dual": True,
    "fused_qk_norm_rope": True,
    "fused_qk_norm_rope_tables": "bfloat16",
    "fused_mlp": True,
    "fused_single_mlp": True,
    "fused_single_act_pack": True,
    "fused_gated_residual": True,
    "fused_bias_colsum": True,
    "joint_single_stream": True,
    "fused_ln_modulate_bwd": True,
    "fused_attn_out_bias": True,
}
#: the hooks the recipe runs, in order (name, order): the pre-quantized gather at 350 and FSDP at 400
RECIPE_HOOKS = [
    ("attention", 100),
    ("projection_fusion", 150),
    ("flux_fused_ops", 160),
    ("quantization", 200),
    ("flux_fused_mlp", 210),
    ("flux_fused_single_mlp", 215),
    ("flux_joint_single_stream", 216),
    ("compile_prepare", 290),
    ("mxfp6_prequant_gather", 350),
    ("fsdp", 400),
    ("compile", 500),
]


def _load_recipe(sharding=None, sdma=True, prequant=True, **parallel):
    """Load the options of the full recipe (``sharding`` added when given; ``sdma`` / ``prequant`` False
    drop the all-gather backend pair / ``mxfp6_prequant_gather``) and validate them; the Flux package is
    imported for its keys."""
    pytest.importorskip("diffusers")
    from primus.backends.diffusion.diffusers import models

    models.load_all(strict=True)
    parallel = {
        "activation_checkpointing": False,
        "reshard_after_forward": False,
        "reduce_dtype": "bfloat16",
        "bf16_all_gather": True,
        **(RECIPE_SDMA if sdma else {}),
        **({"sharding": sharding} if sharding else {}),
        **parallel,
    }
    precision = {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_backend": "flydsl_hybrid"}
    if prequant:
        precision["mxfp6_prequant_gather"] = True
    options.load(
        {
            "primus_diffusion_attention": {"backend": "flash"},
            "primus_diffusion_perf": {"policy": "performance", "sync_free": True},
            "primus_diffusion_parallel": parallel,
            "primus_diffusion_precision": precision,
            "primus_diffusion_compile": {"enable": True, "options": {"combo_kernels": True}},
            "primus_diffusion_flux": dict(RECIPE_FLUX),
        }
    )
    options.validate()


def _applying_hooks(monkeypatch):
    """``(name, order)`` of the model-build hooks that apply to the loaded options on a multi-rank mesh, in
    run order."""
    from primus.backends.diffusion.diffusers.protocols import extension_points

    for module in (fsdp, ddp, flat_buckets):
        monkeypatch.setattr(module, "get_parallel_mesh", lambda: PMESH)
    model = SimpleNamespace(prepare_for_compile=lambda: None)  # the compile-prepare hook asks for it
    return [(h.name, h.order) for h in extension_points.model_build_hooks if h.applies(model, None)]


def _setup_checks(world=8):
    """What the trainer runs at setup with the options loaded: the sharding rules, then the run options."""
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer
    from tests.unit_tests.backends.diffusion.diffusers.fixtures.trainer_args import (
        _trainer_args,
    )

    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    trainer._world_size = lambda: world
    trainer._validate_sharding(_trainer_args())
    DiffusersTrainer._validate_run_options(_trainer_args())


@pytest.mark.parametrize("sharding", [None, "zero3", "zero2"])
def test_flat_recipe_compose_without_zero1_flat_keeps_the_hook_order(monkeypatch, sharding):
    _load_recipe(sharding)
    assert _applying_hooks(monkeypatch) == RECIPE_HOOKS
    _setup_checks()  # the recipe's own setup passes


def test_flat_recipe_compose_builds_with_flat_in_the_place_of_fsdp(monkeypatch):
    # the baseline: the recipe's keys and zero1_flat, without the all-gather backend pair and the pre-quantized gather
    _load_recipe("zero1_flat", sdma=False, prequant=False)
    hooks = _applying_hooks(monkeypatch)
    names = [name for name, _order in hooks]
    assert "fsdp" not in names and "ddp" not in names and "mxfp6_prequant_gather" not in names
    # the recipe's chain with zero1_flat in FSDP's slot (400) and without the gather's hook (350)
    expected = [
        ("zero1_flat", order) if name == "fsdp" else (name, order)
        for name, order in RECIPE_HOOKS
        if name != "mxfp6_prequant_gather"
    ]
    assert hooks == expected
    assert [order for _name, order in hooks] == sorted(order for _name, order in hooks)
    _setup_checks()  # the sharding rules and the Flux keys' run-option checks accept the combination


def test_flat_recipe_compose_takes_the_all_gather_backend_pair_and_the_prequantized_gather(monkeypatch):
    # the recipe's whole key set: the copy-engine all-gather pair is accepted (sdma_modules is matched against the flat buckets
    # at the build); the pre-quantized gather is the flat manager's own (``flat_prequant``) and passes the setup checks
    _load_recipe("zero1_flat")
    _setup_checks()
    _validate()
    # its FSDP2 hook (350) does not apply: the flat manager builds the planes with the buckets
    hooks = _applying_hooks(monkeypatch)
    names = [name for name, _order in hooks]
    assert "mxfp6_prequant_gather" not in names and "fsdp" not in names and "zero1_flat" in names
    # the all-gather pair without the pre-quantized gather passes the setup checks
    options.reset_for_tests()
    _load_recipe("zero1_flat", prequant=False)
    _setup_checks()
    _validate()
    # and without the pair the pre-quantized gather passes too
    options.reset_for_tests()
    _load_recipe("zero1_flat", sdma=False)
    _setup_checks()
    _validate()


def test_the_trainer_wires_the_refusals_and_the_dpo_refusal_covers_the_flat_mode(monkeypatch):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    _load(sharding="zero1_flat")
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    monkeypatch.setattr(trainer, "_world_size", lambda: 4)
    args = SimpleNamespace(sections={"parallelism": {"dp_replicate": 2}})
    with pytest.raises(ValueError, match="dp_replicate > 1"):
        trainer._validate_sharding(args)
    trainer.objective_name = "dpo"
    with pytest.raises(ValueError, match="dpo"):
        trainer._validate_sharding(SimpleNamespace(sections={"parallelism": {}}))


@pytest.mark.parametrize("axis,name", [("tp_size", "tensor"), ("pp_size", "pipeline"), ("ep_size", "expert")])
def test_zero1_flat_refuses_tensor_pipeline_and_expert_parallelism_read_by_name(monkeypatch, axis, name):
    """The degree keys exist only once those parallelism backends are merged, so the trainer reads them by name: a
    base without them never sets one (inert), and the combination is refused as soon as one is set above 1."""
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    monkeypatch.setattr(trainer, "_world_size", lambda: 8)
    _load(sharding="zero1_flat")
    with pytest.raises(ValueError, match=f"zero1_flat is refused with {name} parallelism .*{axis} > 1"):
        trainer._validate_sharding(SimpleNamespace(sections={"parallelism": {axis: 2}}))
    # degree 1 is not a model-parallel run, and an absent key is inert
    trainer._validate_sharding(SimpleNamespace(sections={"parallelism": {axis: 1}}))
    trainer._validate_sharding(SimpleNamespace(sections={"parallelism": {}}))
    flat_buckets.refuse_model_parallel({axis: None})  # an unset value reads as 1
    options.reset_for_tests()
    _load(sharding="zero3")  # the other shardings are not this check's business
    trainer._validate_sharding(SimpleNamespace(sections={"parallelism": {axis: 2}}))


def test_assert_sharded_accepts_a_flat_model_and_still_refuses_a_bare_one():
    from primus.backends.diffusion.diffusers.trainer.trainer import assert_sharded

    pmesh = SimpleNamespace(mesh="m", dims=SimpleNamespace(world_size=2, dp_replicate=1, dp_shard=2, cp=1))
    with pytest.raises(RuntimeError, match="needs an FSDP-wrapped model"):
        assert_sharded(
            SimpleNamespace(_is_fsdp=lambda: False, _is_ddp=lambda: False, _is_flat=lambda: False), pmesh
        )
    flat_model = SimpleNamespace(_is_fsdp=lambda: False, _is_ddp=lambda: False, _is_flat=lambda: True)
    assert_sharded(flat_model, pmesh)


def _compile_item(facts, **sections):
    options.load(sections)
    options.validate()
    return pp.resolve(facts, {}).items[pp.K_COMPILE]


def test_policy_keeps_the_compile_default_for_flat_and_marks_the_fsdp_knobs_inert():
    perf = {"primus_diffusion_perf": {"policy": "performance"}}
    item = _compile_item(pp.Facts(fsdp=False, sharding="zero1_flat"), **perf)
    assert item.value is True and item.source == "policy"  # not pinned off like ddp / zero1
    options.load(perf)
    res = pp.resolve(pp.Facts(fsdp=False, sharding="zero1_flat"), {})
    assert "flat buckets" in res.items[pp.K_BF16].note
    sync = res.items[pp.K_SYNC]
    # the policy default keeps the sync-free loop off while per-block compile is on, whatever the sharding; zero1_flat is not
    # what pins it
    assert sync.value is False and "compile" in sync.note and "zero1_flat" not in sync.note
    # an explicit true is accepted for zero1_flat (it is not a sync-free blocker, as ddp and zero1 are)
    options.load({"primus_diffusion_perf": {"policy": "performance", "sync_free": True}})
    explicit = pp.resolve(pp.Facts(fsdp=False, sharding="zero1_flat"), {}).items[pp.K_SYNC]
    assert explicit.value is True and explicit.source == "explicit"
    with pytest.raises(ValueError, match="not safe here"):
        pp.resolve(pp.Facts(fsdp=False, sharding="ddp"), {})


def test_compile_goes_through_forward_for_a_model_with_a_flat_manager_and_through_the_module_otherwise(
    monkeypatch,
):
    from primus.backends.diffusion.diffusers.compile import hook
    from primus.backends.diffusion.diffusers.compile.config import CompileConfig

    class Unit(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.compiled = []

        def forward(self, x):
            return x

        def compile(self, **kw):
            self.compiled.append(("module", kw))

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Unit(), Unit()])

        def fsdp_wrap_units(self):
            return list(self.blocks)

    calls = []
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: calls.append(kw) or fn)
    cfg = CompileConfig(enable=True)
    _load(sharding="zero1_flat")
    net = Net()
    hook.apply_compile(
        net, cfg
    )  # the option alone (a single process has no manager): the module's own compile
    assert not calls and all(len(u.compiled) == 1 for u in net.blocks)
    _load(sharding="zero3")
    net = Net()
    object.__setattr__(net, "_primus_flat", object())  # what ``apply_flat`` attaches: the manager decides
    hook.apply_compile(net, cfg)
    assert len(calls) == 2 and all(not u.compiled for u in net.blocks)


# ----------------------------------------------------------------------------------- the manager, one rank
class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Linear(4, 8)
        self.blocks = torch.nn.ModuleList(torch.nn.Linear(8, 8) for _ in range(3))
        self.head = torch.nn.Linear(8, 2)
        # used in the first step only (a parameter that gets no gradient later)
        self.extra = torch.nn.Linear(2, 2)
        self.use_extra = True
        # the bias of ``extra`` gets no gradient (it is one of the two parameters of its bucket)
        self.skip_extra_bias = False

    def fsdp_wrap_units(self):
        return list(self.blocks)

    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = torch.relu(block(x))
        x = self.head(x)
        if not self.use_extra:
            return x
        if self.skip_extra_bias:
            return torch.nn.functional.linear(x, self.extra.weight)
        return self.extra(x)


@pytest.fixture(scope="module")
def group():
    if dist.is_initialized():  # left by another module: tear it down, so these tests never skip
        dist.destroy_process_group()
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    yield dist.group.WORLD
    dist.destroy_process_group()


def _build(group, bucket_mb=0.0003):  # 157 elements: every 128-element run is its own bucket
    torch.manual_seed(0)
    net = _Net()
    init = {n: p.detach().clone() for n, p in net.named_parameters()}
    pmesh = SimpleNamespace(dp_group=group, dp_rank=0, dp_size=1)
    apply_flat(net, pmesh, bucket_mb=bucket_mb)
    return net, flat_of(net), init


def _bf16_reference(net):
    ref = _Net()
    ref.load_state_dict({n: p.detach().clone() for n, p in net.state_dict().items()})
    return ref.to(torch.bfloat16)


def test_parameters_become_bf16_views_of_the_buckets_and_masters_keep_the_fp32_values(group):
    net, flat, init = _build(group)
    assert len(flat.buckets) >= 4 and flat.n_modules_hooked >= 4
    names = [n for n, _p in net.named_parameters()]
    assert names == list(init)  # the module tree and the names are unchanged
    for info in flat.params:
        p = info.param
        assert p.dtype == torch.bfloat16 and p.requires_grad and p.is_contiguous()
        buf = flat.buckets[info.bucket].param_buf
        assert p.data_ptr() == buf.data_ptr() + info.offset * 2
        assert torch.equal(p.data, init[info.name].to(torch.bfloat16))
    masters = flat.full_masters()
    assert all(torch.equal(masters[n], init[n]) for n in init)


def test_the_gradient_copy_in_equals_a_plain_bf16_backward_and_accumulation_reduces_once(group):
    net, flat, _ = _build(group)
    ref = _bf16_reference(net)
    x = torch.randn(3, 4, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    flat.zero_grad()
    with flat.no_sync():
        net(x).float().square().mean().backward()
        assert flat.stats["rs"] == 0
    net(x * 2).float().square().mean().backward()
    assert flat.stats["rs"] == len(flat.buckets)  # once per bucket, on the last micro-batch
    got = flat.full_grads()
    ref(x).float().square().mean().backward()
    ref(x * 2).float().square().mean().backward()
    for n, p in ref.named_parameters():
        assert torch.equal(got[n], p.grad.float()), n
    assert all(p.grad is None for p in net.parameters())  # the buckets hold them; the temporaries are gone


def test_a_parameter_without_a_gradient_gets_zeros_not_last_steps_values_and_no_bucket_hangs(group):
    net, flat, _ = _build(group)
    x = torch.randn(3, 4, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    flat.zero_grad()
    net(x).float().square().mean().backward()
    assert flat.full_grads()["extra.weight"].abs().sum() > 0
    net.use_extra = False
    flat.zero_grad()
    rs = flat.stats["rs"]
    net(x).float().square().mean().backward()
    got = flat.full_grads()
    assert got["extra.weight"].abs().sum() == 0 and got["extra.bias"].abs().sum() == 0
    # the bucket of the unused parameter went out at the finish
    assert flat.stats["rs"] - rs == len(flat.buckets)


def test_the_first_parameter_without_a_gradient_is_logged_once_with_its_name(group, monkeypatch):
    """A parameter that gets no gradient keeps its bucket (and every later one) from launching during the backward:
    correct, but the overlap is lost, so rank 0 says which parameter it was, once per run."""
    net, flat, _ = _build(group)
    lines = []  # collected after the build: its summary line is not under test
    monkeypatch.setattr(flat_buckets, "_log_rank_0", lines.append)
    x = torch.randn(3, 4, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    flat.zero_grad()
    net(x).float().square().mean().backward()
    flat.finish_grad_sync()
    assert lines == []  # every parameter got a gradient: nothing to say
    net.use_extra = False
    for _ in range(2):
        flat.zero_grad()
        net(x).float().square().mean().backward()
        flat.finish_grad_sync()
    assert len(lines) == 1  # once per run, not once per step
    assert "extra.weight" in lines[0] and "2 parameters" in lines[0] and "no gradient" in lines[0]


def test_a_micro_batch_that_misses_a_parameter_does_not_launch_its_bucket_on_a_carried_over_count(
    group, monkeypatch
):
    """Gradient accumulation, the first micro-batch (no_sync) gives one of the two parameters of a bucket no gradient:
    the bucket must be launched when the last micro-batch's gradients of both have been copied in, not when a count that
    stayed one short in the first micro-batch is completed by the first hook of the second."""
    net, flat, _ = _build(group)
    ref = _bf16_reference(net)
    x = torch.randn(3, 4, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    sent = []
    real = dist.reduce_scatter_tensor

    def spy(out, inp, *args, **kwargs):
        sent.append(inp.clone())  # the bucket's gradient bytes at the moment of the launch
        return real(out, inp, *args, **kwargs)

    monkeypatch.setattr(dist, "reduce_scatter_tensor", spy)
    flat.zero_grad()
    with flat.no_sync():
        net.skip_extra_bias = True
        net(x).float().square().mean().backward()
        assert flat.stats["rs"] == 0
    net.skip_extra_bias = False
    net(x * 2).float().square().mean().backward()
    got = flat.full_grads()
    assert len(sent) == len(flat.buckets) == flat.stats["rs"]  # strict bucket order: sent[i] is bucket i
    for snapshot, b in zip(sent, flat.buckets):
        complete = torch.equal(snapshot, b.grad_buf)
        assert complete, f"bucket {b.index} was launched before its gradients were complete"
    ref.skip_extra_bias = True
    ref(x).float().square().mean().backward()
    ref.skip_extra_bias = False
    ref(x * 2).float().square().mean().backward()
    for n, p in ref.named_parameters():
        assert torch.equal(got[n], p.grad.float()), n


def test_the_post_step_rebuilds_the_bf16_weights_from_the_masters_and_the_forward_waits_for_the_gather(group):
    net, flat, _ = _build(group)
    opt = torch.optim.AdamW(flat.master_params(), lr=1e-3)
    flat.attach_optimizer(opt)
    for b in flat.buckets:
        b.master.add_(0.25)
        b.grad32.zero_()
        b.master.grad = b.grad32
    opt.step()  # the post-step hook casts the shard and launches one all-gather per bucket
    assert flat.stats["ag"] == len(flat.buckets) and all(b.ag_work is not None for b in flat.buckets)
    net(torch.zeros(1, 4, dtype=torch.bfloat16)).sum()  # the forward-pre-hooks wait
    assert all(b.ag_work is None for b in flat.buckets) and flat.stats["waits"] == len(flat.buckets)
    masters = flat.full_masters()
    for info in flat.params:
        assert torch.equal(info.param.data, masters[info.name].to(torch.bfloat16))


class _LateReduceScatter:
    """A reduce-scatter that lands when it is waited (the worst order on a real stream: after the compute stream
    has written the shard buffer). One rank only: the shard is the whole bucket. Records that it was waited.
    """

    def __init__(self, out, inp):
        self.out, self.inp, self.waited = out, inp, False

    def wait(self):
        if not self.waited:
            self.out.copy_(self.inp)
            self.waited = True


def _late_reduce_scatters(monkeypatch):
    works = []

    def late(out, inp, *args, **kwargs):
        works.append(_LateReduceScatter(out, inp))
        return works[-1]

    monkeypatch.setattr(dist, "reduce_scatter_tensor", late)
    return works


def _spy_all_gathers(monkeypatch, flat):
    """Record, at every launch, whether the bucket's shard buffer holds the rounded masters (not gradient bytes)."""
    real = dist.all_gather_into_tensor
    seen = []

    def spy(out, inp, *args, **kwargs):
        for b in flat.buckets:
            if b.shard_buf.data_ptr() == inp.data_ptr():
                seen.append(torch.equal(inp, b.master.to(torch.bfloat16)))
        return real(out, inp, *args, **kwargs)

    monkeypatch.setattr(dist, "all_gather_into_tensor", spy)
    return seen


def _backward_without_a_step(group, monkeypatch):
    net, flat, _ = _build(group)
    works = _late_reduce_scatters(monkeypatch)
    x = torch.randn(3, 4, generator=torch.Generator().manual_seed(4)).to(torch.bfloat16)
    flat.zero_grad()
    net(x).float().square().mean().backward()
    assert len(works) == len(flat.buckets) and not any(w.waited for w in works)  # in flight, not finished
    return net, flat, works


def test_the_post_step_waits_for_a_reduce_scatter_still_in_flight_before_it_writes_the_shard(
    group, monkeypatch
):
    net, flat, works = _backward_without_a_step(group, monkeypatch)
    gathered = _spy_all_gathers(monkeypatch, flat)
    flat.post_step()  # the backward was not stepped: no finish_grad_sync ran
    assert all(w.waited for w in works) and all(b.rs_work is None for b in flat.buckets)
    assert gathered == [True] * len(flat.buckets)  # every gather carries the rounded masters
    flat.wait_param_sync()
    masters = flat.full_masters()
    for info in flat.params:
        assert torch.equal(info.param.data, masters[info.name].to(torch.bfloat16))


def test_a_rollback_syncs_the_weights_from_the_masters_waits_the_reduce_scatters_and_resets_the_step(
    group, monkeypatch
):
    net, flat, works = _backward_without_a_step(group, monkeypatch)
    assert flat._next == len(flat.buckets) and all(b.ready for b in flat.buckets)
    gathered = _spy_all_gathers(monkeypatch, flat)
    flat.sync_params_from_masters()  # what ``load_checkpoint`` calls
    assert all(w.waited for w in works) and all(b.rs_work is None and b.ag_work is None for b in flat.buckets)
    assert gathered == [True] * len(flat.buckets)
    assert flat._next == 0 and not any(b.ready or b.seen for b in flat.buckets) and not flat._synced
    assert not any(i.has_grad for i in flat.params)  # the dropped backward's gradients are not carried over
    masters = flat.full_masters()
    for info in flat.params:
        assert torch.equal(info.param.data, masters[info.name].to(torch.bfloat16))


def test_the_export_waits_for_the_last_gathers_before_it_reads_the_weights(group):
    from primus.backends.diffusion.diffusers.export.exporter import export_tensors

    net, flat, _ = _build(group)
    opt = torch.optim.AdamW(flat.master_params(), lr=1e-3)
    flat.attach_optimizer(opt)
    for b in flat.buckets:
        b.master.add_(0.25)
        b.grad32.zero_()
        b.master.grad = b.grad32
    opt.step()  # the gathers are launched; no forward follows, so nothing has waited for them
    assert all(b.ag_work is not None for b in flat.buckets)
    exported = dict(export_tensors(net))
    assert all(b.ag_work is None for b in flat.buckets)
    masters = flat.full_masters()
    assert set(exported) == {info.name for info in flat.params}
    for info in flat.params:
        assert exported[info.name].dtype == torch.bfloat16  # the resident weights, not the fp32 masters
        assert torch.equal(exported[info.name], masters[info.name].to(torch.bfloat16))


def test_the_wait_hook_runs_before_a_pre_hook_registered_earlier_on_the_same_module(group):
    torch.manual_seed(0)
    net = _Net()
    probe = []
    holder = []

    def earlier(_module, _args):  # e.g. a hook that quantizes the weight it is about to use
        flat = holder[0]
        bucket = next(i.bucket for i in flat.params if i.name == "blocks.1.weight")
        probe.append(flat.buckets[bucket].ag_work is None)

    net.blocks[1].register_forward_pre_hook(earlier)  # registered before the build, so before the wait hook
    apply_flat(net, SimpleNamespace(dp_group=group, dp_rank=0, dp_size=1), bucket_mb=0.0003)
    flat = flat_of(net)
    holder.append(flat)
    opt = torch.optim.AdamW(flat.master_params(), lr=1e-3)
    flat.attach_optimizer(opt)
    for b in flat.buckets:
        b.grad32.zero_()
        b.master.grad = b.grad32
    opt.step()  # a gather is pending for every bucket
    net(torch.zeros(1, 4, dtype=torch.bfloat16))
    assert probe == [True]  # the wait had already run when the earlier hook looked


def test_the_build_gathers_once_so_the_weights_are_the_rounded_masters_and_the_counters_start_at_zero(
    group, monkeypatch
):
    real = dist.all_gather_into_tensor
    launched = []
    monkeypatch.setattr(dist, "all_gather_into_tensor", lambda *a, **kw: launched.append(1) or real(*a, **kw))
    net, flat, init = _build(group)
    assert len(launched) == len(flat.buckets)  # one all-gather per bucket at the end of the build, no more
    assert flat.stats == {"rs": 0, "ag": 0, "waits": 0}
    assert all(b.ag_work is None for b in flat.buckets)  # waited: the first forward has nothing to wait for
    for info in flat.params:
        assert torch.equal(info.param.data, init[info.name].to(torch.bfloat16))


def test_optimizer_state_is_created_for_a_checkpoint_and_keyed_per_rank_and_bucket(group):
    net, flat, _ = _build(group)
    opt = torch.optim.AdamW(flat.master_params(), lr=1e-3)
    ensure_optimizer_state(opt)
    state = flat.state_dict(opt)
    assert list(state) == ["dp0"]
    assert sorted(state["dp0"]) == sorted(f"b{b.index}" for b in flat.buckets)
    entry = state["dp0"]["b0"]
    assert set(entry) == {"master", "exp_avg", "exp_avg_sq", "step"}
    assert entry["master"] is flat.buckets[0].master and entry["exp_avg"].shape == entry["master"].shape
    sig = flat.layout_signature()
    assert sig["dp_size"] == 1 and len(sig["buckets"]) == len(flat.buckets)
    assert len(sig["params_sha256"]) == 64


# --------------------------------------------------------------------------- flat_small_grad_bytes (the batched copy-in)
#: bytes: under it are the nine small gradients of ``_Net`` (the biases, ``embed.weight`` 64 B, ``head.weight`` 32 B,
#: ``extra.weight`` 8 B); the three 8 x 8 block weights (128 B) are not. Every bucket (one wrap unit or module each) holds at
#: least one small gradient.
SMALL = 100
N_SMALL = 9
SCENARIO = ["plain", "unused", "ga", "ga_partial", "short_bucket", "plain"]


def _build_small(group, small_bytes, bucket_mb=0.0003):
    options.load({"primus_diffusion_parallel": {"flat_small_grad_bytes": small_bytes}} if small_bytes else {})
    return _build(group, bucket_mb)


def _count_foreach(m):
    """Count the batched calls (and the number of tensors in each) under the monkeypatch context ``m``."""
    calls = {"copy": [], "add": []}
    real_copy, real_add = torch._foreach_copy_, torch._foreach_add_

    def copy(dst, src, *a, **kw):
        calls["copy"].append(len(dst))
        return real_copy(dst, src, *a, **kw)

    def add(dst, src, *a, **kw):
        calls["add"].append(len(dst))
        return real_add(dst, src, *a, **kw)

    m.setattr(torch, "_foreach_copy_", copy)
    m.setattr(torch, "_foreach_add_", add)
    return calls


def _backward(net, flat, kind, x):
    """The backward of one step of ``kind`` (after ``zero_grad``): ``plain``; ``unused`` (``extra`` takes no part);
    ``ga`` (a ``no_sync`` micro-batch, then the last); ``ga_partial`` (``extra.bias`` gets no gradient in the first
    micro-batch); ``short_bucket`` (a sync backward in which ``extra.bias`` gets no gradient)."""
    flat.zero_grad()
    if kind == "plain":
        net(x).float().square().mean().backward()
    elif kind == "unused":
        net.use_extra = False
        try:
            net(x).float().square().mean().backward()
        finally:
            net.use_extra = True
    elif kind == "ga":
        with flat.no_sync():
            net(x).float().square().mean().backward()
        net(x * 2).float().square().mean().backward()
    elif kind == "ga_partial":
        with flat.no_sync():
            net.skip_extra_bias = True
            net(x).float().square().mean().backward()
        net.skip_extra_bias = False
        net(x * 2).float().square().mean().backward()
    elif kind == "short_bucket":
        net.skip_extra_bias = True
        try:
            net(x).float().square().mean().backward()
        finally:
            net.skip_extra_bias = False
    else:  # pragma: no cover
        raise AssertionError(kind)


def _run_scenario(group, small_bytes, monkeypatch):
    """The steps of ``SCENARIO`` on a fresh net; per step: the bucket gradient buffers, the reduce-scatter outputs and the
    fp32 gradient shards after ``finish_grad_sync``, the batched calls the backward made, the bucket bytes each
    reduce-scatter was launched with and what each bucket still held before the finish."""
    with monkeypatch.context() as m:
        net, flat, _ = _build_small(group, small_bytes)
        calls = _count_foreach(m)
        sent = []
        real_rs = dist.reduce_scatter_tensor

        def spy(out, inp, *args, **kwargs):
            sent.append(inp.clone())  # the bucket's gradient bytes at the moment of the launch
            return real_rs(out, inp, *args, **kwargs)

        m.setattr(dist, "reduce_scatter_tensor", spy)
        x = torch.randn(3, 4, generator=torch.Generator().manual_seed(7)).to(torch.bfloat16)
        steps = []
        for kind in SCENARIO:
            calls["copy"].clear(), calls["add"].clear(), sent.clear()
            _backward(net, flat, kind, x)
            pending = [(len(b.copy_src), len(b.add_src)) for b in flat.buckets]
            flat.finish_grad_sync()
            assert all(
                p.grad is None for p in net.parameters()
            )  # the buckets hold them; the temporaries are gone
            assert all(not (b.copy_src or b.add_src) for b in flat.buckets)  # nothing held after the finish
            assert len(sent) == len(flat.buckets)  # strict bucket order: sent[i] is bucket i
            steps.append(
                {
                    "kind": kind,
                    "grad_buf": [b.grad_buf.clone() for b in flat.buckets],
                    "shard_buf": [b.shard_buf.clone() for b in flat.buckets],
                    "grad32": flat._grad32_store.clone(),
                    "copies": list(calls["copy"]),
                    "adds": list(calls["add"]),
                    "sent": [t.clone() for t in sent],
                    "pending_before_finish": pending,
                }
            )
    return flat, steps


def test_the_batched_small_gradient_copy_in_is_bit_equal_to_the_per_parameter_one_in_every_kind_of_step(
    group, monkeypatch
):
    _, ref = _run_scenario(group, 0, monkeypatch)
    flat, got = _run_scenario(group, SMALL, monkeypatch)
    n_buckets = len(flat.buckets)
    assert n_buckets == 6 and sum(info.small for info in flat.params) == N_SMALL
    assert not any(info.small for info in flat.params if info.name.startswith("blocks.") and info.numel == 64)
    for r, g in zip(ref, got):
        kind = g["kind"]
        assert not r["copies"] and not r["adds"], "the key at 0 never calls the batched copy or add"
        for k in range(n_buckets):
            assert torch.equal(r["grad_buf"][k], g["grad_buf"][k]), (kind, "grad_buf", k)
            assert torch.equal(r["shard_buf"][k], g["shard_buf"][k]), (kind, "shard_buf", k)
            # the reduce-scatter was launched with the complete bucket: the batch was flushed before the launch
            assert torch.equal(r["sent"][k], g["sent"][k]), (kind, "launched with", k)
        assert torch.equal(r["grad32"], g["grad32"]), (kind, "grad32")
    by_kind = {g["kind"]: g for g in got}
    # one batched copy per bucket in a plain step, covering all of the bucket's small gradients; nothing to add
    plain = got[0]
    assert plain["adds"] == [] and len(plain["copies"]) == n_buckets and sum(plain["copies"]) == N_SMALL
    # ``extra`` (bucket 0, the last in the forward) has no gradient: its two small gradients are not held, the other five
    # buckets copy once each. They are complete but cannot launch behind bucket 0, and are already written at completion
    assert by_kind["unused"]["adds"] == [] and len(by_kind["unused"]["copies"]) == n_buckets - 1
    assert all(p == (0, 0) for p in by_kind["unused"]["pending_before_finish"])
    # two micro-batches: the first (no_sync) copies per parameter (no batched call), the last adds, once per bucket
    assert by_kind["ga"]["copies"] == [] and len(by_kind["ga"]["adds"]) == n_buckets
    # ``extra.bias`` had no gradient in the first micro-batch: it is copied, everything else added
    assert by_kind["ga_partial"]["copies"] == [1] and len(by_kind["ga_partial"]["adds"]) == n_buckets
    # a bucket short of a gradient holds it until ``finish_grad_sync`` launches the bucket, and is complete then
    extra = next(info.bucket for info in flat.params if info.name == "extra.weight")
    assert by_kind["short_bucket"]["pending_before_finish"][extra] == (1, 0)
    assert len(by_kind["short_bucket"]["copies"]) == n_buckets


def test_a_small_gradient_is_held_until_its_bucket_is_complete_and_the_hook_leaves_no_gradient_behind(group):
    net, flat, _ = _build_small(group, SMALL)
    x = torch.randn(3, 4, generator=torch.Generator().manual_seed(8)).to(torch.bfloat16)
    flat.zero_grad()
    head = [i for i in flat.params if i.name.startswith("head.")]
    assert len(head) == 2 and head[0].bucket == head[1].bucket and all(i.small for i in head)
    bucket = flat.buckets[head[0].bucket]
    bucket.grad_buf.fill_(float("nan"))
    seen = []

    def probe_for(info):
        # registered after the flat hook of the parameter, so it sees the state that hook left
        def probe(p):
            view = bucket.grad_buf[info.offset : info.offset + info.numel]
            seen.append((bucket.seen, bool(torch.isnan(view).any()), p.grad is None))

        return probe

    for info in head:
        flat._handles.append(info.param.register_post_accumulate_grad_hook(probe_for(info)))
    net(x).float().square().mean().backward()
    # the first gradient of the bucket is held (view untouched), the last one completes the bucket and flushes both
    assert sorted(seen) == [(0, False, True), (1, True, True)], seen
    for info in head:
        assert not torch.isnan(bucket.grad_buf[info.offset : info.offset + info.numel]).any()


def test_zero_grad_drops_the_gradients_held_by_a_backward_that_never_completed_its_bucket(group, monkeypatch):
    net, flat, _ = _build_small(group, SMALL)
    calls = _count_foreach(monkeypatch)
    x = torch.randn(3, 4, generator=torch.Generator().manual_seed(9)).to(torch.bfloat16)
    _backward(net, flat, "short_bucket", x)
    extra = next(info.bucket for info in flat.params if info.name == "extra.weight")
    assert len(flat.buckets[extra].copy_src) == 1  # held: the bucket is one gradient short
    flat.zero_grad()  # a dropped step / rollback
    assert all(not (b.copy_src or b.copy_dst or b.add_src or b.add_dst) for b in flat.buckets)
    assert not any(i.has_grad for i in flat.params)
    n = len(calls["copy"])
    _backward(net, flat, "plain", x)
    flat.finish_grad_sync()
    assert len(calls["copy"]) - n == len(flat.buckets)  # the next step starts clean: one batch per bucket


def test_the_threshold_is_strict_in_bytes_of_the_bf16_view(group):
    for threshold, small in ((128, False), (129, True)):  # an 8 x 8 block weight is 128 bytes
        net, flat, _ = _build_small(group, threshold)
        assert next(i for i in flat.params if i.name == "blocks.0.weight").small is small
        assert next(i for i in flat.params if i.name == "blocks.0.bias").small is True


def test_the_key_at_zero_holds_nothing_and_describe_mentions_the_batch_only_when_it_is_on(group):
    _, off, _ = _build_small(group, 0)
    assert not any(i.small for i in off.params) and off.small_grad_bytes == 0
    assert "one batch per bucket" not in off.describe()
    _, on, _ = _build_small(group, SMALL)
    assert on.small_grad_bytes == SMALL and f"{N_SMALL} of the 12 gradients" in on.describe()


@pytest.mark.parametrize("sharding", [None, "zero3", "zero2", "zero1", "ddp"])
def test_flat_small_grad_bytes_is_refused_without_zero1_flat(sharding):
    _load(**({"sharding": sharding} if sharding else {}), flat_small_grad_bytes=1048576)
    with pytest.raises(ValueError, match="flat_small_grad_bytes.*zero1_flat"):
        ddp.validate_sharding(ddp.sharding_from_options(), 2, 1, 1, False)


@pytest.mark.parametrize("sharding", ["zero3", "zero1"])
def test_flat_small_grad_bytes_at_zero_is_accepted_with_any_sharding(sharding):
    _load(sharding=sharding, flat_small_grad_bytes=0)
    ddp.validate_sharding(sharding, 2, 1, 1, False)


def test_flat_small_grad_bytes_is_declared_accepted_by_zero1_flat_and_validated():
    _load(sharding="zero1_flat", flat_small_grad_bytes=1048576)
    _validate()
    assert flat_buckets.small_grad_bytes_from_options() == 1048576
    for bad in (-1, "many", 1.5, True):
        options.load({"primus_diffusion_parallel": {"sharding": "zero1_flat", "flat_small_grad_bytes": bad}})
        with pytest.raises(ValueError, match="flat_small_grad_bytes"):
            _validate()
    _load(sharding="zero1_flat")
    assert flat_buckets.small_grad_bytes_from_options() == 0  # default: off


# ---------------------------------------------------------------------- parameters a model declares without a gradient
class _DeclaringNet(_Net):
    """``_Net`` that declares ``extra`` as its parameters without a gradient, as Qwen-Image declares its last-block text stream."""

    def grad_free_prefixes(self):
        return ("extra",)


def test_the_reason_a_parameter_without_a_gradient_is_not_kept_under_the_flat_buckets(group):
    """Why the refusal exists: under the flat buckets the unused parameter has a zero gradient, so AdamW's decoupled weight decay
    moves it; an ordinary optimizer step leaves a parameter whose ``.grad`` is ``None`` alone."""
    net, flat, _ = _build(group)
    net.use_extra = False
    opt = torch.optim.AdamW(flat.master_params(), lr=1e-2, weight_decay=0.5)
    flat.attach_optimizer(opt)
    before = flat.full_masters()["extra.weight"].clone()
    flat.zero_grad()
    net(
        torch.randn(3, 4, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    ).float().square().mean().backward()
    flat.finish_grad_sync()
    opt.step()
    assert not torch.equal(flat.full_masters()["extra.weight"], before)

    plain = _Net()
    plain.use_extra = False
    weight = plain.extra.weight.detach().clone()
    plain_opt = torch.optim.AdamW(plain.parameters(), lr=1e-2, weight_decay=0.5)
    plain(torch.randn(3, 4)).square().mean().backward()
    plain_opt.step()
    assert plain.extra.weight.grad is None and torch.equal(plain.extra.weight, weight)


class _ZeroGradNet(_Net):
    """``_Net`` whose ``extra`` is in the graph but adds nothing to the output: its gradient is a zero tensor, not ``None``."""

    def forward(self, x):
        self.use_extra = False
        out = super().forward(x)
        return out + 0.0 * self.extra(out)


def test_a_parameter_with_an_exactly_zero_gradient_keeps_its_bucket_and_decays_as_under_any_sharding(group):
    """The other side of the refusal: a parameter in the graph whose gradient is exactly zero (not missing) gets that
    gradient in the backward like any other, so its bucket completes there, and AdamW's decoupled weight decay shrinks it
    by ``1 - lr * weight_decay`` per step, as a plain optimizer step does under ``zero3``, ``zero2``, ``zero1`` and ``ddp``.
    """
    torch.manual_seed(0)
    net = _ZeroGradNet()
    apply_flat(net, SimpleNamespace(dp_group=group, dp_rank=0, dp_size=1), bucket_mb=0.0003)
    flat = flat_of(net)
    flat_buckets.refuse_grad_free_parameters(net)  # nothing is declared without a gradient: not refused
    lr, weight_decay = 1e-2, 0.5
    opt = torch.optim.AdamW(flat.master_params(), lr=lr, weight_decay=weight_decay)
    flat.attach_optimizer(opt)
    before = {name: tensor.clone() for name, tensor in flat.full_masters().items()}
    flat.zero_grad()
    x = torch.randn(3, 4, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    net(x).float().square().mean().backward()
    assert all(
        info.has_grad for info in flat.params
    )  # the zero gradient arrived, the extra's bucket completed
    flat.finish_grad_sync()
    opt.step()
    after = flat.full_masters()

    plain = before["extra.weight"].clone().requires_grad_(True)
    plain.grad = torch.zeros_like(plain)  # the gradient of a parameter in the graph under any other sharding
    torch.optim.AdamW([plain], lr=lr, weight_decay=weight_decay).step()
    assert torch.equal(after["extra.weight"], plain.detach())
    assert torch.allclose(
        after["extra.weight"], before["extra.weight"] * (1 - lr * weight_decay), rtol=1e-6, atol=0
    )
    assert not torch.equal(
        after["head.weight"], before["head.weight"]
    )  # the parameters with a gradient moved as well


def test_a_model_that_declares_parameters_without_a_gradient_is_refused_at_build(group):
    net = _DeclaringNet()
    with pytest.raises(
        ValueError,
        match=r"zero1_flat is refused for _DeclaringNet: 2 of its trainable parameters get no gradient",
    ):
        apply_flat(net, SimpleNamespace(dp_group=group, dp_rank=0, dp_size=1), bucket_mb=0.0003)
    assert not flat_of(net)  # nothing was attached, the parameters are untouched


def test_the_refusal_reads_the_declaration_through_wrappers_and_skips_frozen_parameters(group):
    wrapped = _DeclaringNet()
    wrapped.extra = (
        torch.nn.Sequential()
    )  # the declared module sits under an activation-checkpoint style wrapper
    wrapped.extra._checkpoint_wrapped_module = torch.nn.Linear(2, 2)
    wrapped.grad_free_prefixes = lambda: ("extra.",)
    with pytest.raises(ValueError, match="get no gradient"):
        flat_buckets.refuse_grad_free_parameters(wrapped)
    frozen = _DeclaringNet()
    for p in frozen.extra.parameters():
        p.requires_grad_(False)
    flat_buckets.refuse_grad_free_parameters(frozen)  # a frozen parameter is not in the buckets


def test_only_the_models_that_declare_parameters_without_a_gradient_are_refused(group):
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

    flat_buckets.refuse_grad_free_parameters(_Net())  # declares nothing
    flat_buckets.refuse_grad_free_parameters(tm.tiny_wan())  # Wan: every parameter has a gradient
    qwen = tm.tiny_qwen_image()  # the text stream of its last block gets none
    with pytest.raises(
        ValueError, match=r"zero1_flat is refused for TinyQwenImage: 6 of its trainable parameters"
    ):
        flat_buckets.refuse_grad_free_parameters(qwen)
    with pytest.raises(ValueError, match="get no gradient"):
        apply_flat(qwen, SimpleNamespace(dp_group=group, dp_rank=0, dp_size=1))
