###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``torch.compile`` of MoE blocks, single process: the MoE layers that run eagerly (which layers, the deliberate graph break, the
``fullgraph`` rule and its refusal), the compile refusals that expert parallelism and token choice no longer have, and the performance
policy's compile default for them (off for every model with MoE layers). The multi-process cases are ``test_moe_compile_cpu.py``."""

import copy

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.compile import hook as chook  # noqa: E402
from primus.backends.diffusion.diffusers.compile.config import (  # noqa: E402
    CompileConfig,
    check_moe_fullgraph,
)
from primus.backends.diffusion.diffusers.distributed import ep  # noqa: E402
from primus.backends.diffusion.diffusers.perf import policy as pol  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_worker,
)

TC = {"router": "token_choice"}
ENABLE = {"primus_diffusion_compile": {"enable": True}}


def _load(**sections):
    from primus.backends.diffusion.diffusers import components, options

    components.load_all()
    options.load(sections)
    options.validate()


def _model(router="expert_choice"):
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer,
    )

    model = PrimusNucleusMoEImageTransformer.load({"arch": dict(ep_worker.ARCH), "seed": 0})
    if router == "token_choice":
        model.to_token_choice()
    return model


def _validate_ep(**kw):
    base = dict(ep=2, sharding="zero3", dp_replicate=1, cp=1, lora=False, quantized=False)
    base.update(kw)
    ep.validate_ep(**base)


# ---------------------------------------------------------------- which layers


def test_every_layer_of_the_ep_plan_is_a_moe_layer_whatever_the_router(fresh_options):
    _load()
    expert_choice = _model()
    assert chook.moe_layers(expert_choice) == expert_choice.ep_plan()
    token_choice = _model("token_choice")
    assert chook.moe_layers(token_choice) == token_choice.ep_plan()
    assert len(chook.moe_layers(token_choice)) == ep_worker.LAYERS - 1  # block 0 is dense


def test_a_model_without_moe_layers_has_none(fresh_options):
    _load()

    class Dense(torch.nn.Module):
        def fsdp_wrap_units(self):
            return []

    class Planless(Dense):
        def ep_plan(self):
            return None

    assert chook.moe_layers(Dense()) == [] and chook.moe_layers(Planless()) == []


# ---------------------------------------------------------------- the deliberate graph break


class _Layer(torch.nn.Module):
    """A MoE-like layer: its output shape depends on a value the host reads (``.tolist()``), so a graph over it needs a break."""

    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)

    def forward(self, x):
        counts = (x.sum(dim=-1) > 0).long().tolist()
        return self.proj(x) * (1 + sum(counts) * 0.0)


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.pre = torch.nn.Linear(4, 4)
        self.img_mlp = _Layer()

    def forward(self, x):
        return x + self.img_mlp(torch.relu(self.pre(x)))


class _Model(torch.nn.Module):
    def __init__(self, n=2):
        super().__init__()
        self.blocks = torch.nn.ModuleList(_Block() for _ in range(n))

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return x

    def fsdp_wrap_units(self):
        return list(self.blocks)

    def ep_plan(self):
        return [b.img_mlp for b in self.blocks]


def _fresh_dynamo():
    from torch._dynamo.utils import counters

    torch._dynamo.reset()
    counters.clear()
    return counters


def test_run_eagerly_is_one_graph_break_and_leaves_the_values_alone(fresh_options):
    _load()
    counters = _fresh_dynamo()
    model = _Model()
    x = torch.randn(
        3, 4, requires_grad=True
    )  # as a block's input in a model: it needs grad, so the blocks share one cache entry
    ref = model(x)
    chook.apply_compile(
        model, CompileConfig(enable=True, backend="eager")
    )  # fullgraph left at the default: true
    torch.testing.assert_close(model(x), ref)
    reasons = list(counters["graph_break"])
    assert len(reasons) == 1 and "torch.compiler.disable" in reasons[0], reasons
    # two graphs per block code object (before and after the layer): flat over a new input
    graphs = counters["stats"]["unique_graphs"]
    model(torch.randn(3, 4, requires_grad=True))
    assert counters["stats"]["unique_graphs"] == graphs == 2


class _BreakingBlock(_Block):
    """A block with a graph break of its own besides its MoE layer."""

    def forward(self, x):
        y = torch.relu(self.pre(x))
        torch._dynamo.graph_break()
        return x + self.img_mlp(y)


def _breaking_model(n=2):
    model = _Model(n)
    model.blocks = torch.nn.ModuleList(_BreakingBlock() for _ in range(n))
    return model


def test_only_the_deliberate_break_of_a_moe_layer_raises_no_warning(fresh_options, caplog):
    _load()
    _fresh_dynamo()
    model = _Model()
    x = torch.randn(3, 4, requires_grad=True)
    chook.apply_compile(model, CompileConfig(enable=True, backend="eager"))
    model(x)
    assert chook.unexpected_graph_breaks() == []
    with caplog.at_level("WARNING"):
        assert chook.warn_unexpected_graph_breaks() == []
    assert not [r for r in caplog.records if "graph break" in r.getMessage()]


def test_a_graph_break_besides_the_moe_layer_is_reported_by_its_first_line(fresh_options, caplog):
    """A MoE model compiles every block with ``fullgraph: false``, so a new break is silent without this check."""
    _load()
    _fresh_dynamo()
    model = _breaking_model()
    x = torch.randn(3, 4, requires_grad=True)
    chook.apply_compile(model, CompileConfig(enable=True, backend="eager"))
    model(x)
    reasons = chook.unexpected_graph_breaks()
    assert len(reasons) == 1 and reasons[0].startswith("Call to `torch._dynamo.graph_break()`"), reasons
    assert "\n" not in reasons[0]  # the first line only: no address, no hint
    with caplog.at_level("WARNING"):
        chook.warn_unexpected_graph_breaks()
    warned = [
        r.getMessage()
        for r in caplog.records
        if "graph break(s) other than a MoE layer run eagerly" in r.getMessage()
    ]
    assert len(warned) == 1 and "graph_break()" in warned[0] and "TORCH_LOGS=graph_breaks" in warned[0]


def _engine_without_a_model():
    from primus.backends.diffusion.diffusers.engine.engine import DiffusersEngine

    return DiffusersEngine.__new__(DiffusersEngine)


def _count_unexpected_break():
    from torch._dynamo.utils import counters

    counters.clear()
    counters["graph_break"][
        "Call to `torch._dynamo.graph_break()`\n  Explanation: User-inserted graph break."
    ] = 1


@pytest.mark.parametrize(
    "sections, rank, warns",
    [
        (ENABLE, 0, True),
        (ENABLE, 1, False),  # rank 0 only
        (ENABLE, None, True),  # no process group: the single process is rank 0
        ({}, 0, False),  # compile off
    ],
)
def test_the_engine_warns_once_on_rank_zero_at_the_first_optimizer_step(
    fresh_options, monkeypatch, caplog, sections, rank, warns
):
    _load(**sections)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: rank is not None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *a, **k: rank)
    _count_unexpected_break()
    eng = _engine_without_a_model()
    with caplog.at_level("WARNING"):
        eng._check_compile_breaks_once()
        eng._check_compile_breaks_once()  # once per engine: the second call reads nothing
    warned = [
        r for r in caplog.records if "graph break(s) other than a MoE layer run eagerly" in r.getMessage()
    ]
    assert len(warned) == (1 if warns else 0)


def test_a_token_choice_layer_cannot_be_traced_which_is_why_it_runs_eagerly(fresh_options):
    """What the mode is for: with ``fullgraph: true`` over the layer itself dynamo raises (the router's recompute detection and the
    dispatch are not traceable)."""
    _load(primus_diffusion_moe=TC)
    _fresh_dynamo()
    layer = _model("token_choice").transformer_blocks[1].img_mlp
    hidden = ep_worker.ARCH["num_attention_heads"] * ep_worker.ARCH["attention_head_dim"]
    x, temb = torch.randn(1, 4, hidden), torch.randn(1, hidden)
    traced = torch.compile(layer, backend="eager", fullgraph=True)
    with pytest.raises(Exception, match="(?i)unsupported|graph break|not supported"):
        traced(x, x, temb)


def test_an_explicit_fullgraph_false_is_accepted_and_true_is_refused(fresh_options):
    _load(primus_diffusion_compile={"enable": True, "fullgraph": False})
    chook.apply_compile(_Model(), CompileConfig.from_options())
    _load(primus_diffusion_compile={"enable": True, "fullgraph": True})
    with pytest.raises(ValueError, match=r"fullgraph: true is refused for a model with MoE layers"):
        chook.apply_compile(_Model(), CompileConfig.from_options())


def test_a_model_without_moe_layers_keeps_fullgraph_true(fresh_options):
    """No MoE layer to run eagerly: the config is applied as it is (a dense model)."""
    _load()
    model = _Model()
    model.ep_plan = lambda: None
    kwargs = []
    real = torch.nn.Module.compile

    def spy(self, *args, **kw):
        kwargs.append(kw)
        return real(self, *args, **kw)

    torch.nn.Module.compile = spy
    try:
        chook.apply_compile(model, CompileConfig(enable=True, backend="eager"))
    finally:
        torch.nn.Module.compile = real
    assert kwargs and all(k["fullgraph"] is True for k in kwargs)
    assert not any(getattr(b.img_mlp.forward, "_primus_run_eagerly", False) for b in model.blocks)


def test_run_eagerly_is_idempotent_and_a_copy_keeps_its_own_layer(fresh_options):
    _load()
    layer = _Layer()
    chook.run_eagerly(layer)
    first = layer.forward
    chook.run_eagerly(layer)
    assert layer.forward is first and layer.forward._primus_run_eagerly
    twin = copy.deepcopy(layer)
    assert (
        twin.forward.__self__ is twin
    )  # the copy's forward runs on the copy's parameters, not on the original's
    x = torch.randn(2, 4)
    with torch.no_grad():
        twin.proj.weight.mul_(2)
    assert not torch.equal(twin(x), layer(x))


# ---------------------------------------------------------------- setup: the refusals that are gone, the one that is new


def test_expert_parallel_setup_accepts_compile(fresh_options):
    _load(**ENABLE)
    _validate_ep()


def test_token_choice_setup_accepts_compile_at_ep_size_1(fresh_options):
    _load(primus_diffusion_moe=TC, **ENABLE)
    _validate_ep(ep=1)


def test_the_other_refusals_of_expert_parallelism_still_hold_with_compile(fresh_options):
    _load(**ENABLE)
    with pytest.raises(ValueError, match="LoRA"):
        _validate_ep(lora=True)
    with pytest.raises(ValueError, match="'dpo' objective"):
        _validate_ep(objective="dpo")


@pytest.mark.parametrize(
    "sections, moe, refused",
    [
        ({"primus_diffusion_compile": {"enable": True, "fullgraph": True}}, True, True),
        ({"primus_diffusion_compile": {"enable": True, "fullgraph": False}}, True, False),
        ({"primus_diffusion_compile": {"enable": True}}, True, False),  # unset: the mode picks false
        ({"primus_diffusion_compile": {"enable": True, "fullgraph": True}}, False, False),  # no MoE layer
        ({"primus_diffusion_compile": {"enable": False, "fullgraph": True}}, True, False),  # compile off
        ({}, True, False),
    ],
)
def test_an_explicit_fullgraph_true_is_refused_for_a_model_with_moe_layers(
    fresh_options, sections, moe, refused
):
    _load(**sections)
    if refused:
        with pytest.raises(
            ValueError,
            match=r"primus_diffusion_compile\.fullgraph: true is refused for a model with MoE layers",
        ):
            check_moe_fullgraph(moe)
    else:
        check_moe_fullgraph(moe)


def _trainer_validate(monkeypatch, parallelism, model_name="nucleus_moe"):
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    monkeypatch.setenv("WORLD_SIZE", str(parallelism.get("ep_size", 1)))
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    args = SimpleNamespace(sections={"parallelism": parallelism, "optimizer": {}}, model={"name": model_name})
    trainer._validate_ep(args)


class _PastTheModelCheck(Exception):
    """Raised by the stand-in for the first step of ``init()`` after the model is built and the fullgraph check has passed."""


def _trainer_init_until_the_model_check(monkeypatch, model):
    """``DiffusersTrainer.init()`` with ``model`` as the loaded model, up to the step after the ``fullgraph`` check: it raises the check's
    ``ValueError`` or :class:`_PastTheModelCheck`."""
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    def past(*_a, **_k):
        raise _PastTheModelCheck

    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    trainer.backend_args = SimpleNamespace(
        sections={"training": {}}, model={"name": "nucleus_moe", "config": {}}
    )
    trainer.pmesh = SimpleNamespace(ep_mesh=None)
    trainer.device_type = "cpu"  # setup() chooses it with the mesh
    trainer.registration = SimpleNamespace(primus_cls=SimpleNamespace(load=lambda *_a, **_k: model))
    monkeypatch.setattr(trainer, "_meta_build_mode", lambda: None)
    monkeypatch.setattr(trainer, "_apply_profile_to_model", past)
    trainer.init()


@pytest.mark.parametrize("router", ["expert_choice", "token_choice"])
def test_the_trainer_refuses_an_explicit_fullgraph_true_for_a_built_model_with_moe_layers(
    fresh_options, monkeypatch, router
):
    _load(
        primus_diffusion_compile={"enable": True, "fullgraph": True},
        **({"primus_diffusion_moe": TC} if router == "token_choice" else {}),
    )
    with pytest.raises(ValueError, match="fullgraph: true is refused for a model with MoE layers"):
        _trainer_init_until_the_model_check(monkeypatch, _model(router))


def test_a_nucleus_built_without_moe_layers_is_not_refused_for_fullgraph_true(fresh_options, monkeypatch):
    """The refusal follows the built model's ``ep_plan()`` as the compile hook does, not the class capability: a Nucleus with
    ``moe_enabled: false`` has no MoE layer to run eagerly."""
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer,
    )

    _load(primus_diffusion_compile={"enable": True, "fullgraph": True})
    model = PrimusNucleusMoEImageTransformer.load(
        {"arch": dict(ep_worker.ARCH, moe_enabled=False), "seed": 0}
    )
    assert chook.moe_layers(model) == []
    with pytest.raises(_PastTheModelCheck):
        _trainer_init_until_the_model_check(monkeypatch, model)


def test_setup_leaves_the_fullgraph_refusal_to_the_built_model(fresh_options, monkeypatch):
    """Setup cannot see the model's layers, so it no longer refuses on the class capability: the refusal comes with the built model
    (``init()``) and again from the compile hook."""
    _load(primus_diffusion_compile={"enable": True, "fullgraph": True})
    _trainer_validate(monkeypatch, {"ep_size": 2})
    with pytest.raises(ValueError, match="fullgraph: true is refused for a model with MoE layers"):
        chook.apply_compile(_model(), CompileConfig.from_options())


# ---------------------------------------------------------------- the performance policy keeps the default off


def test_the_policy_keeps_compile_off_for_every_model_with_moe_layers_and_honours_an_explicit_true(
    fresh_options,
):
    _load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_parallel={"sharding": "zero3"})
    for facts in (
        pol.Facts(fsdp=True, ep=2, moe_router=True),
        pol.Facts(fsdp=True, token_choice=True, moe_router=True),
        pol.Facts(
            fsdp=True, ep=1, moe_router=True
        ),  # expert choice at ep_size 1: the old default compiled it
    ):
        item = pol.resolve(facts, {}).items[pol.K_COMPILE]
        assert item.value is False and item.source == "pinned" and "opt-in" in item.note, item
        assert "a model that declares MoE layers" in item.note, item
        assert "refused at setup" not in item.note  # the refusal is gone: an explicit enable compiles
    _load(
        primus_diffusion_perf={"policy": "performance"},
        primus_diffusion_parallel={"sharding": "zero3"},
        **ENABLE,
    )
    for facts in (
        pol.Facts(fsdp=True, ep=2, moe_router=True),
        pol.Facts(fsdp=True, ep=1, moe_router=True),
    ):
        assert pol.resolve(facts, {}).value(pol.K_COMPILE) is True


def test_the_policy_still_compiles_a_model_without_moe_layers_by_default(fresh_options):
    """The pin is keyed on the MoE layers, not on the performance policy: a dense model at ep_size 1 keeps the default."""
    _load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_parallel={"sharding": "zero3"})
    assert pol.resolve(pol.Facts(fsdp=True), {}).value(pol.K_COMPILE) is True


# ---------------------------------------------------------------- the MoE pin under pipeline parallelism


def _moe_under_pp(pp_section=None, policy="performance", compile_section=None, **facts):
    """The compile item a policy resolves for a model with MoE layers under pipeline parallelism (``facts``: the router and the rest)."""
    sections = {
        "primus_diffusion_perf": {"policy": policy},
        "primus_diffusion_parallel": {"sharding": "zero3"},
    }
    if pp_section is not None:
        sections["primus_diffusion_pp"] = pp_section
    if compile_section is not None:
        sections["primus_diffusion_compile"] = compile_section
    _load(**sections)
    kw = dict(fsdp=True, pp=2, has_wrap_units=True, moe_router=True)
    kw.update(facts)
    return pol.resolve(pol.Facts(**kw), {}).items[pol.K_COMPILE]


PP_ON = [
    pytest.param(None, id="default_1f1b"),
    pytest.param({"schedule": "1f1b", "virtual_stages": 2}, id="interleaved_1f1b"),
    pytest.param({"schedule": "dualpipev", "virtual_stages": 2, "defer_wgrad": True}, id="dualpipev_defer"),
]
PP_OPT_IN = [
    pytest.param({"schedule": "gpipe"}, id="gpipe"),
    pytest.param({"schedule": "dualpipev", "virtual_stages": 2}, id="dualpipev_without_defer"),
    pytest.param({"schedule": "zbv", "virtual_stages": 2, "defer_wgrad": True}, id="zbv_defer"),
]


@pytest.mark.parametrize("ep", [1, 2], ids=["ep1", "ep2"])
@pytest.mark.parametrize("pp_section", PP_ON)
def test_the_policy_compiles_token_choice_under_pp_with_a_default_on_schedule(fresh_options, pp_section, ep):
    item = _moe_under_pp(pp_section, token_choice=True, ep=ep)
    assert item.value is True and item.source == "policy", item


@pytest.mark.parametrize("pp_section", PP_OPT_IN)
def test_the_policy_keeps_token_choice_under_pp_opt_in_for_the_other_schedules(fresh_options, pp_section):
    item = _moe_under_pp(pp_section, token_choice=True, ep=2)
    assert item.value is False and item.source == "pinned", item
    assert (
        "opt-in" in item.note and "compile under pipeline parallelism is on by default only" in item.note
    ), item
    assert _moe_under_pp(pp_section, token_choice=True, ep=2, compile_section={"enable": True}).value is True


@pytest.mark.parametrize("ep", [1, 2], ids=["ep1", "ep2"])
@pytest.mark.parametrize("pp_section", PP_ON)
def test_the_policy_keeps_expert_choice_under_pp_opt_in(fresh_options, pp_section, ep):
    item = _moe_under_pp(pp_section, token_choice=False, ep=ep)
    assert item.value is False and item.source == "pinned", item
    assert "a model that declares MoE layers" in item.note and "opt-in" in item.note, item
    assert "only for router: token_choice under pipeline parallelism" in item.note, item
    assert (
        _moe_under_pp(pp_section, token_choice=False, ep=ep, compile_section={"enable": True}).value is True
    )


def test_the_policy_keeps_token_choice_without_pp_opt_in(fresh_options):
    """No step-time check without pipeline parallelism: the pin stays for token choice at any ep_size."""
    for ep in (1, 2):
        item = _moe_under_pp(None, pp=1, token_choice=True, ep=ep)
        assert item.value is False and item.source == "pinned", item
        assert "a model that declares MoE layers" in item.note and "opt-in" in item.note, item


def test_the_other_pins_still_come_before_the_token_choice_default_under_pp(fresh_options):
    """The lifted MoE pin leaves every later pin in place: quantized linears, DDP / ZeRO-1, CP, and a refusal of the pipeline."""
    for facts, why in (
        (dict(quantized=True), "quantized"),
        (dict(sharding="ddp"), "sharding ddp"),
        (dict(cp=2), "context parallelism"),
    ):
        item = _moe_under_pp(None, token_choice=True, ep=2, **facts)
        assert item.value is False and item.source == "pinned" and why in item.note, (facts, item)
    item = _moe_under_pp({"stage_metadata": "dynamic"}, token_choice=True, ep=2)
    assert item.value is False and "stage_metadata: dynamic" in item.note, item


def test_an_explicit_false_and_the_conservative_policy_win_over_the_token_choice_default_under_pp(
    fresh_options,
):
    item = _moe_under_pp(None, token_choice=True, ep=2, compile_section={"enable": False})
    assert item.value is False and item.source == "explicit", item
    item = _moe_under_pp(None, token_choice=True, ep=2, policy="conservative")
    assert item.value is False and item.source == "default", item


def test_the_policy_does_not_turn_compile_on_where_an_explicit_fullgraph_true_is_then_refused(fresh_options):
    """A token-choice model with an explicit ``fullgraph: true`` and no ``enable`` used to run eagerly; setup refuses that fullgraph once
    compile is on, so the default stays off for it (an explicit enable still gets the refusal, unchanged)."""
    item = _moe_under_pp(None, token_choice=True, ep=2, compile_section={"fullgraph": True})
    assert item.value is False and item.source == "pinned", item
    assert "fullgraph: true" in item.note and "refused for a model with MoE layers" in item.note, item
    # fullgraph: false is what a MoE model compiles with, so the default stays on
    for compile_section in ({"fullgraph": False}, {}):
        item = _moe_under_pp(None, token_choice=True, ep=2, compile_section=compile_section)
        assert item.value is True and item.source == "policy", (compile_section, item)
    # a dense model keeps fullgraph: true as its own default, explicit or not
    item = _moe_under_pp(None, moe_router=False, compile_section={"fullgraph": True})
    assert item.value is True and item.source == "policy", item
    # the refusal itself is unchanged: an explicit enable with an explicit fullgraph: true is refused for a model with MoE layers
    _load(primus_diffusion_compile={"enable": True, "fullgraph": True})
    with pytest.raises(ValueError, match="fullgraph: true is refused for a model with MoE layers"):
        check_moe_fullgraph(True)
