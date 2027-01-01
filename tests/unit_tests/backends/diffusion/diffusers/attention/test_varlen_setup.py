###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Packed variable-length batches: capability declarations, setup refusals, the perf-policy compile pin, hook
registration and the data path (CPU)."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.attention import varlen  # noqa: E402
from primus.backends.diffusion.diffusers.data import (  # noqa: E402
    latents as latents_mod,
)
from primus.backends.diffusion.diffusers.data import packing as pk  # noqa: E402
from primus.backends.diffusion.diffusers.data.config import DataConfig  # noqa: E402
from primus.backends.diffusion.diffusers.interface import Capabilities  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from primus.backends.diffusion.diffusers.models.qwen_image.model import (  # noqa: E402
    PrimusQwenImageTransformer,
)
from primus.backends.diffusion.diffusers.models.wan.a14b import (  # noqa: E402
    PrimusWan22A14BTransformer,
)
from primus.backends.diffusion.diffusers.models.wan.model import (  # noqa: E402
    PrimusWanTransformer,
)
from primus.backends.diffusion.diffusers.perf import policy as pp  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.data.helpers import (  # noqa: E402
    write_dataset,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

SECTIONS = {"parallelism": {}, "data": {"source": "latents"}}


@pytest.fixture(autouse=True)
def _declared(fresh_options):
    components.load_all()
    yield


def load(**sections):
    options.load(sections)
    options.validate()


# ------------------------------------------------------------------ capabilities
@pytest.mark.parametrize(
    "cls",
    [PrimusWanTransformer, PrimusWan22A14BTransformer, PrimusQwenImageTransformer],
)
def test_the_models_declare_varlen(cls):
    assert cls.capabilities.varlen is True


def test_validate_model_refuses_a_model_without_the_capability():
    class NoVarlen:
        capabilities = Capabilities()

    load(primus_diffusion_varlen={"enable": True})
    with pytest.raises(ValueError, match="does not declare support for packed variable-length"):
        varlen.validate_model(NoVarlen)
    varlen.validate_model(PrimusWanTransformer)


def test_disabled_means_no_checks_and_no_hook():
    load()
    assert not varlen.enabled()
    varlen.validate_model(type("X", (), {"capabilities": Capabilities()}))
    varlen.validate_options({"parallelism": {"sp_size": 4}, "data": {"source": "preference_pairs"}})
    assert not varlen.VarlenBuildHook().applies(None, None)


def test_the_hook_refuses_a_model_without_the_capability():
    load(primus_diffusion_varlen={"enable": True})

    class M(tm.TinyWan):
        capabilities = Capabilities()

    torch.manual_seed(0)
    with pytest.raises(ValueError, match="does not declare support"):
        varlen.VarlenBuildHook().apply(M(**tm.WAN_CONFIG), None)


def test_the_hook_refuses_fp8_attention():
    load(primus_diffusion_varlen={"enable": True}, primus_diffusion_attention={"backend": "fp8"})
    with pytest.raises(ValueError, match="fp8"):
        varlen.VarlenBuildHook().apply(tm.tiny_wan(), None)


# ------------------------------------------------------------------ refusals (v1 policy)
def test_refuses_context_parallelism():
    load(primus_diffusion_varlen={"enable": True})
    with pytest.raises(ValueError, match="context parallelism"):
        varlen.validate_options({**SECTIONS, "parallelism": {"sp_size": 2}})
    varlen.validate_options({**SECTIONS, "parallelism": {"sp_size": 1}})


@pytest.mark.parametrize("key", ["pp_size", "ep_size", "pipeline_parallel_size", "expert_parallel_size"])
def test_refuses_pipeline_and_expert_parallelism(key):
    load(primus_diffusion_varlen={"enable": True})
    with pytest.raises(ValueError, match="pipeline or expert parallelism"):
        varlen.validate_options({**SECTIONS, "parallelism": {key: 2}})
    varlen.validate_options({**SECTIONS, "parallelism": {key: 1}})


def test_the_pp_refusal_stays_until_the_state_is_bound_per_forward():
    """The holder serves one forward followed by its backward; 1F1B pipeline schedules run several forwards before
    their backwards, so PP x varlen must stay refused until the state is bound to the checkpoint (varlen.md, "Design:
    binding the state through the checkpoint context_fn")."""
    load(primus_diffusion_varlen={"enable": True})
    assert varlen._UNSUPPORTED_PARALLELISM.search("pp_size") and varlen._UNSUPPORTED_PARALLELISM.search(
        "pp_degree"
    )
    with pytest.raises(ValueError, match="pipeline or expert parallelism"):
        varlen.validate_options({**SECTIONS, "parallelism": {"pp_size": 2}})
    # off: no refusal, so the check is about varlen, not about pp_size in general
    load(primus_diffusion_varlen={"enable": False})
    varlen.validate_options({**SECTIONS, "parallelism": {"pp_size": 2}})


def test_refuses_explicit_compile_and_allows_compile_off():
    load(primus_diffusion_varlen={"enable": True}, primus_diffusion_compile={"enable": True})
    with pytest.raises(ValueError, match="torch.compile"):
        varlen.validate_options(SECTIONS)
    load(primus_diffusion_varlen={"enable": True}, primus_diffusion_compile={"enable": False})
    varlen.validate_options(SECTIONS)


def test_refuses_fp8_attention_backend():
    load(primus_diffusion_varlen={"enable": True}, primus_diffusion_attention={"backend": "fp8"})
    with pytest.raises(ValueError, match="FP8 variable-length"):
        varlen.validate_options(SECTIONS)
    for ok in ("sdpa", "flash"):
        load(primus_diffusion_varlen={"enable": True}, primus_diffusion_attention={"backend": ok})
        varlen.validate_options(SECTIONS)


@pytest.mark.parametrize("source", ["flux_precomputed", "flux_precomputed_eval", "preference_pairs", "unset"])
def test_refuses_sources_without_a_text_mask(source):
    load(primus_diffusion_varlen={"enable": True})
    with pytest.raises(ValueError, match="per-sample text mask"):
        varlen.validate_options({"parallelism": {}, "data": {"source": source}})


@pytest.mark.parametrize("source", ["latents", "online", "synthetic_latents"])
def test_accepts_sources_with_a_text_mask(source):
    load(primus_diffusion_varlen={"enable": True})
    varlen.validate_options({"parallelism": {}, "data": {"source": source}})


def test_unknown_varlen_option_is_rejected():
    options.load({"primus_diffusion_varlen": {"enabel": True}})
    with pytest.raises(ValueError, match="enabel"):
        options.validate()


# ------------------------------------------------------------------ perf policy
def test_performance_policy_pins_compile_off_under_varlen():
    load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_varlen={"enable": True})
    res = pp.resolve(pp.Facts(fsdp=True, varlen=True), {})
    item = res.items[pp.K_COMPILE]
    assert item.value is False and item.source == "pinned" and "varlen" in item.note
    load(primus_diffusion_perf={"policy": "performance"})
    assert pp.resolve(pp.Facts(fsdp=True), {}).items[pp.K_COMPILE].value is True  # the default without varlen


def test_explicit_compile_wins_in_the_policy_but_setup_refuses_it():
    load(
        primus_diffusion_perf={"policy": "performance"},
        primus_diffusion_varlen={"enable": True},
        primus_diffusion_compile={"enable": True},
    )
    assert pp.resolve(pp.Facts(fsdp=True, varlen=True), {}).items[pp.K_COMPILE].source == "explicit"
    with pytest.raises(ValueError, match="torch.compile"):
        varlen.validate_options(SECTIONS)


# ------------------------------------------------------------------ hook registration
def test_hook_is_registered_between_attention_and_quantization():
    from primus.backends.diffusion.diffusers.protocols import extension_points

    hooks = {h.name: h.order for h in extension_points.model_build_hooks}
    assert hooks["varlen"] == varlen.VARLEN_HOOK_ORDER
    assert hooks["attention"] < hooks["varlen"] < hooks["quantization"]


# ------------------------------------------------------------------ data path
class _Model:
    def conditioning_adapter(self):
        from primus.backends.diffusion.diffusers.models.wan.conditioning import (
            WanConditioningAdapter,
        )

        return WanConditioningAdapter(text_len=6, text_dim=8)


def test_resolve_adapter_wraps_only_when_enabled():
    load()
    assert not isinstance(latents_mod.resolve_adapter(_Model(), "auto"), pk.VarlenAdapter)
    load(primus_diffusion_varlen={"enable": True})
    assert isinstance(latents_mod.resolve_adapter(_Model(), "auto"), pk.VarlenAdapter)
    with pytest.raises(ValueError, match="conditioning adapter"):
        latents_mod.resolve_adapter(object(), "auto")


def test_adapter_none_with_varlen_is_refused_when_the_adapter_is_resolved():
    """The packing is attached by the conditioning adapter, so ``adapter: none`` has no source for it: refused with the
    option named, not at the first ``predict`` (where the batch is found to carry no packing)."""
    load()
    assert latents_mod.resolve_adapter(_Model(), "none") is None  # varlen off: the raw batch, as before
    load(primus_diffusion_varlen={"enable": True})
    with pytest.raises(ValueError, match="primus_diffusion_varlen.enable needs .*adapter != none"):
        latents_mod.resolve_adapter(_Model(), "none")


def test_latents_batches_carry_the_text_packing_through_the_engine_move(tmp_path):
    from primus.backends.diffusion.diffusers.engine.engine import _to_device

    load(primus_diffusion_varlen={"enable": True})
    ds = write_dataset(tmp_path, [(16, 16, 5)] * 4, text_dim=8, text_len=6)
    cfg = DataConfig(batch_size=2, text_len=6, shuffle=False, prefetch=0, read_retries=1, retry_backoff_s=0.0)
    source = latents_mod.LatentsSource(ds, cfg, adapter=latents_mod.resolve_adapter(_Model(), "auto"))
    batch = next(iter(source))
    packing = batch["conditioning"][pk.CONDITIONING_KEY]
    # write_dataset: sample i has 2 + i % 5 real text rows
    assert packing["lengths"] == (2, 3) and packing["cu_seqlens"].tolist() == [0, 2, 5]
    moved = _to_device(batch, "cpu")
    moved_packing = moved["conditioning"][pk.CONDITIONING_KEY]
    assert moved_packing["lengths"] == (2, 3) and moved_packing["max_seqlen"] == 3
    assert moved_packing["cu_seqlens"].dtype == torch.int32 and moved_packing["mask"].dtype == torch.bool
    assert moved["conditioning"]["encoder_hidden_states"].shape == (2, 6, 8)


# ------------------------------------------------------------------ the trainer calls the checks
@pytest.mark.parametrize(
    "sections, extra, msg",
    [
        (
            {"parallelism": {"sp_size": 2}, "data": {"source": "latents"}, "training": {}},
            {},
            "context parallelism",
        ),
        (
            {"parallelism": {}, "data": {"source": "latents"}, "training": {}},
            {"primus_diffusion_compile": {"enable": True}},
            "torch.compile",
        ),
        ({"parallelism": {}, "data": {"source": "flux_precomputed"}, "training": {}}, {}, "text mask"),
    ],
)
def test_trainer_option_checks_refuse_varlen_combinations(sections, extra, msg):
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    load(primus_diffusion_varlen={"enable": True}, **extra)
    with pytest.raises(ValueError, match=msg):
        DiffusersTrainer._validate_run_options(SimpleNamespace(sections=sections))
    load(**extra)  # varlen not enabled: only options.validate() runs here, not the trainer's varlen checks
    options.validate()


def test_trainer_setup_checks_the_model_capability(monkeypatch):
    """``setup`` calls ``varlen.validate_model`` right after the capability requests."""
    import inspect

    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    src = inspect.getsource(DiffusersTrainer.setup)
    assert src.index("registry.validate_requests") < src.index("varlen.validate_model")


def test_an_all_zero_cached_text_stops_the_run_naming_the_sample(tmp_path):
    import glob

    load(primus_diffusion_varlen={"enable": True})
    ds = write_dataset(tmp_path, [(16, 16, 5)] * 2, text_dim=8, text_len=6)
    bad = sorted(glob.glob(f"{ds}/**/s00001.meta", recursive=True))[0]
    d = torch.load(bad, weights_only=True)
    d["text_embeddings"] = torch.zeros_like(d["text_embeddings"])
    torch.save(d, bad)
    cfg = DataConfig(batch_size=2, text_len=6, shuffle=False, prefetch=0, read_retries=1, retry_backoff_s=0.0)
    source = latents_mod.LatentsSource(ds, cfg, adapter=latents_mod.resolve_adapter(_Model(), "auto"))
    with pytest.raises(ValueError, match="s00001.meta"):
        next(iter(source))


def test_trainer_option_checks_refuse_validation_sampling():
    from types import SimpleNamespace

    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    load(primus_diffusion_varlen={"enable": True}, primus_diffusion_validation={"every_n_steps": 10})
    with pytest.raises(ValueError, match="validation sampling"):
        DiffusersTrainer._validate_run_options(
            SimpleNamespace(sections={"parallelism": {}, "data": {"source": "latents"}, "training": {}})
        )


# ------------------------------------------------------------------ the capability claim matches the behaviour
def _latents_source_batch(kind, lengths=(2, 3), width=6):
    """A batch in the layout the ``latents`` source produces (``text_embeds`` / ``text_mask``; Qwen-Image names its
    text ``prompt_embeds``), one allowed source, for each model's own conditioning adapter."""
    b = len(lengths)
    mask = torch.arange(width).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)
    if kind == "wan":
        return {
            "latents": torch.randn(b, 4, 2, 4, 4),
            "text_embeds": torch.randn(b, width, tm.WAN_CONFIG["text_dim"]),
            "text_mask": mask,
        }
    if kind == "qwen":
        return {
            "latents": torch.randn(b, 4, 1, 4, 4),
            "prompt_embeds": torch.randn(b, width, tm.QWEN_CONFIG["joint_attention_dim"]),
            "prompt_embeds_mask": mask,
        }
    return {"latents": torch.randn(b, 16, 4, 4), "text_embeds": torch.randn(b, width, 32), "text_mask": mask}


def _a_source_can_feed(model, kind) -> bool:
    adapter = pk.VarlenAdapter(model.conditioning_adapter())
    try:
        _, cond = adapter.adapt(_latents_source_batch(kind))
    except (KeyError, ValueError):
        return False
    return pk.CONDITIONING_KEY in cond


@pytest.mark.parametrize(
    "kind, make, cls",
    [
        ("wan", lambda: tm.tiny_wan(), PrimusWanTransformer),
        ("qwen", lambda: tm.tiny_qwen_image(), PrimusQwenImageTransformer),
        ("flux", lambda: PrimusFluxTransformer(**tm.FLUX_CONFIG), PrimusFluxTransformer),
    ],
)
def test_a_model_declares_varlen_only_if_an_allowed_source_can_feed_it(kind, make, cls):
    """Capability claim and behaviour must agree: a model that declares ``varlen`` must be able to turn a batch of
    an allowed data source into a text packing; a model no source can feed must not declare it (and is refused).
    """
    load(primus_diffusion_varlen={"enable": True})
    feedable = _a_source_can_feed(make(), kind)
    assert cls.capabilities.varlen is feedable
    if not feedable:
        with pytest.raises(ValueError, match="does not declare support"):
            varlen.validate_model(cls)


def test_flux_is_refused_at_setup_with_a_clear_message():
    load(primus_diffusion_varlen={"enable": True})
    assert PrimusFluxTransformer.capabilities.varlen is False
    with pytest.raises(ValueError, match="PrimusFluxTransformer does not declare support"):
        varlen.validate_model(PrimusFluxTransformer)
    with pytest.raises(ValueError, match="does not declare support"):
        varlen.VarlenBuildHook().apply(PrimusFluxTransformer(**tm.FLUX_CONFIG), None)


# ------------------------------------------------------------------ Wan image-to-video is refused
def test_image_to_video_wan_is_refused_at_build():
    load(primus_diffusion_varlen={"enable": True}, primus_diffusion_attention={"backend": "sdpa"})
    model = tm.tiny_wan()
    model.blocks[0].attn2.add_k_proj = torch.nn.Linear(8, 32)  # the I2V image cross-attention branch
    with pytest.raises(ValueError, match="image-to-video Wan"):
        varlen.VarlenBuildHook().apply(model, None)
    varlen.VarlenBuildHook().apply(tm.tiny_wan(), None)  # text-to-video is unaffected


def test_image_conditioning_is_refused_at_the_forward_with_a_clear_message():
    load(primus_diffusion_varlen={"enable": True}, primus_diffusion_attention={"backend": "sdpa"})
    model = tm.tiny_wan()
    varlen.VarlenBuildHook().apply(model, None)
    latents, t, cond = tm.wan_batch(2)
    cond = dict(cond, encoder_hidden_states_image=torch.randn(2, 4, 8))
    cond[pk.CONDITIONING_KEY] = pk.TextPacking([3, 5], text_len=5).as_dict()
    with pytest.raises(ValueError, match="image-to-video"):
        model.predict(latents, t, cond)
