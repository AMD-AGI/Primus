###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Wan 2.2 T2V A14B on the diffusers path (CPU, tiny): registration, expert window and routing at the boundary, the
truncated sigma draw, diffusers-layout checkpoints of both experts, and stock-diffusers compatibility."""

import inspect
import json
import math

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from diffusers import WanPipeline, WanTransformer3DModel  # noqa: E402

from primus.backends.diffusion.diffusers import registry  # noqa: E402
from primus.backends.diffusion.diffusers.models.wan import a14b  # noqa: E402
from primus.backends.diffusion.diffusers.models.wan.a14b import (  # noqa: E402
    HIGH_NOISE,
    LOW_NOISE,
    PrimusWan22A14BTransformer,
    assemble_pipeline,
    expert_for_sigma,
    expert_for_timestep,
)
from primus.backends.diffusion.diffusers.models.wan.model import (  # noqa: E402
    PrimusWanTransformer,
)
from primus.backends.diffusion.diffusers.objectives.timesteps import (  # noqa: E402
    TimestepSampler,
)
from tests.unit_tests.backends.diffusion.diffusers.models import (  # noqa: E402
    checkpoint_edit as ckpt,
)

CFG = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=2,
    attention_head_dim=16,
    in_channels=4,
    out_channels=4,
    text_dim=16,
    freq_dim=16,
    ffn_dim=32,
    num_layers=2,
)
B = 0.875


def tiny(stage=HIGH_NOISE, seed=0, boundary=B):
    torch.manual_seed(seed)
    return PrimusWan22A14BTransformer(**CFG).configure_stage(stage, boundary)


def inputs(b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(b, 4, 2, 4, 4, generator=g),
        torch.rand(b, generator=g),
        torch.randn(b, 5, 16, generator=g),
    )


def write_pipeline(root, boundary=B, with_index=True):
    """A tiny Wan 2.2 A14B pipeline directory: two experts with different weights."""
    high, low = tiny(HIGH_NOISE, seed=1), tiny(LOW_NOISE, seed=2)
    high.save_pretrained(root / "transformer")
    low.save_pretrained(root / "transformer_2")
    if with_index:
        (root / "model_index.json").write_text(
            json.dumps(
                {
                    "_class_name": "WanPipeline",
                    "boundary_ratio": boundary,
                    "transformer": ["diffusers", "WanTransformer3DModel"],
                    "transformer_2": ["diffusers", "WanTransformer3DModel"],
                }
            )
        )
    return high, low


@pytest.mark.parametrize("layout", ["single", "sharded"])
def test_load_refuses_a_missing_or_an_unexpected_key(tmp_path, layout):
    """A tiny expert saved by stock diffusers under ``transformer/``: the untouched copy loads, a copy with one key
    dropped, one added, or both, is refused with the key names."""
    stock = WanTransformer3DModel(**CFG)
    ckpt.check_strict_load(
        lambda path: PrimusWan22A14BTransformer.load(
            {"load_from_pretrained_path": path, "stage": HIGH_NOISE, "boundary_ratio": B}
        ),
        stock,
        tmp_path,
        layout,
        sub="transformer",
    )


# ---------------------------------------------------------------------------------------------- registration
def test_registered_with_wan21_hooks_and_no_reference_profile():
    reg = registry.get_by_name("wan2_2_a14b")
    assert reg.primus_cls is PrimusWan22A14BTransformer and reg.diffusers_cls is WanTransformer3DModel
    assert registry.get_by_name("wan").primus_cls is PrimusWanTransformer  # Wan 2.1 is unchanged
    caps = PrimusWan22A14BTransformer.capabilities
    assert caps.cp and caps.fp8 and caps.mx and caps.lora
    assert (
        not caps.reference_objective_profiles
        and PrimusWanTransformer.capabilities.reference_objective_profiles
    )
    m = tiny()
    assert len(m.fsdp_wrap_units()) == CFG["num_layers"] and m.cp_plan() is not None
    registry.validate_requests(m, {"cp": 2, "fp8": True, "mx": True, "lora": True})
    assert m.quant_filters().matches("blocks.0.attn1.to_q") and not m.quant_filters().matches("proj_out")


# ---------------------------------------------------------------------------------------------- shapes, keys
@pytest.mark.parametrize("stage", [HIGH_NOISE, LOW_NOISE])
def test_predict_shape_matches_stock_diffusers(stage):
    m = tiny(stage)
    x, t, text = inputs()
    out = m.predict(x, t, {"encoder_hidden_states": text})
    assert out.shape == x.shape and torch.isfinite(out).all()
    stock = WanTransformer3DModel(**CFG)
    stock.load_state_dict(m.state_dict())
    with torch.no_grad():
        ref = stock(hidden_states=x, timestep=t * 1000, encoder_hidden_states=text, return_dict=False)[0]
        torch.testing.assert_close(m.predict(x, t, {"encoder_hidden_states": text}), ref)


def test_state_dict_keys_match_diffusers_and_experts_are_independent():
    high, low = tiny(HIGH_NOISE, seed=1), tiny(LOW_NOISE, seed=2)
    stock_keys = set(WanTransformer3DModel(**CFG).state_dict())
    assert set(high.state_dict()) == stock_keys == set(low.state_dict())
    assert high.export_map() is None  # diffusers names are kept
    assert not torch.equal(high.state_dict()["proj_out.weight"], low.state_dict()["proj_out.weight"])


# ---------------------------------------------------------------------------------------------- stage and window
def test_stage_and_boundary_are_validated():
    m = PrimusWan22A14BTransformer(**CFG)
    with pytest.raises(ValueError, match="needs model.config.stage"):
        m.sigma_window()  # an expert without a stage would train over the whole range
    for bad in (0.0, 1.0, -0.1, 1.5, "x", None):
        with pytest.raises(ValueError, match="boundary_ratio"):
            m.configure_stage(HIGH_NOISE, bad)
    with pytest.raises(ValueError, match="stage"):
        m.configure_stage("both", B)


def test_sigma_window_mode_is_validated_and_defaults_to_truncate():
    assert tiny().window_mode == "truncate"
    assert tiny().configure_stage(HIGH_NOISE, B, "clamp").window_mode == "clamp"
    with pytest.raises(ValueError, match="sigma_window_mode"):
        tiny().configure_stage(HIGH_NOISE, B, "squash")


def test_sigma_window_per_stage():
    assert tiny(HIGH_NOISE).sigma_window() == (B, 1.0)
    assert tiny(LOW_NOISE).sigma_window() == (0.0, B)
    assert tiny(LOW_NOISE, boundary=0.5).sigma_window() == (0.0, 0.5)
    assert PrimusWanTransformer.sigma_window(tiny()) is None  # Wan 2.1 has no window (the mixin default)


def test_expert_routing_at_the_boundary():
    below = math.nextafter(B, 0.0)
    assert expert_for_sigma(B, B) == HIGH_NOISE  # the boundary itself belongs to the high-noise expert
    assert expert_for_sigma(below, B) == LOW_NOISE
    assert expert_for_sigma(1.0, B) == HIGH_NOISE and expert_for_sigma(0.0, B) == LOW_NOISE
    assert tiny().expert_for(B) == HIGH_NOISE and tiny().expert_for(below) == LOW_NOISE
    for t in (0.0, 1.0, 500.0, 874.999, 875.0, 875.001, 999.0, 1000.0):  # timestep = sigma * 1000
        assert expert_for_timestep(t, B) == (HIGH_NOISE if t >= 875.0 else LOW_NOISE)
        assert expert_for_sigma(t / 1000.0, B) == expert_for_timestep(t, B)


def test_routing_rule_is_the_one_stock_diffusers_pipeline_uses():
    """The diffusers pipeline runs ``transformer`` when ``t >= boundary_ratio * num_train_timesteps`` and
    ``transformer_2`` otherwise; if that source changes, this rule (and the window) must be revisited."""
    src = inspect.getsource(WanPipeline.__call__)
    assert "boundary_timestep = self.config.boundary_ratio * self.scheduler.config.num_train_timesteps" in src
    assert "boundary_timestep is None or t >= boundary_timestep" in src
    assert "current_model = self.transformer_2" in src


@pytest.mark.parametrize("stage", [HIGH_NOISE, LOW_NOISE])
@pytest.mark.parametrize(
    "scheme,shift", [("shifted", 3.0), ("uniform", 1.0), ("logit_normal", 1.0), ("logit_normal", 3.0)]
)
def test_windowed_draw_stays_in_the_expert_window_without_a_point_mass(stage, scheme, shift):
    lo, hi = tiny(stage).sigma_window()
    s = TimestepSampler(scheme=scheme, shift=shift, sigma_min=lo, sigma_max=hi, truncate=True)
    sigma = s.sample(20000, torch.Generator().manual_seed(0))
    assert sigma.min() >= lo and sigma.max() <= hi
    edge = (sigma == lo).float().mean() + (sigma == hi).float().mean()
    assert edge < 0.01  # a clamped draw would put ~30-70 % of the samples on the boundary


@pytest.mark.parametrize("stage", [HIGH_NOISE, LOW_NOISE])
def test_windowed_draw_is_the_conditional_distribution(stage):
    """Truncating equals rejection sampling from the unwindowed draw: same quantiles."""
    lo, hi = tiny(stage).sigma_window()
    for scheme, shift in (("shifted", 3.0), ("logit_normal", 1.0)):
        full = TimestepSampler(scheme=scheme, shift=shift).sample(400000, torch.Generator().manual_seed(1))
        kept = full[(full >= lo) & (full <= hi)]
        got = TimestepSampler(scheme=scheme, shift=shift, sigma_min=lo, sigma_max=hi, truncate=True).sample(
            50000, torch.Generator().manual_seed(2)
        )
        q = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])
        assert torch.allclose(torch.quantile(kept, q), torch.quantile(got, q), atol=0.01), (scheme, shift)


def test_unwindowed_draw_is_unchanged_and_mode_cannot_be_truncated():
    g = lambda: torch.Generator().manual_seed(3)  # noqa: E731
    for scheme in ("uniform", "shifted", "logit_normal", "mode"):
        plain = TimestepSampler(scheme=scheme, shift=3.0)
        assert torch.equal(
            plain.sample(8, g()), TimestepSampler(scheme=scheme, shift=3.0, truncate=True).sample(8, g())
        )
    with pytest.raises(ValueError, match="mode"):
        TimestepSampler(scheme="mode", sigma_min=0.5, truncate=True)


# ---------------------------------------------------------------------------------------------- loading
def test_load_picks_the_expert_of_the_stage_from_a_pipeline_dir(tmp_path):
    high, low = write_pipeline(tmp_path)
    x, t, text = inputs()
    cond = {"encoder_hidden_states": text}
    base = {"load_from_pretrained_path": str(tmp_path)}  # boundary_ratio from model_index.json
    with torch.no_grad():
        h = PrimusWan22A14BTransformer.load({**base, "stage": "high_noise"})
        lo = PrimusWan22A14BTransformer.load({**base, "stage": "low_noise"})
        torch.testing.assert_close(h.predict(x, t, cond), high.predict(x, t, cond))
        torch.testing.assert_close(lo.predict(x, t, cond), low.predict(x, t, cond))
    assert (h.stage, h.boundary_ratio, h.sigma_window()) == (HIGH_NOISE, B, (B, 1.0))
    assert (lo.stage, lo.sigma_window()) == (LOW_NOISE, (0.0, B))
    assert isinstance(h, PrimusWan22A14BTransformer)


def test_load_validates_stage_boundary_and_paths(tmp_path):
    write_pipeline(tmp_path / "idx")
    write_pipeline(tmp_path / "noidx", with_index=False)
    for sub in (
        "transformer",
        "transformer_2",
    ):  # no model_index.json and no sidecar: nothing records the boundary
        (tmp_path / "noidx" / sub / "primus_wan.json").unlink()
    load = PrimusWan22A14BTransformer.load
    with pytest.raises(ValueError, match="stage is required"):
        load({"load_from_pretrained_path": str(tmp_path / "idx")})
    with pytest.raises(ValueError, match="stage is required"):
        load({"load_from_pretrained_path": str(tmp_path / "idx"), "stage": "both"})
    with pytest.raises(ValueError, match="required"):
        load({"stage": "high_noise"})
    with pytest.raises(ValueError, match="boundary_ratio is not set"):
        load({"load_from_pretrained_path": str(tmp_path / "noidx"), "stage": "high_noise"})
    assert (
        load(
            {
                "load_from_pretrained_path": str(tmp_path / "noidx"),
                "stage": "low_noise",
                "boundary_ratio": 0.9,
            }
        ).boundary_ratio
        == 0.9
    )
    with pytest.raises(ValueError, match=r"in \(0, 1\)"):
        load(
            {"load_from_pretrained_path": str(tmp_path / "idx"), "stage": "high_noise", "boundary_ratio": 1.0}
        )
    (tmp_path / "idx" / "transformer_2" / "config.json").unlink()
    with pytest.raises(ValueError, match="transformer_2/config.json"):
        load({"load_from_pretrained_path": str(tmp_path / "idx"), "stage": "low_noise"})


def _stock_pipeline(root):
    """A pipeline directory as diffusers ships it: no ``primus_wan.json`` next to the weights, so nothing but the
    folder name says which expert a directory holds."""
    high, low = write_pipeline(root)
    for sub in ("transformer", "transformer_2"):
        (root / sub / "primus_wan.json").unlink()
    return high, low


#: ``model_index.json`` of a pipeline that has one expert: Wan 2.1, and a single-expert Wan 2.2 one
ONE_EXPERT_INDEXES = [
    pytest.param(
        {"_class_name": "WanPipeline", "transformer": ["diffusers", "WanTransformer3DModel"]}, id="wan21"
    ),
    pytest.param(
        {
            "_class_name": "WanPipeline",
            "transformer": ["diffusers", "WanTransformer3DModel"],
            "transformer_2": [None, None],
        },
        id="single_expert",
    ),
]


@pytest.mark.parametrize("stage,sub", [(LOW_NOISE, "transformer"), (HIGH_NOISE, "transformer_2")])
@pytest.mark.parametrize("index", ["a14b_index", "no_index", "unreadable_index"])
def test_a_subfolder_that_is_the_other_experts_is_refused(tmp_path, stage, sub, index):
    """An explicit ``subfolder`` skipped the stage-to-folder mapping: ``stage: low_noise`` with ``subfolder:
    transformer`` loaded the high-noise weights and trained them as the low-noise expert, with nothing to say so.
    It is refused when the pipeline's ``model_index.json`` lists a ``transformer_2`` with a class and when nothing readable says
    that the pipeline has one expert (a hub id has no local index to read); the message does not say what the path
    is."""
    _stock_pipeline(tmp_path)
    if index == "no_index":
        (tmp_path / "model_index.json").unlink()
    elif index == "unreadable_index":
        (tmp_path / "model_index.json").write_text("{not json")
    other = HIGH_NOISE if stage == LOW_NOISE else LOW_NOISE
    with pytest.raises(
        ValueError,
        match=rf"subfolder '{sub}' is the folder of the {other} expert in a Wan 2.2 A14B pipeline.*"
        rf"stage is {stage}.*Remove subfolder.*set stage: {other}",
    ) as err:
        PrimusWan22A14BTransformer.load(
            {
                "load_from_pretrained_path": str(tmp_path),
                "stage": stage,
                "subfolder": sub,
                "boundary_ratio": B,
            }
        )
    assert str(tmp_path) not in str(err.value)


def test_the_refusal_for_a_path_that_is_not_a_local_directory_says_a_local_copy_loads_as_given():
    """A hub id has no index to read here, so the other expert's folder is refused on trust. Both remedies of the
    message fail for a hub id of a single-expert pipeline (it has no ``transformer_2``, and the other stage trains the
    other noise window), so the message says what does work: a local copy loads the subfolder as given, which the
    test above shows for a readable index that lists one expert. A local directory gets no such sentence."""
    with pytest.raises(
        ValueError, match=r"is the folder of the high_noise expert.*local copy of a pipeline"
    ) as err:
        PrimusWan22A14BTransformer.load(
            {
                "load_from_pretrained_path": "some-org/some-single-expert-pipeline",
                "stage": LOW_NOISE,
                "subfolder": "transformer",
                "boundary_ratio": B,
            }
        )
    assert "not a local directory" in str(err.value) and "loads this subfolder as given" in str(err.value)


def test_the_refusal_for_a_local_directory_has_no_local_copy_sentence(tmp_path):
    _stock_pipeline(tmp_path)
    (tmp_path / "model_index.json").unlink()
    with pytest.raises(ValueError, match="is the folder of the high_noise expert") as err:
        PrimusWan22A14BTransformer.load(
            {
                "load_from_pretrained_path": str(tmp_path),
                "stage": LOW_NOISE,
                "subfolder": "transformer",
                "boundary_ratio": B,
            }
        )
    assert "local copy" not in str(err.value)


@pytest.mark.parametrize("index", ONE_EXPERT_INDEXES)
@pytest.mark.parametrize("stage,sub", [(LOW_NOISE, "transformer"), (HIGH_NOISE, "transformer_2")])
def test_an_explicit_subfolder_is_used_as_given_when_the_index_lists_one_expert(tmp_path, index, stage, sub):
    """The same ``subfolder`` under the ``model_index.json`` of a pipeline with one expert is no other expert's
    folder (the bare-folder rule reads the same index the same way): it loads, as the stage it was given."""
    high, low = _stock_pipeline(tmp_path)
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    x, t, text = inputs()
    cond = {"encoder_hidden_states": text}
    expected = high if sub == "transformer" else low
    with torch.no_grad():
        model = PrimusWan22A14BTransformer.load(
            {
                "load_from_pretrained_path": str(tmp_path),
                "stage": stage,
                "subfolder": sub,
                "boundary_ratio": B,
            }
        )
        torch.testing.assert_close(model.predict(x, t, cond), expected.predict(x, t, cond))
    assert model.stage == stage


def _bare(path):
    """A bare expert directory as the loader config gets it: the model YAML sets ``boundary_ratio`` (a bare folder
    has no ``model_index.json`` of its own to read it from)."""
    return {"load_from_pretrained_path": str(path), "boundary_ratio": B}


@pytest.mark.parametrize("stage,folder", [(LOW_NOISE, "transformer"), (HIGH_NOISE, "transformer_2")])
def test_a_bare_stock_expert_folder_of_the_other_expert_is_refused(tmp_path, stage, folder):
    """``load_from_pretrained_path`` that is the stock expert folder itself resolves to no subfolder, so the check on
    an explicit ``subfolder`` never ran and the weights of the other expert trained under this stage, in silence.
    """
    _stock_pipeline(tmp_path)
    named = HIGH_NOISE if folder == "transformer" else LOW_NOISE
    with pytest.raises(ValueError, match=rf"stock '{folder}' folder.*the {named} expert.*stage is {stage}"):
        PrimusWan22A14BTransformer.load({**_bare(tmp_path / folder), "stage": stage})
    with pytest.raises(ValueError, match=f"the {named} expert"):  # a trailing slash names the same folder
        PrimusWan22A14BTransformer.load({**_bare(str(tmp_path / folder) + "/"), "stage": stage})


def test_a_bare_stock_expert_folder_loads_as_the_expert_its_name_says(tmp_path):
    high, low = _stock_pipeline(tmp_path)
    x, t, text = inputs()
    cond = {"encoder_hidden_states": text}
    with torch.no_grad():
        for stage, folder, expected in ((HIGH_NOISE, "transformer", high), (LOW_NOISE, "transformer_2", low)):
            model = PrimusWan22A14BTransformer.load({**_bare(tmp_path / folder), "stage": stage})
            torch.testing.assert_close(model.predict(x, t, cond), expected.predict(x, t, cond))
            assert model.stage == stage


def test_a_bare_folder_that_is_not_a_stock_expert_is_left_to_the_stage(tmp_path):
    """The name rule is for stock folders only: a folder with a sidecar is judged by the sidecar, a folder without
    a ``model_index.json`` beside it or with another name has nothing that says which expert it holds."""
    _stock_pipeline(tmp_path)
    (tmp_path / "copy").symlink_to(tmp_path / "transformer_2")
    PrimusWan22A14BTransformer.load({**_bare(tmp_path / "copy"), "stage": HIGH_NOISE})
    (tmp_path / "model_index.json").unlink()
    for folder, stage in (("transformer", LOW_NOISE), ("transformer_2", HIGH_NOISE)):
        PrimusWan22A14BTransformer.load({**_bare(tmp_path / folder), "stage": stage})
    other = tmp_path / "with_sidecar"
    other.mkdir()
    write_pipeline(other)  # sidecars kept: the saved stage decides, and says so in its own words
    with pytest.raises(ValueError, match="is the high_noise expert but model.config.stage is low_noise"):
        PrimusWan22A14BTransformer.load({**_bare(other / "transformer"), "stage": LOW_NOISE})


@pytest.mark.parametrize("index", ONE_EXPERT_INDEXES)
def test_the_name_rule_is_for_a_pipeline_with_two_experts_only(tmp_path, index):
    """A ``transformer`` folder under the ``model_index.json`` of a pipeline that has one expert is not an A14B expert
    folder: it is not refused for a ``stage``, and no message calls it an A14B pipeline."""
    _stock_pipeline(tmp_path)
    (tmp_path / "model_index.json").write_text(json.dumps(index))
    for stage in (LOW_NOISE, HIGH_NOISE):
        model = PrimusWan22A14BTransformer.load({**_bare(tmp_path / "transformer"), "stage": stage})
        assert model.stage == stage
    # the same folders under the index of an A14B pipeline are the ones the name rule judges
    (tmp_path / "model_index.json").write_text(
        json.dumps({**index, "transformer_2": ["diffusers", "WanTransformer3DModel"]})
    )
    with pytest.raises(ValueError, match="stock 'transformer' folder of a Wan 2.2 A14B pipeline"):
        PrimusWan22A14BTransformer.load({**_bare(tmp_path / "transformer"), "stage": LOW_NOISE})


def test_an_explicit_subfolder_that_agrees_with_the_stage_or_names_no_stock_expert_loads(tmp_path):
    high, low = _stock_pipeline(tmp_path)
    x, t, text = inputs()
    cond = {"encoder_hidden_states": text}
    base = {"load_from_pretrained_path": str(tmp_path)}
    (tmp_path / "mine").symlink_to(tmp_path / "transformer_2")  # a folder that is not one of the stock names
    with torch.no_grad():
        for stage, sub, expected in (
            (HIGH_NOISE, "transformer", high),
            (LOW_NOISE, "transformer_2", low),
            (LOW_NOISE, "mine", low),
        ):
            model = PrimusWan22A14BTransformer.load({**base, "stage": stage, "subfolder": sub})
            torch.testing.assert_close(model.predict(x, t, cond), expected.predict(x, t, cond))
            assert model.stage == stage


def test_a_misspelled_model_config_key_is_refused(tmp_path):
    """``sigma_window_mod: clamp`` was ignored and the run sampled with the default ``truncate``."""
    write_pipeline(tmp_path)
    base = {"load_from_pretrained_path": str(tmp_path), "stage": "high_noise"}
    with pytest.raises(
        ValueError, match=r"does not read: \['sigma_window_mod'\].*did you mean 'sigma_window_mode'"
    ):
        PrimusWan22A14BTransformer.load({**base, "sigma_window_mod": "clamp"})
    with pytest.raises(ValueError, match=r"does not read: \['dtype'\]"):
        PrimusWan22A14BTransformer.load({**base, "dtype": "bf16"})
    for key, value in (("sigma_window_mode", "clamp"), ("boundary_ratio", B), ("subfolder", "transformer")):
        PrimusWan22A14BTransformer.load({**base, key: value})  # every key the loader reads is accepted


def test_checkpoint_roundtrip_keeps_the_stage_and_refuses_the_other_expert(tmp_path):
    m = tiny(LOW_NOISE, seed=5, boundary=0.9)
    m.save_pretrained(tmp_path / "final")
    side = json.loads((tmp_path / "final" / "primus_wan.json").read_text())
    assert side["stage"] == LOW_NOISE and side["boundary_ratio"] == 0.9 and side["timestep_scale"] == 1000.0
    cfg = {"load_from_pretrained_path": str(tmp_path / "final"), "stage": "low_noise"}
    back = PrimusWan22A14BTransformer.load(cfg)  # boundary_ratio restored from the sidecar
    assert back.boundary_ratio == 0.9 and back.stage == LOW_NOISE
    for k, v in m.state_dict().items():
        assert torch.equal(back.state_dict()[k], v)
    with pytest.raises(ValueError, match="low_noise expert but model.config.stage is high_noise"):
        PrimusWan22A14BTransformer.load({**cfg, "stage": "high_noise"})
    with pytest.raises(ValueError, match="differs from the 0.9"):
        PrimusWan22A14BTransformer.load({**cfg, "boundary_ratio": 0.8})
    stock = WanTransformer3DModel.from_pretrained(tmp_path / "final")  # stock diffusers reads it
    x, t, text = inputs()
    with torch.no_grad():
        torch.testing.assert_close(
            stock(hidden_states=x, timestep=t * 1000, encoder_hidden_states=text, return_dict=False)[0],
            m.predict(x, t, {"encoder_hidden_states": text}),
        )


def test_resume_state_refuses_a_checkpoint_of_the_other_expert():
    high, low = tiny(HIGH_NOISE), tiny(LOW_NOISE)
    high.check_resume_state(high.runtime_state())
    with pytest.raises(ValueError, match="high_noise expert .* this run is low_noise"):
        low.check_resume_state(high.runtime_state())
    with pytest.raises(ValueError, match="boundary_ratio"):
        tiny(HIGH_NOISE, boundary=0.8).check_resume_state(high.runtime_state())
    with pytest.raises(ValueError, match="no Wan 2.2 expert record"):
        high.check_resume_state(None)
    assert PrimusWanTransformer.runtime_state(tiny()) == {}  # Wan 2.1 records nothing


# ---------------------------------------------------------------------------------------------- both experts
def test_assemble_pipeline_writes_the_diffusers_layout_of_both_experts(tmp_path):
    high, low = tiny(HIGH_NOISE, seed=1), tiny(LOW_NOISE, seed=2)
    high.save_pretrained(tmp_path / "run_high" / "final")
    low.save_pretrained(tmp_path / "run_low" / "final")
    base = tmp_path / "base"
    (base / "vae").mkdir(parents=True)
    (base / "vae" / "config.json").write_text("{}")
    (base / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "WanPipeline",
                "vae": ["diffusers", "AutoencoderKLWan"],
                "transformer": ["diffusers", "WanTransformer3DModel"],
                "boundary_ratio": 0.5,
            }
        )
    )
    (base / "transformer").mkdir()  # the released experts are replaced, never mixed in
    out = assemble_pipeline(
        str(tmp_path / "out"),
        high_noise=str(tmp_path / "run_high" / "final"),
        low_noise=str(tmp_path / "run_low" / "final"),
        base_pipeline=str(base),
    )
    index = json.loads((tmp_path / "out" / "model_index.json").read_text())
    assert index["boundary_ratio"] == B  # the experts' recorded value wins over the base pipeline's
    assert index["transformer"] == index["transformer_2"] == ["diffusers", "WanTransformer3DModel"]
    assert (tmp_path / "out" / "vae" / "config.json").exists()
    x, t, text = inputs()
    with torch.no_grad():
        for sub, ref in (("transformer", high), ("transformer_2", low)):
            stock = WanTransformer3DModel.from_pretrained(out, subfolder=sub)
            assert set(stock.state_dict()) == set(ref.state_dict())
            torch.testing.assert_close(
                stock(hidden_states=x, timestep=t * 1000, encoder_hidden_states=text, return_dict=False)[0],
                ref.predict(x, t, {"encoder_hidden_states": text}),
            )
        # the training path reads its own output back, one expert per stage
        for stage, ref in ((HIGH_NOISE, high), (LOW_NOISE, low)):
            m = PrimusWan22A14BTransformer.load({"load_from_pretrained_path": out, "stage": stage})
            torch.testing.assert_close(
                m.predict(x, t, {"encoder_hidden_states": text}),
                ref.predict(x, t, {"encoder_hidden_states": text}),
            )


def test_assembled_experts_only_dir_loads_with_stock_wan_pipeline(tmp_path):
    high, low = tiny(HIGH_NOISE, seed=1), tiny(LOW_NOISE, seed=2)
    high.save_pretrained(tmp_path / "h")
    low.save_pretrained(tmp_path / "l")
    out = assemble_pipeline(
        str(tmp_path / "o"), high_noise=str(tmp_path / "h"), low_noise=str(tmp_path / "l")
    )
    # no vae / text encoder / tokenizer / scheduler in the experts-only layout: passed as None
    pipe = WanPipeline.from_pretrained(out, vae=None, text_encoder=None, tokenizer=None, scheduler=None)
    assert pipe.config.boundary_ratio == B
    for stock, ref in ((pipe.transformer, high), (pipe.transformer_2, low)):
        assert set(stock.state_dict()) == set(ref.state_dict())
        assert all(torch.equal(v, ref.state_dict()[k]) for k, v in stock.state_dict().items())


def test_assemble_pipeline_refuses_wrong_inputs(tmp_path):
    high, low = tiny(HIGH_NOISE), tiny(LOW_NOISE)
    high.save_pretrained(tmp_path / "h")
    low.save_pretrained(tmp_path / "l")
    other = tiny(LOW_NOISE, boundary=0.5)
    other.save_pretrained(tmp_path / "l5")
    with pytest.raises(ValueError, match="is the low_noise expert, not high_noise"):
        assemble_pipeline(str(tmp_path / "o1"), high_noise=str(tmp_path / "l"), low_noise=str(tmp_path / "l"))
    with pytest.raises(ValueError, match="different boundary ratios"):
        assemble_pipeline(
            str(tmp_path / "o2"), high_noise=str(tmp_path / "h"), low_noise=str(tmp_path / "l5")
        )
    with pytest.raises(ValueError, match="not an expert directory"):
        assemble_pipeline(
            str(tmp_path / "o3"), high_noise=str(tmp_path / "nope"), low_noise=str(tmp_path / "l")
        )
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("")
    with pytest.raises(ValueError, match="not empty"):
        assemble_pipeline(
            str(tmp_path / "full"), high_noise=str(tmp_path / "h"), low_noise=str(tmp_path / "l")
        )
    assert a14b.SUBFOLDER == {HIGH_NOISE: "transformer", LOW_NOISE: "transformer_2"}
