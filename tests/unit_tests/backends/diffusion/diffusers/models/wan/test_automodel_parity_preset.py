###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The Wan 2.2 A14B AutoModel-parity example preset: every key is declared (a misspelled key would be ignored
otherwise), the option set is exactly the AutoModel-style keep list and reshard policy plus the head/tail keys, and a
keep list without activation checkpointing is refused."""

from pathlib import Path

import pytest
import yaml

pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("diffusers")

from primus.backends.diffusion.diffusers import (  # noqa: E402
    components,
    models,
    options,
)
from primus.backends.diffusion.diffusers.distributed import fsdp  # noqa: E402
from primus.backends.diffusion.diffusers.perf import policy as pp  # noqa: E402

ROOT = Path(__file__).resolve().parents[7]
PRESET = (
    ROOT
    / "examples/diffusion/configs/MI355X/wan2.2_t2v_a14b_diffusers-automodel-parity-480p29f-pretrain.yaml"
)

EXPECTED_PARALLEL = {
    "activation_checkpointing": True,
    "activation_checkpointing_skip_last_blocks": 0,
    "keep_self_attention_outputs": True,
    "keep_ffn_up_outputs": True,
    "keep_qkv_outputs": True,
    "reshard_after_forward": False,
    "reduce_dtype": "bfloat16",
    "bf16_all_gather": True,
}
EXPECTED_WAN = {
    "ffn_down_fused": True,
    "fused_qkv": True,
    "patch_embed_linear": True,
    "compile_head_tail": True,
}


#: the sections this test validates (the others are declared by components loaded lazily by the trainer)
OWN = ("primus_diffusion_parallel", "primus_diffusion_wan", "primus_diffusion_perf")


def sections():
    modules = yaml.safe_load(PRESET.read_text())["modules"]
    overrides = {k: v for m in modules.values() for k, v in (m.get("overrides") or {}).items()}
    return {k: v for k, v in overrides.items() if k.startswith("primus_diffusion_")}


def test_the_option_sets_are_exactly_the_automodel_settings():
    s = sections()
    assert s["primus_diffusion_parallel"] == EXPECTED_PARALLEL
    assert s["primus_diffusion_wan"] == EXPECTED_WAN
    assert s["primus_diffusion_perf"] == {"policy": "performance", "sync_free": False}
    assert "block_single_graph" not in s["primus_diffusion_wan"]  # satisfied by fullgraph: no key


def test_the_env_block_is_the_automodel_recipes():
    env = yaml.safe_load(PRESET.read_text())["env"]
    assert env == {
        "TORCHINDUCTOR_COORDINATE_DESCENT_TUNING": "1",
        "USE_HIPBLASLT": "1",
        "TORCH_BLAS_PREFER_HIPBLASLT": "1",
        "HIP_FORCE_DEV_KERNARG": "1",
        "GPU_MAX_HW_QUEUES": "6",
    }


def test_every_key_is_declared_and_the_policy_resolves(fresh_options):
    models.load_all()
    components.load_all()
    options.load({k: v for k, v in sections().items() if k in OWN})
    options.validate()  # raises on an undeclared (misspelled) key
    pp.validate()
    assert (
        fsdp.bf16_gather_mode_from_options() == "all"
    )  # the root is gathered in bf16 too, as AutoModel does
    assert options.flag("primus_diffusion_parallel.reshard_after_forward", True) is False
    res = pp.resolve(pp.Facts(fsdp=True), {})
    assert res.value(pp.K_COMPILE) is True and res.value(pp.K_SYNC) is False


def _header():
    lines = []
    for line in PRESET.read_text().splitlines():
        if not line.startswith("#"):
            break
        lines.append(line)
    return "\n".join(lines)


def test_the_header_lists_the_differences_it_claims_and_the_config_has_them():
    """The header names the sigma draw, the starting weights, the data and the trained expert; each statement is the
    config's: no ``sigma_window_mode`` (the default truncates, AutoModel clamps), the released weights are loaded
    (AutoModel's ``mode: pretrain`` starts random), one batch is repeated, the high-noise expert is the one trained.
    """
    header = _header()
    for phrase in ("the sigma draw", "the starting weights", "the data:", "high-noise"):
        assert phrase in header, phrase
    modules = yaml.safe_load(PRESET.read_text())["modules"]["pre_trainer"]
    assert "model" not in modules["overrides"]  # no sigma_window_mode, stage or path override
    preset = ROOT / "primus/configs/models/diffusion" / modules["model"]
    config = yaml.safe_load(preset.read_text())["model"]["config"]
    assert config["stage"] == "high_noise" and config["load_from_pretrained_path"]
    assert "sigma_window_mode" not in config
    from primus.backends.diffusion.diffusers.models.wan import a14b

    assert a14b.PrimusWan22A14BTransformer.window_mode == "truncate"
    assert sections()["primus_diffusion_data"]["synthetic"]["per_step"] is False


def test_the_preset_does_not_change_the_other_presets():
    other = sections()
    plain = PRESET.with_name("wan2.2_t2v_a14b_diffusers-synthetic-480p29f-pretrain.yaml")
    base = yaml.safe_load(plain.read_text())["modules"]["pre_trainer"]["overrides"]
    assert "primus_diffusion_wan" not in base  # the base recipe keeps the stock layout
    assert other["primus_diffusion_data"] == {
        k: v for k, v in base["primus_diffusion_data"].items()
    }  # same cell: batch, seed, shapes


def test_the_keep_list_without_activation_checkpointing_is_refused(fresh_options):
    from primus.backends.diffusion.diffusers.distributed import selective_ac

    models.load_all()
    components.load_all()
    s = sections()
    s["primus_diffusion_parallel"] = {**s["primus_diffusion_parallel"], "activation_checkpointing": False}
    options.load({k: v for k, v in s.items() if k in OWN})
    with pytest.raises(ValueError, match="activation_checkpointing"):
        selective_ac.keep_options()
