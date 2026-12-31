###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Which example presets set which perf policy: the two user presets say ``performance`` (the perf gates passed), the
conservative measurement recipes say ``conservative``, everything else leaves the key out (a run without it is ``conservative``)."""

from pathlib import Path

import pytest
import yaml

from primus.backends.diffusion.diffusers import components, models, options
from primus.backends.diffusion.diffusers.perf import policy as pp
from primus.backends.diffusion.diffusers.trainer import (  # noqa: F401  declares primus_diffusion_objective
    trainer as _trainer,
)

ROOT = Path(__file__).resolve().parents[6]
EXAMPLES = ROOT / "examples" / "diffusion" / "configs" / "MI355X"

EXPECTED = {
    # user presets: performance (perf gates passed, incl. Wan 14B)
    "wan2.1_t2v_14b_diffusers-pretrain.yaml": "performance",
    "flux.1_schnell_t2i_diffusers-synthetic-pretrain.yaml": "performance",
    "wan2.2_t2v_a14b_diffusers-pretrain.yaml": "performance",
    # the AutoModel-parity preset: the settings of the AutoModel recipe, performance policy
    "flux.1_schnell_t2i_diffusers-automodel-parity-256px-pretrain.yaml": "performance",
    # the AutoModel-parity preset: the settings of the AutoModel recipe, performance policy
    "wan2.2_t2v_a14b_diffusers-automodel-parity-480p29f-pretrain.yaml": "performance",
    # the measurement recipes: conservative base; the `performance` variant is the same file with policy: performance
    "wan2.1_t2v_14b_diffusers-synthetic-12480tok-pretrain.yaml": "conservative",
    "wan2.1_t2v_14b_diffusers-synthetic-37440tok-pretrain.yaml": "conservative",
    "wan2.1_t2v_14b_diffusers-synthetic-75600tok-cp16-pretrain.yaml": "conservative",
    "flux.1_schnell_t2i_diffusers-pretrain-bench.yaml": "conservative",
    "wan2.2_t2v_a14b_diffusers-synthetic-480p29f-pretrain.yaml": "conservative",
    # reduced Nucleus-Image MoE expert-parallel recipes
    "nucleus_moe_reduced_diffusers-ep1_dp8.yaml": "conservative",
    "nucleus_moe_reduced_diffusers-ep2_dp8.yaml": "conservative",
    "nucleus_moe_reduced_diffusers-ep4_dp8.yaml": "conservative",
    "nucleus_moe_reduced_diffusers-ep8_dp8.yaml": "conservative",
    # the pipeline x expert pair (4 GPUs) and its no-pipeline reference (2 GPUs)
    "nucleus_moe_reduced_diffusers-pp2_ep2_dp2_m2.yaml": "conservative",
    "nucleus_moe_reduced_diffusers-ref_ep2_dp2_m2.yaml": "conservative",
    # the moe100b video slice presets (S 32,760 and 75,600)
    "nucleus_moe_100b_diffusers-video_s32760.yaml": "conservative",
    "nucleus_moe_100b_diffusers-video_s75600.yaml": "conservative",
    # the nucleus32 expert x context-parallel carrier (EP8 x CP8, S 32,760)
    "nucleus_moe_32b_diffusers-video_s32760_ep8_cp8.yaml": "conservative",
}


def overrides(path):
    modules = yaml.safe_load(path.read_text()).get("modules") or {}
    return {k: v for module in modules.values() for k, v in ((module or {}).get("overrides") or {}).items()}


def test_perf_policy_per_example_preset():
    found = {}
    for path in sorted(EXAMPLES.glob("*.yaml")):
        policy = (overrides(path).get("primus_diffusion_perf") or {}).get("policy")
        if policy is not None:
            found[path.name] = policy
    assert found == EXPECTED


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_the_example_perf_section_validates(fresh_options, name):
    models.load_all()  # a model's data source declares its keys (flux: sharding)
    components.load_all()
    sections = {k: v for k, v in overrides(EXAMPLES / name).items() if k.startswith("primus_diffusion_")}
    options.load(sections)
    options.validate()
    pp.validate()
    assert pp.policy_from_options() == (EXPECTED[name], "explicit")


def test_the_measurement_bases_default_the_output_dir_and_leave_compile_unset():
    for name in (
        "wan2.1_t2v_14b_diffusers-synthetic-12480tok-pretrain.yaml",
        "wan2.1_t2v_14b_diffusers-synthetic-37440tok-pretrain.yaml",
        "wan2.1_t2v_14b_diffusers-synthetic-75600tok-cp16-pretrain.yaml",
        "wan2.2_t2v_a14b_diffusers-synthetic-480p29f-pretrain.yaml",
        "flux.1_schnell_t2i_diffusers-pretrain-bench.yaml",
    ):
        ov = overrides(EXAMPLES / name)
        assert ov["training"]["output_dir"].startswith("${OUTPUT_DIR:./output/")
        assert "enable" not in (ov.get("primus_diffusion_compile") or {})


@pytest.mark.parametrize(
    "name",
    [
        "wan2.1_t2v_14b_diffusers-pretrain.yaml",
        "wan2.2_t2v_a14b_diffusers-pretrain.yaml",
        "flux.1_schnell_t2i_diffusers-synthetic-pretrain.yaml",
    ],
)
def test_the_user_presets_use_performance_and_say_how_to_opt_out(name):
    text = (EXAMPLES / name).read_text()
    assert "policy: performance" in text and "flip to performance" not in text
    assert "enable: false` to opt out" in text


@pytest.mark.parametrize(
    "name",
    [
        "wan2.1_t2v_14b_diffusers-pretrain.yaml",
        "wan2.2_t2v_a14b_diffusers-pretrain.yaml",
        "flux.1_schnell_t2i_diffusers-synthetic-pretrain.yaml",
    ],
)
def test_the_user_presets_pin_sync_free_off_and_resolve_it_so(fresh_options, name):
    models.load_all()
    components.load_all()
    sections = {k: v for k, v in overrides(EXAMPLES / name).items() if k.startswith("primus_diffusion_")}
    assert sections["primus_diffusion_perf"]["sync_free"] is False
    options.load(sections)
    options.validate()
    pp.validate()
    res = pp.resolve(pp.Facts(fsdp=True), {})
    assert res.value(pp.K_SYNC) is False and res.items[pp.K_SYNC].source == "explicit"
    assert res.value(pp.K_COMPILE) is True  # compile stays on in the presets


@pytest.mark.parametrize(
    "name",
    [
        "wan2.1_t2v_14b_diffusers-pretrain.yaml",
        "wan2.1_t2v_14b_diffusers-synthetic-12480tok-pretrain.yaml",
        "wan2.1_t2v_14b_diffusers-synthetic-37440tok-pretrain.yaml",
        "wan2.2_t2v_a14b_diffusers-pretrain.yaml",
        "wan2.2_t2v_a14b_diffusers-synthetic-480p29f-pretrain.yaml",
    ],
)
def test_the_wan_14b_presets_resolve_with_activation_checkpointing_on(fresh_options, name):
    # the 14B presets keep AC on: the Wan 2.1 14B pretrain preset ran out of memory in the first forward with it off; for
    # the other presets the need is the per-block activation estimate (no run with AC off has been made)
    models.load_all()
    components.load_all()
    sections = {k: v for k, v in overrides(EXAMPLES / name).items() if k.startswith("primus_diffusion_")}
    options.load(sections)
    options.validate()
    assert options.flag("primus_diffusion_parallel.activation_checkpointing", False) is True
