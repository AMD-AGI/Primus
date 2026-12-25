###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Flux quantization on CPU with a fake Turbo: the 418 eligible linears, the precision groups against native's group
selection (read-only, every ``FLUX_*`` variable off), group counts, refusals. The schedule, resume and eval
precision are in ``quantization/test_precision_schedule.py``. GPU numerics are not covered here."""

import fnmatch

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.nn as nn  # noqa: E402

from primus.backends.diffusion.diffusers import components  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux import quant  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from primus.backends.diffusion.diffusers.quantization import (  # noqa: E402
    precision as prec,
)
from primus.backends.diffusion.diffusers.quantization.hook import (  # noqa: E402
    apply_precision,
)
from primus.backends.diffusion.diffusers.quantization.swap import MARK  # noqa: E402

SECTION = "primus_diffusion_precision"
FULL = dict(
    patch_size=1, in_channels=64, out_channels=None, num_layers=19, num_single_layers=38,
    attention_head_dim=128, num_attention_heads=24, joint_attention_dim=4096,
    pooled_projection_dim=768, guidance_embeds=False, axes_dims_rope=(16, 56, 56),
)  # fmt: skip

#: native fused module suffix -> diffusers unfused suffixes (the table of ``quant.py``)
DOUBLE_MAP = {
    "img_attn.qkv": ["attn.to_q", "attn.to_k", "attn.to_v"],
    "txt_attn.qkv": ["attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"],
    "img_attn.proj": ["attn.to_out.0"],
    "txt_attn.proj": ["attn.to_add_out"],
    "img_mlp.0": ["ff.net.0.proj"],
    "img_mlp.2": ["ff.net.2"],
    "txt_mlp.0": ["ff_context.net.0.proj"],
    "txt_mlp.2": ["ff_context.net.2"],
}
SINGLE_MAP = {
    "linear1": ["attn.to_q", "attn.to_k", "attn.to_v", "proj_mlp"],
    "linear2": ["proj_out"],
}
#: native Linears that are not quantized (modulation, embedders, final layer)
NATIVE_UNQUANTIZED = [
    "double_blocks.0.img_mod.lin", "double_blocks.0.txt_mod.lin", "single_blocks.0.modulation.lin",
    "img_in", "txt_in", "final_layer.linear", "final_layer.adaLN_modulation.1", "time_in.in_layer",
]  # fmt: skip


@pytest.fixture(autouse=True)
def _opts(fresh_options):
    yield


@pytest.fixture
def full_model():  # fresh per test: the swap is in place
    with torch.device("meta"):  # shapes only
        return PrimusFluxTransformer(**FULL)


class FakeLinear(nn.Linear):
    def forward(self, x):  # pragma: no cover - never called on the meta model
        return super().forward(x)


class FakeBackend:
    def __init__(self):
        self.checked = []

    def check(self, p):
        self.checked.append(p.linear)

    def _convert(self, tag):
        def convert(lin):
            lin.__class__ = FakeLinear
            lin.tag = tag

        return convert

    def fp8(self, p):
        return self._convert(p.linear)

    def band_fp8(self):
        return self._convert("band")

    def fp4(self, p):
        return self._convert("mxfp4")


def run(model, **opts):
    from primus.backends.diffusion.diffusers import options

    options.load({SECTION: opts})
    backend = FakeBackend()
    return apply_precision(model, prec.Precision.from_options(), backend), backend


def tags(model):
    out = {}
    for name, m in model.named_modules():
        if isinstance(m, FakeLinear):
            out.setdefault(m.tag, []).append(name)
    return out


def first_group(name):
    for group, globs in quant.PRECISION_GROUPS.items():
        if any(fnmatch.fnmatchcase(name, g) for g in globs):
            return group
    return None


# ---------------------------------------------------------------- 418 and group counts
def test_418_eligible_linears_swap_and_everything_else_stays(full_model):
    report, backend = run(full_model, linear="mxfp4")
    assert report.total == 418 == 19 * 12 + 38 * 5 and backend.checked == ["mxfp4"]
    swapped = set(tags(full_model)["mxfp4"])
    assert len(swapped) == 418 and not any("norm" in n for n in swapped) and "proj_out" not in swapped
    assert all(getattr(m, MARK, None) is None for n, m in full_model.named_modules()
               if isinstance(m, nn.Linear) and n not in swapped)  # fmt: skip
    components.load_all()  # the capability the hook requests is declared by the model
    assert PrimusFluxTransformer.capabilities.fp8 and PrimusFluxTransformer.capabilities.mx


def test_group_counts_with_listed_order(full_model):
    report, backend = run(
        full_model, linear="mxfp8", groups={"qkv": "fp8", "text": "mxfp4", "single": "bf16"}
    )
    got = {k: len(v) for k, v in report.converted.items()}
    # qkv 114 (fp8); text 114 - 57 qkv already taken = 57 (mxfp4); single 190 kept bf16; image 57 stays mxfp8
    assert got == {"fp8": 114, "mxfp4": 57, "mxfp8": 57}, got
    assert report.kept == 190 and report.total + report.kept == 418
    assert sorted(backend.checked) == ["fp8", "mxfp4", "mxfp8"]
    assert {first_group(n) for n in tags(full_model)["mxfp4"]} == {"text"}
    assert all(".attn.to_" in n or ".attn.add_" in n for n in tags(full_model)["fp8"])


def test_listing_order_decides_which_group_wins(full_model):
    report, _ = run(full_model, linear="mxfp8", groups={"text": "mxfp4", "qkv": "fp8"})
    got = {k: len(v) for k, v in report.converted.items()}
    assert got == {"mxfp4": 114, "fp8": 57, "mxfp8": 247}, got  # text 114 first; qkv keeps the 57 image q/k/v


def test_sizes_of_the_groups(full_model):
    names = [n for n, m in full_model.named_modules()
             if isinstance(m, nn.Linear) and full_model.quant_filters().matches(n)]  # fmt: skip
    counts = {g: sum(any(fnmatch.fnmatchcase(n, p) for p in globs) for n in names)
              for g, globs in quant.PRECISION_GROUPS.items()}  # fmt: skip
    assert counts == {"qkv": 114, "image": 114, "text": 114, "single": 190}
    # every eligible linear belongs to some group: no recipe can leave one unassigned by accident
    assert all(first_group(n) is not None for n in names)


# ---------------------------------------------------------------- golden against native's group selection
def _native_kind():
    pytest.importorskip("triton")
    from primus.backends.diffusion.models.registrations import flux as native

    return native._flux_block_kind


def test_groups_match_native_qkv_full_selection(monkeypatch, full_model):
    import os

    for key in [k for k in os.environ if k.startswith("FLUX_")]:
        monkeypatch.delenv(key)  # native's selection is read with every FLUX_* switch off
    kind = _native_kind()
    native_names = [f"double_blocks.{i}.{s}" for i in range(19) for s in DOUBLE_MAP]
    native_names += [f"single_blocks.{i}.{s}" for i in range(38) for s in SINGLE_MAP]
    kinds = {n: kind(nn.Linear(2, 2), n) for n in native_names}
    assert sum(k is not None for k in kinds.values()) == 228  # native quantizes 228 of them
    assert sum(k == "qkv" for k in kinds.values()) == 38
    assert all(kind(nn.Linear(2, 2), n) is None for n in NATIVE_UNQUANTIZED)

    def unfused(native_name):
        block, idx, suffix = native_name.split(".", 2)
        if block == "double_blocks":
            return [f"transformer_blocks.{idx}.{s}" for s in DOUBLE_MAP[suffix]]
        return [f"single_transformer_blocks.{idx}.{s}" for s in SINGLE_MAP[suffix]]

    expected_all = [u for n in native_names if kinds[n] is not None for u in unfused(n)]
    eligible = [n for n, m in full_model.named_modules()
                if isinstance(m, nn.Linear) and full_model.quant_filters().matches(n)]  # fmt: skip
    assert sorted(expected_all) == sorted(eligible) and len(set(eligible)) == 418  # the same weights, split

    for native_name, k in kinds.items():
        for u in unfused(native_name):
            in_qkv = any(fnmatch.fnmatchcase(u, g) for g in quant.PRECISION_GROUPS["qkv"])
            # native "qkv" exactly the double-block q/k/v of both streams; its single linear1 is "full"
            assert in_qkv == (k == "qkv"), (native_name, u)
            stream = first_group(u) if not in_qkv else None
            if native_name.startswith("single_blocks"):
                assert stream == "single"
            elif not in_qkv:
                assert stream == ("image" if native_name.split(".")[2].startswith("img_") else "text")
    # and the groups partition the eligible set when listed qkv-first
    assert {first_group(n) for n in eligible} == {"qkv", "image", "text", "single"}


# ---------------------------------------------------------------- refusals
def test_unknown_group_and_bad_values_refuse(full_model):
    with pytest.raises(ValueError, match="does not define"):
        run(full_model, linear="mxfp4", groups={"audio": "fp8"})
    with pytest.raises(ValueError, match="invalid"):
        run(full_model, linear="mxfp4", groups={"text": "fp6"})
    with pytest.raises(ValueError, match="mapping"):
        run(full_model, linear="mxfp4", groups=["text"])
    with pytest.raises(ValueError, match="default mode"):
        run(full_model, linear="bf16", groups={"text": "mxfp4"})


def test_model_without_groups_and_without_capability_refuse():
    from primus.backends.diffusion.diffusers.interface import Capabilities
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

    wan = tm.tiny_wan()
    wan.capabilities = Capabilities(fp8=True, mx=True)
    with pytest.raises(ValueError, match="precision_groups"):
        run(wan, linear="fp8", groups={"text": "mxfp4"})
    flux = PrimusFluxTransformer(**tm.FLUX_CONFIG)
    flux.capabilities = Capabilities(fp8=True)  # a model that declares fp8 only
    with pytest.raises(ValueError, match="capabilities.mx"):
        run(flux, linear="fp8", groups={"text": "mxfp4"})
