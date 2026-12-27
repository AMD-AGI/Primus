###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU tests of the Muse Spark vision tower and projector (phase ``vision``).

* the grid helpers (window order, frame / window segments, position table taps, pixel
  shuffle) against HF ``transformers.vision_utils`` as ``MuseSparkVisionModel`` calls them,
  for a grid that is not a multiple of the window and for a 2-frame video;
* the vision fields of the released ``config.json`` (and the layouts that are refused);
* the HF -> Megatron mapping: every vision tensor once, the per-head QKV interleave;
* parity of :class:`MuseSparkVisionEncoder` (Megatron ``TransformerBlock`` built on one
  CPU rank) with HF ``MuseSparkModel.get_image_features`` in fp32 on a small random config:
  a non-square image, a 2-frame video and a grid that is not a multiple of the window;
* the converter: text-only by default (the ``vision_config`` is not read); with
  ``vision=True`` the vision modules are in the exact-mapping check, the vision chunk of
  ``iter_mcore_state_dict`` consumes them, and the estimate counts the tower; the posttrain
  hook passes ``vision=True`` (and the tower's cut) when the fine-tune sets
  ``muse_spark_vision`` (``hook_prepare`` and the hook's ``_native_main``);
* the training memory check counts the frozen tower on the first stage;
* ``vision_config_from_text_config`` (the fields, the depth cut, the backend, the text
  model's width) and ``MuseSparkModel`` with ``muse_spark_vision`` (the tower on the first
  stage only, frozen, ``get_image_features``, the converted keys load into it).

The HF reference needs transformers with ``muse_spark`` (5.20.0); without it those tests skip.
"""

import contextlib
import json
import os
from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.checkpoint import muse_spark_vision_mapping as vmap
from primus.backends.megatron.checkpoint import native_loader_muse_spark as conv
from primus.backends.megatron.core.models.muse_spark import vision_grid as vg
from primus.backends.megatron.core.models.muse_spark.vision_fields import (
    RELEASED_VISION,
    cut_for_text_config,
    cut_vision_fields,
    default_vision_layer_types,
    vision_fields_from_hf,
    vision_param_count,
    vision_param_split,
)
from tests.unit_tests.backends.megatron.muse_spark.test_muse_spark_cpu import (
    _convert_hook,
    _GroupedModel,
    _Store,
    _tiny_checkpoint,
)

# vision part of meta-models/Muse-Spark-Open-816B-A42B config.json
RELEASED = {
    "image_token_id": 200092,
    "video_token_id": 200091,
    "audio_token_id": 200038,
    "out_hidden_size": 6144,
    "projector_hidden_act": "gelu",
    "projector_hidden_size": 4096,
    "text_config": {"hidden_size": 8192, "rms_norm_eps": 1e-05},
    "vision_config": {
        "hidden_act": "gelu",
        "hidden_size": 1536,
        "intermediate_size": 8960,
        "layer_norm_eps": 1e-05,
        "layer_types": (["window_attention"] * 3 + ["full_attention"]) * 12
        + ["window_attention", "full_attention"],
        "max_position_embeddings": 1024,
        "merge_size": 2,
        "num_attention_heads": 16,
        "num_hidden_layers": 50,
        "patch_size": 14,
        "patch_temporal": 2,
        "pos_emb_height": 32,
        "pos_emb_width": 32,
        "rope_parameters": {"rope_theta": 10000, "rope_type": "axial"},
    },
}
# the text_config keys derive_megatron_fields reads (released values, 4-layer cut)
TEXT = {
    "hidden_size": 8192,
    "num_attention_heads": 128,
    "num_key_value_heads": 16,
    "head_dim": 64,
    "num_hidden_layers": 4,
    "intermediate_size": 16384,
    "moe_intermediate_size": 4096,
    "moe_hidden_size": 4096,
    "num_local_experts": 256,
    "num_experts_per_tok": 8,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
    "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "sliding_attention"],
    "layer_rope_theta": [500000.0, 0, 500000.0, 500000.0],
    "mlp_layer_types": ["sparse"] * 4,
    "sliding_window": 2048,
    "tie_word_embeddings": False,
    "vocab_size": 202048,
}
# grids: a non-square image, a 2-frame video, an image larger than one window (side 4)
GRIDS = torch.tensor([[1, 6, 10], [2, 4, 4], [1, 10, 12]])


def _hf_vision_utils():
    import inspect

    hvu = pytest.importorskip("transformers.vision_utils")
    fn = getattr(hvu, "get_vision_interpolation_indices_and_weights", None)
    if fn is None or "padding" not in inspect.signature(fn).parameters:
        pytest.skip("transformers.vision_utils predates the muse_spark helpers (need transformers 5.20)")
    return hvu


# ---------------------------------------------------------------- grid helpers
@pytest.mark.parametrize("window", [4, 32])
def test_window_index_and_segments_match_hf(window):
    hvu = _hf_vision_utils()
    want_idx, want_cu = hvu.get_vision_window_index(
        GRIDS, spatial_merge_size=1, window_size=window * 14, patch_size=14
    )
    idx, cu = vg.vision_window_index(GRIDS, window)
    assert torch.equal(idx, want_idx) and torch.equal(cu, want_cu)
    assert sorted(idx.tolist()) == list(range(int(GRIDS.prod(-1).sum())))  # a permutation


def test_frame_segments_positions_and_shuffle_match_hf():
    hvu = _hf_vision_utils()
    assert torch.equal(vg.vision_cu_seqlens(GRIDS), hvu.get_vision_cu_seqlens(GRIDS))
    assert vg.vision_cu_seqlens(GRIDS).tolist() == [0, 60, 76, 92, 212]  # one segment per frame
    assert torch.equal(
        vg.vision_position_ids(GRIDS), hvu.get_vision_position_ids(GRIDS, spatial_merge_size=1)
    )
    idx, w = vg.vision_interpolation_indices_and_weights(GRIDS[:, [0, 2, 1]], 4)
    want_idx, want_w = hvu.get_vision_interpolation_indices_and_weights(
        GRIDS[:, [0, 2, 1]],
        num_grid_per_side=4,
        mode="bilinear",
        align_corners=False,
        spatial_merge_size=1,
        padding="zeros",
    )
    assert torch.equal(idx, want_idx)
    torch.testing.assert_close(w, want_w, rtol=0, atol=0)


def test_pixel_shuffle_groups_2x2_blocks():
    grid = torch.tensor([[1, 2, 4]])
    x = torch.arange(8, dtype=torch.float32)[:, None].repeat(1, 3)  # patch id in every channel
    out = vg.pixel_shuffle(x, grid, 2)
    assert out.shape == (2, 12)
    # block 0 is patches (0, 1, 4, 5); channels interleave the four patches
    assert out[0, :4].tolist() == [0, 1, 4, 5] and out[1, :4].tolist() == [2, 3, 6, 7]
    with pytest.raises(ValueError, match="multiple of merge_size"):
        vg.vision_pixel_shuffle_index(torch.tensor([[1, 3, 4]]), 2)


TRACKER = "latest_checkpointed_iteration.txt"  # Megatron's tracker file


# ---------------------------------------------------------------- config fields
def test_vision_fields_of_the_released_config():
    f = vision_fields_from_hf(RELEASED)
    assert (f["num_layers"], f["hidden_size"], f["num_attention_heads"], f["ffn_hidden_size"]) == (
        50,
        1536,
        16,
        8960,
    )
    assert (f["patch_size"], f["patch_temporal"], f["pos_emb_size"], f["merge_size"]) == (14, 2, 32, 2)
    assert f["vision_rope_theta"] == 10000.0 and f["layernorm_epsilon"] == 1e-5
    assert (f["out_hidden_size"], f["projector_hidden_size"], f["text_hidden_size"]) == (6144, 4096, 8192)
    assert f["perception_norm_eps"] == 1e-5
    full = [i for i, x in enumerate(f["vision_layer_types"]) if x == "full_attention"]
    assert full == list(range(3, 48, 4)) + [49]  # every 4th (0-based 3, 7, ..., 47) and the last
    assert f["vision_layer_types"] == default_vision_layer_types(50)
    # ~1.93B: 50 layers of ~37M (attention 9.4M, MLP 27.5M) + the projector (~75M)
    assert 1.9e9 < vision_param_count(f) < 1.95e9


@pytest.mark.parametrize(
    "change, match",
    [
        ({"rope_parameters": {"rope_type": "default", "rope_theta": 1}}, "axial"),
        ({"hidden_act": "silu"}, "hidden_act"),
        ({"pos_emb_width": 16}, "non-square"),
        ({"layer_types": ["cross_attention"] * 50}, "unsupported"),
        ({"layer_types": ["full_attention"] * 3}, "entries for 50 layers"),
    ],
)
def test_vision_fields_refuse_layouts_not_built(change, match):
    cfg = dict(RELEASED, vision_config=dict(RELEASED["vision_config"], **change))
    with pytest.raises(ValueError, match=match):
        vision_fields_from_hf(cfg)


def test_text_only_config_builds_no_vision_tower():
    with pytest.raises(ValueError, match="no vision_config"):
        vision_fields_from_hf({"text_config": {}})
    with pytest.raises(ValueError, match="text-only"):
        vmap.vision_hf_prefix("model.")
    assert vmap.vision_hf_prefix("model.language_model.") == "model."


# ---------------------------------------------------------------- weight mapping
def _hf_vision_tensors(prefix="model.", layers=2, h=8, ffn=12, in_dim=24, table=16, out=32, p=6, text=10):
    # HF stores q / k / v as separate [h, h] projections: their shapes do not depend on the head count
    g = torch.Generator().manual_seed(0)

    def r(*s):
        return torch.randn(*s, generator=g)

    t = {
        f"{prefix}vision_tower.patch_embedder.patch_embedding.weight": r(h, in_dim),
        f"{prefix}vision_tower.patch_embedder.position_embedding_table.weight": r(table, h),
        f"{prefix}vision_adapter.fc1.weight": r(p, out),
        f"{prefix}vision_adapter.fc2.weight": r(p, p),
        f"{prefix}vision_projection.weight": r(text, p),
    }
    for n in ("ln_pre", "ln_post"):
        t[f"{prefix}vision_tower.{n}.weight"], t[f"{prefix}vision_tower.{n}.bias"] = r(h), r(h)
    for i in range(layers):
        L = f"{prefix}vision_tower.layers.{i}."
        for n in ("norm1", "norm2"):
            t[L + n + ".weight"], t[L + n + ".bias"] = r(h), r(h)
        for n in ("q_proj", "k_proj", "v_proj", "proj"):
            t[L + f"attn.{n}.weight"], t[L + f"attn.{n}.bias"] = r(h, h), r(h)
        t[L + "mlp.fc1.weight"], t[L + "mlp.fc1.bias"] = r(ffn, h), r(ffn)
        t[L + "mlp.fc2.weight"], t[L + "mlp.fc2.bias"] = r(h, ffn), r(h)
    return t


def test_vision_mapping_consumes_every_tensor_once_and_interleaves_qkv_per_head():
    t = _hf_vision_tensors()
    consumed = []
    sd = vmap.map_vision_state_dict(lambda n: consumed.append(n) or t[n], "model.", 2, 2)
    assert sorted(consumed) == sorted(t) and len(consumed) == len(set(consumed))
    assert all(k.startswith("vision.") for k in sd)
    L = "vision.vision_model.decoder.layers.1.self_attention."
    qkv = sd[L + "linear_qkv.weight"].view(2, 3, 4, 8)  # [head, (q, k, v), head_dim, hidden]
    H = "model.vision_tower.layers.1.attn."
    for j, n in enumerate(("q_proj", "k_proj", "v_proj")):
        torch.testing.assert_close(qkv[:, j].reshape(8, 8), t[H + n + ".weight"])
        torch.testing.assert_close(
            sd[L + "linear_qkv.bias"].view(2, 3, 4)[:, j].reshape(8), t[H + n + ".bias"]
        )
    torch.testing.assert_close(
        sd["vision.vision_projection.projection.weight"], t["model.vision_projection.weight"]
    )
    # a depth cut maps the first layers only
    part = vmap.map_vision_state_dict(lambda n: t[n], "model.", 1, 2)
    assert not any(".layers.1." in k for k in part)


# ---------------------------------------------------------------- converter wiring
def test_the_converter_reads_the_vision_config_only_when_the_tower_is_asked_for():
    cfg = dict(RELEASED, text_config=TEXT)
    text_only = conv.derive_text_fields(cfg)  # the text decoder alone
    assert text_only["muse_spark_vision"] is False and text_only["muse_spark_vision_fields"] is None
    f = conv.with_vision(text_only, cfg, True)
    # derive_megatron_fields keeps its text-only contract: the tower only when asked for
    assert conv.derive_megatron_fields(cfg) == text_only and f["muse_spark_image_token_id"] == 200092
    assert conv.derive_megatron_fields({"text_config": TEXT})["muse_spark_vision"] is False
    assert f["muse_spark_vision"] is True and f["muse_spark_vision_fields"]["num_layers"] == 50
    extra = conv.estimate_num_params(f) - conv.estimate_num_params(text_only)
    assert extra == vision_param_count(f["muse_spark_vision_fields"]) == 1928137216
    # a cut tower: its first layers and their types
    cut = conv.with_vision(text_only, cfg, True, vision_num_layers=4)["muse_spark_vision_fields"]
    assert (
        cut["num_layers"] == 4 and cut["vision_layer_types"] == RELEASED["vision_config"]["layer_types"][:4]
    )
    # vision=False drops the fields too; vision=True on a text-only config is refused
    assert conv.with_vision(f, cfg, False)["muse_spark_vision_fields"] is None
    with pytest.raises(ValueError, match="no vision_config"):
        conv.with_vision(text_only, {"text_config": TEXT}, True)
    # a vision layout the port does not build: text-only still converts, vision is refused
    odd = dict(cfg, vision_config=dict(RELEASED["vision_config"], hidden_act="gelu_pytorch_tanh"))
    assert conv.MuseSparkConverter(vision=False).fields(odd)["muse_spark_vision"] is False
    assert conv.MuseSparkConverter().fields(odd)["muse_spark_vision"] is False  # the default
    with pytest.raises(ValueError, match="hidden_act"):
        conv.MuseSparkConverter(vision=True).fields(odd)
    # the vision modules are mapped with the tower, set aside without it; audio always aside
    assert conv.out_of_scope_prefixes("model.language_model.", vision=True) == ("model.audio_tower.",)
    aside = conv.out_of_scope_prefixes("model.language_model.", vision=False)
    assert set(aside) == {
        "model.vision_tower.",
        "model.vision_adapter.",
        "model.vision_projection.",
        "model.audio_tower.",
    }


@pytest.mark.parametrize("vision", [False, True])
def test_open_store_follows_the_converters_vision_choice(monkeypatch, vision):
    t = {k: v for k, v in _tiny_checkpoint()[0].items() if not k.startswith("model.vision_")}
    t.update(_hf_vision_tensors())
    monkeypatch.setattr(conv.common, "SafetensorsStore", lambda d: _Store(t))
    store = conv.MuseSparkConverter(log=lambda *a: None, vision=vision).open_store("hf")
    vision_keys = {k for k in t if k.startswith("model.vision_")}
    assert store.vision is vision
    assert (vision_keys <= store.all_keys()) is vision  # in the exact-mapping check with the tower
    assert bool(vision_keys & set(store.skipped)) is (not vision)  # set aside without it
    assert "model.audio_tower.proj.weight" in store.skipped


class _VisionModel(_GroupedModel):
    """A text model stub with the ``.vision`` the converter maps into (2 layers, 2 heads)."""

    def __init__(self, padded_vocab, L):
        super().__init__(padded_vocab, L)
        self.vision = SimpleNamespace(config=SimpleNamespace(num_layers=2, num_attention_heads=2))


def test_the_mapping_yields_the_vision_chunk_and_consumes_every_vision_tensor():
    t, margs, fields = _tiny_checkpoint()
    t = {k: v for k, v in t.items() if not k.startswith("model.vision_")}  # the fixture's placeholders
    t.update(_hf_vision_tensors())
    store = conv.MappedStore(_Store(t), log=lambda *a: None, vision=True)
    chunks = [
        dict(c) for c, _ in conv.iter_mcore_state_dict(_VisionModel(16, 2), store, margs, fields, print)
    ]
    assert len(chunks) == 1 + 1 + 2  # embedding / head, the vision tower, one per decoder layer
    vision = chunks[1]
    assert vision and all(
        k.startswith("vision.vision_model.") or k.startswith("vision.vision_projection.") for k in vision
    )
    assert "vision.vision_model.decoder.layers.1.self_attention.linear_qkv.weight" in vision
    sd, consumed = conv.build_mcore_state_dict(_VisionModel(16, 2), store, margs, fields, lambda *a: None)
    assert consumed == store.all_keys()  # the exact-mapping check holds: every vision tensor consumed
    torch.testing.assert_close(
        sd["vision.vision_projection.projection.weight"], t["model.vision_projection.weight"]
    )
    # one source of truth: a model with a tower and a store that sets the vision keys aside
    with pytest.raises(ValueError, match="vision=True"):
        conv.build_mcore_state_dict(
            _VisionModel(16, 2), conv.MappedStore(_Store(t), log=lambda *a: None), margs, fields, print
        )


def test_a_cut_tower_converts_its_first_layers_exactly(monkeypatch):
    # convert(vision=True, vision_num_layers=2) of a 4-layer tower: the store drops vision
    # layers >= 2 (logged), the mapping consumes the rest, the exact-mapping check holds
    t, margs, fields = _tiny_checkpoint()
    t = {k: v for k, v in t.items() if not k.startswith("model.vision_")}
    t.update(_hf_vision_tensors(layers=4))
    monkeypatch.setattr(conv.common, "SafetensorsStore", lambda d: _Store(t))
    logs = []
    store = conv.MuseSparkConverter(log=logs.append, vision=True, vision_num_layers=2).open_store("hf")
    assert {k for k in store.dropped if "vision_tower.layers." in k} == {
        k for k in t if k.startswith(("model.vision_tower.layers.2.", "model.vision_tower.layers.3."))
    }
    assert any("vision layers >= 2" in m for m in logs)
    sd, consumed = conv.build_mcore_state_dict(_VisionModel(16, 2), store, margs, fields, lambda *a: None)
    assert consumed == store.all_keys()
    assert not any(".layers.2." in k for k in sd if k.startswith("vision."))
    # a plain (text-only) store with a vision model, or the reverse, is refused before any read
    with pytest.raises(ValueError, match="open it with vision=False"):
        conv.build_mcore_state_dict(_GroupedModel(16, 2), store, margs, fields, print)


@pytest.mark.parametrize("bad", [2.7, True, "two", 0, -1, "1.5"])
def test_the_vision_depth_is_a_positive_integer(bad):
    from primus.backends.megatron.core.models.muse_spark.vision_fields import (
        parse_vision_num_layers,
    )

    with pytest.raises(ValueError, match="muse_spark_vision_num_layers"):
        cut_vision_fields(RELEASED_VISION, bad)
    from primus.backends.megatron.checkpoint.native_registry import NativeConvertRefused

    with pytest.raises(NativeConvertRefused, match="muse_spark_vision_num_layers"):
        conv.planned_vision(None, SimpleNamespace(muse_spark_vision=True, muse_spark_vision_num_layers=bad))
    assert parse_vision_num_layers("4") == parse_vision_num_layers(4.0) == 4
    assert parse_vision_num_layers(None) is None and parse_vision_num_layers(" ") is None


def test_the_vision_choice_reaches_the_converter(monkeypatch):
    seen = []

    class _Conv:
        def __init__(
            self, log=None, num_layers=None, vision=False, vision_num_layers=None, turbo_attention=False
        ):
            seen.append((vision, vision_num_layers, turbo_attention))

        def convert(self, *a, **kw):
            return "ok"

    monkeypatch.setattr(conv, "MuseSparkConverter", _Conv)
    monkeypatch.setattr(conv, "refuse_existing_output", lambda d: (None, None))
    assert conv.convert("/hf", "/nonexistent-out", vision=True, vision_num_layers=4) == "ok"
    assert conv.convert("/hf", "/nonexistent-out") == "ok"
    assert conv.convert("/hf", "/nonexistent-out", turbo_attention=True) == "ok"
    # text only and TE attention by default
    assert seen == [(True, 4, False), (False, None, False), (False, None, True)]


def _train_ctx(config, argv=()):
    from primus.backends.megatron.checkpoint import native_registry as registry

    return registry.ConvertContext(
        hf_path="/x",
        hf_config=dict(RELEASED, text_config=TEXT),
        family=registry.get_family("muse_spark"),
        experiment={},
        options={},
        argv=list(argv),
        config_value=config.get,
    )


def test_the_prepare_step_converts_the_tower_when_the_fine_tune_builds_it(tmp_path):
    base = {"num_layers": 4, "muse_spark_skip_memory_check": True}
    plain = conv.hook_prepare(_train_ctx(base))
    assert plain.convert_kwargs == {} and plain.path_suffix == ""
    plan = conv.hook_prepare(_train_ctx({**base, "muse_spark_vision": True}))
    assert plan.convert_kwargs == {"vision": True, "vision_num_layers": None}
    assert plan.path_suffix == "_vision"
    # the command line wins, and a cut tower gets its own directory and record
    ctx = _train_ctx(
        base, ["train", "posttrain", "--muse_spark_vision", "true", "--muse_spark_vision_num_layers", "2"]
    )
    cut = conv.hook_prepare(ctx)
    assert cut.convert_kwargs == {"vision": True, "vision_num_layers": 2} and cut.path_suffix == "_vision2"
    out = tmp_path / "ckpt_vision2"
    cut.before_convert(out)
    assert (tmp_path / "ckpt_vision2.muse_spark_layers").read_text().strip() == "all+vision2"
    # the depth record alone is not enough: training reads the tower from muse_spark_vision.json
    # (fifth review of #1659), which the conversion writes beside its checkpoint
    assert "has no muse_spark_vision.json" in cut.check_existing(out)
    out.mkdir()
    conv.write_vision_record(out, conv.cut_vision_fields(conv.vision_fields_from_hf(RELEASED), 2))
    assert cut.check_existing(out) is None
    # a text-only fine-tune does not reuse a checkpoint converted with the tower
    assert "with the first 2 vision tower layer(s)" in plain.check_existing(out)
    # a checkpoint without any record: reused by a text fine-tune, refused for the tower
    # unless it carries the converter's muse_spark_vision.json
    from primus.backends.megatron.core.models.muse_spark.vision_fields import (
        write_vision_record,
    )

    old = tmp_path / "old"
    old.mkdir()
    assert plain.check_existing(old) is None
    assert "has no muse_spark_vision.json" in plan.check_existing(old)
    write_vision_record(old, conv.vision_fields_from_hf(RELEASED))
    assert plan.check_existing(old) is None


def test_the_prepare_step_refuses_a_bad_vision_choice_up_front(tmp_path):
    # refused by hook_prepare (NativeConvertRefused), before a directory or record is planned
    from primus.backends.megatron.checkpoint.native_registry import NativeConvertRefused

    base = {"num_layers": 4, "muse_spark_skip_memory_check": True}
    # a cut deeper than the checkpoint's tower (50 layers)
    with pytest.raises(NativeConvertRefused, match="has 50 layers"):
        conv.hook_prepare(_train_ctx({**base, "muse_spark_vision": True, "muse_spark_vision_num_layers": 51}))
    # a cut without the tower is not dropped silently
    with pytest.raises(NativeConvertRefused, match="muse_spark_vision is off"):
        conv.hook_prepare(_train_ctx({**base, "muse_spark_vision_num_layers": 4}))
    # a checkpoint without a vision_config
    ctx = _train_ctx({**base, "muse_spark_vision": True})
    ctx.hf_config.pop("vision_config")
    with pytest.raises(NativeConvertRefused, match="no vision_config"):
        conv.hook_prepare(ctx)
    # the fit check sees the checkpoint's vision sizes, not the released ones
    a = SimpleNamespace(
        muse_spark_vision=True, muse_spark_vision_num_layers=None, muse_spark_vision_fields=None
    )
    small = dict(RELEASED, text_config=TEXT)
    small["vision_config"] = dict(
        RELEASED["vision_config"], num_hidden_layers=4, layer_types=default_vision_layer_types(4)
    )
    sctx = _train_ctx(base)
    sctx.hf_config.update(small)
    assert conv.planned_vision(sctx, a) == (True, None)
    assert a.muse_spark_vision_fields["num_layers"] == 4


def test_the_hook_passes_the_vision_choice_to_convert(tmp_path, monkeypatch):
    # end to end through the hook's _native_main: muse_spark_vision in the fine-tune's
    # config reaches convert(vision=True), and the keywords bind to the real convert()
    import inspect

    from primus.backends.megatron.checkpoint import native_convert_common as common
    from primus.backends.megatron.checkpoint import (
        native_loader_muse_spark_text as conv_text,
    )

    real_signature = inspect.signature(conv_text.convert)
    hook = _convert_hook()
    monkeypatch.setattr(common, "ensure_megatron_on_path", lambda: "")
    monkeypatch.setattr(common, "apply_convert_patches", lambda **k: 0)
    config = {
        "muse_spark_vision": True,
        "muse_spark_vision_num_layers": 3,
        "muse_spark_skip_memory_check": True,
    }
    monkeypatch.setattr(hook, "_config_reader", lambda config_file: config.get)
    monkeypatch.setenv("NODE_RANK", "0")
    calls = []

    def convert(*args, **kwargs):
        real_signature.bind(*args, **kwargs)
        calls.append(kwargs)
        (tmp_path / "out" / "release").mkdir(parents=True)
        (tmp_path / "out" / common.TRACKER_FILENAME).write_text("release")

    monkeypatch.setattr(conv_text, "convert", convert)
    cfg = dict(
        RELEASED,
        architectures=["MuseSparkForConditionalGeneration"],
        model_type="muse_spark",
        text_config=TEXT,
    )
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    experiment = {"tp": 1, "pp": 1, "ep": 1, "ckpt_format": "torch_dist"}
    hook._native_main(
        str(tmp_path), {"out": str(tmp_path / "out"), "ckpt_format": None}, experiment, config_file="x.yaml"
    )
    assert len(calls) == 1
    assert calls[0]["vision"] is True and calls[0]["vision_num_layers"] == 3


def test_the_registered_family_plans_the_vision_conversion():
    # through the registry, as the hook does: the family selected for the checkpoint's
    # config.json resolves its prepare hook, which plans convert(vision=True) for a fine-tune
    # with muse_spark_vision (and a text-only plan without it)
    from primus.backends.megatron.checkpoint import native_registry as registry

    cfg = dict(
        RELEASED,
        architectures=["MuseSparkForConditionalGeneration"],
        model_type="muse_spark",
        text_config=TEXT,
    )
    fam = registry.family_for_config(cfg)
    assert fam is not None and fam.name == "muse_spark"
    prepare = fam.hook("prepare")
    base = {"num_layers": 4, "muse_spark_skip_memory_check": True}

    def ctx(config):
        return registry.ConvertContext(
            hf_path="/x",
            hf_config=cfg,
            family=fam,
            experiment={},
            options={},
            argv=[],
            config_value=config.get,
        )

    plan = prepare(ctx({**base, "muse_spark_vision": True, "muse_spark_vision_num_layers": 2}))
    assert plan.convert_kwargs == {"vision": True, "vision_num_layers": 2} and plan.path_suffix == "_vision2"
    assert "vision" not in prepare(ctx(base)).convert_kwargs
    # the kwargs bind to the registered converter's convert()
    import inspect

    inspect.signature(fam.converter_module().convert).bind("/hf", "/out", **plan.convert_kwargs)


# ---------------------------------------------------------------- memory check
def test_the_memory_check_counts_the_frozen_tower_on_the_first_stage():
    from primus.backends.megatron.core.models.muse_spark import memory_check as mc

    a = SimpleNamespace(
        num_layers=4,
        hidden_size=8192,
        num_attention_heads=128,
        kv_channels=64,
        group_query_attention=True,
        num_query_groups=16,
        num_experts=256,
        moe_ffn_hidden_size=4096,
        moe_latent_size=4096,
        swiglu=True,
        vocab_size=202048,
        untie_embeddings_and_output_weights=True,
        attention_output_gate=True,
        bf16=True,
        tensor_model_parallel_size=2,
        pipeline_model_parallel_size=2,
        expert_model_parallel_size=8,
    )
    with_tower = SimpleNamespace(**vars(a), muse_spark_vision=True)
    n = mc.vision_params_of(with_tower)
    assert n == vision_param_count(RELEASED_VISION) and mc.vision_params_of(a) == 0
    assert mc.vision_weight_bytes(a) == (0, 0)
    # the trainable split leaves the frozen tower out; total_params adds it
    assert mc.param_split(with_tower) == mc.param_split(a)
    assert mc.total_params(with_tower) - mc.total_params(a) == n
    cut = SimpleNamespace(**vars(with_tower), muse_spark_vision_num_layers=2)
    assert mc.vision_params_of(cut) == vision_param_count(cut_vision_fields(RELEASED_VISION, 2))
    # one stage (PP 1): the tower adds exactly its bf16 weights, the TP-split part over TP 2
    # and the replicated part whole (no grads, no optimizer states: those would add 4 + 12
    # more bytes per parameter)
    split, replicated = vision_param_split(RELEASED_VISION)
    assert split + replicated == n and 3e6 < replicated < 4e6  # patch + table + norms + row biases
    assert mc.vision_weight_bytes(with_tower) == (2 * split, 2 * replicated)
    on_gpu = 2 * split / 2 + 2 * replicated
    pp1 = dict(vars(a), pipeline_model_parallel_size=1)
    delta = mc.state_bytes_per_gpu(
        SimpleNamespace(**pp1, muse_spark_vision=True), 16
    ) - mc.state_bytes_per_gpu(SimpleNamespace(**pp1), 16)
    assert delta == pytest.approx(on_gpu)
    # PP 2: on the first stage only. With stage 0 emptied the result is the larger of the
    # tower's bytes and stage 1's own cost; with stage 1 emptied it is stage 0 plus the tower
    stages = mc._stage_params(a, mc.param_parts(a))
    s1 = mc.state_bytes_per_gpu(a, 32, stage_params=[(0, 0), stages[1]])
    assert mc.state_bytes_per_gpu(with_tower, 32, stage_params=[(0, 0), stages[1]]) == pytest.approx(
        max(s1, on_gpu)
    )
    s0 = mc.state_bytes_per_gpu(a, 32, stage_params=[stages[0], (0, 0)])
    assert mc.state_bytes_per_gpu(with_tower, 32, stage_params=[stages[0], (0, 0)]) == pytest.approx(
        s0 + on_gpu
    )
    # the precomputed bytes (suggest_layout's loop) give the same result
    assert mc.state_bytes_per_gpu(
        with_tower, 32, vision_bytes=mc.vision_weight_bytes(with_tower)
    ) == mc.state_bytes_per_gpu(with_tower, 32)

    # the converter's estimate and the training count agree
    cfg = dict(RELEASED, text_config=TEXT)
    f = conv.with_vision(conv.derive_megatron_fields(cfg), cfg, True)
    assert conv.estimate_num_params(f) == mc.total_params(
        SimpleNamespace(**conv._param_args(f).__dict__), 202048
    )


# ---------------------------------------------------------------- parity with HF
@pytest.fixture(scope="module")
def _one_rank():
    """A one-rank gloo group and Megatron's parallel state (TP = PP = 1) for the module;
    torn down after it when this fixture created them."""
    pytest.importorskip("megatron.core")
    import socket

    from megatron.core import parallel_state as ps

    made_group = not torch.distributed.is_initialized()
    if made_group:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        torch.distributed.init_process_group(
            "gloo", init_method=f"tcp://127.0.0.1:{port}", world_size=1, rank=0
        )
    made_state = not ps.model_parallel_is_initialized()
    if made_state:
        ps.initialize_model_parallel(1, 1)
    yield
    if made_state:
        ps.destroy_model_parallel()
    if made_group:
        torch.distributed.destroy_process_group()


def _hf_model():
    hc = pytest.importorskip("transformers.models.muse_spark.configuration_muse_spark")
    hm = pytest.importorskip("transformers.models.muse_spark.modeling_muse_spark")
    # not a palindrome: a reversed layer-type mapping builds another pattern and fails parity
    lt = ["window_attention", "window_attention", "full_attention"]
    vc = hc.MuseSparkVisionConfig(
        hidden_size=64,
        intermediate_size=96,
        num_attention_heads=4,
        num_hidden_layers=3,
        layer_types=lt,
        pos_emb_height=4,
        pos_emb_width=4,
        patch_size=2,
    )
    tc = hc.MuseSparkTextConfig(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        moe_hidden_size=16,
        intermediate_size=64,
        vocab_size=128,
        layer_types=["sliding_attention"],
        layer_rope_theta=[500000.0],
        mlp_layer_types=["sparse"],
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    ac = hc.MuseSparkAudioConfig(hidden_sizes=[8, 8, 8, 8], out_hidden_size=32)
    cfg = hc.MuseSparkConfig(
        vision_config=vc.to_dict(),
        text_config=tc.to_dict(),
        audio_config=ac.to_dict(),
        out_hidden_size=256,
        projector_hidden_size=48,
    )
    cfg._attn_implementation = "eager"
    cfg.vision_config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = hm.MuseSparkModel(cfg).float().eval()
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n.startswith("vision"):
                p.normal_(0, 0.3)  # away from the init (LayerNorm 1 / 0) so every weight matters
    return model, cfg


def _port_encoder(hf, cfg, **overrides):
    from primus.backends.megatron.core.models.muse_spark.muse_spark_vision_config import (
        MuseSparkVisionTransformerConfig,
    )
    from primus.backends.megatron.core.models.muse_spark.muse_spark_vision_model import (
        MuseSparkVisionEncoder,
    )

    fields = dict(vision_fields_from_hf(cfg.to_dict()), **overrides)
    mc = MuseSparkVisionTransformerConfig(**fields, use_cpu_initialization=True, params_dtype=torch.float32)
    m = MuseSparkVisionEncoder(mc).eval()
    sd = {"model." + k: v for k, v in hf.state_dict().items()}
    mapped = vmap.map_vision_state_dict(
        lambda n: sd[n], "model.", mc.num_layers, mc.num_attention_heads, target=""
    )
    missing, unexpected = m.load_state_dict(mapped, strict=False)
    assert not unexpected and not [k for k in missing if "_extra_state" not in k]
    return m


def test_vision_features_match_hf_get_image_features(_one_rank):
    hf, cfg = _hf_model()
    port = _port_encoder(hf, cfg)
    n = int(GRIDS.prod(-1).sum())
    px = torch.randn(n, 2 * 3 * 2 * 2, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = hf.get_image_features(px, GRIDS).pooler_output
        got = port.get_image_features(px, GRIDS)
    assert [g.shape for g in got] == [w.shape for w in want] == [(15, 32), (8, 32), (30, 32)]
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w, rtol=0, atol=1e-5)
    # the converter's estimate counts exactly the built parameters
    built = sum(p.numel() for p in port.parameters())
    assert built == vision_param_count(vision_fields_from_hf(cfg.to_dict()))
    assert built == sum(p.numel() for n, p in hf.named_parameters() if n.startswith("vision"))


def test_vision_parity_catches_a_wrong_layer_pattern(_one_rank):
    # all-full attention differs from the window / full pattern on a grid larger than a window
    hf, cfg = _hf_model()
    port = _port_encoder(hf, cfg, vision_layer_types=["full_attention"] * 3)
    grid = GRIDS[2:]
    px = torch.randn(int(grid.prod(-1).sum()), 24, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        diff = (
            (port.get_image_features(px, grid)[0] - hf.get_image_features(px, grid).pooler_output[0])
            .abs()
            .max()
        )
    assert diff > 1e-3


def test_get_image_features_of_no_image_is_empty(_one_rank):
    hf, cfg = _hf_model()
    port = _port_encoder(hf, cfg)
    empty = torch.zeros((0, 3), dtype=torch.long)
    with torch.no_grad():
        feats = port(torch.zeros((0, 24)), empty)
    assert feats.shape == (0, 32) and port.get_image_features(torch.zeros((0, 24)), empty) == []
    # the grid helpers return empty index tensors for no image
    idx, cu = vg.vision_window_index(empty, 4)
    assert idx.numel() == 0 and cu.tolist() == [0]
    assert vg.vision_position_ids(empty).shape == (0, 2)
    assert vg.vision_pixel_shuffle_index(empty, 2).numel() == 0
    assert vg.vision_interpolation_indices_and_weights(empty, 4)[0].shape == (0, 4)


def test_segment_attention_batches_equal_length_runs():
    # consecutive equal-length segments run as one batched call; the result and the gradients are
    # those of one call per segment (fp64, any mix of runs, empty segments, strided q / k / v)
    pytest.importorskip("megatron.core")
    from primus.backends.megatron.core.transformer.muse_spark import (
        vision_attention as va,
    )

    def per_segment(q, k, v, bounds, scale):
        s, b, nh, hd = q.shape
        qq, kk, vv = (t.permute(1, 2, 0, 3) for t in (q, k, v))
        outs = [
            torch.nn.functional.scaled_dot_product_attention(
                qq[:, :, a:e], kk[:, :, a:e], vv[:, :, a:e], scale=scale
            )
            for a, e in zip(bounds[:-1], bounds[1:])
            if e > a
        ]
        return torch.cat(outs, 2).permute(2, 0, 1, 3).reshape(s, b, nh * hd)

    torch.manual_seed(0)
    cases = {
        (0, 16, 32, 48, 60, 76, 92, 100): [(0, 3, 16), (48, 1, 12), (60, 2, 16), (92, 1, 8)],
        (0, 100): [(0, 1, 100)],
        (0, 16, 16, 32, 50, 66, 82, 100): [(0, 2, 16), (32, 1, 18), (50, 2, 16), (82, 1, 18)],
        (0, 7, 30, 31, 100): [(0, 1, 7), (7, 1, 23), (30, 1, 1), (31, 1, 69)],
    }
    for bounds, runs in cases.items():
        bounds = list(bounds)
        assert [tuple(r) for r in va._equal_length_runs(bounds)] == runs
        qkv = torch.randn(100, 2, 3, 24, dtype=torch.float64, requires_grad=True)
        q, k, v = qkv.split(8, dim=-1)  # strided, as after the QKV split
        g = torch.randn(100, 2, 24, dtype=torch.float64)
        got = va.segment_attention(q, k, v, bounds, 0.3)
        (got * g).sum().backward()
        got_grad, qkv.grad = qkv.grad.clone(), None
        want = per_segment(q, k, v, bounds, 0.3)
        (want * g).sum().backward()
        torch.testing.assert_close(got, want, rtol=0, atol=1e-12)
        torch.testing.assert_close(got_grad, qkv.grad, rtol=0, atol=1e-12)


def test_segment_attention_on_flydsl_is_one_varlen_call(monkeypatch):
    # flydsl=True hands every segment of the layer to flydsl_attention in one call on the packed
    # [b * s, heads, head_dim] sequence, batch i's segments at offset i * s (here a reference
    # stand-in, as the kernels need gfx1250): the result and the gradients are those of SDPA
    pytest.importorskip("megatron.core")
    from primus.backends.megatron.core.transformer.muse_spark import (
        vision_attention as va,
    )

    calls = []

    def reference(q, k, v, segments, scale):
        calls.append((tuple(q.shape), list(segments)))
        outs = [
            torch.nn.functional.scaled_dot_product_attention(
                *(t[a:e].transpose(0, 1) for t in (q, k, v)), scale=scale
            ).transpose(0, 1)
            for a, e in zip(segments[:-1], segments[1:])
            if e > a
        ]
        return torch.cat(outs)

    monkeypatch.setattr(va, "flydsl_attention", reference)
    torch.manual_seed(0)
    bounds = [0, 16, 32, 32, 48, 60, 76, 92, 100]
    qkv = torch.randn(100, 2, 3, 24, dtype=torch.float64, requires_grad=True)
    q, k, v = qkv.split(8, dim=-1)
    g = torch.randn(100, 2, 24, dtype=torch.float64)
    got = va.segment_attention(q, k, v, bounds, 0.3, flydsl=True)
    (got * g).sum().backward()
    got_grad, qkv.grad = qkv.grad.clone(), None
    want = va.segment_attention(q, k, v, bounds, 0.3)
    (want * g).sum().backward()
    assert calls == [((200, 3, 8), bounds[:-1] + [100 + x for x in bounds[:-1]] + [200])]
    torch.testing.assert_close(got, want, rtol=0, atol=1e-12)
    torch.testing.assert_close(got_grad, qkv.grad, rtol=0, atol=1e-12)


def test_segment_attention_guards():
    pytest.importorskip("megatron.core")
    from primus.backends.megatron.core.transformer.muse_spark.vision_attention import (
        segment_attention,
    )

    q = torch.randn(6, 1, 2, 4)
    full = segment_attention(q, q, q, [0, 6], 0.5)
    parts = segment_attention(q, q, q, torch.tensor([0, 2, 6]), 0.5)
    want = torch.nn.functional.scaled_dot_product_attention(
        *(x.permute(1, 2, 0, 3)[:, :, :2] for x in (q, q, q)), scale=0.5
    )
    torch.testing.assert_close(parts[:2], want.permute(2, 0, 1, 3).reshape(2, 1, 8))
    assert not torch.allclose(full[:2], parts[:2])  # the segments matter
    for bad in ([0, 4, 2, 6], [1, 6], [0, 5]):
        with pytest.raises(ValueError, match="non-decreasing"):
            segment_attention(q, q, q, bad, 0.5)
    with pytest.raises(ValueError, match="key / value heads"):
        segment_attention(q, q[:, :, :1], q[:, :, :1], [0, 6], 0.5)
    assert segment_attention(q[:0], q[:0], q[:0], [0], 0.5).shape == (0, 1, 8)
    # the bounds of the packed params are checked once, when they are built
    from primus.backends.megatron.core.transformer.muse_spark.vision_attention import (
        MuseSparkVisionPackedSeqParams,
    )

    p = MuseSparkVisionPackedSeqParams(
        qkv_format="sbhd", frame_bounds=torch.tensor([0, 2, 6]), window_bounds=[0, 6]
    )
    assert p.frame_bounds == [0, 2, 6] and p.window_bounds == [0, 6]
    with pytest.raises(ValueError, match="non-decreasing"):
        MuseSparkVisionPackedSeqParams(qkv_format="sbhd", frame_bounds=[0, 4, 2, 6])
    torch.testing.assert_close(segment_attention(q, q, q, p.frame_bounds, 0.5, checked=True), parts)
    with pytest.raises(ValueError, match="end at"):
        segment_attention(q, q, q, [0, 5], 0.5, checked=True)


def _text_config(**kw):
    """The text-config attributes vision_config_from_text_config reads."""
    base = dict(
        hidden_size=32,
        layernorm_epsilon=1e-6,
        tensor_model_parallel_size=1,
        params_dtype=torch.float32,
        use_cpu_initialization=True,
        perform_initialization=True,
        muse_spark_vision_fields=None,
        muse_spark_vision_num_layers=None,
        muse_spark_vision_linear_backend=None,
        # the config's placeholder-id defaults (MuseSparkTransformerConfig)
        muse_spark_image_token_id=200092,
        muse_spark_video_token_id=200091,
        muse_spark_audio_token_id=200038,
    )
    return SimpleNamespace(**{**base, **kw})


def test_vision_config_from_text_config():
    pytest.importorskip("megatron.core")
    from primus.backends.megatron.core.models.muse_spark.muse_spark_vision_config import (
        vision_config_from_text_config,
    )

    small = dict(
        RELEASED_VISION,
        num_layers=3,
        hidden_size=64,
        num_attention_heads=4,
        ffn_hidden_size=96,
        pos_emb_size=4,
        patch_size=2,
        out_hidden_size=256,
        projector_hidden_size=48,
        text_hidden_size=999,
        perception_norm_eps=0.5,
        vision_layer_types=["window_attention", "full_attention", "full_attention"],
    )
    c = vision_config_from_text_config(_text_config(muse_spark_vision_fields=small))
    # the converter's fields; the text model's width and eps, not the fields'
    assert (c.num_layers, c.hidden_size, c.text_hidden_size, c.perception_norm_eps) == (3, 64, 32, 1e-6)
    assert c.vision_linear_backend == "local"
    # the depth cut applies to the converter's fields too
    cut = vision_config_from_text_config(
        _text_config(muse_spark_vision_fields=small, muse_spark_vision_num_layers=2)
    )
    assert cut.num_layers == 2 and cut.vision_layer_types == ["window_attention", "full_attention"]
    # no fields: the released sizes, cut
    rel = vision_config_from_text_config(_text_config(muse_spark_vision_num_layers=4))
    assert (rel.num_layers, rel.hidden_size, rel.out_hidden_size) == (4, 1536, 6144)
    assert rel.vision_layer_types == default_vision_layer_types(50)[:4]
    with pytest.raises(ValueError, match="has 3 layers"):
        vision_config_from_text_config(
            _text_config(muse_spark_vision_fields=small, muse_spark_vision_num_layers=5)
        )
    te = vision_config_from_text_config(
        _text_config(muse_spark_vision_fields=small, muse_spark_vision_linear_backend="te")
    )
    assert te.vision_linear_backend == "te"
    # the FlyDSL attention switch: off unless the text config turns it on
    assert c.vision_flydsl_attention is False
    fly = vision_config_from_text_config(
        _text_config(muse_spark_vision_fields=small, muse_spark_vision_flydsl_attention="true")
    )
    assert fly.vision_flydsl_attention is True
    with pytest.raises(ValueError, match="unknown Muse Spark vision config fields"):
        vision_config_from_text_config(_text_config(), dict(small, bogus=1))


def _model_with_vision(monkeypatch, pre_process, fields, vision=True):
    """MuseSparkModel's own __init__ (the GPT build stubbed: no decoder needed here), with
    ``muse_spark_vision`` on. Skipped where Transformer Engine is installed without a GPU:
    importing its modules there creates a device stream (TE's cpu_offload) and fails."""
    import importlib.util

    if importlib.util.find_spec("transformer_engine") is not None and not torch.cuda.is_available():
        pytest.skip("Transformer Engine is installed but no GPU is visible (TE's import needs a device)")
    from megatron.core.models.common.embeddings.language_model_embedding import (
        LanguageModelEmbedding,
    )
    from megatron.core.models.gpt.gpt_model import GPTModel

    from primus.backends.megatron.core.models.muse_spark import muse_spark_model as msm

    def fake_gpt_init(self, config, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.config = config
        self.pre_process = pre_process
        self.pg_collection = None
        self.embedding = object.__new__(LanguageModelEmbedding)
        torch.nn.Module.__init__(self.embedding)

    monkeypatch.setattr(GPTModel, "__init__", fake_gpt_init)
    cfg = _text_config(
        embedding_norm=True, hidden_dropout=0.0, muse_spark_vision=vision, muse_spark_vision_fields=fields
    )
    return msm.MuseSparkModel(cfg)


def test_muse_spark_model_builds_the_frozen_tower_on_the_first_stage(_one_rank, monkeypatch):
    hf, cfg = _hf_model()
    fields = vision_fields_from_hf(cfg.to_dict())
    model = _model_with_vision(monkeypatch, True, fields)
    assert model.vision is not None and model.vision.config.num_layers == 3
    assert all(not p.requires_grad for p in model.vision.parameters())  # frozen
    # the converter's keys (vision.*) load into the built model, every one, exactly
    sd = {"model." + k: v for k, v in hf.state_dict().items()}
    mapped = vmap.map_vision_state_dict(lambda n: sd[n], "model.", 3, 4, target="vision.")
    own = {k for k in model.state_dict() if k.startswith("vision.") and "_extra_state" not in k}
    assert set(mapped) == own
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    assert not unexpected and not [k for k in missing if k.startswith("vision.") and "_extra_state" not in k]
    model.eval()
    px = torch.randn(int(GRIDS.prod(-1).sum()), 24, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        got = model.get_image_features(px, GRIDS)
        want = hf.get_image_features(px, GRIDS).pooler_output
    assert len(got) == len(want) == len(GRIDS)
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w, rtol=0, atol=1e-5)
    # a later pipeline stage builds no tower
    later = _model_with_vision(monkeypatch, False, fields)
    assert later.vision is None
    with pytest.raises(RuntimeError, match="no vision tower"):
        later.get_image_features(px, GRIDS)


def test_attach_vision_adds_the_hf_tower_to_a_text_only_model(_one_rank, monkeypatch):
    # the parity build is text-only (owner decision X34); an image hook adds the tower from
    # the HF checkpoint (attach_vision): the real MuseSparkModel.add_vision_tower, then HF parity
    hf, cfg = _hf_model()
    model = _model_with_vision(monkeypatch, True, None, vision=False)
    assert model.vision is None
    model.embedding.word_embeddings = torch.nn.Embedding(4, 32)
    model.muse_spark_hf_dir = "/hf"
    sd = {"model." + k: v for k, v in hf.state_dict().items()}
    sd["model.language_model.embed_tokens.weight"] = torch.zeros(4, 32)

    class _Store:
        def all_keys(self):
            return set(sd)

        def get(self, name, dtype):
            return sd[name].to(dtype)

    monkeypatch.setattr(conv.common, "read_hf_config", lambda d: cfg.to_dict())
    monkeypatch.setattr(conv.common, "SafetensorsStore", lambda d: _Store())
    px = torch.randn(int(GRIDS.prod(-1).sum()), 24, generator=torch.Generator().manual_seed(3))
    got = conv.image_features(model, px, GRIDS)
    assert model.vision is not None and model.config.muse_spark_vision is True
    assert all(not p.requires_grad for p in model.vision.parameters()) and not model.vision.training
    with torch.no_grad():
        want = torch.cat(list(hf.get_image_features(px, GRIDS).pooler_output))
    assert got.shape == want.shape
    torch.testing.assert_close(got, want, rtol=0, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the te backend needs Transformer Engine on a GPU")
def test_the_te_backend_loads_the_same_keys_and_matches_hf(_one_rank):
    pytest.importorskip("transformer_engine")
    hf, cfg = _hf_model()
    local = _port_encoder(hf, cfg)
    te = _port_encoder(hf, cfg, vision_linear_backend="te")
    assert {k for k in te.state_dict() if "_extra_state" not in k} == {
        k for k in local.state_dict() if "_extra_state" not in k
    }
    te = te.cuda()
    px = torch.randn(int(GRIDS.prod(-1).sum()), 24, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        want = hf.get_image_features(px, GRIDS).pooler_output
        got = te.get_image_features(px.cuda(), GRIDS)
    assert len(got) == len(want) == len(GRIDS)
    for g, w in zip(got, want):
        torch.testing.assert_close(g.cpu(), w, rtol=0, atol=1e-4)


# the vision fields of the small HF config of _hf_model, without HF (structural tests)
SMALL_FIELDS = dict(
    RELEASED_VISION,
    num_layers=3,
    hidden_size=64,
    num_attention_heads=4,
    ffn_hidden_size=96,
    layernorm_epsilon=1e-5,
    patch_size=2,
    patch_temporal=2,
    pos_emb_size=4,
    merge_size=2,
    vision_rope_theta=10000.0,
    vision_layer_types=["window_attention", "full_attention", "window_attention"],
    out_hidden_size=256,
    projector_hidden_size=48,
)


def test_muse_spark_model_vision_structure_without_hf(_one_rank, monkeypatch):
    # no transformers needed: the tower on the first stage only, frozen, the converter's keys
    # equal the built model's, and no tower on a later stage
    model = _model_with_vision(monkeypatch, True, SMALL_FIELDS)
    assert model.vision is not None and model.vision.config.num_layers == 3
    assert all(not p.requires_grad for p in model.vision.parameters())
    # the frozen tower stays in eval mode when the model trains
    model.train()
    assert model.training and not model.vision.training
    hf_keys = _hf_vision_tensors(layers=3, h=64, ffn=96, in_dim=24, table=16, out=256, p=48, text=32)
    mapped = vmap.map_vision_state_dict(lambda n: hf_keys[n], "model.", 3, 4, target="vision.")
    own = {k for k in model.state_dict() if k.startswith("vision.") and "_extra_state" not in k}
    assert set(mapped) == own
    for k, v in mapped.items():
        assert tuple(model.state_dict()[k].shape) == tuple(v.shape), k
    # the memory check's TP-split / replicated count is the built tower's
    split, replicated = vision_param_split(dict(SMALL_FIELDS, text_hidden_size=32))
    assert split + replicated == sum(p.numel() for p in model.vision.parameters())
    later = _model_with_vision(monkeypatch, False, SMALL_FIELDS)
    assert later.vision is None
    with pytest.raises(RuntimeError, match="no vision tower"):
        later.get_image_features(torch.zeros(4, 24), torch.tensor([[1, 2, 2]]))


def test_vision_mapping_refuses_a_head_count_that_does_not_split():
    t = _hf_vision_tensors()  # 8 rows per projection
    with pytest.raises(ValueError, match="3 equal heads"):
        vmap.map_vision_state_dict(lambda n: t[n], "model.", 2, 3)
    bad = dict(t, **{"model.vision_tower.layers.0.attn.k_proj.weight": torch.zeros(4, 8)})
    with pytest.raises(ValueError, match="do not split"):
        vmap.map_vision_state_dict(lambda n: bad[n], "model.", 2, 2)
    bad = dict(t, **{"model.vision_tower.layers.0.attn.v_proj.bias": torch.zeros(4)})
    with pytest.raises(ValueError, match="biases"):
        vmap.map_vision_state_dict(lambda n: bad[n], "model.", 2, 2)


def test_the_store_parses_its_vision_flag_and_cut_as_the_converter_does():
    t, _, _ = _tiny_checkpoint()
    t = {k: v for k, v in t.items() if not k.startswith("model.vision_")}
    t.update(_hf_vision_tensors(layers=4))
    logs = []
    store = conv.MappedStore(_Store(t), log=logs.append, vision=True, vision_num_layers="2.0")
    assert {k for k in store.dropped} == {
        k for k in t if k.startswith(("model.vision_tower.layers.2.", "model.vision_tower.layers.3."))
    }
    # only the cut that is set is named
    assert any("(vision layers >= 2, dropped" in m for m in logs)
    assert not any("decoder layers >= None" in m for m in logs)
    assert conv.MappedStore(_Store(t), log=lambda *a: None, vision="false").vision is False
    with pytest.raises(ValueError):
        conv.MappedStore(_Store(t), log=lambda *a: None, vision="ture")
    with pytest.raises(ValueError, match="muse_spark_vision_num_layers"):
        conv.MappedStore(_Store(t), log=lambda *a: None, vision=True, vision_num_layers=2.5)
    logs.clear()
    conv.MappedStore(_Store(t), log=logs.append, num_layers=1)
    assert any("(decoder layers >= 1, dropped" in m for m in logs)


def test_a_vision_cut_equal_to_the_tower_is_the_full_tower():
    ctx = _train_ctx({"num_layers": 4, "muse_spark_skip_memory_check": True})
    a = SimpleNamespace(muse_spark_vision=True, muse_spark_vision_num_layers=50)
    assert conv.planned_vision(ctx, a) == (True, None)
    plan = conv.hook_prepare(
        _train_ctx(
            {
                "num_layers": 4,
                "muse_spark_skip_memory_check": True,
                "muse_spark_vision": True,
                "muse_spark_vision_num_layers": 50,
            }
        )
    )
    assert plan.path_suffix == "_vision" and plan.convert_kwargs["vision_num_layers"] is None


def test_the_converted_vision_sizes_reach_the_training_build(tmp_path):
    # a checkpoint whose vision_config is not the released one: the converter records the
    # sizes it built, the build_args patch reads them from pretrained_checkpoint, and the
    # training-side sizes (vision_config_from_text_config / the memory check) are the record's
    from primus.backends.megatron.core.models.muse_spark.vision_fields import (
        VISION_RECORD,
        read_vision_record,
        resolve_vision_fields,
        write_vision_record,
    )
    from primus.backends.megatron.patches.args import (
        muse_spark_vision_record_patches as rec,
    )

    cfg = dict(RELEASED, text_config=TEXT)
    cfg["vision_config"] = dict(
        RELEASED["vision_config"],
        num_hidden_layers=6,
        hidden_size=768,
        layer_types=default_vision_layer_types(6),
    )
    cfg["out_hidden_size"] = 768 * 4  # hidden_size * merge_size**2
    fields = conv.with_vision(conv.derive_megatron_fields(cfg), cfg, True)["muse_spark_vision_fields"]
    ckpt = tmp_path / "ckpt_vision"
    ckpt.mkdir()
    (ckpt / TRACKER).write_text("release")
    write_vision_record(ckpt, fields)
    assert (ckpt / VISION_RECORD).is_file() and read_vision_record(ckpt) == fields
    assert read_vision_record(tmp_path) is None and read_vision_record(None) is None
    args = SimpleNamespace(
        muse_spark_vision=True,
        muse_spark_vision_fields=None,
        pretrained_checkpoint=str(ckpt),
        load=None,
        hidden_size=8192,
        layernorm_epsilon=1e-5,
        muse_spark_vision_num_layers=None,
    )
    rec.patch_muse_spark_vision_record(SimpleNamespace(extra={"backend_args": args}))
    assert args.muse_spark_vision_fields == fields
    got = resolve_vision_fields(args)
    assert (got["num_layers"], got["hidden_size"]) == (6, 768)  # not the released 50 / 1536
    # the real build_args layout: the Primus-only muse_spark_vision* keys are in
    # module_config.params, not in backend_args (merged into it only after this phase)
    backend = SimpleNamespace(pretrained_checkpoint=str(ckpt), load=None, hidden_size=8192)
    params = SimpleNamespace(
        muse_spark_vision=True, muse_spark_vision_fields=None, muse_spark_vision_num_layers=None
    )
    rec.patch_muse_spark_vision_record(
        SimpleNamespace(extra={"backend_args": backend, "module_config": SimpleNamespace(params=params)})
    )
    assert params.muse_spark_vision_fields == fields
    # the record is carried into save: a resume from the run's own saves builds the same tower
    save = tmp_path / "save"
    run = SimpleNamespace(**dict(vars(args), muse_spark_vision_fields=None, save=str(save)))
    rec.patch_muse_spark_vision_record(SimpleNamespace(extra={"backend_args": run}))
    assert read_vision_record(save) == fields
    (save / TRACKER).write_text("10")
    resume = SimpleNamespace(
        **dict(vars(run), muse_spark_vision_fields=None, load=str(save), pretrained_checkpoint=None)
    )
    rec.patch_muse_spark_vision_record(SimpleNamespace(extra={"backend_args": resume}))
    assert resume.muse_spark_vision_fields == fields
    # a save that records another tower is refused
    write_vision_record(save, cut_vision_fields(fields, 4))
    again = SimpleNamespace(**dict(vars(run), muse_spark_vision_fields=None))
    with pytest.raises(SystemExit, match="another vision tower"):
        rec.patch_muse_spark_vision_record(SimpleNamespace(extra={"backend_args": again}))
    # without the tower the patch changes nothing
    off = SimpleNamespace(**dict(vars(args), muse_spark_vision=False, muse_spark_vision_fields=None))
    rec.patch_muse_spark_vision_record(SimpleNamespace(extra={"backend_args": off}))
    assert off.muse_spark_vision_fields is None
    # a broken record is refused, not ignored
    (ckpt / VISION_RECORD).write_text("[]")
    with pytest.raises(ValueError, match="not a Muse Spark vision record"):
        read_vision_record(ckpt)


def test_the_converter_writes_the_vision_record(tmp_path, monkeypatch):
    # MuseSparkConverter.convert writes the record before the save (and its tracker), only with the tower
    from primus.backends.megatron.core.models.muse_spark.vision_fields import (
        read_vision_record,
        write_vision_record,
    )

    cfg = dict(RELEASED, text_config=TEXT)
    monkeypatch.setattr(conv.common, "read_hf_config", lambda d: cfg)
    monkeypatch.setattr(conv.common, "ensure_megatron_on_path", lambda: "")
    monkeypatch.setattr(conv, "check_convert_size", lambda *a, **k: 0)
    monkeypatch.setattr(conv, "check_vision_tensors", lambda d: None)  # the weight index (its own test)
    monkeypatch.setattr(conv, "build_margs", lambda fields, args, hf: SimpleNamespace(num_layers=4))
    monkeypatch.setattr(conv.common, "init_megatron_single_process", lambda m, *a, **k: m)
    monkeypatch.setattr(conv, "build_model", lambda m: SimpleNamespace(state_dict=lambda: {}))
    monkeypatch.setattr(conv, "check_fp32_tensors", lambda *a: None)
    monkeypatch.setattr(
        conv.MuseSparkConverter, "open_store", lambda self, d: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(conv, "stream_into_model", lambda *a: ({}, set()))
    monkeypatch.setattr(conv.common, "assert_bridge_free", lambda *a: None)
    monkeypatch.setattr(conv, "prepare_torch_dist_save", lambda *a: None)
    seen = []
    # the record is in place when the save (which writes the tracker) runs
    monkeypatch.setattr(
        conv.common,
        "load_validate_save",
        lambda m, sd, c, st, margs, save_dir, log: seen.append(read_vision_record(save_dir)),
    )
    monkeypatch.setattr(conv, "unsplit_expert_fc1_save", lambda model: contextlib.nullcontext())
    for vision, want in ((True, 4), (False, None)):
        out = tmp_path / f"out{vision}"
        if not vision:
            # a record a killed vision conversion left: the text-only conversion removes it
            # before the save, so the text-only checkpoint never carries it
            out.mkdir()
            write_vision_record(out, RELEASED_VISION)
        conv.MuseSparkConverter(
            log=lambda *a: None, vision=vision, vision_num_layers=4 if vision else None
        ).convert(str(tmp_path), str(out))
        rec = read_vision_record(out)
        assert (rec["num_layers"] if rec else None) == want
        assert (seen[-1]["num_layers"] if seen[-1] else None) == want


def test_a_vision_cut_without_the_tower_is_refused():
    cfg = dict(RELEASED, text_config=TEXT)
    with pytest.raises(ValueError, match="vision is off"):
        conv.with_vision(conv.derive_megatron_fields(cfg), cfg, False, 4)
    assert conv.with_vision(conv.derive_megatron_fields(cfg), cfg, False, None)["muse_spark_vision"] is False


def test_vision_layer_index_of_a_key_without_a_layer_number():
    assert vmap.vision_layer_index("model.vision_tower.layers.scale", "model.") is None
    assert vmap.vision_layer_index("model.vision_tower.layers.12.mlp.fc1.weight", "model.") == 12
    assert vmap.vision_layer_index("model.vision_tower.ln_pre.weight", "model.") is None


@pytest.mark.parametrize("value, want", [(None, "local"), ("", "local"), (" TE ", "te"), ("local", "local")])
def test_the_text_config_normalises_the_vision_linear_backend(value, want):
    pytest.importorskip("megatron.core")
    from primus.backends.megatron.core.models.muse_spark.muse_spark_transformer_config import (
        MuseSparkTransformerConfig,
    )

    kw = dict(num_layers=4, hidden_size=64, num_attention_heads=4, window_size=None)
    assert (
        MuseSparkTransformerConfig(
            **kw, muse_spark_vision_linear_backend=value
        ).muse_spark_vision_linear_backend
        == want
    )
    with pytest.raises(ValueError, match="muse_spark_vision_linear_backend"):
        MuseSparkTransformerConfig(**kw, muse_spark_vision_linear_backend="tex")


def test_the_text_config_parses_the_placeholder_ids():
    pytest.importorskip("megatron.core")
    from primus.backends.megatron.core.models.muse_spark.muse_spark_transformer_config import (
        MuseSparkTransformerConfig,
    )

    kw = dict(num_layers=4, hidden_size=64, num_attention_heads=4, window_size=None)
    c = MuseSparkTransformerConfig(**kw, muse_spark_image_token_id="200092", muse_spark_video_token_id=" 7 ")
    assert (c.muse_spark_image_token_id, c.muse_spark_video_token_id, c.muse_spark_audio_token_id) == (
        200092,
        7,
        200038,
    )
    for bad in (-1, "x", 2.5):
        with pytest.raises(ValueError, match="non-negative integer token id"):
            MuseSparkTransformerConfig(**kw, muse_spark_image_token_id=bad)
    with pytest.raises(ValueError, match="must differ"):
        MuseSparkTransformerConfig(**kw, muse_spark_image_token_id=200091)
    # the converter's copy of the HF ids is strict too: a bool is not id 1
    with pytest.raises(ValueError, match="non-negative integer token id"):
        conv.with_vision({}, dict(RELEASED, image_token_id=True), True)


@pytest.mark.parametrize("bad", [0, -1, True, "abc", 2.5, 99])
def test_the_text_config_checks_the_vision_depth_on_every_rank(bad):
    # checked in __post_init__ (every rank), not only when the first stage builds the tower
    pytest.importorskip("megatron.core")
    from primus.backends.megatron.core.models.muse_spark.muse_spark_transformer_config import (
        MuseSparkTransformerConfig,
    )

    kw = dict(num_layers=4, hidden_size=64, num_attention_heads=4, window_size=None, muse_spark_vision=True)
    with pytest.raises(ValueError, match="muse_spark_vision_num_layers"):
        MuseSparkTransformerConfig(**kw, muse_spark_vision_num_layers=bad)
    assert (
        MuseSparkTransformerConfig(**kw, muse_spark_vision_num_layers="4").muse_spark_vision_num_layers == 4
    )
    assert MuseSparkTransformerConfig(**kw).muse_spark_vision_num_layers is None


def test_the_text_config_checks_the_vision_fields_on_every_rank():
    pytest.importorskip("megatron.core")
    from primus.backends.megatron.core.models.muse_spark.muse_spark_transformer_config import (
        MuseSparkTransformerConfig,
    )

    kw = dict(num_layers=4, hidden_size=64, num_attention_heads=4, window_size=None, muse_spark_vision=True)
    for bad, match in (
        ({"num_layers": 4}, "missing keys"),
        (dict(RELEASED_VISION, num_layers=0.5), "num_layers"),
    ):
        with pytest.raises(ValueError, match=match):
            MuseSparkTransformerConfig(**kw, muse_spark_vision_fields=bad)
    small = dict(RELEASED_VISION, num_layers=6, vision_layer_types=default_vision_layer_types(6))
    c = MuseSparkTransformerConfig(**kw, muse_spark_vision_fields=small, muse_spark_vision_num_layers=6)
    assert c.muse_spark_vision_fields["num_layers"] == 6
    with pytest.raises(ValueError, match="has 6 layers"):  # the cut above the fields' depth
        MuseSparkTransformerConfig(**kw, muse_spark_vision_fields=small, muse_spark_vision_num_layers=7)


def test_only_the_released_depth_may_omit_its_layer_types():
    # a field set (explicit muse_spark_vision_fields, or a record) without vision_layer_types
    # is the released tower; at any other depth the HF default (last layer full) and the
    # released tower cut (last layer may be window) differ, so the types are required
    from primus.backends.megatron.core.models.muse_spark.vision_fields import (
        check_vision_fields,
    )

    full = check_vision_fields(dict(RELEASED_VISION))
    assert full["vision_layer_types"] == default_vision_layer_types(50)
    for n in (6, 10, 51):
        with pytest.raises(ValueError, match="give vision_layer_types"):
            check_vision_fields(dict(RELEASED_VISION, num_layers=n))
    # an empty list is not "missing": refused, not replaced by a default
    with pytest.raises(ValueError, match="0 entries for 50 layers"):
        check_vision_fields(dict(RELEASED_VISION, vision_layer_types=[]))
    with pytest.raises(ValueError, match="must be a list"):
        check_vision_fields(dict(RELEASED_VISION, vision_layer_types="full_attention"))
    # the same 10-layer sizes from an HF config and from explicit fields with the HF types
    # build the same tower (the reviewer's probe)
    hf = dict(RELEASED, vision_config=dict(RELEASED["vision_config"], num_hidden_layers=10))
    hf["vision_config"].pop("layer_types", None)
    from_hf = vision_fields_from_hf(hf)
    assert from_hf["vision_layer_types"] == default_vision_layer_types(10)
    assert from_hf["vision_layer_types"][-1] == "full_attention"
    given = check_vision_fields(
        {k: v for k, v in from_hf.items() if k != "vision_layer_types"}
        | {"vision_layer_types": from_hf["vision_layer_types"]}
    )
    assert given == from_hf
    # an empty HF layer_types list is refused too
    bad = dict(RELEASED, vision_config=dict(RELEASED["vision_config"], layer_types=[]))
    with pytest.raises(ValueError, match="0 entries"):
        vision_fields_from_hf(bad)
    # a cut of a checked field set keeps the set's own first types
    assert cut_vision_fields(full, 6)["vision_layer_types"] == default_vision_layer_types(50)[:6]


def test_the_fields_check_the_axial_rope_head_width_on_every_rank():
    # head_dim = hidden / heads must be a multiple of 4 (2D axial RoPE): refused by the
    # fields check (every rank, the text config's __post_init__), not first at the build
    from primus.backends.megatron.core.models.muse_spark.vision_fields import (
        check_vision_fields,
    )

    six = dict(
        RELEASED_VISION,
        hidden_size=24,
        num_attention_heads=4,
        out_hidden_size=96,
        num_layers=2,
        vision_layer_types=["window_attention", "full_attention"],
    )
    with pytest.raises(ValueError, match="multiple of 4"):
        check_vision_fields(six)
    ok = check_vision_fields(dict(six, num_attention_heads=3))  # head_dim 8
    assert ok["num_attention_heads"] == 3


def test_the_projector_never_asks_a_linear_to_gather(_one_rank, monkeypatch):
    # TE's column-parallel linear refuses gather_output=True: the projector gathers itself.
    # A provider whose column-parallel linear refuses it, as TE's does, builds the projector,
    # and its output equals the local backend's (same weights).
    from megatron.core.models.backends import LocalSpecProvider
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear

    from primus.backends.megatron.core.models.muse_spark import (
        muse_spark_vision_model as vm,
    )
    from primus.backends.megatron.core.models.muse_spark.muse_spark_vision_config import (
        MuseSparkVisionTransformerConfig,
    )

    class _NoGather(ColumnParallelLinear):
        def __init__(self, *a, gather_output=False, **k):
            if gather_output:
                raise ValueError("Transformer Engine linear layers do not support gather_output = True")
            super().__init__(*a, gather_output=gather_output, **k)

    class _Provider(LocalSpecProvider):
        def column_parallel_linear(self):
            return _NoGather

    fields = dict(SMALL_FIELDS, text_hidden_size=32, perception_norm_eps=1e-6)
    mc = MuseSparkVisionTransformerConfig(**fields, use_cpu_initialization=True, params_dtype=torch.float32)
    local = vm.MuseSparkVisionProjector(mc)
    monkeypatch.setattr(vm, "_spec_provider", lambda backend: _Provider())
    strict = vm.MuseSparkVisionProjector(mc)
    strict.load_state_dict(local.state_dict())
    x = torch.randn(5, mc.out_hidden_size)
    with torch.no_grad():
        torch.testing.assert_close(strict(x), local(x))
    assert strict(x).shape == (5, 32)


def test_the_vision_core_attention_guards():
    pytest.importorskip("megatron.core")
    from primus.backends.megatron.core.transformer.muse_spark.vision_attention import (
        MuseSparkVisionCoreAttention,
        MuseSparkVisionPackedSeqParams,
    )

    class _Cfg:
        attention_dropout = 0.0
        softmax_scale = None
        kv_channels = 4

        @staticmethod
        def is_window_layer(n):
            return n == 1

    cfg = _Cfg()
    # softmax scale: the argument, then config.softmax_scale, then kv_channels ** -0.5
    assert MuseSparkVisionCoreAttention(cfg, 2).scale == 0.5
    assert MuseSparkVisionCoreAttention(cfg, 2, softmax_scale=0.3).scale == 0.3
    cfg2 = _Cfg()
    cfg2.softmax_scale = 0.7
    assert MuseSparkVisionCoreAttention(cfg2, 2).scale == 0.7
    with pytest.raises(ValueError, match="no dropout"):
        MuseSparkVisionCoreAttention(cfg, 2, attention_dropout=0.1)
    q = torch.randn(6, 1, 2, 4)
    full = MuseSparkVisionCoreAttention(cfg, 2)
    window = MuseSparkVisionCoreAttention(cfg, 1)
    p = MuseSparkVisionPackedSeqParams(qkv_format="sbhd", frame_bounds=[0, 6], window_bounds=None)
    with pytest.raises(ValueError, match="attention bias"):
        full(q, q, q, attention_bias=torch.zeros(1), packed_seq_params=p)
    with pytest.raises(ValueError, match="needs MuseSparkVisionPackedSeqParams"):
        full(q, q, q)
    with pytest.raises(ValueError, match="no window segments"):
        window(q, q, q, packed_seq_params=p)
    assert full(q, q, q, packed_seq_params=p).shape == (6, 1, 8)


def test_the_image_merge_matches_hf_inputs_embeds(_one_rank, monkeypatch):
    # embed_with_images is HF MuseSparkModel.forward up to the text decoder: placeholder ids
    # -> token 0 before the (normed) lookup, then the image features at the image
    # placeholders, batch-major. Compared with the inputs_embeds HF passes to its language model.
    hf, cfg = _hf_model()
    fields = vision_fields_from_hf(cfg.to_dict())
    model = _model_with_vision(monkeypatch, True, fields)
    sd = {"model." + k: v for k, v in hf.state_dict().items()}
    mapped = vmap.map_vision_state_dict(lambda n: sd[n], "model.", 3, 4, target="vision.")
    model.load_state_dict(mapped, strict=False)
    table = hf.language_model.embed_tokens.weight.detach()
    eps = cfg.text_config.rms_norm_eps

    class _Embed(torch.nn.Module):  # Megatron's [s, b, h] layout, HF's normed lookup
        def forward(self, input_ids, position_ids=None):
            x = torch.nn.functional.embedding(input_ids, table)
            x = x * torch.pow(x.pow(2).mean(-1, keepdim=True) + eps, -0.5)
            return x.transpose(0, 1)

    model.embedding = _Embed()
    model.config.sequence_parallel = False
    model.config.muse_spark_image_token_id = 100
    model.config.muse_spark_video_token_id = 101
    model.config.muse_spark_audio_token_id = 102
    hf.config.image_token_id, hf.config.video_token_id, hf.config.audio_token_id = 100, 101, 102
    grid = torch.tensor([[1, 2, 4], [1, 4, 2]])  # 2 + 2 merged tokens
    px = torch.randn(int(grid.prod(-1).sum()), 24, generator=torch.Generator().manual_seed(5))
    ids = torch.tensor([[5, 100, 100, 7, 100, 9], [100, 3, 4, 5, 6, 8]])
    seen = {}
    hf.language_model.register_forward_pre_hook(
        lambda m, a, k: seen.update(x=k["inputs_embeds"]), with_kwargs=True
    )
    model.eval()
    with torch.no_grad():
        hf(input_ids=ids, pixel_values=px, image_grid_thw=grid)
        got = model.embed_with_images(ids, px, grid)
    assert got.shape == (6, 2, 32)
    torch.testing.assert_close(got.transpose(0, 1), seen["x"], rtol=0, atol=1e-5)
    # the placeholder rows are the features; the others the normed lookup of their ids
    feats = torch.cat(model.get_image_features(px, grid))
    torch.testing.assert_close(got.transpose(0, 1)[ids == 100], feats, rtol=0, atol=0)
    with pytest.raises(ValueError, match="do not match"):
        model.embed_with_images(ids[:, :3], px, grid)
    with pytest.raises(NotImplementedError, match="not ported"):
        model.embed_with_images(torch.tensor([[101, 5]]), px, grid)
    with pytest.raises(ValueError, match="no pixel_values"):
        model.embed_with_images(ids)
    torch.testing.assert_close(
        model.embed_with_images(torch.tensor([[5, 6]])), _Embed()(torch.tensor([[5, 6]]))
    )
    # pixel_values with no image in the batch (image_grid_thw of shape (0, 3)): the text embeddings
    torch.testing.assert_close(
        model.embed_with_images(torch.tensor([[5, 6]]), px[:0], grid[:0]), _Embed()(torch.tensor([[5, 6]]))
    )
    # context parallelism is refused (the decoder input is the whole sequence)
    model.config.context_parallel_size = 2
    with pytest.raises(RuntimeError, match="context_parallel_size 1"):
        model.embed_with_images(ids, px, grid)
    model.config.context_parallel_size = 1


def test_pixel_shuffle_refuses_rows_that_do_not_match_the_grid():
    with pytest.raises(ValueError, match="describes 16 patches"):
        vg.pixel_shuffle(torch.randn(20, 3), torch.tensor([[1, 4, 4]]), 2)
    with pytest.raises(ValueError, match="window_patches"):
        vg.vision_window_index(torch.tensor([[1, 4, 4]]), 0)


def test_forward_with_images_is_inference_only_and_cuts_the_padded_vocab(_one_rank, monkeypatch):
    # forward_with_images: no autograd graph, eval mode during the call (MoE routing as in
    # evaluation), the caller's train mode restored, the padded vocab columns cut on request
    model = _model_with_vision(monkeypatch, True, SMALL_FIELDS)
    model.post_process = True
    model.parallel_output = True
    seen = {}

    def fake_embed(ids, px, grid):
        seen["embed_grad"] = torch.is_grad_enabled()
        return torch.zeros(ids.shape[1], ids.shape[0], 4, requires_grad=True)

    weight = torch.ones(1, requires_grad=True)

    def fake_forward(ids, pos, mask, decoder_input=None):
        seen.update(grad=torch.is_grad_enabled(), training=model.training)
        # each column its own value (and a graph when grad is on), so the cut is visible
        cols = torch.arange(10, dtype=torch.float32) * weight
        return cols.expand(ids.shape[0], ids.shape[1], 10)

    monkeypatch.setattr(model, "embed_with_images", fake_embed)
    monkeypatch.setattr(model, "forward", fake_forward)
    model.train()
    out = model.forward_with_images(torch.zeros(1, 3, dtype=torch.long), vocab_size=8)
    assert out.shape == (1, 3, 8) and not out.requires_grad
    assert out[0, 0].tolist() == list(range(8))  # the first 8 columns, the padding cut
    assert seen == {"embed_grad": False, "grad": False, "training": False}
    assert model.training and not model.vision.training
    for bad in (11, 0, -1, 2.5, True):
        with pytest.raises(ValueError, match="vocab_size must be an int in 1..10"):
            model.forward_with_images(torch.zeros(1, 3, dtype=torch.long), vocab_size=bad)


def test_forward_with_images_checks_vocab_size_against_the_whole_vocabulary(_one_rank, monkeypatch):
    # the head shard is rows / TP whatever parallel_output is: the pre-check uses the whole
    # vocabulary (parallel_output False included), and tied embeddings are checked too
    model = _model_with_vision(monkeypatch, True, SMALL_FIELDS)
    model.post_process = True
    model.pg_collection = SimpleNamespace(tp=SimpleNamespace(size=lambda: 8))
    model.output_layer = SimpleNamespace(weight=torch.zeros(202048 // 8, 4))
    ran = []

    def fake_forward(ids, pos, mask, decoder_input=None):
        ran.append(1)
        return torch.zeros(ids.shape[0], ids.shape[1], 202048)

    monkeypatch.setattr(model, "embed_with_images", lambda ids, px, grid: None)
    monkeypatch.setattr(model, "forward", fake_forward)
    ids = torch.zeros(1, 3, dtype=torch.long)
    for parallel_output in (False, True):
        model.parallel_output = parallel_output
        if parallel_output:  # the gather of the fake [.., 202048] logits is not run here
            monkeypatch.setattr(
                "primus.backends.megatron.core.models.muse_spark.muse_spark_model."
                "gather_from_tensor_model_parallel_region",
                lambda x, group=None: x,
            )
        assert model.forward_with_images(ids, vocab_size=202048).shape[-1] == 202048
    ran.clear()
    with pytest.raises(ValueError, match="1..202048"):
        model.forward_with_images(ids, vocab_size=202049)
    assert not ran  # refused before the forward
    model.output_layer = SimpleNamespace(weight=None)  # tied: the embedding table
    model.embedding.word_embeddings = SimpleNamespace(weight=torch.zeros(202048 // 8, 4))
    with pytest.raises(ValueError, match="1..202048"):
        model.forward_with_images(ids, vocab_size=202049)
    assert not ran


def test_a_load_without_the_vision_weights_raises(_one_rank, monkeypatch):
    # the tower is frozen and never trained: a load that leaves its weights at init (a
    # text-only checkpoint under any strictness) must stop, not run on random weights
    model = _model_with_vision(monkeypatch, True, SMALL_FIELDS)
    with pytest.raises(RuntimeError, match="no weights for .* vision tower parameters"):
        model.load_state_dict({}, strict=False)
    keys = {k: v.clone() for k, v in model.state_dict().items() if k.startswith("vision.") and v is not None}
    model.load_state_dict(keys, strict=False)  # every vision weight: loads


def test_the_image_hooks_run_the_model(monkeypatch):
    # the converter's image hooks (ADR 0061) unwrap Megatron's wrappers and call the model
    calls = []

    class _M:
        vision = SimpleNamespace(
            vision_model=SimpleNamespace(
                patch_embed=SimpleNamespace(weight=torch.zeros(1)),
                __call__=None,
            )
        )

        muse_spark_vocab_size = 7

        def get_image_features(self, px, g):
            calls.append((g.dtype, torch.are_deterministic_algorithms_enabled(), torch.is_grad_enabled()))
            return [torch.ones(2, 3), torch.zeros(1, 3)]

        def embed_with_images(self, *a):
            pass

        def forward_with_images(self, ids, px, g, vocab_size=None):
            return ("logits", tuple(ids.shape), g.tolist(), vocab_size)

    m = _M()
    m.vision.vision_model = _Tower()
    wrapped = SimpleNamespace(module=SimpleNamespace(module=m))
    px, g = torch.zeros(4, 24), torch.tensor([[1, 2, 2]], dtype=torch.int32)
    before = torch.are_deterministic_algorithms_enabled()
    # the hooks' own calls run without gradient and with deterministic algorithms, then the
    # caller's setting is back
    assert conv.image_features(wrapped, px, g).shape == (3, 3) and calls == [(torch.long, True, False)]
    assert torch.are_deterministic_algorithms_enabled() is before
    assert conv.vision_tower_states(wrapped, px, g) == ("tower", [[1, 2, 2]])
    # the padded vocabulary columns are cut to the checkpoint's vocab_size
    assert conv.logits_with_images(wrapped, torch.arange(5), px, g) == ("logits", (1, 5), [[1, 2, 2]], 7)
    with pytest.raises(ValueError, match="image_grid_thw"):
        conv.image_features(wrapped, px, None)
    with pytest.raises(ValueError, match="need pixel_values"):
        conv.image_features(wrapped, None, g)
    # a model without the tower and without an HF directory to read it from: a clear error
    no_tower = SimpleNamespace(module=SimpleNamespace(vision=None, embed_with_images=None))
    for hook in (conv.image_features, conv.vision_tower_states):
        with pytest.raises(RuntimeError, match="no vision tower"):
            hook(no_tower, px, g)
    from primus.backends.megatron.checkpoint import (
        native_loader_muse_spark_text as text,
    )

    assert text.image_features is conv.image_features and text.logits_with_images is conv.logits_with_images


class _Tower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = torch.nn.Linear(1, 1)

    def forward(self, px, g):
        return ("tower", g.tolist())


def test_build_model_leaves_the_forward_and_the_global_mode_alone(monkeypatch):
    # owner decision X34: no instance patch of forward; a copy keeps its own weights
    lin = torch.nn.Linear(2, 2)
    monkeypatch.setattr(conv.common, "build_mcore_gpt_model", lambda margs, family=None: lin)
    model = conv.build_model(SimpleNamespace(vocab_size=11, muse_spark_hf_dir="/hf"))
    assert "forward" not in vars(model)
    assert model.muse_spark_vocab_size == 11 and model.muse_spark_hf_dir == "/hf"
    import copy

    twin = copy.deepcopy(model)
    with torch.no_grad():
        twin.weight.zero_()
        twin.bias.zero_()
    assert torch.count_nonzero(twin(torch.ones(1, 2))) == 0
    before = torch.are_deterministic_algorithms_enabled()
    model(torch.ones(1, 2))
    assert torch.are_deterministic_algorithms_enabled() is before


def test_the_deterministic_scope_restores_the_callers_mode():
    was = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    try:
        torch.use_deterministic_algorithms(False)
        with conv.deterministic_algorithms():
            assert torch.are_deterministic_algorithms_enabled()
        assert torch.are_deterministic_algorithms_enabled() is False
    finally:
        torch.use_deterministic_algorithms(was[0], warn_only=was[1])
    # a caller in strict deterministic mode keeps strict mode (not warn_only), also when the
    # scope's body raises
    raised = False
    try:
        torch.use_deterministic_algorithms(True)
        try:
            with conv.deterministic_algorithms():
                inside = torch.is_deterministic_algorithms_warn_only_enabled()
                raise ValueError("boom")
        except ValueError:
            raised = True
        strict = (
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
        )
    finally:
        torch.use_deterministic_algorithms(was[0], warn_only=was[1])
    # strict inside the scope too (review of #1659): not weakened to warn_only
    assert raised and inside is False and strict == (True, False)


def test_derive_megatron_fields_never_builds_the_tower_itself():
    # owner decision X34: the text-only contract, even with a vision_config (buildable or not)
    for vision in (RELEASED["vision_config"], {"hidden_act": "silu"}):
        cfg = dict(RELEASED, text_config=TEXT, vision_config=vision)
        f = conv.derive_megatron_fields(cfg)
        assert f["muse_spark_vision"] is False and f == conv.derive_text_fields(cfg)
    # asked for, a vision_config the port cannot build raises, naming the field
    with pytest.raises(ValueError, match="hidden_act"):
        conv.with_vision({}, dict(RELEASED, vision_config={"hidden_act": "silu"}), True)


def test_the_image_hooks_add_the_tower_from_the_checkpoint(monkeypatch):
    # a text-only parity model gets the tower when an image hook asks for it (attach_vision),
    # from the HF config and weights; an unbuildable vision_config raises, never drops it
    cfg = dict(RELEASED, text_config=TEXT)
    added = []

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision = None
            self.embedding = SimpleNamespace(word_embeddings=torch.nn.Linear(1, 1))
            self.config = SimpleNamespace()
            self.muse_spark_hf_dir = "/hf"

        def embed_with_images(self):
            pass

        def add_vision_tower(self, fields, state_dict, placeholder_ids=None, device=None, dtype=None):
            # the contract of MuseSparkModel.add_vision_tower: load first, attach on success
            tower = _FakeTower(fields)
            tower.load_state_dict(state_dict)
            added.append(fields["num_layers"])
            for name, value in (placeholder_ids or {}).items():
                setattr(self.config, name, value)
            self.vision = tower
            return tower

    monkeypatch.setattr(conv.common, "read_hf_config", lambda d: cfg)
    monkeypatch.setattr(conv.common, "SafetensorsStore", lambda d: _NamesStore())
    monkeypatch.setattr(
        conv, "map_vision_state_dict", lambda get, prefix, n, h, target, **kw: {"k": get("x")}
    )
    m = _Model()
    assert conv.attach_vision(m) is m and added == [50] and m.config.muse_spark_image_token_id == 200092
    assert set(m.vision.loaded) == {"k"}  # the HF vision weights, loaded into the tower
    assert conv.attach_vision(m) is m and added == [50]  # once
    monkeypatch.setattr(
        conv.common, "read_hf_config", lambda d: dict(cfg, vision_config={"hidden_act": "silu"})
    )
    with pytest.raises(ValueError, match="cannot provide it: .*hidden_act"):
        conv.attach_vision(_Model())
    # review of #1659: a vision tensor the mapping does not read (another adapter variant) is
    # refused, as the converter's exact-mapping check refuses it; a layer past a cut is not
    monkeypatch.setattr(conv.common, "read_hf_config", lambda d: cfg)

    class _Extra(_NamesStore):
        def all_keys(self):
            return super().all_keys() | {"x", "model.vision_adapter.extra.weight"}

    monkeypatch.setattr(conv.common, "SafetensorsStore", lambda d: _Extra())
    with pytest.raises(ValueError, match="does not map .*vision_adapter.extra.weight"):
        conv.attach_vision(_Model())

    class _PastCut(_NamesStore):
        def all_keys(self):
            return super().all_keys() | {"x", "model.vision_tower.layers.70.attn.proj.weight"}

    monkeypatch.setattr(conv.common, "SafetensorsStore", lambda d: _PastCut())
    assert conv.attach_vision(_Model()).vision is not None


class _NamesStore:
    def all_keys(self):
        return {"model.language_model.embed_tokens.weight"}

    def get(self, name, dtype):
        return torch.zeros(1, dtype=dtype)


class _FakeTower(torch.nn.Module):
    def __init__(self, fields):
        super().__init__()
        self.config = SimpleNamespace(num_layers=fields["num_layers"], num_attention_heads=1)
        self.loaded = None

    def load_state_dict(self, sd, strict=True):
        self.loaded = sd
        return [], []


def test_a_mapped_store_refuses_a_vision_cut_without_the_tower():
    store = SimpleNamespace(all_keys=lambda: {"model.language_model.embed_tokens.weight"})
    with pytest.raises(ValueError, match="vision is off"):
        conv.MappedStore(store, log=lambda *a: None, vision=False, vision_num_layers=2)


def test_the_record_refusal_names_the_vision_choice():
    msg = conv._cut_record_check(None, False)
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ckpt")
        with open(conv.cut_record_path(path), "w") as fh:
            fh.write("all+vision3")
        text = msg(path)
    assert "with the first 3 vision tower layer(s)" in text and "without the vision tower" in text
    assert "decoder layer(s), but" not in text


def test_the_memory_check_reads_json_text_vision_fields():
    from primus.backends.megatron.core.models.muse_spark.memory_check import (
        vision_params_of,
    )

    a = SimpleNamespace(
        muse_spark_vision=True,
        muse_spark_vision_fields=json.dumps(cut_vision_fields(RELEASED_VISION, 2)),
        muse_spark_vision_num_layers=None,
        hidden_size=8192,
        layernorm_epsilon=1e-5,
    )
    two = vision_params_of(a)
    assert two == vision_param_count(cut_for_text_config(cut_vision_fields(RELEASED_VISION, 2), a))
    a.muse_spark_vision_fields = None
    assert two < vision_params_of(a)


def test_a_reused_conversion_must_record_the_planned_tower(tmp_path):
    # a muse_spark_vision.json without a conversion record is reused only when it records the
    # tower this fine-tune plans (depth and sizes)
    path = str(tmp_path / "ckpt")
    os.makedirs(path)
    released = conv.check_vision_fields(RELEASED_VISION)
    three = conv.cut_vision_fields(released, 3)
    from primus.backends.megatron.core.models.muse_spark.vision_fields import (
        write_vision_record,
    )

    write_vision_record(path, three)
    full = conv._cut_record_check(None, vision=True, vision_layers=None, planned_fields=released)
    assert "records a vision tower of 3 layers" in full(path)
    assert conv._cut_record_check(None, vision=True, vision_layers=3, planned_fields=three)(path) is None
    # without the planned sizes, the cut's depth is compared
    assert "records 3 vision layers" in conv._cut_record_check(None, vision=True, vision_layers=5)(path)


def test_planned_vision_refuses_a_malformed_vision_config():
    ctx = SimpleNamespace(hf_config=dict(RELEASED, vision_config={"num_hidden_layers": "x"}), hf_path="/hf")
    a = SimpleNamespace(
        muse_spark_vision=True, muse_spark_vision_num_layers=None, muse_spark_vision_fields=None
    )
    with pytest.raises(conv.registry.NativeConvertRefused, match="cannot provide it"):
        conv.planned_vision(ctx, a)
    # a vision_config, or its rope_parameters, of the wrong type: refused, never a raw AttributeError
    for vision in ("oops", [1], dict(RELEASED["vision_config"], rope_parameters="axial")):
        odd = SimpleNamespace(hf_config=dict(RELEASED, vision_config=vision), hf_path="/hf")
        with pytest.raises(conv.registry.NativeConvertRefused, match="must be a dict"):
            conv.planned_vision(odd, a)
    # a user-set muse_spark_vision_fields: the checkpoint's sizes are accepted, other sizes and a
    # malformed value are refused
    good = SimpleNamespace(hf_config=RELEASED, hf_path="/hf")
    fields = conv.hf_vision_fields(RELEASED)[0]
    same = SimpleNamespace(
        muse_spark_vision=True, muse_spark_vision_num_layers=None, muse_spark_vision_fields=dict(fields)
    )
    assert conv.planned_vision(good, same) == (True, None)
    other = SimpleNamespace(
        muse_spark_vision=True,
        muse_spark_vision_num_layers=None,
        muse_spark_vision_fields=dict(fields, num_attention_heads=12),
    )
    with pytest.raises(conv.registry.NativeConvertRefused, match="differ from the vision_config"):
        conv.planned_vision(good, other)
    junk = SimpleNamespace(
        muse_spark_vision=True, muse_spark_vision_num_layers=None, muse_spark_vision_fields="[1, 2]"
    )
    with pytest.raises(conv.registry.NativeConvertRefused):
        conv.planned_vision(good, junk)
    bad_id = SimpleNamespace(hf_config=dict(RELEASED, image_token_id=-3), hf_path="/hf")
    with pytest.raises(conv.registry.NativeConvertRefused, match="image_token_id"):
        conv.planned_vision(bad_id, a)
    # without a ctx: the released tower, its full depth normalised to no cut
    a = SimpleNamespace(
        muse_spark_vision=True, muse_spark_vision_num_layers=50, muse_spark_vision_fields=None
    )
    assert conv.planned_vision(None, a) == (True, None) and a.muse_spark_vision_fields["num_layers"] == 50


def test_vision_hf_prefix_strips_the_trailing_component_only():
    assert vmap.vision_hf_prefix("model.language_model.") == "model."
    for bad in ("model.multimodal_language_model.x.", "language_model.model.", "model."):
        with pytest.raises(ValueError, match="does not end in"):
            vmap.vision_hf_prefix(bad)
    assert conv.out_of_scope_prefixes("model.", vision=False) == ()


def test_the_cut_without_tower_check_is_one_helper():
    with pytest.raises(ValueError, match="vision is off"):
        conv.refuse_cut_without_vision(2)
    conv.refuse_cut_without_vision(None)
    conv.refuse_cut_without_vision(" ")


def test_embed_with_images_refuses_features_of_another_width(_one_rank, monkeypatch):
    model = _model_with_vision(monkeypatch, True, SMALL_FIELDS)
    model.config.sequence_parallel = False
    model.config.context_parallel_size = 1
    model.config.muse_spark_image_token_id, model.config.muse_spark_video_token_id = 200092, 200091
    model.config.muse_spark_audio_token_id = 200038

    class _Emb(torch.nn.Module):
        def forward(self, input_ids, position_ids):
            return torch.zeros(input_ids.shape[1], 1, 4)

    model.embedding = _Emb()
    monkeypatch.setattr(model, "get_image_features", lambda px, g: [torch.zeros(1, 8)])
    ids = torch.tensor([[1, model.config.muse_spark_image_token_id, 2]])
    with pytest.raises(ValueError, match="width is 4"):
        model.embed_with_images(ids, torch.zeros(4, 24), torch.tensor([[1, 2, 2]]))


def test_a_matching_cut_record_still_checks_the_vision_sizes(tmp_path):
    # the depth record 'all+vision' matches, but muse_spark_vision.json records another tower:
    # refused (the sizes are compared whenever vision is on), not reused
    from primus.backends.megatron.core.models.muse_spark.vision_fields import (
        write_vision_record,
    )

    path = str(tmp_path / "ckpt")
    os.makedirs(path)
    released = conv.check_vision_fields(RELEASED_VISION)
    with open(conv.cut_record_path(path), "w") as fh:
        fh.write(conv._cut_record_value(None, True))
    write_vision_record(path, conv.cut_vision_fields(released, 49))
    check = conv._cut_record_check(None, vision=True, planned_fields=released)
    assert "records a vision tower of 49 layers" in check(path)
    write_vision_record(path, released)
    assert check(path) is None
    # a depth record that names the tower without a vision record: not reused, since training
    # refuses a checkpoint without muse_spark_vision.json (fifth review of #1659)
    os.unlink(os.path.join(path, conv.VISION_RECORD))
    assert "has no muse_spark_vision.json" in check(path)


def test_a_corrupt_vision_record_is_a_refusal_not_a_crash(tmp_path):
    path = str(tmp_path / "ckpt")
    os.makedirs(path)
    with open(os.path.join(path, conv.VISION_RECORD), "w") as fh:
        json.dump({"muse_spark_vision_fields": dict(RELEASED_VISION, num_layers=49)}, fh)
    msg = conv._cut_record_check(None, vision=True)(path)
    assert "is not a valid vision record" in msg and "native_ckpt_out" in msg


def test_write_vision_record_checks_before_it_writes(tmp_path):
    from primus.backends.megatron.core.models.muse_spark.vision_fields import (
        write_vision_record,
    )

    bad = dict(RELEASED_VISION, num_layers=49, vision_layer_types=["window_attention"] * 50)
    with pytest.raises(ValueError):
        write_vision_record(str(tmp_path), bad)
    assert os.listdir(tmp_path) == []  # no record, no temp file


def test_map_vision_state_dict_checks_its_counts():
    for n, h in ((1, 0), (0, 1), (True, 1), (1, 2.0)):
        with pytest.raises(ValueError, match="must be a positive integer"):
            vmap.map_vision_state_dict(lambda name: torch.zeros(1), "model.", n, h)
    for bad in ("language_model.", "xlanguage_model."):
        with pytest.raises(ValueError, match="no wrapper"):
            vmap.vision_hf_prefix(bad)
    assert vmap.vision_hf_prefix("model.language_model.") == "model."


def _tower_weights(monkeypatch):
    """A full state dict of a SMALL_FIELDS tower (from a model built with it)."""
    donor = _model_with_vision(monkeypatch, True, SMALL_FIELDS)
    return {
        k[len("vision.") :]: v.clone()
        for k, v in donor.state_dict().items()
        if k.startswith("vision.") and isinstance(v, torch.Tensor)
    }


def test_add_vision_tower_guards_the_weights_like_init(_one_rank, monkeypatch):
    # a tower added later refuses a load without its weights, as one built in __init__ does
    sd = _tower_weights(monkeypatch)
    model = _model_with_vision(monkeypatch, True, None, vision=False)
    model.add_vision_tower(SMALL_FIELDS, sd)
    for k, v in model.vision.state_dict().items():
        if v is not None and "_extra_state" not in k:
            assert torch.equal(v, sd[k])  # the given weights, not a random init
    assert model.config.muse_spark_vision is True and model.vision is not None
    # an attached (inference) tower is kept across a load without vision.* weights: the model's
    # own checkpoints are text-only (fifth review of #1659)
    kept = {k: v.detach().clone() for k, v in model.vision.state_dict().items() if torch.is_tensor(v)}
    model.load_state_dict({}, strict=False)
    assert all(torch.equal(v, kept[k]) for k, v in model.vision.state_dict().items() if torch.is_tensor(v))


def test_a_failed_add_vision_tower_leaves_the_model_as_it_was(_one_rank, monkeypatch):
    model = _model_with_vision(monkeypatch, True, None, vision=False)
    before = (model.config.muse_spark_vision, model.config.muse_spark_vision_fields)

    sd = _tower_weights(monkeypatch)
    partial = {k: v for k, v in sd.items() if "ln_pre" not in k}
    with pytest.raises(RuntimeError, match="do not fit the tower: missing"):
        model.add_vision_tower(SMALL_FIELDS, partial)
    with pytest.raises(ValueError, match="needs the tower's weights"):  # no random tower
        model.add_vision_tower(SMALL_FIELDS, None)
    with pytest.raises(ValueError, match="missing keys"):  # checked before the build
        model.add_vision_tower({"num_layers": 3}, sd)
    with pytest.raises(ValueError, match="must differ"):
        model.add_vision_tower(SMALL_FIELDS, sd, placeholder_ids={"muse_spark_video_token_id": 200092})
    assert model.vision is None
    assert (model.config.muse_spark_vision, model.config.muse_spark_vision_fields) == before
    assert not model._load_state_dict_post_hooks
    model.load_state_dict({}, strict=False)  # text-only: no vision guard


def test_attach_vision_attaches_only_after_the_weights_load(monkeypatch):
    # a store read that fails leaves no tower: the next hook call raises again, never runs
    # a random-init tower
    cfg = dict(RELEASED, text_config=TEXT)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vision = None
            self.embedding = SimpleNamespace(word_embeddings=torch.nn.Linear(1, 1))
            self.config = SimpleNamespace(muse_spark_vision_num_layers=None)
            self.muse_spark_hf_dir = "/hf"

        def embed_with_images(self):
            pass

        def add_vision_tower(self, fields, state_dict, placeholder_ids=None, device=None, dtype=None):
            tower = _FakeTower(fields)
            tower.load_state_dict(state_dict)
            self.vision = tower
            return tower

    class _Failing(_NamesStore):
        def __init__(self):
            self._handles = {"shard": object()}
            opened.append(self)

        def get(self, name, dtype):
            raise KeyError(name)

    opened = []
    monkeypatch.setattr(conv.common, "read_hf_config", lambda d: cfg)
    monkeypatch.setattr(conv.common, "SafetensorsStore", lambda d: _Failing())
    monkeypatch.setattr(
        conv, "map_vision_state_dict", lambda get, prefix, n, h, target, **kw: {"k": get("x")}
    )
    m = _Model()
    for _ in range(2):
        with pytest.raises(KeyError):
            conv.attach_vision(m)
        assert m.vision is None
    assert len(opened) == 2 and all(not st._handles for st in opened)  # released on a failure too


def test_attach_vision_applies_the_models_vision_cut(_one_rank, monkeypatch):
    hf, cfg = _hf_model()
    model = _model_with_vision(monkeypatch, True, None, vision=False)
    model.config.muse_spark_vision_num_layers = 2
    model.embedding.word_embeddings = torch.nn.Embedding(4, 32)
    model.muse_spark_hf_dir = "/hf"
    sd = {"model." + k: v for k, v in hf.state_dict().items()}
    sd["model.language_model.embed_tokens.weight"] = torch.zeros(4, 32)

    class _Store:
        def all_keys(self):
            return set(sd)

        def get(self, name, dtype):
            return sd[name].to(dtype)

    monkeypatch.setattr(conv.common, "read_hf_config", lambda d: cfg.to_dict())
    monkeypatch.setattr(conv.common, "SafetensorsStore", lambda d: _Store())
    conv.attach_vision(model)
    assert model.vision.config.num_layers == 2


def test_logits_with_images_without_pixels_reads_no_tower(monkeypatch):
    calls = []

    class _M:
        vision = None
        muse_spark_vocab_size = 7
        embedding = SimpleNamespace(word_embeddings=SimpleNamespace(weight=torch.zeros(1)))

        def embed_with_images(self, *a):
            pass

        def forward_with_images(self, ids, px, grid, vocab_size=None):
            calls.append((px, grid, vocab_size))
            return torch.zeros(1)

    monkeypatch.setattr(conv, "attach_vision", lambda *a, **k: pytest.fail("the tower was read"))
    conv.logits_with_images(_M(), torch.tensor([1, 2]), None)
    assert calls == [(None, None, 7)]


def test_grid_helpers_refuse_bad_input_with_value_error():
    with pytest.raises(ValueError, match="int32 or int64"):
        vg.vision_cu_seqlens(torch.tensor([[1.0, 2.0, 2.0]]))
    with pytest.raises(ValueError, match="int32 or int64"):
        vg.vision_interpolation_indices_and_weights(torch.tensor([[1.0, 2.0, 2.0]]), 4)
    for bad in (1.5, True, 0):
        with pytest.raises(ValueError, match="window_patches"):
            vg.vision_window_index(torch.tensor([[1, 2, 2]]), bad)
    # the checked path gives the same result
    g = torch.tensor([[1, 4, 6], [2, 2, 2]])
    assert torch.equal(vg.vision_cu_seqlens(g), vg.vision_cu_seqlens(g, checked=True))
    for a, b in zip(vg.vision_window_index(g, 2), vg.vision_window_index(g, 2, checked=True)):
        assert torch.equal(a, b)


def test_vision_mapping_refuses_malformed_keys_and_weights():
    assert vmap.vision_layer_index("model.vision_tower.layers.\u00b2.w", "model.") is None
    assert vmap.vision_layer_index("model.vision_tower.layers.12.w", "model.") == 12
    with pytest.raises(ValueError, match="do not split"):
        vmap.map_vision_state_dict(lambda n: torch.zeros(4), "model.", 1, 2)


def test_vision_fields_from_hf_warns_on_a_defaulted_size():
    cfg = dict(RELEASED, vision_config=dict(RELEASED["vision_config"], num_hidden_layers=None))
    with pytest.warns(UserWarning, match="num_hidden_layers=50"):
        assert vision_fields_from_hf(cfg)["num_layers"] == 50


def test_the_image_hooks_refuse_a_grid_that_is_not_images_by_3():
    # review of #1659: a flat or mis-shaped image_grid_thw is refused, never reinterpreted as rows
    pixels = torch.zeros(8, 4)
    assert conv._grid(torch.tensor([[1, 2, 2]]), pixels).tolist() == [[1, 2, 2]]
    for bad in (
        torch.tensor([1, 2, 2, 1, 4, 4]),
        torch.tensor([[1, 2, 2, 1]]),
        torch.zeros(2, 3, 1, dtype=torch.long),
    ):
        with pytest.raises(ValueError, match=r"shape \(images, 3\)"):
            conv._grid(bad, pixels)
    # only int32 / int64 (review of #1659): a bool grid would read as 1x1x1, uint8 fails later
    for dtype in (torch.bool, torch.uint8, torch.float32):
        with pytest.raises(ValueError, match="int32 or int64"):
            conv._grid(torch.tensor([[1, 4, 4]]).to(dtype), pixels)
        with pytest.raises(ValueError, match="int32 or int64"):
            vg.check_vision_grid(torch.tensor([[1, 4, 4]]).to(dtype))


def test_the_vision_mapping_refuses_weights_of_another_width():
    # review of #1659: the q / k / v weights must be the config's hidden_size square (the weights
    # do not record the head count; the config is its only source)
    t = _hf_vision_tensors(layers=1, h=8)
    vmap.map_vision_state_dict(lambda n: t[n], "model.", 1, 2, hidden_size=8)
    with pytest.raises(ValueError, match="hidden_size 16"):
        vmap.map_vision_state_dict(lambda n: t[n], "model.", 1, 2, hidden_size=16)


def test_the_projector_norm_follows_the_fused_attn_norm_flag():
    # review of #1659: muse_spark_fused_attn_norm reaches the projector's weightless norm too
    pytest.importorskip("megatron.core")
    from primus.backends.megatron.core.models.muse_spark.muse_spark_vision_config import (
        vision_config_from_text_config,
    )

    assert vision_config_from_text_config(_text_config()).perception_norm_fused is True
    off = vision_config_from_text_config(_text_config(muse_spark_fused_attn_norm=False))
    assert off.perception_norm_fused is False


def test_a_tower_attached_for_inference_is_left_out_of_checkpoints():
    # review of #1659: add_vision_tower leaves the args at muse_spark_vision false, so the
    # model's checkpoints (and the dist-checkpoint load template) stay text-only
    pytest.importorskip("megatron.core")
    from collections import OrderedDict

    from primus.backends.megatron.core.models.muse_spark.muse_spark_model import (
        _without_attached_vision,
    )

    sd = OrderedDict([("embedding.w", 1), ("vision.vision_model.patch_embed.weight", 2), ("decoder.x", 3)])
    plain = SimpleNamespace()
    assert _without_attached_vision(plain, sd) is sd
    attached = SimpleNamespace(muse_spark_vision_attached=True)
    out = _without_attached_vision(attached, sd)
    assert list(out) == ["embedding.w", "decoder.x"] and type(out) is OrderedDict
    # a wrapped model's keys (module.vision.*) are left out too (fifth review)
    wrapped = OrderedDict([("module.embedding.w", 1), ("module.vision.x", 2)])
    assert list(_without_attached_vision(attached, wrapped)) == ["module.embedding.w"]


def test_an_attached_tower_is_kept_across_a_text_only_load():
    # fifth review of #1659: the model's own (text-only) checkpoints load into it again, and the
    # attached tower keeps its weights
    pytest.importorskip("megatron.core")
    from primus.backends.megatron.core.models.muse_spark.muse_spark_model import (
        MuseSparkModel,
    )

    class _M(MuseSparkModel):
        def __init__(self):  # only the module state the load uses, not a GPT model
            torch.nn.Module.__init__(self)
            self.emb = torch.nn.Linear(2, 2)
            self.vision = torch.nn.Linear(2, 2)
            self.muse_spark_vision_attached = True

    m = _M()
    before = m.vision.weight.detach().clone()
    text_only = {k: torch.ones_like(v) for k, v in m.state_dict().items() if not k.startswith("vision.")}
    m.load_state_dict(text_only)  # strict: the tower's keys come from the tower itself
    assert torch.equal(m.vision.weight, before) and torch.equal(m.emb.weight, torch.ones(2, 2))


def test_the_image_hooks_move_pixels_to_the_tower():
    # review of #1659: pixel_values reach the tower's device and dtype (HF moves them too)
    w = torch.zeros(2, 2, dtype=torch.bfloat16)
    m = SimpleNamespace(
        vision=SimpleNamespace(vision_model=SimpleNamespace(patch_embed=SimpleNamespace(weight=w)))
    )
    out = conv._to_tower(m, torch.ones(3, 4, dtype=torch.float32))
    assert out.dtype == torch.bfloat16 and out.device == w.device
    assert conv._to_tower(m, None) is None


def test_a_vision_conversion_of_a_checkpoint_without_vision_tensors_stops_first(monkeypatch):
    # review of #1659: refused from the weight index, before the output is claimed
    class _Store:
        def __init__(self, keys):
            self._keys = keys

        def all_keys(self):
            return set(self._keys)

    text = ["model.language_model.embed_tokens.weight", "lm_head.weight"]
    monkeypatch.setattr(conv.common, "SafetensorsStore", lambda d: _Store(text))
    with pytest.raises(ValueError, match="has no .*vision_tower"):
        conv.check_vision_tensors("/hf")
    full = text + [
        "model.vision_tower.ln_pre.weight",
        "model.vision_adapter.fc1.weight",
        "model.vision_projection.weight",
    ]
    monkeypatch.setattr(conv.common, "SafetensorsStore", lambda d: _Store(full))
    conv.check_vision_tensors("/hf")


def test_the_model_path_refuses_a_bool_grid_too():
    # third review of #1659: the tower's own grid copy keeps the dtype, so check_vision_grid
    # refuses a bool grid there as well (cast to long it would read as 1x1x1)
    pytest.importorskip("megatron.core")
    from primus.backends.megatron.core.models.muse_spark.muse_spark_vision_model import (
        _cpu_grid,
    )

    assert _cpu_grid(torch.tensor([[1, 4, 4]], dtype=torch.int32)).dtype == torch.long
    for dtype in (torch.bool, torch.uint8):
        with pytest.raises(ValueError, match="int32 or int64"):
            vg.check_vision_grid(_cpu_grid(torch.tensor([[1, 4, 4]]).to(dtype)))


def test_a_conversion_without_its_vision_record_is_not_reused(tmp_path):
    # fifth review of #1659: training refuses a checkpoint without muse_spark_vision.json, so the
    # converter's reuse check does too, also when the depth record names the tower
    d = tmp_path / "conv"
    d.mkdir()
    want = conv._cut_record_value(None, True, None)
    with open(conv.cut_record_path(str(d)), "w") as f:
        f.write(want)
    msg = conv._cut_record_check(None, vision=True)(str(d))
    assert msg is not None and "has no muse_spark_vision.json" in msg
