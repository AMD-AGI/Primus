###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU tests of the Muse Spark vision field helpers: ``vision_fields_set``, the normalised
``cut_vision_fields``, ``resolve_vision_fields`` with a set dict, ``parse_token_id``, and the
TP checks of the vision sizes in ``MuseSparkTransformerConfig.__post_init__``."""

from types import SimpleNamespace

import pytest

from primus.backends.megatron.core.models.muse_spark.number_utils import parse_token_id
from primus.backends.megatron.core.models.muse_spark.vision_fields import (
    RELEASED_VISION,
    check_vision_fields,
    check_vision_tp,
    cut_vision_fields,
    default_vision_layer_types,
    resolve_vision_fields,
    same_vision_sizes,
    vision_fields_set,
)


@pytest.mark.parametrize("value, want", [(None, False), ("", False), ("  ", False), ({}, True), ("{}", True)])
def test_vision_fields_set(value, want):
    assert vision_fields_set(value) is want
    assert vision_fields_set(RELEASED_VISION)


def test_cut_vision_fields_always_has_layer_types():
    released = check_vision_fields(RELEASED_VISION)
    for n in (None, 50, "50"):
        cut = cut_vision_fields(RELEASED_VISION, n)
        assert cut["vision_layer_types"] == default_vision_layer_types(50)
        assert cut is not RELEASED_VISION and "vision_layer_types" not in RELEASED_VISION
        assert same_vision_sizes(cut, released)
    assert cut_vision_fields(RELEASED_VISION, 6)["vision_layer_types"] == default_vision_layer_types(50)[:6]
    # same_vision_sizes also takes RELEASED_VISION itself (no layer types: the released ones)
    assert same_vision_sizes(RELEASED_VISION, released)
    assert not same_vision_sizes(cut_vision_fields(RELEASED_VISION, 6), released)


def _text(**kw):
    base = dict(
        hidden_size=8192,
        layernorm_epsilon=1e-5,
        muse_spark_vision_fields=None,
        muse_spark_vision_num_layers=None,
    )
    return SimpleNamespace(**{**base, **kw})


def test_resolve_vision_fields_checks_a_set_dict():
    assert resolve_vision_fields(_text())["num_layers"] == 50
    assert resolve_vision_fields(_text(muse_spark_vision_fields=" "))["num_layers"] == 50
    with pytest.raises(ValueError, match="missing keys"):  # {} is set: not the released tower
        resolve_vision_fields(_text(muse_spark_vision_fields={}))
    with pytest.raises(ValueError, match="hidden_size"):  # a dict is checked too
        resolve_vision_fields(_text(muse_spark_vision_fields=dict(RELEASED_VISION, hidden_size=1000)))
    with pytest.raises(ValueError, match="vision sizes"):
        resolve_vision_fields(_text(muse_spark_vision_fields=[1]))
    # a partial dict is refused, as check_vision_fields (the config and the build) refuses it
    with pytest.raises(ValueError, match="missing keys"):
        resolve_vision_fields(_text(muse_spark_vision_fields={"ffn_hidden_size": 96}))
    assert (
        resolve_vision_fields(_text(muse_spark_vision_fields=dict(RELEASED_VISION, ffn_hidden_size=96)))[
            "ffn_hidden_size"
        ]
        == 96
    )
    small = dict(RELEASED_VISION, num_layers=6, vision_layer_types=default_vision_layer_types(6))
    got = resolve_vision_fields(_text(muse_spark_vision_fields=small, muse_spark_vision_num_layers=2))
    assert got["num_layers"] == 2 and got["vision_layer_types"] == default_vision_layer_types(6)[:2]


@pytest.mark.parametrize("value, want", [(0, 0), (7, 7), ("200092", 200092), (" 7 ", 7), (5.0, 5)])
def test_parse_token_id(value, want):
    assert parse_token_id(value, "x") == want


@pytest.mark.parametrize("bad", [True, False, 2.5, "abc", -1, "-3", None])
def test_parse_token_id_refuses(bad):
    with pytest.raises(ValueError) as e:
        parse_token_id(bad, "muse_spark_image_token_id")
    assert str(e.value) == f"muse_spark_image_token_id must be a non-negative integer token id, got {bad!r}"


def test_check_vision_tp():
    f = check_vision_fields(RELEASED_VISION)
    for tp in (1, 2, 4, 8, 16):
        check_vision_tp(f, tp)
    with pytest.raises(
        ValueError, match="num_attention_heads=16 is not divisible by tensor_model_parallel_size=32"
    ):
        check_vision_tp(f, 32)
    with pytest.raises(ValueError, match="ffn_hidden_size"):
        check_vision_tp(dict(f, ffn_hidden_size=8962), 4)
    with pytest.raises(ValueError, match="projector_hidden_size"):
        check_vision_tp(dict(f, projector_hidden_size=4098), 4)


def _config_cls():
    pytest.importorskip("megatron.core")
    from primus.backends.megatron.core.models.muse_spark.muse_spark_transformer_config import (
        PLACEHOLDER_ID_FIELDS,
        MuseSparkTransformerConfig,
    )

    assert PLACEHOLDER_ID_FIELDS == (
        "muse_spark_image_token_id",
        "muse_spark_video_token_id",
        "muse_spark_audio_token_id",
    )
    return MuseSparkTransformerConfig


KW = dict(num_layers=4, hidden_size=64, num_attention_heads=4, window_size=None)


def test_the_text_config_checks_the_vision_tp_split():
    cls = _config_cls()
    # the released heads (16) do not split over TP 32 (the text model's 32 heads do):
    # refused on every rank, not only on the first stage
    kw = dict(
        KW,
        hidden_size=256,
        num_attention_heads=32,
        tensor_model_parallel_size=32,
        expert_tensor_parallel_size=1,
    )
    with pytest.raises(ValueError, match="num_attention_heads=16"):
        cls(**kw, muse_spark_vision=True)
    cls(**kw)  # without the tower: no vision check
    odd = dict(RELEASED_VISION, ffn_hidden_size=8962)
    with pytest.raises(ValueError, match="ffn_hidden_size=8962"):
        cls(
            **dict(KW, tensor_model_parallel_size=4, expert_tensor_parallel_size=1),
            muse_spark_vision=True,
            muse_spark_vision_fields=odd,
        )
    odd = dict(RELEASED_VISION, projector_hidden_size=4098)
    with pytest.raises(ValueError, match="projector_hidden_size=4098"):
        cls(
            **dict(KW, tensor_model_parallel_size=4, expert_tensor_parallel_size=1),
            muse_spark_vision=True,
            muse_spark_vision_fields=odd,
        )
    c = cls(**dict(KW, tensor_model_parallel_size=4, expert_tensor_parallel_size=1), muse_spark_vision=True)
    assert c.muse_spark_vision_fields is None


def test_the_text_config_refuses_empty_vision_fields():
    cls = _config_cls()
    with pytest.raises(ValueError, match="missing keys"):
        cls(**KW, muse_spark_vision=True, muse_spark_vision_fields={})
    assert cls(**KW, muse_spark_vision=True, muse_spark_vision_fields="  ").muse_spark_vision_fields is None
    # the tower off (review of #1659): leftover vision sizes are ignored, with a warning; the
    # depth cut is kept (parsed), for an image hook that attaches the tower for inference
    with pytest.warns(UserWarning, match="muse_spark_vision_fields is ignored"):
        off = cls(**KW, muse_spark_vision_fields={}, muse_spark_vision_num_layers="4")
    assert off.muse_spark_vision_fields is None and off.muse_spark_vision_num_layers == 4
    # the depth cut is still checked against the released tower when the fields are unset
    with pytest.raises(ValueError, match="has 50 layers"):
        cls(**KW, muse_spark_vision=True, muse_spark_vision_num_layers=51)


def test_the_text_config_placeholder_ids_use_parse_token_id():
    cls = _config_cls()
    for bad in (True, -1, "x", 2.5):
        with pytest.raises(
            ValueError, match="muse_spark_audio_token_id must be a non-negative integer token id"
        ):
            cls(**KW, muse_spark_audio_token_id=bad)
    assert cls(**KW, muse_spark_audio_token_id="5").muse_spark_audio_token_id == 5


def test_vision_fields_take_yaml_floats_and_the_text_side_keys_are_optional():
    # review of #1659: PyYAML reads 1e-5 (no dot) as a string; the projector's width and eps
    # are the text model's, so a user's fields may leave them out
    from primus.backends.megatron.core.models.muse_spark.vision_fields import (
        RELEASED_VISION,
        check_vision_fields,
    )

    f = check_vision_fields(dict(RELEASED_VISION, layernorm_epsilon="1e-5", perception_norm_eps=" 1e-6 "))
    assert f["layernorm_epsilon"] == 1e-5 and f["perception_norm_eps"] == 1e-6
    with pytest.raises(ValueError, match="must be a number"):
        check_vision_fields(dict(RELEASED_VISION, layernorm_epsilon="tiny"))
    short = {k: v for k, v in RELEASED_VISION.items() if k not in ("text_hidden_size", "perception_norm_eps")}
    assert check_vision_fields(short) == check_vision_fields(RELEASED_VISION)


def test_check_vision_fields_takes_the_namespace_of_a_module_config():
    # the record patch sets a dict during build_args; Primus's module config hands it to the
    # Megatron args as a namespace
    from primus.backends.megatron.core.models.muse_spark.vision_fields import (
        RELEASED_VISION,
        check_vision_fields,
    )

    assert check_vision_fields(SimpleNamespace(**RELEASED_VISION)) == check_vision_fields(
        dict(RELEASED_VISION)
    )
    with pytest.raises(ValueError, match="expected a dict"):
        check_vision_fields([1, 2])
