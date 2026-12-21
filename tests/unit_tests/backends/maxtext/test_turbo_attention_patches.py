###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""maxtext.attention.turbo_flydsl_packed: with use_turbo_attention, AttentionOp.cudnn_flash_attention hands
eligible calls to the Primus-Turbo kernels and everything else to the original (TE) method, unchanged. Runs
without JAX or MaxText (stub modules; the kernel wrapper is replaced by a recorder)."""

import sys
import types

import pytest

from primus.backends.maxtext.kernels import turbo_attention
from primus.backends.maxtext.patches import turbo_attention_patches


class _Config:
    def __init__(self, use_turbo_attention):
        self.use_turbo_attention = use_turbo_attention


def _install_stubs(monkeypatch):
    common_types = types.ModuleType("maxtext.common.common_types")
    common_types.MODEL_MODE_TRAIN = "train"
    attention_op = types.ModuleType("maxtext.layers.attention_op")

    class AttentionOp:
        def __init__(self, config):
            self.config = config

        def cudnn_flash_attention(
            self, query, key, value, decoder_segment_ids, segment_positions, model_mode="train", sinks=None
        ):
            return ("te", query, decoder_segment_ids, model_mode, sinks)

    attention_op.AttentionOp = AttentionOp
    pkgs = {
        "maxtext": types.ModuleType("maxtext"),
        "maxtext.common": types.ModuleType("maxtext.common"),
        "maxtext.layers": types.ModuleType("maxtext.layers"),
        "maxtext.common.common_types": common_types,
        "maxtext.layers.attention_op": attention_op,
    }
    pkgs["maxtext.layers"].attention_op = attention_op
    pkgs["maxtext.common"].common_types = common_types
    for name, mod in pkgs.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(turbo_attention_patches, "log_rank_0", lambda *a, **k: None)
    monkeypatch.setattr(turbo_attention_patches, "warning_rank_0", lambda *a, **k: None)
    return AttentionOp


@pytest.fixture
def op_class(monkeypatch):
    cls = _install_stubs(monkeypatch)
    calls = {"turbo": [], "fallback": []}
    reasons = {"value": None}
    monkeypatch.setattr(
        turbo_attention, "unsupported_reason", lambda op, q, k, v, sinks, mode: reasons["value"]
    )
    monkeypatch.setattr(
        turbo_attention,
        "packed_attention",
        lambda op, q, k, v, seg: calls["turbo"].append((q, seg)) or ("turbo", q, seg),
    )
    monkeypatch.setattr(turbo_attention, "log_fallback", lambda reason, q: calls["fallback"].append(reason))
    turbo_attention_patches.patch_turbo_flydsl_packed(None)
    return cls, calls, reasons


def test_flag_off_keeps_te(op_class):
    cls, calls, _ = op_class
    out = cls(_Config(False)).cudnn_flash_attention("q", "k", "v", "seg", "pos", "train")
    assert out == ("te", "q", "seg", "train", None)
    assert calls == {"turbo": [], "fallback": []}


def test_eligible_call_takes_turbo(op_class):
    cls, calls, _ = op_class
    out = cls(_Config(True)).cudnn_flash_attention("q", "k", "v", "seg", "pos", "train")
    assert out == ("turbo", "q", "seg")
    assert calls["turbo"] == [("q", "seg")]


def test_ineligible_call_falls_back_to_te(op_class):
    cls, calls, reasons = op_class
    reasons["value"] = "attention sinks"
    out = cls(_Config(True)).cudnn_flash_attention("q", "k", "v", "seg", "pos", "train", sinks="s")
    assert out == ("te", "q", "seg", "train", "s")
    assert calls["fallback"] == ["attention sinks"]


def test_installs_once(op_class):
    cls, _, _ = op_class
    wrapped = cls.cudnn_flash_attention
    turbo_attention_patches.patch_turbo_flydsl_packed(None)
    assert cls.cudnn_flash_attention is wrapped
    assert getattr(wrapped, "__primus_turbo_attention__", False)
