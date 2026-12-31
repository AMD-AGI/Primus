###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The attention patches must route packed data (real or synthetic) to TE's THD branch, keep the synthetic causal
shortcut to unpacked batches, and send head_dim > 256 to the dense-mask branch, whichever form of
AttentionOp.cudnn_flash_attention the MaxText in use has (no JAX import; run on the torch CI image)."""

import sys
import types

import pytest

from primus.backends.maxtext.patches import _source_patch_utils as spu
from primus.backends.maxtext.patches import attention_patches

# The branch chain of AttentionOp.cudnn_flash_attention, reduced to what the patches anchor on. Each branch
# reports the route it picks: THD layout, causal mask without attn_mask (the shortcut), or a dense mask.
_PINNED_PACKING = '    if self.config.packing and self.config.dataset_type != "synthetic":\n'
_UPSTREAM_FIXED_PACKING = "    if self.config.packing:\n"
_ROCM_RELEASE_SHORTCUT = (
    '    elif self.config.dataset_type == "synthetic":\n'
    "      attn_mask = None\n"
    "      dummy_attn_mask = None\n"
    '      mask_type = "causal"\n'
)
_ATTENTION_OP_SOURCE = """
MODEL_MODE_PREFILL = "prefill"


class AttentionOp:
  def __init__(self, config):
    self.config = config

  def cudnn_flash_attention(self, query, model_mode="train"):
    _, _, _, head_dim = query.shape
    using_context_parallelism = False
    mask_type = "padding_causal"
    qkv_layout = "BSHD_BSHD_BSHD"
    attn_mask = None
{packing}      qkv_layout = "THD_THD_THD"
      attn_mask = "sequence_descriptor"
    elif using_context_parallelism:
      attn_mask = None
      mask_type = "causal"
{shortcut}    elif model_mode == MODEL_MODE_PREFILL and self.config.attention_kernel == "cudnn":
      attn_mask = None
      mask_type = "causal"
    else:
      attn_mask = "dense_mask"
    return qkv_layout, mask_type, attn_mask
"""

THD = ("THD_THD_THD", "padding_causal", "sequence_descriptor")
SHORTCUT = ("BSHD_BSHD_BSHD", "causal", None)
DENSE = ("BSHD_BSHD_BSHD", "padding_causal", "dense_mask")


def _load(tmp_path, monkeypatch, packing_line, shortcut=""):
    files = {
        "maxtext/__init__.py": "",
        "maxtext/layers/__init__.py": "",
        "maxtext/layers/attention_op.py": _ATTENTION_OP_SOURCE.format(
            packing=packing_line, shortcut=shortcut
        ),
    }
    for rel, text in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    for name in [m for m in sys.modules if m == "maxtext" or m.startswith("maxtext.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(attention_patches, "log_rank_0", lambda *a, **k: None)
    monkeypatch.setattr(attention_patches, "warning_rank_0", lambda *a, **k: None)
    monkeypatch.setattr(spu, "SOURCE_PATCH_FAILURES", [])
    from maxtext.layers import attention_op

    return attention_op


@pytest.fixture(autouse=True)
def _drop_fake_maxtext():
    yield
    for name in [m for m in sys.modules if m == "maxtext" or m.startswith("maxtext.")]:
        sys.modules.pop(name)


def _apply(with_packed_synthetic_thd=True):
    # Registration (= application) order in attention_patches.
    attention_patches.patch_synthetic_causal_mask(None)
    if with_packed_synthetic_thd:
        attention_patches.patch_packed_synthetic_thd(None)
    attention_patches.patch_packed_unfused_dense_mask(None)


def _route(attention_op, dataset_type, packing, head_dim=128):
    config = types.SimpleNamespace(dataset_type=dataset_type, packing=packing, attention_kernel="cudnn")
    query = types.SimpleNamespace(shape=(2, 16, 4, head_dim))
    return attention_op.AttentionOp(config).cudnn_flash_attention(query)


@pytest.mark.parametrize(
    "packing_line, shortcut",
    [
        # pinned MaxText: synthetic excluded from THD, no shortcut
        (_PINNED_PACKING, ""),
        # ROCm/maxtext release branch: unguarded shortcut in the source
        (_PINNED_PACKING, _ROCM_RELEASE_SHORTCUT),
        # MaxText with the packed-synthetic fix
        (_UPSTREAM_FIXED_PACKING, ""),
    ],
    ids=["pinned", "rocm_release", "upstream_fixed"],
)
def test_routes(tmp_path, monkeypatch, packing_line, shortcut):
    attention_op = _load(tmp_path, monkeypatch, packing_line, shortcut)
    _apply()
    source = spu.get_source(attention_op.AttentionOp, "cudnn_flash_attention")
    assert "    if self.config.packing and head_dim <= 256:\n" in source
    assert source.count('self.config.dataset_type == "synthetic"') == 1

    assert _route(attention_op, "synthetic", packing=True) == THD
    assert _route(attention_op, "synthetic", packing=False) == SHORTCUT
    assert _route(attention_op, "hf", packing=True) == THD
    assert _route(attention_op, "hf", packing=False) == DENSE
    # TE fused attention stops at head_dim 256; its unfused fallback needs the dense mask.
    assert _route(attention_op, "synthetic", packing=True, head_dim=512) == DENSE
    assert _route(attention_op, "hf", packing=True, head_dim=512) == DENSE
    assert _route(attention_op, "synthetic", packing=False, head_dim=512) == SHORTCUT


def test_dense_mask_patch_without_packed_synthetic_thd(tmp_path, monkeypatch):
    # PRIMUS_PATCHES can leave packed_synthetic_thd out; the head_dim guard must still find the packing line.
    attention_op = _load(tmp_path, monkeypatch, _PINNED_PACKING)
    _apply(with_packed_synthetic_thd=False)
    assert _route(attention_op, "hf", packing=True) == THD
    assert _route(attention_op, "hf", packing=True, head_dim=512) == DENSE
    assert _route(attention_op, "synthetic", packing=False) == SHORTCUT
    assert spu.SOURCE_PATCH_FAILURES == []
