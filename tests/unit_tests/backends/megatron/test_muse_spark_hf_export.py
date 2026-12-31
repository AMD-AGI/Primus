###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The Megatron -> HF export of Muse Spark (checkpoint/muse_spark_hf_export.py), on CPU: each
inverse undoes the converter's mapping exactly (random tensors). The whole export of a real
checkpoint, and its forward round trip, are checked on a GPU node (``--verify``)."""

import pytest
import torch

pytest.importorskip("megatron.core")

from primus.backends.megatron.checkpoint import muse_spark_hf_export as ex  # noqa: E402
from primus.backends.megatron.checkpoint import (  # noqa: E402
    muse_spark_vision_mapping as vmap,
)


def test_the_vision_inverse_undoes_the_converter_mapping():
    g = torch.Generator().manual_seed(0)
    L, H, hidden, ffn = 2, 4, 16, 24
    t = "model.vision_tower."
    hf = {
        t + "patch_embedder.patch_embedding.weight": torch.randn(hidden, 12, generator=g),
        t + "patch_embedder.position_embedding_table.weight": torch.randn(9, hidden, generator=g),
    }
    for norm in ("ln_pre", "ln_post"):
        hf[f"{t}{norm}.weight"], hf[f"{t}{norm}.bias"] = torch.randn(hidden, generator=g), torch.randn(
            hidden, generator=g
        )
    for n in range(L):
        h = f"{t}layers.{n}."
        for x in ("norm1", "norm2"):
            hf[f"{h}{x}.weight"], hf[f"{h}{x}.bias"] = torch.randn(hidden, generator=g), torch.randn(
                hidden, generator=g
            )
        for x in "qkv":
            hf[f"{h}attn.{x}_proj.weight"] = torch.randn(hidden, hidden, generator=g)
            hf[f"{h}attn.{x}_proj.bias"] = torch.randn(hidden, generator=g)
        hf[f"{h}attn.proj.weight"], hf[f"{h}attn.proj.bias"] = torch.randn(
            hidden, hidden, generator=g
        ), torch.randn(hidden, generator=g)
        hf[f"{h}mlp.fc1.weight"], hf[f"{h}mlp.fc1.bias"] = torch.randn(ffn, hidden, generator=g), torch.randn(
            ffn, generator=g
        )
        hf[f"{h}mlp.fc2.weight"], hf[f"{h}mlp.fc2.bias"] = torch.randn(hidden, ffn, generator=g), torch.randn(
            hidden, generator=g
        )
    for name, shape in (
        ("vision_adapter.fc1.weight", (8, 64)),
        ("vision_adapter.fc2.weight", (8, 8)),
        ("vision_projection.weight", (32, 8)),
    ):
        hf["model." + name] = torch.randn(*shape, generator=g)
    mega = vmap.map_vision_state_dict(lambda n: hf[n], "model.", L, H, hidden_size=hidden)
    back = ex.vision_to_hf(mega, "model.", L, H)
    assert set(back) == set(hf)
    for k, v in hf.items():
        assert torch.equal(back[k], v), k


def test_the_gated_qkv_split_undoes_the_converter_concat():
    g = torch.Generator().manual_seed(1)
    ng, nh, hd, hidden = 2, 8, 4, 16
    q_rows = (nh // ng) * hd
    q, gate = torch.randn(nh * hd, hidden, generator=g), torch.randn(nh * hd, hidden, generator=g)
    k, v = torch.randn(ng * hd, hidden, generator=g), torch.randn(ng * hd, hidden, generator=g)
    # the converter's gated_qkv: per KV group [q rows, gate rows, k rows, v rows]
    fused = torch.cat(
        [
            q.reshape(ng, q_rows, hidden),
            gate.reshape(ng, q_rows, hidden),
            k.reshape(ng, hd, hidden),
            v.reshape(ng, hd, hidden),
        ],
        dim=1,
    ).reshape(-1, hidden)
    out = ex.split_gated_qkv(fused, ng, q_rows, hd, hidden)
    for a, b in zip(out, (q, gate, k, v)):
        assert torch.equal(a, b)


def test_the_tracker_names_the_iteration_directory(tmp_path):
    assert ex.checkpoint_iteration_dir(str(tmp_path)) == str(tmp_path)  # no tracker: the dir itself
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("release")
    assert ex.checkpoint_iteration_dir(str(tmp_path)).endswith("/release")
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("30\n")
    assert ex.checkpoint_iteration_dir(str(tmp_path)).endswith("/iter_0000030")


def test_an_fp32_tensor_is_not_rounded_to_the_source_dtype(tmp_path):
    from safetensors.torch import load_file

    gate = torch.tensor([1.0 + 2**-12, 0.5], dtype=torch.float32)  # not representable in bf16
    w = torch.randn(2, 2).to(torch.bfloat16)
    dtypes = {"gate": torch.bfloat16, "w": torch.bfloat16, "bias": torch.float32}
    ex._save(
        {"gate": gate, "w": w, "bias": torch.ones(2, dtype=torch.bfloat16)},
        str(tmp_path / "a.safetensors"),
        dtypes,
    )
    back = load_file(str(tmp_path / "a.safetensors"))
    assert back["gate"].dtype == torch.float32 and torch.equal(back["gate"], gate)
    assert back["w"].dtype == torch.bfloat16 and torch.equal(back["w"], w)
    assert back["bias"].dtype == torch.float32  # the source's dtype when it is wider
    with pytest.raises(KeyError, match="invent"):
        ex._save({"new": gate}, str(tmp_path / "b.safetensors"), dtypes)
