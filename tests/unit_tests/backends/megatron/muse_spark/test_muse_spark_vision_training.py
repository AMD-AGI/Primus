###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Muse Spark's vision tower in training: images through the training forward
(``MuseSparkModel.forward(pixel_values=, image_grid_thw=)``), the trainable tower
(``muse_spark_vision_trainable``), the SFT image-QA data path and the memory check.

The gradient test compares the port with HF on a small config: the same images and the same
loss on the merged decoder input give the same gradients for every tower weight (the
converter's mapping is linear, so HF's gradients map to the port's names as its weights do)."""

from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.checkpoint import muse_spark_vision_mapping as vmap
from primus.backends.megatron.core.models.muse_spark.vision_fields import (
    vision_fields_from_hf,
)
from tests.unit_tests.backends.megatron.muse_spark.test_muse_spark_vision import (  # noqa: F401 - a fixture
    SMALL_FIELDS,
    _hf_model,
    _one_rank,
    _text_config,
)

IMAGE, VIDEO, AUDIO = 100, 101, 102


def _model(monkeypatch, fields, trainable, **extra):
    """MuseSparkModel's own __init__ with the GPT build stubbed (as test_muse_spark_vision's
    _model_with_vision), the tower trainable or not."""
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
        self.pre_process = True
        self.pg_collection = None
        self.embedding = object.__new__(LanguageModelEmbedding)
        torch.nn.Module.__init__(self.embedding)

    monkeypatch.setattr(GPTModel, "__init__", fake_gpt_init)
    cfg = _text_config(
        embedding_norm=True,
        hidden_dropout=0.0,
        muse_spark_vision=True,
        muse_spark_vision_fields=fields,
        muse_spark_vision_trainable=trainable,
        **extra,
    )
    m = msm.MuseSparkModel(cfg)
    m.config.sequence_parallel = False
    m.config.muse_spark_image_token_id, m.config.muse_spark_video_token_id = IMAGE, VIDEO
    m.config.muse_spark_audio_token_id = AUDIO
    return m


def _hf_embed(hf, cfg):
    table = hf.language_model.embed_tokens.weight.detach()
    eps = cfg.text_config.rms_norm_eps

    class _Embed(torch.nn.Module):  # Megatron's [s, b, h] layout, HF's normed lookup
        def forward(self, input_ids, position_ids=None):
            x = torch.nn.functional.embedding(input_ids, table)
            x = x * torch.pow(x.pow(2).mean(-1, keepdim=True) + eps, -0.5)
            return x.transpose(0, 1)

    return _Embed()


GRID = torch.tensor([[1, 2, 4], [1, 4, 2]])  # 2 + 2 merged tokens
IDS = torch.tensor([[5, IMAGE, IMAGE, 7, IMAGE, 9], [IMAGE, 3, 4, 5, 6, 8]])


def test_the_tower_gradients_match_hf(_one_rank, monkeypatch):
    hf, cfg = _hf_model()
    hf.config.image_token_id, hf.config.video_token_id, hf.config.audio_token_id = IMAGE, VIDEO, AUDIO
    fields = vision_fields_from_hf(cfg.to_dict())
    model = _model(monkeypatch, fields, trainable=True)
    sd = {"model." + k: v for k, v in hf.state_dict().items()}
    model.load_state_dict(
        vmap.map_vision_state_dict(lambda n: sd[n], "model.", 3, 4, target="vision."), strict=False
    )
    model.embedding = _hf_embed(hf, cfg)
    model.train()
    hf.train()
    px = torch.randn(int(GRID.prod(-1).sum()), 24, generator=torch.Generator().manual_seed(5))
    w = torch.randn(2, 6, 32, generator=torch.Generator().manual_seed(6))  # a fixed loss on [b, s, h]

    # HF: the inputs_embeds its language model receives, with the gradient kept
    seen = {}
    hf.language_model.register_forward_pre_hook(
        lambda m, a, k: seen.update(x=k["inputs_embeds"]), with_kwargs=True
    )
    hf(input_ids=IDS, pixel_values=px, image_grid_thw=GRID)
    (seen["x"] * w).sum().backward()
    hf_grads = {
        "model." + n: p.grad
        for n, p in hf.named_parameters()
        if n.startswith("vision") and p.grad is not None
    }

    # the port: the training decoder input [s, b, h]
    x = model._training_decoder_input(IDS, px, GRID)
    torch.testing.assert_close(x.transpose(0, 1), seen["x"].detach(), rtol=0, atol=1e-5)
    (x.transpose(0, 1) * w).sum().backward()
    want = vmap.map_vision_state_dict(lambda n: hf_grads[n], "model.", 3, 4, target="vision.")
    got = {"vision." + n: p.grad for n, p in model.vision.named_parameters()}
    assert set(want) <= set(got)
    for k, g in want.items():
        assert got[k] is not None, k
        torch.testing.assert_close(got[k], g, rtol=1e-4, atol=1e-5, msg=lambda m, k=k: f"{k}: {m}")


def test_a_micro_batch_without_images_reduces_zero_tower_gradients(_one_rank, monkeypatch):
    hf, cfg = _hf_model()
    model = _model(monkeypatch, vision_fields_from_hf(cfg.to_dict()), trainable=True)
    model.embedding = _hf_embed(hf, cfg)
    model.train()
    x = model._training_decoder_input(torch.tensor([[5, 6, 7]]), None, None)
    x.sum().backward()
    for n, p in model.vision.named_parameters():
        assert p.grad is not None and not p.grad.any(), n  # a (zero) gradient: its buckets reduce


def test_images_without_placeholders_are_refused(_one_rank, monkeypatch):
    # a wrong image token id, a template without the placeholder or a truncation: the images would
    # be dropped and the step trained on the text alone
    hf, cfg = _hf_model()
    model = _model(monkeypatch, vision_fields_from_hf(cfg.to_dict()), trainable=True)
    model.embedding = _hf_embed(hf, cfg)
    px = torch.randn(int(GRID.prod(-1).sum()), 24, generator=torch.Generator().manual_seed(5))
    with pytest.raises(ValueError, match="no image placeholder"):
        model._training_decoder_input(torch.tensor([[5, 6, 7], [8, 9, 4]]), px, GRID)


def test_features_computed_beforehand_give_the_same_decoder_input(_one_rank, monkeypatch):
    # greedy decoding runs the tower once per image (image_features_for_decoder) and merges the
    # features at every step (forward(image_features=...))
    from megatron.core.models.gpt.gpt_model import GPTModel

    hf, cfg = _hf_model()
    model = _model(monkeypatch, vision_fields_from_hf(cfg.to_dict()), trainable=False)
    model.embedding = _hf_embed(hf, cfg)
    model.embedding.word_embeddings = torch.nn.Embedding(1, 1)  # the dtype the features merge in
    model.eval()
    px = torch.randn(int(GRID.prod(-1).sum()), 24, generator=torch.Generator().manual_seed(5))
    feats = model.image_features_for_decoder(px, GRID)
    assert [tuple(f.shape) for f in feats] == [(2, 32), (2, 32)]
    want = model._training_decoder_input(IDS, px, GRID)
    seen = {}
    monkeypatch.setattr(GPTModel, "forward", lambda self, *a, **k: seen.update(k))
    model(IDS, None, None, image_features=feats)
    assert torch.equal(seen["decoder_input"], want)
    with pytest.raises(ValueError, match="not both"):
        model._training_decoder_input(IDS, px, GRID, image_features=feats)
    model.embedding.word_embeddings.bfloat16()  # a bf16 model's embedding: the features rounded once
    assert model.image_features_for_decoder(px, GRID)[0].dtype == torch.bfloat16


class _TableEmbed(torch.nn.Module):
    """A trainable token embedding in Megatron's [s, b, h] layout."""

    def __init__(self, table):
        super().__init__()
        self.table = torch.nn.Parameter(table)

    def forward(self, input_ids, position_ids=None):
        return torch.nn.functional.embedding(input_ids, self.table).transpose(0, 1).contiguous()


def _trainable_model(monkeypatch):
    """The model with a trainable tower (a small one, no transformers needed; seeded weights) and
    a trainable embedding table, and the pixels of IDS / GRID."""
    model = _model(monkeypatch, dict(SMALL_FIELDS), trainable=True)
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for p in model.vision.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.1)
    model.embedding = _TableEmbed(torch.randn(128, 32, generator=g))
    model.train()
    return model, torch.randn(int(GRID.prod(-1).sum()), 24, generator=g)


def test_the_host_token_ids_give_the_same_decoder_input_and_gradients(_one_rank, monkeypatch):
    model, px = _trainable_model(monkeypatch)
    w = torch.randn(2, 6, 32, generator=torch.Generator().manual_seed(6))  # a fixed loss on [b, s, h]

    def run(**kw):
        for p in model.parameters():
            p.grad = None
        x = model._training_decoder_input(IDS, px, GRID, **kw)
        (x.transpose(0, 1) * w).sum().backward()
        return x.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}

    want, want_grads = run()
    assert "embedding.table" in want_grads and any(n.startswith("vision.") for n in want_grads)

    # with the host copy the features go in by row index: masked_scatter (whose backward runs
    # nonzero on the device) is not called, and neither is a read-back of the device ids
    def refused(*args, **kwargs):
        pytest.fail("masked_scatter with host_input_ids")

    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "masked_scatter", refused)
        got, got_grads = run(host_input_ids=IDS.clone())
    assert got.shape == (6, 2, 32) and got.is_contiguous()
    assert torch.equal(got, want)
    assert set(got_grads) == set(want_grads)
    for name, g in want_grads.items():
        assert torch.equal(got_grads[name], g), name


def test_the_host_token_ids_are_checked_as_the_device_ids_are(_one_rank, monkeypatch):
    model, px = _trainable_model(monkeypatch)
    video = IDS.clone()
    video[0, 0] = VIDEO
    with pytest.raises(NotImplementedError, match="video"):
        model._training_decoder_input(video, px, GRID, host_input_ids=video.clone())
    with pytest.raises(ValueError, match="host_input_ids has shape"):
        model._training_decoder_input(IDS, px, GRID, host_input_ids=IDS[:, :-1])
    fewer = IDS.clone()
    fewer[1, 0] = 3  # one placeholder less than the features
    with pytest.raises(ValueError, match="do not fit 3 image tokens"):
        model._training_decoder_input(fewer, px, GRID, host_input_ids=fewer.clone())
    none = torch.tensor([[5, 6, 7], [8, 9, 4]])
    with pytest.raises(ValueError, match="no image placeholder"):
        model._training_decoder_input(none, px, GRID, host_input_ids=none.clone())


@pytest.mark.parametrize("nonblocking", [False, True])
@pytest.mark.parametrize("takes", [False, True])
def test_the_forward_step_hands_the_host_token_ids_to_a_model_that_takes_them(
    monkeypatch, nonblocking, takes
):
    import sys
    import types

    from primus.backends.megatron.sft import forward_step as fs

    # the forward step reads megatron.training.get_args only: a stand-in module, so the test does
    # not depend on that package's import (it needs a GPU where Megatron's SSM extras are installed)
    training = types.ModuleType("megatron.training")
    training.get_args = lambda: SimpleNamespace(sft_nonblocking_batch=nonblocking)
    monkeypatch.setitem(sys.modules, "megatron.training", training)
    monkeypatch.setattr(fs, "_pre_forward_canary", lambda model: None)
    monkeypatch.setattr(fs, "_sft_get_cp_group", lambda: None)
    ids = torch.tensor([5, IMAGE, IMAGE, 6])  # one sample without the batch dimension
    batch = {
        "input_ids": ids,
        "labels": torch.tensor([IMAGE, IMAGE, 6, 7]),
        "loss_mask": torch.ones(4),
        "pixel_values": torch.arange(48.0).view(1, 8, 6),
        "image_patches": torch.tensor([4]),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
    }
    seen = {}

    class _Model:
        takes_host_input_ids = takes
        training = True

        def __call__(self, tokens, position_ids, attention_mask, **kwargs):
            seen.update(kwargs, tokens=tokens)
            return torch.zeros(1, 4, device=tokens.device)

    fs.create_sft_forward_step()(iter([batch]), _Model())
    assert seen["tokens"].shape == (1, 4) and torch.equal(seen["tokens"].cpu(), ids.view(1, 4))
    # the padding is dropped on either path
    assert torch.equal(seen["pixel_values"].cpu(), torch.arange(24.0).view(4, 6))
    assert torch.equal(seen["labels"].cpu(), batch["labels"].view(1, 4))
    if nonblocking and takes:
        host = seen["host_input_ids"]
        assert host.device.type == "cpu" and host.shape == (1, 4) and torch.equal(host, ids.view(1, 4))
    else:
        assert "host_input_ids" not in seen


@pytest.mark.parametrize("path", ["schedule_plan", "legacy"])
def test_the_forward_step_refuses_images_on_paths_that_drop_them(monkeypatch, path):
    megatron_training = pytest.importorskip("megatron.training")
    from primus.backends.megatron.sft.forward_step import create_sft_forward_step

    monkeypatch.setattr(
        megatron_training, "get_args", lambda: SimpleNamespace(use_legacy_models=path == "legacy")
    )
    batch = {
        "input_ids": torch.tensor([[5, IMAGE, IMAGE, 6]]),
        "labels": torch.tensor([[IMAGE, IMAGE, 6, 7]]),
        "loss_mask": torch.ones(1, 4),
        "pixel_values": torch.ones(1, 4, 6),
        "image_patches": torch.tensor([4]),
        "image_grid_thw": torch.tensor([[1, 2, 2]]),
    }

    def dropped(*args, **kwargs):
        pytest.fail("the model was called without the images")

    model = SimpleNamespace(build_schedule_plan=dropped)  # not callable either: the legacy path cannot run it
    with pytest.raises(NotImplementedError, match="model's own forward"):
        create_sft_forward_step()(iter([batch]), model, return_schedule_plan=path == "schedule_plan")


def test_the_tower_is_trained_only_when_asked(_one_rank, monkeypatch):
    hf, cfg = _hf_model()
    fields = vision_fields_from_hf(cfg.to_dict())
    frozen = _model(monkeypatch, fields, trainable=False)
    frozen.train()
    assert all(not p.requires_grad for p in frozen.vision.parameters()) and not frozen.vision.training
    trained = _model(monkeypatch, fields, trainable=True)
    trained.train()
    assert all(p.requires_grad for p in trained.vision.parameters()) and trained.vision.training
    trained.eval()
    assert not trained.vision.training


def test_an_fp32_tower_stays_fp32_in_a_bf16_model(_one_rank, monkeypatch):
    hf, cfg = _hf_model()
    fields = vision_fields_from_hf(cfg.to_dict())
    model = _model(monkeypatch, fields, trainable=True, muse_spark_vision_fp32=True)
    model.bfloat16()  # Float16Module's blanket cast
    assert all(p.dtype == torch.float32 for p in model.vision.parameters())
    model.train()
    px = torch.randn(int(GRID.prod(-1).sum()), 24).bfloat16()  # Float16Module casts the inputs too
    feats = model.vision(px, GRID)
    assert feats.dtype == torch.float32
    feats.sum().backward()
    assert all(p.grad is not None and p.grad.dtype == torch.float32 for p in model.vision.parameters())
    # without the flag the tower follows the cast
    plain = _model(monkeypatch, fields, trainable=True)
    plain.bfloat16()
    assert all(p.dtype == torch.bfloat16 for p in plain.vision.parameters())


def test_the_config_refuses_a_trainable_tower_without_the_tower():
    pytest.importorskip("megatron.core")
    from tests.unit_tests.backends.megatron.muse_spark.test_muse_spark_vision_fields import (
        KW,
        _config_cls,
    )

    cls = _config_cls()
    with pytest.raises(ValueError, match="needs muse_spark_vision"):
        cls(**KW, muse_spark_vision_trainable=True)
    assert (
        cls(**KW, muse_spark_vision=True, muse_spark_vision_trainable=True).muse_spark_vision_trainable
        is True
    )


def test_the_config_refuses_a_vision_switch_without_the_one_it_runs_on():
    pytest.importorskip("megatron.core")
    from tests.unit_tests.backends.megatron.muse_spark.test_muse_spark_vision_fields import (
        KW,
        _config_cls,
    )

    cls = _config_cls()
    chain = [
        "muse_spark_vision",
        "muse_spark_vision_flydsl_attention",
        "muse_spark_vision_fused_attention",
        "muse_spark_vision_lean_layers",
    ]
    gemm = ["muse_spark_vision", "muse_spark_vision_bf16x3_gemm", "muse_spark_vision_bf16x1_backward"]
    for names in (chain, gemm):
        for i, name in enumerate(names):
            assert getattr(cls(**KW, **dict.fromkeys(names[: i + 1], True)), name) is True
            if i:  # every switch below it on, the one it runs on off
                on = dict.fromkeys(names[: i - 1] + [name], True)
                with pytest.raises(ValueError, match=f"{name} needs {names[i - 1]}: true"):
                    cls(**KW, **on)
    # a bf16 tower (no muse_spark_vision_fp32) keeps the bf16x3 switch: its linears run as without it
    assert cls(**KW, **dict.fromkeys(gemm, True)).muse_spark_vision_fp32 is False


@pytest.mark.parametrize("nonblocking", [False, True])
def test_the_forward_step_drops_the_image_padding(nonblocking):
    from functools import partial

    from primus.backends.megatron.sft import forward_step

    _image_inputs = partial(forward_step._image_inputs, nonblocking=nonblocking)

    pv = torch.zeros(3, 10, 4)
    pv[0, :6] = 1.0
    pv[2, :4] = 3.0
    batch = {
        "pixel_values": pv,
        "image_patches": torch.tensor([6, 0, 4]),
        "image_grid_thw": torch.tensor([[1, 2, 3], [0, 0, 0], [1, 2, 2]]),
    }
    out = _image_inputs(batch)
    assert out["pixel_values"].shape == (10, 4)
    assert out["pixel_values"][:6].eq(1).all() and out["pixel_values"][6:].eq(3).all()
    assert out["image_grid_thw"].tolist() == [[1, 2, 3], [1, 2, 2]]
    # the variable-length layout: the rows as they are
    flat = _image_inputs({**batch, "pixel_values": torch.arange(40.0).view(10, 4)})
    assert torch.equal(flat["pixel_values"].cpu(), torch.arange(40.0).view(10, 4))
    assert _image_inputs({"input_ids": torch.zeros(1)}) == {}
    none = _image_inputs(
        {"pixel_values": pv, "image_patches": torch.zeros(3), "image_grid_thw": torch.zeros(3, 3)}
    )
    assert none == {"pixel_values": None, "image_grid_thw": None}


class _FakeTokenizer:
    """Characters as tokens (code % 50 + 10); ``|`` is the end of turn (id 3)."""

    eos_token_id, pad_token_id = 2, 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [3 if ch == "|" else 10 + ord(ch) % 50 for ch in text]}


class _FakeProcessor:
    """Muse Spark's layout in miniature: ``U:<image>question A:answer|`` (``|`` ends the turn);
    two image tokens per image."""

    image_token = "<|patch|>"

    def __init__(self):
        self.tokenizer = _FakeTokenizer()
        self.seen_kwargs = []

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, **kw):
        self.seen_kwargs.append(kw)
        text = f"U:<|patch|>{msgs[0]['content'][1]['text']} A:"
        if len(msgs) > 1:
            text += msgs[1]["content"][0]["text"] + "|"
        return text

    def __call__(self, images, text, return_tensors="pt", **kw):
        self.call_kwargs = kw
        t = text[0].replace(self.image_token, "\x01\x01")
        ids = [IMAGE if ch == "\x01" else self.tokenizer(ch)["input_ids"][0] for ch in t]
        return {
            "input_ids": torch.tensor([ids]),
            "pixel_values": torch.ones(8, 6),
            "image_grid_thw": torch.tensor([[1, 2, 4]]),
        }


def test_the_image_qa_dataset_supervises_the_answer_and_the_end_of_turn(tmp_path, monkeypatch):
    import transformers
    from PIL import Image

    from primus.backends.megatron.sft.image_qa_dataset import ImageQASFTDataset

    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    (tmp_path / "d.jsonl").write_text(
        '{"image": "a.png", "question": "q?", "answer": "ok", "answers": ["ok"]}\n'
    )
    proc = _FakeProcessor()
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", staticmethod(lambda p: proc))
    ds = ImageQASFTDataset(
        str(tmp_path / "d.jsonl"),
        "/hf",
        max_seq_length=16,
        num_samples=3,
        max_image_patches=10,
        chat_template_kwargs='{"current_date": "2026-01-04"}',
    )
    assert len(ds) == 3  # repeated up to the requested samples
    s = ds[2]
    tok = proc.tokenizer
    prompt = len("U:") + 2 + len("q? A:")  # the image's 2 tokens in the prompt
    ids = s["input_ids"].tolist()
    assert ids[prompt : prompt + 3] == tok("ok|")["input_ids"]  # the answer and the end of turn
    assert ids[prompt + 3 :] == [0] * (16 - prompt - 3)
    assert s["labels"][:-1].tolist() == ids[1:]
    # label space: positions whose next token is the answer or the end of turn
    assert [i for i, v in enumerate(s["loss_mask"].tolist()) if v] == list(range(prompt - 1, prompt + 2))
    assert (
        s["pixel_values"].shape == (10, 6)
        and int(s["image_patches"]) == 8
        and s["pixel_values"][8:].eq(0).all()
    )
    assert s["image_grid_thw"].tolist() == [1, 2, 4] and int(s["index"]) == 0
    assert all(kw == {"current_date": "2026-01-04"} for kw in proc.seen_kwargs)
    # generation: the same prompt, stopping at the end of turn
    p_ids, pv, grid, row = ds.encode_prompt(0)
    assert p_ids.tolist() == ids[:prompt] and row["answers"] == ["ok"] and ds.end_of_turn_ids() == [3]
    with pytest.raises(ValueError, match="cannot be cut"):
        ImageQASFTDataset(str(tmp_path / "d.jsonl"), "/hf", max_seq_length=8, num_samples=1)[0]
    assert proc.call_kwargs == {}  # no cap: the processor's own default
    ImageQASFTDataset(str(tmp_path / "d.jsonl"), "/hf", 16, 1, 10, max_image_tokens=1600).encode_prompt(0)
    assert proc.call_kwargs == {"max_image_tokens": 1600}


def test_the_question_suffix_is_appended_in_training_and_generation(tmp_path, monkeypatch):
    import transformers
    from PIL import Image

    from primus.backends.megatron.sft.image_qa_dataset import ImageQASFTDataset

    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    (tmp_path / "d.jsonl").write_text('{"image": "a.png", "question": "q?", "answer": "ok"}\n')
    proc = _FakeProcessor()
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", staticmethod(lambda p: proc))
    tok = proc.tokenizer
    # a yaml or shell value may carry the newline escaped: it is the same suffix
    for suffix in ("\nOne word.", "\\nOne word."):
        ds = ImageQASFTDataset(str(tmp_path / "d.jsonl"), "/hf", 32, 1, 10, question_suffix=suffix)
        want = tok("U:")["input_ids"] + [IMAGE, IMAGE] + tok("q?\nOne word. A:")["input_ids"]
        assert ds.encode_prompt(0)[0].tolist() == want
        ids = ds[0]["input_ids"].tolist()
        assert ids[: len(want)] == want and ids[len(want) : len(want) + 3] == tok("ok|")["input_ids"]
    plain = ImageQASFTDataset(str(tmp_path / "d.jsonl"), "/hf", 32, 1, 10)
    assert (
        plain.encode_prompt(0)[0].tolist()
        == tok("U:")["input_ids"] + [IMAGE, IMAGE] + tok("q? A:")["input_ids"]
    )


def test_the_training_order_is_a_seeded_permutation_per_epoch(tmp_path, monkeypatch):
    import transformers
    from PIL import Image

    from primus.backends.megatron.sft.image_qa_dataset import ImageQASFTDataset

    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    rows = "".join(f'{{"image": "a.png", "question": "q{i}", "answer": "a"}}\n' for i in range(7))
    (tmp_path / "d.jsonl").write_text(rows)
    monkeypatch.setattr(
        transformers.AutoProcessor, "from_pretrained", staticmethod(lambda p: _FakeProcessor())
    )

    def order(seed, epochs=3):
        ds = ImageQASFTDataset(str(tmp_path / "d.jsonl"), "/hf", 32, 21, 10, shuffle_seed=seed)
        return [ds.row_index(i) for i in range(7 * epochs)]

    plain = order(None)
    assert plain == list(range(7)) * 3
    a, b = order(1234), order(1234)
    assert a == b  # reproducible from the seed
    epochs = [a[i * 7 : (i + 1) * 7] for i in range(3)]
    assert all(sorted(e) == list(range(7)) for e in epochs)  # every row once per epoch
    assert len({tuple(e) for e in epochs}) > 1 and a != order(4321)
    ds = ImageQASFTDataset(str(tmp_path / "d.jsonl"), "/hf", 32, 21, 10, shuffle_seed=1234)
    assert int(ds[3]["index"]) == a[3]  # the sample carries its file row


def test_the_template_kwargs_take_a_namespace_json_or_nothing():
    from primus.backends.megatron.sft.image_qa_dataset import parse_template_kwargs

    assert parse_template_kwargs(None) == {} and parse_template_kwargs(" ") == {}
    assert parse_template_kwargs('{"a": 1}') == {"a": 1} == parse_template_kwargs(SimpleNamespace(a=1))
    with pytest.raises(ValueError, match="must be a dict"):
        parse_template_kwargs("[1]")


def test_the_memory_check_counts_a_trainable_tower():
    from primus.backends.megatron.core.models.muse_spark.memory_check import (
        state_bytes_per_gpu,
    )
    from tests.unit_tests.backends.megatron.muse_spark.test_muse_spark_memory_check import (
        _a,
    )

    frozen = state_bytes_per_gpu(_a(muse_spark_vision=True), 8)
    trained = state_bytes_per_gpu(_a(muse_spark_vision=True, muse_spark_vision_trainable=True), 8)
    plain = state_bytes_per_gpu(_a(), 8)
    assert plain < frozen < trained
