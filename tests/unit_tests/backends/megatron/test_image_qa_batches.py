###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Image-QA SFT batches (``sft/image_qa_dataset.py``): the variable-length layout
(``sft_image_qa_pad_multiple``), the length buckets (``sft_image_qa_length_bucket``), the
synthetic rows (``mock_data``) and the length index of the processor-built dataset."""

from types import SimpleNamespace

import pytest
import torch

from primus.backends.megatron.sft import image_qa_dataset as iqa
from primus.backends.megatron.sft.forward_step import _image_inputs

IMAGE = 200092


def _mock(samples=64, pad=0, rows=64, **kw):
    return iqa.MockImageQADataset(
        samples, 2048, IMAGE, patch_dim=12, rows=rows, max_image_tokens=1600, pad_to_multiple=pad, **kw
    )


def test_mock_rows_have_the_processor_layout():
    ds = _mock(reserved_ids=(200091, 200038))
    lengths = ds.row_lengths()
    for r in (0, 7, 63):
        prompt, answer, pv, grid, _ = ds.encode_supervised(r)
        t, h, w = grid.tolist()
        image = int((prompt == IMAGE).sum())
        assert (t, h % 2, w % 2) == (1, 0, 0) and image == h * w // 4 <= 1600
        assert pv.shape == (h * w, 12) and pv.dtype == torch.float32
        text = prompt[prompt != IMAGE].tolist() + answer[:-1]
        assert all(1000 <= i < 100000 for i in text) and answer[-1] == 2  # plain ids, then the end of turn
        assert lengths[r] == len(prompt) + len(answer)
        again = ds.encode_supervised(r)
        assert torch.equal(again[0], prompt) and torch.equal(again[2], pv)  # a function of (seed, row)
    assert len(set(lengths)) > 8 and max(lengths) <= 2048  # a mix of sizes, inside seq_length
    assert _mock(seed=7).row_lengths() != lengths
    with pytest.raises(ValueError, match="placeholder ids"):
        _mock(text_ids=(1000, 250000))


def test_a_variable_length_batch_is_the_fixed_one_cut_to_its_longest_sample():
    fixed, var = _mock(), _mock(pad=64)
    idx = [3, 4, 5]
    want = torch.utils.data.default_collate([fixed[i] for i in idx])
    got = torch.utils.data.default_collate([var[i] for i in idx])  # ImageQASample -> collate_image_qa
    longest = max(fixed.row_lengths()[i] for i in idx)
    width = got["input_ids"].shape[1]
    assert width % 64 == 0 and longest <= width < longest + 64 and width < 2048
    for key in ("input_ids", "labels", "loss_mask"):
        assert torch.equal(got[key], want[key][:, :width]), key
        assert got[key].dtype == want[key].dtype
    assert not want["loss_mask"][:, width:].any()  # nothing supervised is cut
    counts = want["image_patches"].tolist()
    assert got["image_patches"].tolist() == counts and got["pixel_values"].shape == (sum(counts), 12)
    rows = torch.cat([want["pixel_values"][i, :n] for i, n in enumerate(counts)])
    assert torch.equal(got["pixel_values"], rows)
    assert torch.equal(got["image_grid_thw"], want["image_grid_thw"])
    assert torch.equal(got["index"], want["index"])
    assert got["length"].tolist() == want["length"].tolist() == [fixed.row_lengths()[i] for i in idx]
    # the forward step reads both layouts the same
    a, b = _image_inputs(want), _image_inputs(got)
    assert torch.equal(a["pixel_values"], b["pixel_values"])
    assert torch.equal(a["image_grid_thw"], b["image_grid_thw"])
    with pytest.raises(ValueError, match="image_patches sum"):
        _image_inputs({**got, "pixel_values": got["pixel_values"][:-1]})


def test_a_batch_is_never_padded_above_seq_length():
    longest = max(_mock(rows=4).row_lengths())
    limit = longest + 3  # the next multiple of 64 is above it
    assert longest % 64 and -(-longest // 64) * 64 > limit
    ds = iqa.MockImageQADataset(4, limit, IMAGE, 4, rows=4, max_image_tokens=1600, pad_to_multiple=64)
    assert iqa.collate_image_qa([ds[i] for i in range(4)])["input_ids"].shape[1] == limit
    with pytest.raises(ValueError, match="pad_multiple"):
        iqa.MockImageQADataset(4, limit, IMAGE, 4, rows=4, pad_to_multiple=-1)
    # rows that do not fit are refused when the dataset is built: here the cut, and the largest
    # mock size without sft_image_max_tokens (it is the only resize of the mock images)
    with pytest.raises(ValueError, match="sft_image_max_tokens"):
        iqa.MockImageQADataset(4, longest - 1, IMAGE, 4, rows=4, max_image_tokens=1600)
    with pytest.raises(ValueError, match="sft_image_max_tokens"):
        iqa.MockImageQADataset(4, 2048, IMAGE, 4, rows=4, sizes=((1.0, 4000, 3000),))


def test_the_data_loader_batches_variable_length_samples_in_its_workers():
    ds = _mock(pad=64)
    # a spawned worker: it gets the collate by importing the dataset's module, and it runs none of the at-fork
    # hooks of what earlier tests of this process have loaded (one of them can block a forked worker forever)
    loader = torch.utils.data.DataLoader(
        ds, batch_sampler=[[0, 1], [2, 3]], num_workers=1, multiprocessing_context="spawn"
    )
    batches = list(loader)
    assert [b["input_ids"].shape[0] for b in batches] == [2, 2]
    assert all(b["input_ids"].shape[1] % 64 == 0 for b in batches)
    assert batches[1]["index"].tolist() == [2, 3]


def test_length_buckets_regroup_a_window_without_changing_its_rows():
    window, chunk, micro = 32, 8, 2
    ds = _mock(samples=128, pad=64, rows=50, shuffle_seed=11)
    base = [ds.row_index(i) for i in range(128)]
    ds.set_length_buckets(window, chunk, micro)
    order = [ds.row_index(i) for i in range(128)]
    lengths = ds.row_lengths()
    assert order != base
    spans = []
    for w in range(0, 128, window):
        assert sorted(order[w : w + window]) == sorted(base[w : w + window])  # the same rows
        for c in range(w, w + window, chunk):
            got = [lengths[r] for r in order[c : c + chunk]]
            spans.append((min(got), max(got)))
            # every rank's micro-batch: neighbours in the chunk's sorted lengths
            ranks = sorted(sorted(got[i : i + micro], reverse=True) for i in range(0, chunk, micro))
            assert [n for rank in reversed(ranks) for n in rank] == sorted(got, reverse=True)
        # the chunks of a window do not overlap in length: each holds a run of the sorted window
        s = sorted(spans[-window // chunk :])
        assert all(a[1] <= b[0] for a, b in zip(s, s[1:]))
    # a chunk is far narrower than the window it comes from
    spread = sum(hi - lo for lo, hi in spans) / len(spans)
    assert spread < 0.3 * (max(lengths) - min(lengths))
    again = _mock(samples=128, pad=64, rows=50, shuffle_seed=11)
    again.set_length_buckets(window, chunk, micro)
    assert [again.row_index(i) for i in range(128)] == order  # the same on every rank
    assert int(ds[5]["index"]) == order[5]
    ds.set_length_buckets(0, chunk, micro)
    assert [ds.row_index(i) for i in range(128)] == base
    with pytest.raises(ValueError, match="multiple"):
        ds.set_length_buckets(30, 8, 2)


def test_the_length_bucket_setting_is_checked_and_scaled_to_samples():
    from primus.backends.megatron.sft.runtime import _image_qa_length_buckets

    args = SimpleNamespace(
        sft_image_qa_length_bucket=8,
        dataloader_type="single",
        micro_batch_size=2,
        global_batch_size=128,
        data_parallel_size=8,
    )
    assert _image_qa_length_buckets(args, 64) == (1024, 16, 2)
    assert _image_qa_length_buckets(SimpleNamespace(sft_image_qa_length_bucket=0), 64) is None
    with pytest.raises(ValueError, match="sft_image_qa_pad_multiple"):
        _image_qa_length_buckets(args, 0)
    args.dataloader_type = "cyclic"
    with pytest.raises(ValueError, match="dataloader_type: single"):
        _image_qa_length_buckets(args, 64)


def test_mock_data_builds_synthetic_train_and_validation_rows():
    from primus.backends.megatron.sft.runtime import _mock_image_qa_kwargs

    args = SimpleNamespace(
        muse_spark_image_token_id=IMAGE,
        muse_spark_video_token_id=200091,
        muse_spark_audio_token_id=200038,
        vocab_size=202048,
        seed=5,
        sft_mock_image_qa_rows=40,
    )
    kw = _mock_image_qa_kwargs(args)
    assert kw["patch_dim"] == 2 * 3 * 14 * 14 and kw["rows"] == 40 and kw["text_ids"] == (1000, 100000)
    train, valid, test = iqa.build_image_qa_datasets(
        None, None, 2048, (64, 16, 0), max_image_tokens=1600, pad_to_multiple=64,
        length_buckets=(32, 8, 1), shuffle_seed=5, mock=kw,
    )  # fmt: skip
    assert test is None and len(train) == 64 and len(valid) == 40
    assert train._buckets == (32, 8, 1) and valid._buckets is None
    assert train.row_lengths() != valid.row_lengths()  # other rows
    assert [valid.row_index(i) for i in range(3)] == [0, 1, 2]  # validation in row order
    with pytest.raises(ValueError, match="image placeholder"):
        _mock_image_qa_kwargs(SimpleNamespace(vocab_size=1000))


def test_the_length_index_of_a_dataset_file_is_built_once(tmp_path, monkeypatch):
    import transformers
    from PIL import Image

    from tests.unit_tests.backends.megatron.muse_spark.test_muse_spark_vision_training import (
        _FakeProcessor,
    )

    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    rows = "".join(f'{{"image": "a.png", "question": "{"q" * (i + 1)}", "answer": "a"}}\n' for i in range(5))
    (tmp_path / "d.jsonl").write_text(rows)
    monkeypatch.setattr(
        transformers.AutoProcessor, "from_pretrained", staticmethod(lambda p: _FakeProcessor())
    )
    monkeypatch.setenv("PRIMUS_PACK_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PRIMUS_IMAGE_QA_LENGTH_WORKERS", "0")

    def dataset(**kw):
        return iqa.ImageQASFTDataset(str(tmp_path / "d.jsonl"), "/hf", 64, 5, 10, pad_to_multiple=8, **kw)

    ds = dataset()
    lengths = ds.row_lengths()
    assert lengths == [len(ds[i]["input_ids"]) for i in range(5)] and lengths == sorted(lengths)
    assert len(list((tmp_path / "cache").glob("image_qa_lengths_*.json"))) == 1
    cached = dataset()
    monkeypatch.setattr(cached, "_encoded_length", lambda r: pytest.fail("encoded again"))
    assert cached.row_lengths() == lengths
    # another prompt (the suffix): another index
    assert dataset(question_suffix="!!").row_lengths() == [n + 2 for n in lengths]
    assert len(list((tmp_path / "cache").glob("image_qa_lengths_*.json"))) == 2
    # a processor directory: its config files are part of the key (max_pixels changes the lengths)
    (tmp_path / "proc").mkdir()
    (tmp_path / "proc" / "preprocessor_config.json").write_text('{"max_pixels": 1}')
    local = iqa.ImageQASFTDataset(str(tmp_path / "d.jsonl"), str(tmp_path / "proc"), 64, 5, 10)
    key = iqa._row_lengths_key(local)
    (tmp_path / "proc" / "preprocessor_config.json").write_text('{"max_pixels": 1000}')
    assert iqa._row_lengths_key(local) != key != iqa._row_lengths_key(ds)


def test_the_posttrain_hook_skips_the_conversion_for_mock_image_qa_only(monkeypatch):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[4] / "runner/helpers/hooks/train/posttrain/megatron"
    spec = importlib.util.spec_from_file_location(
        "convert_hook_mock_image_qa", path / "01_convert_checkpoints.py"
    )
    hook = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook)
    monkeypatch.setattr(hook, "load_primus_config", lambda config, cli: object())

    def hf_path(mock=None, form=None, **module):
        params = {"tokenizer_model": "org/model", "mock_data": mock, "sft_conversation_format": form}
        cfg = SimpleNamespace(params=SimpleNamespace(**params), **module)
        monkeypatch.setattr(hook, "get_module_config", lambda c, name: cfg if name == "sft_trainer" else None)
        return hook.get_checkpoint_config("x.yaml")[0]

    assert hf_path(True, "image_qa") is None
    assert hf_path(form="image_qa", mock_data="true") is None  # a key of the module itself
    # a text SFT run never read mock_data: a stray key must not keep its checkpoint from being converted
    assert hf_path(True, "alpaca") == hf_path(True) == hf_path(False, "image_qa") == "org/model"
