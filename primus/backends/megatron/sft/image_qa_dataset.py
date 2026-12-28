###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Image question answering SFT samples (``sft_conversation_format: image_qa``).

A local JSON / JSONL file of rows ``{"image": <path>, "question": <text>, "answer": <text>}``
(an image path relative to the file's directory, or absolute; other keys, such as the human
``answers`` the evaluation scores against, are kept). Each row becomes one sample with one image,
built by the model's own Hugging Face processor (``AutoProcessor``, from
``sft_image_processor_path``, else ``tokenizer_model``).

The conversation is the processor's chat template, rendered with ``chat_template_kwargs``
(``sft_chat_template_kwargs``; pin every input the template reads from the environment, e.g.
Muse Spark's ``current_date``, so the tokens do not change from day to day): the user turn holds
the image and the question, the assistant turn the answer. The template is rendered once with a
sentinel answer; the text before it is the prompt (the processor expands its image placeholder to
the image's patch tokens and returns ``pixel_values`` / ``image_grid_thw``), the answer and the
text after it (the template's end of turn, e.g. Muse Spark's ``<|eot|>``) are the supervised
tokens. Generation (``image_qa_eval``) uses the same prompt (:meth:`ImageQASFTDataset.encode_prompt`)
and stops at the first token of that end of turn.

The loss covers the supervised tokens only, with the conventions of the text SFT path
(``preprocessing.tokenize_formatted_sft_sample``): ``labels[i] = input_ids[i + 1]``,
``loss_mask`` in label space, everything padded to ``max_seq_length``. A sample longer than
``max_seq_length`` is refused (its image tokens cannot be cut). ``question_suffix``
(``sft_image_qa_question_suffix``) is appended to every question, in training and evaluation alike
(e.g. an answer-format instruction); ``max_image_tokens``
(``sft_image_max_tokens``) caps an image's tokens, the processor resizing a larger image down.

Two batch layouts:

* fixed (the default): so that PyTorch's default collate stacks the samples, every sample is
  padded to ``max_seq_length`` tokens and its image is returned at a fixed shape:
  ``pixel_values`` zero-padded to ``max_image_patches`` rows, with ``image_patches`` (the real
  row count) and ``image_grid_thw`` ``[3]``; ``sft/forward_step.py`` drops the padding.
  ``length`` is the sample's own token count (the log's unpadded throughput).
* variable length (``pad_to_multiple`` > 0, ``sft_image_qa_pad_multiple``): a sample keeps its own
  length (an :class:`ImageQASample`) and :func:`collate_image_qa` pads a micro-batch to its
  longest sample, rounded up to a multiple of ``pad_to_multiple`` (attention kernels with a
  block size want a multiple of it), never above ``max_seq_length``; ``pixel_values`` are the
  micro-batch's patches concatenated, without padding. The supervised tokens and their targets
  are those of the fixed layout, so the loss is the same; the model computes fewer tokens.

The dataset repeats its rows up to the number of samples Megatron asks for, epoch after epoch: in
file order, or with ``shuffle_seed`` (the training set: the run's ``seed``) in a new seeded
permutation each epoch, so the data order is reproducible; ``index`` is the row's position in
the file. With length buckets (:meth:`ImageQARows.set_length_buckets`,
``sft_image_qa_length_bucket``) that order is regrouped inside windows of consecutive samples, so
that the samples of one micro-batch, on every data-parallel rank, have similar lengths: a window
serves the same rows as without buckets, in another order.

:class:`MockImageQADataset` (``mock_data: true``) makes rows of the same layout without files or
a processor, for benchmarks and tests.
"""

import json
import os
from typing import Optional

_SENTINEL = "PRIMUSIMAGEQAANSWERSENTINEL"


def parse_template_kwargs(value) -> dict:
    """``sft_chat_template_kwargs`` as a dict: a dict, its JSON text, a namespace (a nested dict
    in Primus's module config), or None / blank (no extra kwargs)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict) and hasattr(value, "__dict__"):
        value = dict(vars(value))
    if not isinstance(value, dict):
        raise ValueError(
            f"sft_chat_template_kwargs must be a dict (or its JSON text), got {type(value).__name__}"
        )
    return dict(value)


import math
import random

import torch
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate_fn_map

from primus.backends.megatron.sft.preprocessing import load_local_records, log_rank_0

FORMAT = "image_qa"


class ImageQASample(dict):
    """One sample of the variable-length layout: ``input_ids`` / ``labels`` / ``loss_mask`` ``[n]``
    (its own length), ``pixel_values`` ``[patches, dim]``, ``length``, ``image_patches``,
    ``image_grid_thw`` ``[3]``, ``index``, and what the collate needs (``pad_id``,
    ``pad_to_multiple``, ``max_seq_length``). Its own type, so that PyTorch's default collate (the one Megatron's data
    loader uses) batches it with :func:`collate_image_qa`."""


def collate_image_qa(samples, *, collate_fn_map=None):
    """A micro-batch of :class:`ImageQASample`: the tokens padded to the longest sample, rounded up
    to a multiple of ``pad_to_multiple`` and never above ``max_seq_length`` (``input_ids`` and
    ``labels`` with ``pad_id``, ``loss_mask`` with 0); ``pixel_values`` concatenated in batch order
    without padding (``image_patches`` ``[b]`` rows per sample)."""
    first = samples[0]
    multiple, limit = int(first["pad_to_multiple"]), int(first["max_seq_length"])
    longest = max(int(s["input_ids"].shape[0]) for s in samples)
    width = max(longest, min(-(-longest // multiple) * multiple, limit))
    out = {}
    for key, fill in (
        ("input_ids", int(first["pad_id"])),
        ("labels", int(first["pad_id"])),
        ("loss_mask", 0),
    ):
        rows = torch.full((len(samples), width), fill, dtype=first[key].dtype)
        for row, s in zip(rows, samples):
            row[: s[key].shape[0]] = s[key]
        out[key] = rows
    out["pixel_values"] = torch.cat([s["pixel_values"] for s in samples], dim=0)
    for key in ("length", "image_patches", "image_grid_thw", "index"):
        out[key] = torch.stack([s[key] for s in samples])
    return out


# the default collate batches an ImageQASample with collate_image_qa (in the workers too: they
# import this module with the dataset)
default_collate_fn_map[ImageQASample] = collate_image_qa


class ImageQARows(Dataset):
    """What the image-QA datasets share: the sample layout (fixed or variable length), the order of
    the rows (file order or a seeded permutation per epoch, optionally regrouped by length) and
    the samples Megatron asks for. A subclass gives the rows: :meth:`encode_supervised` and
    :meth:`num_rows` (and :meth:`row_lengths` when it knows them without encoding)."""

    def _init_rows(
        self,
        max_seq_length,
        num_samples,
        max_image_patches,
        pad_id,
        shuffle_seed=None,
        pad_to_multiple=0,
    ):
        self.max_seq_length = int(max_seq_length)
        self.max_image_patches = int(max_image_patches)
        self.pad_id = int(pad_id)
        self.shuffle_seed = shuffle_seed
        self.pad_to_multiple = int(pad_to_multiple or 0)
        if self.pad_to_multiple < 0:
            raise ValueError(f"image_qa: sft_image_qa_pad_multiple must be >= 0, got {pad_to_multiple}")
        self.num_samples = max(int(num_samples), self.num_rows())
        self._orders = {}
        self._buckets = None
        self._windows = {}
        self._lengths = None

    def num_rows(self) -> int:
        raise NotImplementedError

    def encode_supervised(self, row_idx):
        """(prompt ids [n], the supervised ids, pixel_values [patches, dim], image_grid_thw [3],
        row) of row ``row_idx``: a training sample before padding."""
        raise NotImplementedError

    def __len__(self) -> int:
        return self.num_samples

    def base_row(self, idx: int) -> int:
        """The row at position ``idx`` of the stream without length buckets: epoch
        ``idx // rows`` in file order or, with ``shuffle_seed``, in that epoch's seeded
        permutation."""
        n = self.num_rows()
        epoch, pos = divmod(int(idx), n)
        if self.shuffle_seed is None:
            return pos
        if epoch not in self._orders:
            order = list(range(n))
            random.Random(int(self.shuffle_seed) * 1000003 + epoch).shuffle(order)
            self._orders[epoch] = order
        return self._orders[epoch][pos]

    def row_lengths(self):
        """The token count of every row (prompt with its image tokens + supervised tokens), as a
        list. The default encodes every row once (a subclass that knows the lengths overrides it)."""
        if self._lengths is None:
            self._lengths = [self._encoded_length(r) for r in range(self.num_rows())]
        return self._lengths

    def _encoded_length(self, row_idx) -> int:
        prompt_ids, answer_ids = self.encode_supervised(row_idx)[:2]
        return len(prompt_ids) + len(answer_ids)

    def set_length_buckets(self, window: int, chunk: int, micro_batch: int = 1):
        """Regroup the order by length: the stream is cut into windows of ``window`` samples
        (whole global batches), and inside a window the rows are sorted by length and dealt into
        chunks of ``chunk`` samples (one micro-batch of every data-parallel rank:
        ``micro_batch_size x data-parallel size``, which Megatron's sampler reads as consecutive
        samples), so that the ranks' micro-batches of one chunk, and the samples inside each, have
        similar lengths. The chunks of a window are then shuffled (seeded), and so are the ranks'
        micro-batches inside a chunk, so a global batch mixes lengths and no rank always gets the
        longest. A window serves exactly the rows the stream would serve there without buckets.
        ``window`` 0 turns the buckets off."""
        window, chunk, micro_batch = int(window), int(chunk), int(micro_batch)
        if window <= 0:
            self._buckets = None
            return
        if chunk <= 0 or micro_batch <= 0 or chunk % micro_batch or window % chunk:
            raise ValueError(
                f"image_qa length buckets: window {window} must be a multiple of chunk {chunk}, and "
                f"chunk a multiple of micro_batch {micro_batch}"
            )
        self._buckets = (window, chunk, micro_batch)
        self._windows = {}
        self.row_lengths()  # here, in the main process: a data-loader worker cannot build the index

    def _window_order(self, w: int):
        order = self._windows.get(w)
        if order is None:
            window, chunk, micro_batch = self._buckets
            lengths = self.row_lengths()
            rows = [self.base_row(p) for p in range(w * window, (w + 1) * window)]
            rows.sort(key=lambda r: -lengths[r])  # stable: equal lengths keep the stream's order
            seed = 0 if self.shuffle_seed is None else int(self.shuffle_seed)
            rng = random.Random((seed * 1000003 + w) * 2 + 1)
            chunks = []
            for start in range(0, window, chunk):
                ranks = [rows[i : i + micro_batch] for i in range(start, start + chunk, micro_batch)]
                rng.shuffle(ranks)
                chunks.append([r for rank in ranks for r in rank])
            rng.shuffle(chunks)
            order = [r for c in chunks for r in c]
            if len(self._windows) >= 4:  # consecutive samples: a few windows are enough
                self._windows.pop(next(iter(self._windows)))
            self._windows[w] = order
        return order

    def row_index(self, idx: int) -> int:
        """The row of sample ``idx``: :meth:`base_row`, regrouped by length inside its window
        when :meth:`set_length_buckets` is on."""
        if self._buckets is None:
            return self.base_row(idx)
        w, pos = divmod(int(idx), self._buckets[0])
        return self._window_order(w)[pos]

    def __getitem__(self, idx: int):
        r = self.row_index(idx)
        prompt_ids, answer_ids, pv, grid, row = self.encode_supervised(r)
        ids = prompt_ids.tolist() + list(answer_ids)
        supervised = [0] * len(prompt_ids) + [1] * len(answer_ids)
        if len(ids) > self.max_seq_length:
            raise ValueError(
                f"image_qa: row {r} has {len(ids)} tokens (with its image), more than "
                f"seq_length {self.max_seq_length}; image tokens cannot be cut: raise seq_length or shrink "
                "the image (the processor's max_pixels)"
            )
        if pv.shape[0] > self.max_image_patches:
            raise ValueError(
                f"image_qa: row {r} has {pv.shape[0]} patches, more than "
                f"sft_max_image_patches {self.max_image_patches}"
            )
        # variable length: one pad token, so the last token's (unsupervised) target is the pad id as
        # in the fixed layout; the collate pads the rest
        pad = 1 if self.pad_to_multiple else self.max_seq_length - len(ids)
        input_ids = torch.tensor(ids + [self.pad_id] * pad, dtype=torch.long)
        supervised = torch.tensor(supervised + [0] * pad, dtype=torch.long)
        labels = input_ids.clone()
        labels[:-1] = input_ids[1:]
        loss_mask = torch.zeros_like(supervised)
        loss_mask[:-1] = supervised[1:]  # label space, as the text SFT path
        common = {
            "length": torch.tensor(len(ids), dtype=torch.long),  # the sample's own tokens
            "image_patches": torch.tensor(pv.shape[0], dtype=torch.long),
            "image_grid_thw": grid,
            "index": torch.tensor(r, dtype=torch.long),
        }
        if self.pad_to_multiple:
            n = len(ids)
            return ImageQASample(
                input_ids=input_ids[:n],
                labels=labels[:n],
                loss_mask=loss_mask[:n],
                pixel_values=pv,
                pad_id=self.pad_id,
                pad_to_multiple=self.pad_to_multiple,
                max_seq_length=self.max_seq_length,
                **common,
            )
        pixel_values = torch.zeros(self.max_image_patches, pv.shape[-1], dtype=pv.dtype)
        pixel_values[: pv.shape[0]] = pv
        return {
            "input_ids": input_ids,
            "labels": labels,
            "loss_mask": loss_mask,
            "pixel_values": pixel_values,
            **common,
        }


class ImageQASFTDataset(ImageQARows):
    def __init__(
        self,
        dataset_name: str,
        processor_path: str,
        max_seq_length: int,
        num_samples: int,
        max_image_patches: int = 16384,
        pad_token_id: Optional[int] = None,
        chat_template_kwargs=None,
        shuffle_seed: Optional[int] = None,
        max_image_tokens: Optional[int] = None,
        question_suffix: str = "",
        pad_to_multiple: int = 0,
    ):
        super().__init__()
        if not (
            dataset_name.endswith(".json") or dataset_name.endswith(".jsonl") or os.path.isfile(dataset_name)
        ):
            raise ValueError(
                f"image_qa: sft_dataset_name must be a local .json / .jsonl file of "
                f"{{image, question, answer}} rows, got {dataset_name!r}"
            )
        if not processor_path:
            raise ValueError(
                "image_qa: set sft_image_processor_path (or tokenizer_model) to the model's HF directory"
            )
        from transformers import AutoProcessor

        self.rows = load_local_records(dataset_name)
        for i, r in enumerate(self.rows):
            missing = [k for k in ("image", "question", "answer") if not r.get(k)]
            if missing:
                raise ValueError(f"image_qa: row {i} of {dataset_name} has no {missing}")
        self.dataset_name = dataset_name
        self.processor_path = str(processor_path)
        self.root = os.path.dirname(os.path.abspath(dataset_name))
        self.processor = AutoProcessor.from_pretrained(processor_path)
        self.template_kwargs = parse_template_kwargs(chat_template_kwargs)
        self.max_image_tokens = int(max_image_tokens) if max_image_tokens else None
        self.question_suffix = str(question_suffix or "").replace("\\n", "\n")
        tok = self.processor.tokenizer
        self.eos_id = tok.eos_token_id
        pad_id = next((v for v in (pad_token_id, tok.pad_token_id, self.eos_id) if v is not None), 0)
        self._init_rows(max_seq_length, num_samples, max_image_patches, pad_id, shuffle_seed, pad_to_multiple)
        log_rank_0(
            f"[SFT image_qa] {len(self.rows)} rows from {dataset_name}, {self.num_samples} samples, "
            f"processor {processor_path}, max_image_patches {self.max_image_patches}"
            + (f", batches padded to a multiple of {self.pad_to_multiple}" if self.pad_to_multiple else "")
        )

    def num_rows(self) -> int:
        return len(self.rows)

    def _image(self, path):
        from PIL import Image

        full = path if os.path.isabs(path) else os.path.join(self.root, path)
        img = Image.open(full)
        return img.convert("RGB")

    def _template_parts(self, question):
        """(prompt text, end-of-turn text after the answer) of the chat template for ``question``."""
        text = str(question) + self.question_suffix
        user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}
        bot = {"role": "assistant", "content": [{"type": "text", "text": _SENTINEL}]}
        text = self.processor.apply_chat_template([user, bot], tokenize=False, **self.template_kwargs)
        if text.count(_SENTINEL) != 1:
            raise ValueError("image_qa: the chat template does not render the assistant's answer verbatim")
        prompt, end = text.split(_SENTINEL)
        return prompt, end

    def end_of_turn_ids(self):
        """Token ids of the template's text after an answer (the end of the assistant turn)."""
        return self.processor.tokenizer(self._template_parts("q")[1], add_special_tokens=False)["input_ids"]

    def encode_prompt(self, idx):
        """(prompt ids [n], pixel_values [patches, dim], image_grid_thw [3], row) of row ``idx``:
        the processor's encoding of the prompt with its image (training and generation)."""
        row = self.rows[idx % len(self.rows)]
        prompt, _ = self._template_parts(row["question"])
        kw = {"max_image_tokens": self.max_image_tokens} if self.max_image_tokens else {}
        enc = self.processor(images=[self._image(row["image"])], text=[prompt], return_tensors="pt", **kw)
        pv = enc["pixel_values"]
        return (
            enc["input_ids"][0],
            pv.reshape(-1, pv.shape[-1]),
            enc["image_grid_thw"].reshape(-1)[:3].long(),
            row,
        )

    def encode_supervised(self, row_idx):
        """(prompt ids [n], the supervised ids (the answer and the end of turn), pixel_values,
        image_grid_thw, row) of file row ``row_idx``: a training sample before padding."""
        prompt_ids, pv, grid, row = self.encode_prompt(row_idx)
        _, end = self._template_parts(row["question"])
        answer_ids = self.processor.tokenizer(str(row["answer"]) + end, add_special_tokens=False)["input_ids"]
        return prompt_ids, list(answer_ids), pv, grid, row

    def row_lengths(self):
        """Every row's token count, from the processor (each image is read once), kept in a file
        beside the packed-SFT caches (``PRIMUS_PACK_CACHE_DIR``) under a key of the file, the
        processor (its path and, for a directory, its ``*.json`` files' sizes and times) and every
        setting that changes a prompt: the ranks of a run build it once. The images are not part
        of the key: after replacing some under their old names, delete the index."""
        if self._lengths is None:
            self._lengths = _cached_row_lengths(self)
        return self._lengths


def _row_lengths_key(ds: ImageQASFTDataset) -> str:
    import hashlib

    st = os.stat(ds.dataset_name)
    processor = str(ds.processor_path)
    configs = (
        sorted(e.path for e in os.scandir(processor) if e.name.endswith(".json"))
        if os.path.isdir(processor)
        else []
    )
    parts = (
        os.path.abspath(ds.dataset_name),
        st.st_size,
        int(st.st_mtime),
        len(ds.rows),
        ds.processor_path,
        [(os.path.basename(p), os.path.getsize(p), int(os.path.getmtime(p))) for p in configs],
        json.dumps(ds.template_kwargs, sort_keys=True, default=str),
        ds.max_image_tokens,
        ds.question_suffix,
    )
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:20]


class _RowLengths(Dataset):
    """Row -> its token count, for the loader that builds the length index."""

    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return self.ds.num_rows()

    def __getitem__(self, row):
        return self.ds._encoded_length(row)


def _cached_row_lengths(ds: ImageQASFTDataset):
    """The length index of ``ds``: read from its cache file, else built with a data loader (the
    processor on ``PRIMUS_IMAGE_QA_LENGTH_WORKERS`` workers, default 8) and written there."""
    from primus.backends.megatron.sft.packing import _resolve_pack_cache_dir

    def build():
        workers = int(os.environ.get("PRIMUS_IMAGE_QA_LENGTH_WORKERS", "8") or 0)
        log_rank_0(f"[SFT image_qa] length index: encoding {ds.num_rows()} rows once ({workers} workers)")
        loader = torch.utils.data.DataLoader(_RowLengths(ds), batch_size=64, num_workers=workers)
        return [int(n) for batch in loader for n in batch.tolist()]

    try:
        from filelock import FileLock
    except ImportError:
        return build()
    cache_dir = _resolve_pack_cache_dir()
    cache_file = cache_dir / f"image_qa_lengths_{_row_lengths_key(ds)}.json"
    lock_dir = os.environ.get("PRIMUS_PACK_LOCK_DIR") or str(cache_dir)  # node-local when set
    os.makedirs(lock_dir, exist_ok=True)
    with FileLock(os.path.join(lock_dir, cache_file.name + ".lock")):
        if cache_file.exists():
            with open(cache_file) as f:
                lengths = json.load(f)
            if len(lengths) == ds.num_rows():
                log_rank_0(f"[SFT image_qa] length index: {cache_file}")
                return lengths
        lengths = build()
        tmp = str(cache_file) + f".tmp{os.getpid()}"
        with open(tmp, "w") as f:
            json.dump(lengths, f)
        os.replace(tmp, cache_file)
        log_rank_0(f"[SFT image_qa] length index written: {cache_file}")
        return lengths


# (weight, width, height) in pixels: an assumed mix of photo sizes with the longest side 1024
# (the sizes most TextVQA / Open Images files have), a few small ones and a few large ones
MOCK_IMAGE_SIZES = (
    (0.44, 1024, 768),
    (0.24, 1024, 683),
    (0.11, 768, 1024),
    (0.05, 683, 1024),
    (0.05, 1024, 576),
    (0.03, 1024, 1024),
    (0.03, 800, 600),
    (0.02, 640, 480),
    (0.02, 500, 375),
    (0.01, 4000, 3000),
)


class MockImageQADataset(ImageQARows):
    """Synthetic image-QA rows in the layout of :class:`ImageQASFTDataset` (``mock_data: true``):
    no files and no processor, for benchmarks and tests. Row ``r`` is a pure function of
    ``(seed, r)``: an image size drawn from ``sizes`` (:data:`MOCK_IMAGE_SIZES`), resized as a
    NaViT processor does (each side a multiple of ``patch_size x merge_size`` pixels, shrunk to
    ``max_image_tokens``: without it the largest size does not fit a usual ``seq_length``, which
    is refused here, not at the first such row), a prompt of random text tokens around the image
    placeholders
    (``image_token_id``, one per ``merge_size x merge_size`` patches), and a short answer ending
    with ``end_id``; ``pixel_values`` are standard normal. Text ids are drawn from
    ``[text_ids[0], text_ids[1])``, which must hold no placeholder id (the image one, and the
    model's other ``reserved_ids``)."""

    def __init__(
        self,
        num_samples: int,
        max_seq_length: int,
        image_token_id: int,
        patch_dim: int,
        text_ids=(1000, 100000),
        rows: int = 4096,
        seed: int = 1234,
        patch_size: int = 14,
        merge_size: int = 2,
        max_image_tokens: Optional[int] = None,
        max_image_patches: int = 16384,
        pad_token_id: int = 0,
        end_id: int = 2,
        shuffle_seed: Optional[int] = None,
        pad_to_multiple: int = 0,
        sizes=MOCK_IMAGE_SIZES,
        reserved_ids=(),
    ):
        super().__init__()
        lo, hi = int(text_ids[0]), int(text_ids[1])
        reserved = sorted({int(image_token_id), *(int(i) for i in reserved_ids)})
        if not 0 <= lo < hi or any(lo <= i < hi for i in reserved):
            raise ValueError(
                f"mock image_qa: text ids [{lo}, {hi}) must be a non-empty range without the "
                f"placeholder ids {reserved}"
            )
        self.rows_n = int(rows)
        self.seed = int(seed)
        self.image_token_id = int(image_token_id)
        self.patch_dim = int(patch_dim)
        self.text_ids = (lo, hi)
        self.patch_size, self.merge_size = int(patch_size), int(merge_size)
        self.max_image_tokens = int(max_image_tokens) if max_image_tokens else None
        self.end_id = int(end_id)
        self.sizes = tuple(sizes)
        self._init_rows(
            max_seq_length, num_samples, max_image_patches, pad_token_id, shuffle_seed, pad_to_multiple
        )
        lengths = self.row_lengths()
        if max(lengths) > self.max_seq_length:
            raise ValueError(
                f"mock image_qa: a row has {max(lengths)} tokens (with its image), more than seq_length "
                f"{self.max_seq_length}: set sft_image_max_tokens (the mock images are resized to it "
                "only) or raise seq_length"
            )
        log_rank_0(
            f"[SFT image_qa] mock data: {self.rows_n} rows of {min(lengths)}-{max(lengths)} tokens "
            f"(mean {sum(lengths) / len(lengths):.0f}), {self.num_samples} samples"
            + (f", batches padded to a multiple of {self.pad_to_multiple}" if self.pad_to_multiple else "")
        )

    def num_rows(self) -> int:
        return self.rows_n

    def _shape(self, row_idx):
        """(grid rows, grid columns in patches, prompt tokens before the image, after it, answer
        tokens) of row ``row_idx``."""
        rng = random.Random(self.seed * 1000003 + int(row_idx))
        pick, acc = rng.random() * sum(s[0] for s in self.sizes), 0.0
        for weight, width, height in self.sizes:
            acc += weight
            if pick <= acc:
                break
        unit = self.patch_size * self.merge_size
        tw = max(1, round(width * rng.uniform(0.97, 1.0) / unit))
        th = max(1, round(height * rng.uniform(0.97, 1.0) / unit))
        if self.max_image_tokens and tw * th > self.max_image_tokens:
            scale = math.sqrt(self.max_image_tokens / (tw * th))
            tw, th = max(1, int(tw * scale)), max(1, int(th * scale))
        return (
            th * self.merge_size,
            tw * self.merge_size,
            rng.randint(30, 45),
            rng.randint(20, 40),
            rng.randint(2, 6),
        )

    def row_lengths(self):
        if self._lengths is None:
            m2 = self.merge_size**2
            self._lengths = [
                before + h * w // m2 + after + answer + 1
                for h, w, before, after, answer in map(self._shape, range(self.rows_n))
            ]
        return self._lengths

    def encode_supervised(self, row_idx):
        row_idx = int(row_idx) % self.rows_n
        h, w, before, after, answer = self._shape(row_idx)
        g = torch.Generator().manual_seed(self.seed * 1000003 + row_idx)
        text = torch.randint(self.text_ids[0], self.text_ids[1], (before + after + answer,), generator=g)
        image = torch.full((h * w // self.merge_size**2,), self.image_token_id, dtype=torch.long)
        prompt_ids = torch.cat([text[:before], image, text[before : before + after]])
        answer_ids = text[before + after :].tolist() + [self.end_id]
        pv = torch.randn(h * w, self.patch_dim, generator=g)
        return prompt_ids, answer_ids, pv, torch.tensor([1, h, w], dtype=torch.long), {"index": row_idx}


def build_image_qa_datasets(
    dataset_name,
    processor_path,
    max_seq_length,
    train_val_test_num_samples,
    max_image_patches=16384,
    valid_dataset_name=None,
    chat_template_kwargs=None,
    shuffle_seed=None,
    max_image_tokens=None,
    question_suffix="",
    pad_to_multiple=0,
    length_buckets=None,
    mock=None,
):
    """``(train, valid, test)``: the image-QA dataset for training, the validation file's when
    given (else None), no test set. ``pad_to_multiple``: the variable-length layout, for both.
    ``length_buckets``: ``(window, chunk, micro_batch)`` of the training set's
    :meth:`ImageQARows.set_length_buckets`. ``mock``: the keyword arguments of
    :class:`MockImageQADataset` (``image_token_id``, ``patch_dim``, ...) for synthetic rows instead
    of the files (``mock_data: true``); the validation set is then other rows of the same kind."""
    train_samples, valid_samples, _ = train_val_test_num_samples

    def build(name, samples, seed=None, row_seed=0):
        if mock is not None:
            kw = dict(mock)
            kw["seed"] = int(kw.get("seed", 1234)) + row_seed
            return MockImageQADataset(
                samples,
                max_seq_length,
                max_image_patches=max_image_patches,
                shuffle_seed=seed,
                max_image_tokens=max_image_tokens,
                pad_to_multiple=pad_to_multiple,
                **kw,
            )
        return ImageQASFTDataset(
            name,
            processor_path,
            max_seq_length,
            samples,
            max_image_patches,
            chat_template_kwargs=chat_template_kwargs,
            shuffle_seed=seed,
            max_image_tokens=max_image_tokens,
            question_suffix=question_suffix,
            pad_to_multiple=pad_to_multiple,
        )

    train = build(dataset_name, train_samples, shuffle_seed) if train_samples > 0 else None
    if train is not None and length_buckets:
        train.set_length_buckets(*length_buckets)
    has_valid = (valid_dataset_name or mock is not None) and valid_samples > 0
    valid = build(valid_dataset_name, valid_samples, row_seed=1) if has_valid else None
    return train, valid, None
