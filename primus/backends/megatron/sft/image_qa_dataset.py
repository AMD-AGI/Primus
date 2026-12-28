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

So that PyTorch's default collate stacks the samples, the image is returned at a fixed shape:
``pixel_values`` zero-padded to ``max_image_patches`` rows, with ``image_patches`` (the real
row count) and ``image_grid_thw`` ``[3]``; ``sft/forward_step.py`` drops the padding. The
dataset repeats its rows up to the number of samples Megatron asks for, epoch after epoch: in
file order, or with ``shuffle_seed`` (the training set: the run's ``seed``) in a new seeded
permutation each epoch, so the data order is reproducible; ``index`` is the row's position in
the file.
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


import torch
from torch.utils.data import Dataset

from primus.backends.megatron.sft.preprocessing import load_local_records, log_rank_0

FORMAT = "image_qa"


class ImageQASFTDataset(Dataset):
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
        self.root = os.path.dirname(os.path.abspath(dataset_name))
        self.processor = AutoProcessor.from_pretrained(processor_path)
        self.template_kwargs = parse_template_kwargs(chat_template_kwargs)
        self.shuffle_seed = shuffle_seed
        self.max_image_tokens = int(max_image_tokens) if max_image_tokens else None
        self.question_suffix = str(question_suffix or "").replace("\\n", "\n")
        self._orders = {}
        tok = self.processor.tokenizer
        self.eos_id = tok.eos_token_id
        self.pad_id = next((v for v in (pad_token_id, tok.pad_token_id, self.eos_id) if v is not None), 0)
        self.max_seq_length = int(max_seq_length)
        self.max_image_patches = int(max_image_patches)
        self.num_samples = max(int(num_samples), len(self.rows))
        log_rank_0(
            f"[SFT image_qa] {len(self.rows)} rows from {dataset_name}, {self.num_samples} samples, "
            f"processor {processor_path}, max_image_patches {self.max_image_patches}"
        )

    def __len__(self) -> int:
        return self.num_samples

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

    def row_index(self, idx: int) -> int:
        """The file row of sample ``idx``: epoch ``idx // rows`` in file order or, with
        ``shuffle_seed``, in that epoch's seeded permutation."""
        n = len(self.rows)
        epoch, pos = divmod(int(idx), n)
        if self.shuffle_seed is None:
            return pos
        if epoch not in self._orders:
            import random

            order = list(range(n))
            random.Random(int(self.shuffle_seed) * 1000003 + epoch).shuffle(order)
            self._orders[epoch] = order
        return self._orders[epoch][pos]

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
        pad = self.max_seq_length - len(ids)
        input_ids = torch.tensor(ids + [int(self.pad_id)] * pad, dtype=torch.long)
        supervised = torch.tensor(supervised + [0] * pad, dtype=torch.long)
        labels = input_ids.clone()
        labels[:-1] = input_ids[1:]
        loss_mask = torch.zeros_like(supervised)
        loss_mask[:-1] = supervised[1:]  # label space, as the text SFT path

        if pv.shape[0] > self.max_image_patches:
            raise ValueError(
                f"image_qa: row {r} has {pv.shape[0]} patches, more than "
                f"sft_max_image_patches {self.max_image_patches}"
            )
        pixel_values = torch.zeros(self.max_image_patches, pv.shape[-1], dtype=pv.dtype)
        pixel_values[: pv.shape[0]] = pv
        return {
            "input_ids": input_ids,
            "labels": labels,
            "loss_mask": loss_mask,
            "pixel_values": pixel_values,
            "image_patches": torch.tensor(pv.shape[0], dtype=torch.long),
            "image_grid_thw": grid,
            "index": torch.tensor(r, dtype=torch.long),
        }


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
):
    """``(train, valid, test)``: the image-QA dataset for training, the validation file's when
    given (else None), no test set."""
    train_samples, valid_samples, _ = train_val_test_num_samples

    def build(name, samples, seed=None):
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
        )

    train = build(dataset_name, train_samples, shuffle_seed) if train_samples > 0 else None
    valid = build(valid_dataset_name, valid_samples) if valid_dataset_name and valid_samples > 0 else None
    return train, valid, None
