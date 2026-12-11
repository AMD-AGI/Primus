###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Image question answering SFT samples (``sft_conversation_format: image_qa``).

A local JSON / JSONL file of rows ``{"image": <path>, "question": <text>, "answer": <text>}``
(an image path relative to the file's directory, or absolute). Each row becomes one sample with
one image, built by the model's own Hugging Face processor (``AutoProcessor``, from
``sft_image_processor_path``, else ``tokenizer_model``): its chat template puts the image
placeholder and the question in the user turn and the answer in the assistant turn, and the
processor expands the placeholder to the image's patch tokens and returns ``pixel_values`` and
``image_grid_thw``.

The loss covers the answer tokens and a closing EOS only, with the conventions of the text SFT
path (``preprocessing.tokenize_formatted_sft_sample``): ``labels[i] = input_ids[i + 1]``,
``loss_mask`` in label space, everything padded to ``max_seq_length``. A sample longer than
``max_seq_length`` is refused (its image tokens cannot be cut).

So that PyTorch's default collate stacks the samples, the image is returned at a fixed shape:
``pixel_values`` zero-padded to ``max_image_patches`` rows, with ``image_patches`` (the real
row count) and ``image_grid_thw`` ``[3]``; ``sft/forward_step.py`` drops the padding. The
dataset repeats its rows (index modulo the row count) up to the number of samples Megatron
asks for.
"""

import os
from typing import Optional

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

    def _encode(self, image, text):
        return self.processor(images=[image], text=[text], return_tensors="pt")

    def __getitem__(self, idx: int):
        row = self.rows[idx % len(self.rows)]
        image = self._image(row["image"])
        user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": row["question"]}]}
        prompt = self.processor.apply_chat_template([user], add_generation_prompt=True, tokenize=False)
        full = self._encode(image, prompt + str(row["answer"]))
        prompt_len = int(self._encode(image, prompt)["input_ids"].shape[1])
        ids = full["input_ids"][0].tolist()
        supervised = [0] * prompt_len + [1] * (len(ids) - prompt_len)
        if self.eos_id is not None:
            ids.append(int(self.eos_id))
            supervised.append(1)
        if len(ids) > self.max_seq_length:
            raise ValueError(
                f"image_qa: sample {idx % len(self.rows)} has {len(ids)} tokens (with its image), more than "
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

        pv = full["pixel_values"]
        pv = pv.reshape(-1, pv.shape[-1])
        if pv.shape[0] > self.max_image_patches:
            raise ValueError(
                f"image_qa: sample {idx % len(self.rows)} has {pv.shape[0]} patches, more than "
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
            "image_grid_thw": full["image_grid_thw"].reshape(-1)[:3].long(),
        }


def build_image_qa_datasets(
    dataset_name,
    processor_path,
    max_seq_length,
    train_val_test_num_samples,
    max_image_patches=16384,
    valid_dataset_name=None,
):
    """``(train, valid, test)``: the image-QA dataset for training, the validation file's when
    given (else None), no test set."""
    train_samples, valid_samples, _ = train_val_test_num_samples
    train = (
        ImageQASFTDataset(dataset_name, processor_path, max_seq_length, train_samples, max_image_patches)
        if train_samples > 0
        else None
    )
    valid = (
        ImageQASFTDataset(
            valid_dataset_name, processor_path, max_seq_length, valid_samples, max_image_patches
        )
        if valid_dataset_name and valid_samples > 0
        else None
    )
    return train, valid, None
