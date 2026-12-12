###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""TextVQA accuracy of a Hugging Face Muse Spark checkpoint: the reference for the recipe's
generation-based evaluation.

The prompts are the training run's own (``ImageQASFTDataset.encode_prompt``: the same processor,
chat template and template kwargs), decoding is greedy with the same stop tokens (the template's
end of turn and EOS) and new-token limit, and the score is the same TextVQA accuracy
(``vqa_metric``). Use it for the zero-shot baseline of the released model, and to cross-check the
Primus evaluation (compare its ``--sft_eval_predictions_dir`` files with this script's
``--predictions``, row by row).

    python hf_textvqa_eval.py --model <hf dir> --data <textvqa dir>/validation.jsonl \\
        [--samples N] [--dtype bfloat16] [--predictions out.jsonl]
"""

import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF directory (the released model or a cut)")
    ap.add_argument("--data", required=True, help="validation.jsonl from prepare_textvqa.py")
    ap.add_argument("--samples", type=int, default=0, help="first N rows (0: all)")
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--seq-length", type=int, default=2048)
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--template-kwargs", default='{"current_date": "2026-01-04", "reasoning_effort": "low"}')
    ap.add_argument("--predictions", default=None, help="JSONL of the predictions")
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--max-image-tokens", type=int, default=1600, help="the recipe's sft_image_max_tokens")
    ap.add_argument(
        "--question-suffix",
        default="\nAnswer the question using a single word or phrase.",
        help="the recipe's sft_image_qa_question_suffix",
    )
    a = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    import torch
    from transformers import AutoModelForImageTextToText

    from primus.backends.megatron.sft.image_qa_dataset import ImageQASFTDataset
    from primus.backends.megatron.sft.vqa_metric import vqa_accuracy

    ds = ImageQASFTDataset(
        a.data,
        a.model,
        a.seq_length,
        1,
        1 << 20,
        chat_template_kwargs=a.template_kwargs,
        max_image_tokens=a.max_image_tokens,
        question_suffix=a.question_suffix,
    )
    tok = ds.processor.tokenizer
    stops = [ds.end_of_turn_ids()[0]] + ([int(ds.eos_id)] if ds.eos_id is not None else [])
    model = AutoModelForImageTextToText.from_pretrained(
        a.model, dtype=getattr(torch, a.dtype), attn_implementation=a.attn, device_map="balanced"
    ).eval()
    dev = model.get_input_embeddings().weight.device
    n = len(ds.rows) if a.samples <= 0 else min(a.samples, len(ds.rows))
    score, out = 0.0, []
    for i in range(n):
        ids, pv, grid, row = ds.encode_prompt(i)
        with torch.no_grad():
            gen = model.generate(
                input_ids=ids[None].to(dev),
                attention_mask=torch.ones_like(ids)[None].to(dev),
                pixel_values=pv.to(dev, getattr(torch, a.dtype)),
                image_grid_thw=grid[None].to(dev),
                max_new_tokens=a.max_new_tokens,
                do_sample=False,
                eos_token_id=stops,
                pad_token_id=int(ds.pad_id),
            )
        new = gen[0, ids.shape[0] :].tolist()
        new = new[: next((j for j, t in enumerate(new) if t in stops), len(new))]
        pred = tok.decode(new, skip_special_tokens=True).strip()
        acc = vqa_accuracy(pred, row["answers"])
        score += acc
        out.append(
            {
                "row": i,
                "question_id": row.get("question_id"),
                "prediction": pred,
                "accuracy": acc,
                "tokens": new,
            }
        )
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{n}: accuracy so far {score / (i + 1):.4f}", flush=True)
    if a.predictions:
        with open(a.predictions, "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
    print(json.dumps({"accuracy": score / max(n, 1), "samples": n, "dtype": a.dtype}), flush=True)


if __name__ == "__main__":
    main()
