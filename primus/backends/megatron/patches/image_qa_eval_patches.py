###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Image-QA SFT: TextVQA accuracy of generated answers, and the teacher-forced validation loss,
at every evaluation.

With ``sft_conversation_format: image_qa`` and ``sft_eval_generation: true``, every
``evaluate_and_print_results`` (the periodic validation, the one after training, and the only
one of a ``skip_train`` run: a zero-shot baseline) is followed by greedy decoding of the
validation file's rows and their TextVQA accuracy (``sft/image_qa_eval.py``). The accuracy is
stored in ``args._eval_accuracy`` (the same on every rank), where the MLPerf logging patch reads
it for ``eval_accuracy`` and ``mlperf_target_accuracy``; this patch installs first (priority 10)
so that patch's wrapper encloses it.

With ``sft_eval_loss: true`` it also computes the teacher-forced loss of the first
``sft_eval_loss_samples`` rows (0: every row; the same rows each time) per question and per token
(``image_qa_eval.validation_loss``) and stores the per-question loss in ``args._eval_val_loss``,
which the MLPerf logging patch uses as the validation loss (``target_val_loss``) when no
``mlperf_target_accuracy`` is set.

Keys (``sft_trainer.yaml``): ``sft_eval_loss``, ``sft_eval_loss_samples``, ``sft_eval_generation``, ``sft_eval_generation_samples`` (0: every
row), ``sft_eval_max_new_tokens``, ``sft_eval_micro_batch_size`` (0: the training
micro-batch size), ``sft_eval_predictions_dir`` (per-rank predictions as JSONL,
null: none), ``sft_eval_kv_cache`` (decode with a key / value cache).
"""

import os
import time

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

PATCH = "megatron.sft.image_qa_generation_eval"


def _enabled(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    return (
        args is not None
        and getattr(args, "sft_conversation_format", None) == "image_qa"
        and (bool(getattr(args, "sft_eval_generation", False)) or bool(getattr(args, "sft_eval_loss", False)))
    )


def _eval_dataset(args, need_answers=True):
    from primus.backends.megatron.sft.image_qa_dataset import ImageQASFTDataset

    name = getattr(args, "sft_valid_dataset_name", None)
    if not name:
        raise ValueError("sft_eval_generation needs sft_valid_dataset_name (rows with the human 'answers')")
    ds = ImageQASFTDataset(
        name,
        getattr(args, "sft_image_processor_path", None) or getattr(args, "tokenizer_model", None),
        int(args.seq_length),
        1,
        int(getattr(args, "sft_max_image_patches", 16384) or 16384),
        chat_template_kwargs=getattr(args, "sft_chat_template_kwargs", None),
        max_image_tokens=getattr(args, "sft_image_max_tokens", None),
        question_suffix=getattr(args, "sft_image_qa_question_suffix", None) or "",
    )
    missing = [i for i, r in enumerate(ds.rows) if not r.get("answers")] if need_answers else []
    if missing:
        raise ValueError(
            f"sft_eval_generation: {len(missing)} rows of {name} have no 'answers' (e.g. row {missing[0]})"
        )
    return ds


@register_patch(
    PATCH,
    backend="megatron",
    phase="before_train",
    description="image_qa SFT: TextVQA accuracy of greedy answers after every evaluation",
    condition=_enabled,
    priority=10,
)
def patch_image_qa_generation_eval(ctx: PatchContext):
    import megatron.training.training as megatron_training

    orig = megatron_training.evaluate_and_print_results
    if getattr(orig, "_primus_image_qa_eval", False):
        return
    state = {}

    def evaluate_and_print_results(*a, **kw):
        result = orig(*a, **kw)
        from megatron.training import get_args as megatron_args

        from primus.backends.megatron.sft.image_qa_eval import (
            generate_and_score,
            validation_loss,
        )

        args = megatron_args()
        model = kw["model"] if "model" in kw else a[3]
        iteration = kw["iteration"] if "iteration" in kw else a[4]
        if state.get("iteration") == iteration:
            # Megatron evaluates again after the loop when the last step was an eval step
            args._eval_accuracy = state.get("accuracy")
            args._eval_val_loss = state.get("val_loss")
            return result
        generation = bool(getattr(args, "sft_eval_generation", False))
        if "dataset" not in state:
            state["dataset"] = _eval_dataset(args, need_answers=generation)
        mbs = int(getattr(args, "sft_eval_micro_batch_size", 0) or args.micro_batch_size)
        state["iteration"] = iteration
        if getattr(args, "sft_eval_loss", False):
            vl = validation_loss(
                model,
                state["dataset"],
                limit=int(getattr(args, "sft_eval_loss_samples", 0) or 0),
                seq_length=int(args.seq_length),
                micro_batch_size=mbs,
                vocab_size=len(state["dataset"].processor.tokenizer),
            )
            args._eval_val_loss = state["val_loss"] = vl["loss_per_question"]
            log_rank_0(
                f"[image_qa eval] iteration {iteration}: validation loss {vl['loss_per_question']:.6f} per "
                f"question, {vl['loss_per_token']:.6f} per token over {vl['samples']} samples "
                f"({vl['tokens']} tokens)"
            )
        if not generation:
            for chunk in model:
                chunk.train()
            return result
        out_dir = getattr(args, "sft_eval_predictions_dir", None)
        t0 = time.perf_counter()
        res = generate_and_score(
            model,
            state["dataset"],
            limit=int(getattr(args, "sft_eval_generation_samples", 0) or 0),
            max_new_tokens=int(getattr(args, "sft_eval_max_new_tokens", 16) or 16),
            seq_length=int(args.seq_length),
            micro_batch_size=mbs,
            vocab_size=len(state["dataset"].processor.tokenizer),
            predictions_path=os.path.join(out_dir, f"iter{iteration:07d}") if out_dir else None,
            kv_cache=bool(getattr(args, "sft_eval_kv_cache", False)),
        )
        for chunk in model:
            chunk.train()
        args._eval_accuracy = res["accuracy"]
        state["accuracy"] = res["accuracy"]
        log_rank_0(
            f"[image_qa eval] iteration {iteration}: TextVQA accuracy {res['accuracy']:.4f} over "
            f"{res['samples']} samples ({res['steps']} decoding steps, {res['micro_batches']} forward "
            f"micro-batches per rank{', KV cache' if getattr(args, 'sft_eval_kv_cache', False) else ''}, "
            f"{time.perf_counter() - t0:.1f} s)"
        )
        return result

    evaluate_and_print_results._primus_image_qa_eval = True
    megatron_training.evaluate_and_print_results = evaluate_and_print_results
    log_rank_0(f"[Patch:{PATCH}] TextVQA accuracy after every evaluation")
