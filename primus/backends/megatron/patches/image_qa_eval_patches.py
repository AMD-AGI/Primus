###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Image-QA SFT: TextVQA accuracy of generated answers at every evaluation.

With ``sft_conversation_format: image_qa`` and ``sft_eval_generation: true``, every
``evaluate_and_print_results`` (the periodic validation, the one after training, and the only
one of a ``skip_train`` run: a zero-shot baseline) is followed by greedy decoding of the
validation file's rows and their TextVQA accuracy (``sft/image_qa_eval.py``). The accuracy is
stored in ``args._eval_accuracy`` (the same on every rank), where the MLPerf logging patch reads
it for ``eval_accuracy`` and ``mlperf_target_accuracy``; this patch installs first (priority 10)
so that patch's wrapper encloses it.

Keys (``sft_trainer.yaml``): ``sft_eval_generation``, ``sft_eval_generation_samples`` (0: every
row), ``sft_eval_max_new_tokens``, ``sft_eval_micro_batch_size`` (0: the training
micro-batch size), ``sft_eval_predictions_dir`` (per-rank predictions as JSONL,
null: none).
"""

import os

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

PATCH = "megatron.sft.image_qa_generation_eval"


def _enabled(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    return (
        args is not None
        and getattr(args, "sft_conversation_format", None) == "image_qa"
        and bool(getattr(args, "sft_eval_generation", False))
    )


def _eval_dataset(args):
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
    missing = [i for i, r in enumerate(ds.rows) if not r.get("answers")]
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

        from primus.backends.megatron.sft.image_qa_eval import generate_and_score

        args = megatron_args()
        model = kw["model"] if "model" in kw else a[3]
        iteration = kw["iteration"] if "iteration" in kw else a[4]
        if state.get("iteration") == iteration:
            # Megatron evaluates again after the loop when the last step was an eval step
            args._eval_accuracy = state["accuracy"]
            return result
        if "dataset" not in state:
            state["dataset"] = _eval_dataset(args)
        out_dir = getattr(args, "sft_eval_predictions_dir", None)
        res = generate_and_score(
            model,
            state["dataset"],
            limit=int(getattr(args, "sft_eval_generation_samples", 0) or 0),
            max_new_tokens=int(getattr(args, "sft_eval_max_new_tokens", 16) or 16),
            seq_length=int(args.seq_length),
            micro_batch_size=int(getattr(args, "sft_eval_micro_batch_size", 0) or args.micro_batch_size),
            vocab_size=len(state["dataset"].processor.tokenizer),
            predictions_path=os.path.join(out_dir, f"iter{iteration:07d}") if out_dir else None,
        )
        for chunk in model:
            chunk.train()
        args._eval_accuracy = res["accuracy"]
        state.update(iteration=iteration, accuracy=res["accuracy"])
        log_rank_0(
            f"[image_qa eval] iteration {iteration}: TextVQA accuracy {res['accuracy']:.4f} over "
            f"{res['samples']} samples ({res['steps']} decoding steps)"
        )
        return result

    evaluate_and_print_results._primus_image_qa_eval = True
    megatron_training.evaluate_and_print_results = evaluate_and_print_results
    log_rank_0(f"[Patch:{PATCH}] TextVQA accuracy after every evaluation")
