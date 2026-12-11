###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import time

import torch
from megatron.core import parallel_state
from megatron.core.full_cuda_graph import FullCudaGraphWrapper
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.rerun_state_machine import RerunMode, get_rerun_state_machine
from megatron.training import ft_integration, get_args, get_timers
from megatron.training.utils import is_last_rank

from primus.backends.megatron.training.eval_batch import (
    eval_micro_batch_size_scope,
    get_eval_global_batch_size,
    get_eval_micro_batch_size,
    get_eval_num_microbatches,
)
from primus.backends.megatron.training.global_vars import get_train_start_time
from primus.backends.megatron.training.utils import is_pipeline_stage_containing_loss
from primus.core.utils.module_utils import log_rank_0


def primus_evaluate(
    forward_step_func,
    data_iterator,
    model,
    process_non_loss_data_func,
    config,
    verbose=True,
    non_loss_data_func=None,
    eval_iters=None,
    pg_collection=None,
    p2p_communicator=None,
    callback_manager=None,
    is_test=False,
):
    """Evaluation."""
    args = get_args()
    timers = get_timers()
    # Megatron-core 0.19+ pass the process groups; Megatron-LM main also passes callbacks.
    schedule_kwargs = {}
    if pg_collection is not None:
        schedule_kwargs["pg_collection"] = pg_collection
    if p2p_communicator is not None:
        schedule_kwargs["p2p_communicator"] = p2p_communicator
    step_start_event = "on_test_step_start" if is_test else "on_eval_step_start"
    step_end_event = "on_test_step_end" if is_test else "on_eval_step_end"

    timers("evaluate", log_level=0).start(barrier=True)

    if args.vision_pretraining and args.vision_pretraining_type == "dino":
        from megatron.legacy.model.vision.knn_monitor import compute_feature_bank

        compute_feature_bank(model)

    # Turn on evaluation mode which disables dropout.
    for model_module in model:
        model_module.eval()

    # Disable result validation during evaluation
    rerun_state_machine = get_rerun_state_machine()
    rerun_mode = rerun_state_machine.get_mode()
    rerun_state_machine.set_mode(RerunMode.DISABLED)

    # Accumulate numerator and denominator separately across all eval iterations
    total_loss_numerators = {}
    total_loss_denominators = {}

    # Evaluation's own batch shape (eval_global_batch_size / eval_micro_batch_size),
    # the training one unless the config overrides it.
    eval_batch_size = get_eval_global_batch_size(args)
    eval_micro_batch_size = get_eval_micro_batch_size(args)
    eval_num_microbatches = get_eval_num_microbatches(args)
    forward_backward_func = get_forward_backward_func(schedule_pg_collection=pg_collection)
    if args.cuda_graph_impl == "full_iteration":
        forward_backward_func = FullCudaGraphWrapper(
            forward_backward_func,
            cuda_graph_warmup_steps=args.cuda_graph_warmup_steps,
            use_single_mempool=config.cuda_graph_use_single_mempool,
        )

    if eval_iters is None:
        eval_iters = args.eval_iters

    # Megatron's get_batch sizes the TP receive buffers from args.micro_batch_size, so
    # it must read the evaluation value for the whole pass.
    with torch.no_grad(), eval_micro_batch_size_scope(args):
        iteration = 0
        if verbose:
            log_rank_0(f"Evaluating on {eval_iters * eval_batch_size} samples")
        while iteration < eval_iters:
            iteration += 1
            if verbose:
                log_rank_0(f"Evaluating iter {iteration}/{eval_iters}")

            # Don't care about timing during evaluation
            config.timers = None
            ft_integration.on_eval_step_start()
            if callback_manager is not None:
                callback_manager.trigger(step_start_event)
            loss_dicts = forward_backward_func(
                forward_step_func=forward_step_func,
                data_iterator=data_iterator,
                model=model,
                num_microbatches=eval_num_microbatches,
                seq_length=args.seq_length,
                micro_batch_size=eval_micro_batch_size,
                decoder_seq_length=args.decoder_seq_length,
                forward_only=True,
                **schedule_kwargs,
            )
            if callback_manager is not None:
                callback_manager.trigger(step_end_event)
            ft_integration.on_eval_step_end()
            config.timers = get_timers()

            # Empty unused memory
            if args.empty_unused_memory_level >= 1:
                torch.cuda.empty_cache()

            if is_pipeline_stage_containing_loss():
                # Accumulate loss across microbatches for this iteration.
                for key in loss_dicts[0].keys():
                    numerator = 0
                    denominator = 0
                    for x in loss_dicts:
                        val = x[key]
                        # there is one dict per microbatch. in new reporting, we average
                        # over the total number of tokens across the global batch.
                        if isinstance(val, tuple) or isinstance(val, list):
                            numerator += val[0]
                            denominator += val[1]
                        elif isinstance(val, torch.Tensor) and val.numel() == 2:
                            # [loss, num_tokens] from pretrain_gpt loss_func (Megatron default)
                            numerator += val[0]
                            denominator += val[1]
                        else:
                            # legacy behavior. we average over the number of microbatches,
                            # and so the denominator is 1.
                            numerator += val
                            denominator += 1
                    # Accumulate across all eval iterations
                    if key not in total_loss_numerators:
                        total_loss_numerators[key] = 0
                        total_loss_denominators[key] = 0
                    total_loss_numerators[key] += numerator
                    total_loss_denominators[key] += denominator

            args.consumed_valid_samples += eval_batch_size

            if args.exit_duration_in_mins:
                train_time = (time.time() - get_train_start_time()) / 60.0
                done_cuda = torch.tensor(
                    [train_time > args.exit_duration_in_mins], dtype=torch.int, device="cuda"
                )
                torch.distributed.all_reduce(done_cuda, op=torch.distributed.ReduceOp.MAX)
                done = done_cuda.item()
                if done:
                    rerun_state_machine.set_mode(rerun_mode)
                    log_rank_0("Exiting during evaluation, timelimit reached")
                    return None, None, True

        # DP all-reduce for tuple-path (validation) metrics so that every
        # rank sees the same globally-averaged loss.  Scalar/legacy metrics
        # are NOT all-reduced, matching upstream Megatron's evaluate().
        total_loss_dict = {}
        if is_pipeline_stage_containing_loss():
            from megatron.core import mpu

            dp_group = mpu.get_data_parallel_group(with_context_parallel=True)
            for key in total_loss_numerators.keys():
                num = total_loss_numerators[key]
                den = total_loss_denominators[key]
                if isinstance(num, torch.Tensor) and isinstance(den, torch.Tensor):
                    torch.distributed.all_reduce(num, group=dp_group)
                    torch.distributed.all_reduce(den, group=dp_group)

            for key in total_loss_numerators.keys():
                # Reduce numerator/denominator across data-parallel ranks so the
                # validation loss is a TRUE global average, identical on every rank.
                # Without this, args._eval_val_loss stays a per-rank local value, and
                # the target-eval-loss early stop (mlperf_pretrain_trainer.py) is then
                # evaluated inconsistently: near the target one rank's local loss can
                # dip <= target and exit train() alone while the others keep training,
                # desyncing collectives (grad-norm all-reduce) -> NCCL hang at ~172k.
                reduced = torch.tensor(
                    [float(total_loss_numerators[key]), float(total_loss_denominators[key])],
                    dtype=torch.float64,
                    device="cuda",
                )
                torch.distributed.all_reduce(
                    reduced,
                    op=torch.distributed.ReduceOp.SUM,
                    group=parallel_state.get_data_parallel_group(),
                )
                # Keep the result as a 0-dim tensor: downstream Megatron code
                # (evaluate_and_print_results) and mlperf logging call .item() on it.
                if reduced[1].item() > 0:
                    total_loss_dict[key] = (reduced[0] / reduced[1]).to(torch.float32)
                else:
                    total_loss_dict[key] = torch.zeros((), dtype=torch.float32, device="cuda")
            if "lm loss" in total_loss_dict:
                val = total_loss_dict["lm loss"]
                args._eval_val_loss = val.item() if hasattr(val, "item") else float(val)

        collected_non_loss_data = None
        if non_loss_data_func is not None:
            collected_non_loss_data = non_loss_data_func(model)
        elif process_non_loss_data_func is not None and is_last_rank():
            collected_non_loss_data = forward_backward_func(
                forward_step_func=forward_step_func,
                data_iterator=data_iterator,
                model=model,
                num_microbatches=eval_num_microbatches,
                seq_length=args.seq_length,
                micro_batch_size=eval_micro_batch_size,
                decoder_seq_length=args.decoder_seq_length,
                forward_only=True,
                collect_non_loss_data=True,
                **schedule_kwargs,
            )

    # Move model back to the train mode.
    for model_module in model:
        model_module.train()

    timers("evaluate").stop()
    timers.log(["evaluate"])

    rerun_state_machine.set_mode(rerun_mode)

    return total_loss_dict, collected_non_loss_data, False
