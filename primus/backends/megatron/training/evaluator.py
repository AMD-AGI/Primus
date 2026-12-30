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
from primus.backends.megatron.training.eval_budget import (
    assert_eval_budget_samples_applied,
)
from primus.backends.megatron.training.eval_session import begin_eval_session
from primus.backends.megatron.training.global_vars import get_train_start_time
from primus.backends.megatron.training.utils import is_pipeline_stage_containing_loss
from primus.core.utils.module_utils import log_rank_0

# The key under which the diffusion validation path reports
# (summed per-sample loss, sample count). Its denominator is the only one that
# is a sample count rather than a microbatch or token count.
VAL_LOSS_KEY = "loss"


def _record_consumed_valid_samples(args, observed_samples, eval_iters, eval_batch_size):
    """Advance ``consumed_valid_samples`` by the configured budget; check it against what was read.

    The counter advances by ``eval_iters x eval_batch_size`` on every rank. Only
    the loss stage of a pipeline sees ``observed_samples``, so a counter that
    followed the observed count would differ between ranks. The observed count
    is the check on the configured one, and is logged: a short read counted as
    a full one would otherwise be indistinguishable from a correct run.
    """
    expected = eval_iters * eval_batch_size
    args.consumed_valid_samples += expected

    if observed_samples is None:
        # No loss-bearing stage on this rank, or a metric that carries token or
        # microbatch counts rather than sample counts (the LLM path). Nothing to
        # check the configured budget against.
        return

    # The count is reduced over the data-parallel-with-context-parallel group, and
    # every CP rank of a sample reports it, so the reduced count is cp_size times
    # the number of samples read.
    cp_size = parallel_state.get_context_parallel_world_size()
    if cp_size > 1:
        if observed_samples % cp_size != 0:
            log_rank_0(
                f"[eval] reduced sample count {observed_samples} is not a multiple of "
                f"context_parallel_size={cp_size}; comparing {observed_samples // cp_size} whole samples"
            )
        observed_samples //= cp_size

    if observed_samples == expected:
        log_rank_0(
            f"[eval] covered {observed_samples} samples "
            f"({eval_iters} iterations x {eval_batch_size} per iteration)"
        )
        return

    # Under context parallelism the per-rank counts need not split evenly, so a
    # mismatch is only logged there.
    detail = (
        f"Evaluation read {observed_samples} samples but the configuration "
        f"implies {expected} ({eval_iters} iterations x {eval_batch_size}). "
        f"Difference: {expected - observed_samples}."
    )
    if cp_size == 1:
        raise RuntimeError(
            f"{detail}\nSee eval_budget: Energon workers whose batch quota is short "
            f"leave the tail of their slice unread. Check val_num_workers."
        )
    log_rank_0(f"[eval] {detail} (context_parallel_size={cp_size}, not asserting)")


def _reduction_device(numerators):
    """Build the packed buffer where the accumulators already live."""
    for value in numerators.values():
        if isinstance(value, torch.Tensor):
            return value.device
    return torch.device("cuda")


def reduce_eval_losses(numerators, denominators, dp_group):
    """Reduce every accumulated (numerator, denominator) pair across data parallelism.

    Every numerator and denominator of every key is packed on the device into
    one fp64 buffer and reduced once; the reduced buffer is read back with a
    single device-to-host copy, so there is one host sync in all, after the
    reduction, however many keys there are. The result is identical on
    every rank, which an early stop on a target evaluation loss relies on: if
    ranks disagreed near the target, one could leave ``train()`` alone while
    the others keep training and the next collective would hang.

    Reducing once over the data-parallel-with-context-parallel group also keeps
    each denominator a true global count. Reducing tensor accumulators over
    that group and then again over the data-parallel group, as before, gave the
    right ratio but multiplied both sides by the data-parallel size, so the
    denominator could not be read as a sample count.

    Returns:
        ``(total_loss_dict, observed_samples)``, where ``observed_samples`` is
        the globally reduced ``VAL_LOSS_KEY`` denominator -- a sample count --
        or None when no such key was reported.
    """
    keys = sorted(numerators.keys())
    device = _reduction_device(numerators)
    # Tensor accumulators are cast on the device (no .item() / float() per value,
    # each of which would be its own host sync); Python numbers are copied in.
    values = [
        (
            value.detach().reshape(()).to(device=device, dtype=torch.float64)
            if isinstance(value, torch.Tensor)
            else torch.tensor(float(value), dtype=torch.float64, device=device)
        )
        for key in keys
        for value in (numerators[key], denominators[key])
    ]
    packed = torch.stack(values) if values else torch.zeros(0, dtype=torch.float64, device=device)
    torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM, group=dp_group)

    reduced = packed.tolist()
    total_loss_dict = {}
    observed_samples = None
    for index, key in enumerate(keys):
        numerator, denominator = reduced[2 * index], reduced[2 * index + 1]
        # Keep the result as a 0-dim tensor: downstream Megatron code
        # (evaluate_and_print_results) and the benchmark logging patch call .item().
        if denominator > 0:
            total_loss_dict[key] = torch.tensor(
                numerator / denominator, dtype=torch.float32, device=packed.device
            )
        else:
            total_loss_dict[key] = torch.zeros((), dtype=torch.float32, device=packed.device)
        if key == VAL_LOSS_KEY:
            observed_samples = int(round(denominator))

    return total_loss_dict, observed_samples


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

    # Before any forward step, so consumers deriving per-microbatch state can
    # tell this evaluation apart from the previous one even at the same step.
    begin_eval_session()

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
    # the training one unless the config overrides it. Refuse an eval_budget_samples whose
    # derivation of eval_iters did not take effect before evaluating anything.
    assert_eval_budget_samples_applied(args)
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

            if args.exit_duration_in_mins:
                train_time = (time.time() - get_train_start_time()) / 60.0
                done_cuda = torch.tensor(
                    [train_time > args.exit_duration_in_mins], dtype=torch.int, device="cuda"
                )
                torch.distributed.all_reduce(done_cuda, op=torch.distributed.ReduceOp.MAX)
                done = done_cuda.item()
                if done:
                    # The iterations completed so far were evaluated, so they count; a
                    # time-limited job checkpoints on this exit.
                    args.consumed_valid_samples += iteration * eval_batch_size
                    rerun_state_machine.set_mode(rerun_mode)
                    log_rank_0("Exiting during evaluation, timelimit reached")
                    return None, None, True

        total_loss_dict = {}
        observed_samples = None
        if is_pipeline_stage_containing_loss():
            from megatron.core import mpu

            total_loss_dict, observed_samples = reduce_eval_losses(
                total_loss_numerators,
                total_loss_denominators,
                mpu.get_data_parallel_group(with_context_parallel=True),
            )
            if "lm loss" in total_loss_dict:
                args._eval_val_loss = total_loss_dict["lm loss"].item()

        _record_consumed_valid_samples(args, observed_samples, eval_iters, eval_batch_size)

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
