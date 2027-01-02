###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
MLPerf Warmup Patches for Flux Training.

Wraps megatron.training.training.train_step with a one-shot hook that runs
all warmup steps in a tight loop on the first invocation, then executes the
first real training step and self-removes.  This avoids relying on Megatron's
local ``iteration`` variable (which cannot be controlled from a train_step
wrapper) and mirrors NeMo's approach of running warmup before real data is
touched.

Priority 95 ensures this hook is the outermost wrapper around the full
train_step chain (FP8 cache, delayed scaling, wall-clock timer, etc.).
Self-removal restores the inner chain intact.

A resumed run (Megatron restored ``args.iteration > 0``) skips the warmup,
because its epilogue zeroes the optimizer step counters and
``consumed_train_samples`` that the checkpoint just loaded. The skip still
refreshes the FSDP2 FP8 all-gather cache, which is filled at wrap time,
before the checkpoint loads, and would otherwise hold FP8 copies of the
pre-load weights for the first resumed step. After a real warmup the
diffusion forward-step counter that seeds per-step RNG is rewound to the
current iteration; a forward step without a rewind hook logs a warning.
"""

import logging

import torch
import torch.distributed

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0, warning_rank_0

logger = logging.getLogger(__name__)


class _NoopScheduler:
    """Stands in for the LR scheduler in the warmup's ``train_step`` calls.

    ``train_step`` calls ``opt_param_scheduler.step`` after the optimizer step, which would advance the
    schedule and write its lr and weight decay into every param group, replacing the weight decay of 0
    that ``_neuter_optimizer`` set (it also sets the betas and bias correction, and leaves the lr
    alone). ``step`` accepts any arguments and does nothing. Nothing else of the scheduler is read
    during a step; any other access raises.
    """

    def step(self, *args, **kwargs):
        pass


def _log(msg):
    log_rank_0(f"[MLPerf_WARMUP] {msg}")


def _warmup_enabled(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    return args is not None and getattr(args, "warmup_train_steps", 0) > 0


def _is_resumed_training(args) -> bool:
    """Return whether Megatron has restored a positive training iteration."""
    iteration = getattr(args, "iteration", 0)
    return isinstance(iteration, int) and not isinstance(iteration, bool) and iteration > 0


def _refresh_fsdp2_fp8_cache(models, megatron_args, fatal=False):
    """Recompute the FSDP2 FP8 all-gather scales and data cache from current weights.

    ``precompute_fp8_scales_for_fsdp`` runs once at FSDP wrap time, before
    ``load_checkpoint``, and ``fsdp_pre_all_gather`` returns the cached FP8
    data until the per-step refresh runs after the first train step. Call this
    whenever the weights changed behind that cache (warmup restore, resume).
    A failure is logged as a warning and swallowed, unless ``fatal`` is set, in
    which case it is re-raised (the resume path: a stale cache would make the
    first resumed step all-gather the pre-load weights).
    """
    try:
        from primus.backends.megatron.core.distributed.fsdp2_fp8_all_gather import (
            precompute_fp8_scales_for_fsdp,
        )

        precompute_fp8_scales_for_fsdp(
            models[0],
            cache_data=getattr(megatron_args, "fp8_precompute_data_cache", True),
            use_cpp_quantize=getattr(megatron_args, "use_cpp_fp8_quantize", False),
            stochastic_rounding=getattr(megatron_args, "fp8_all_gather_stochastic_rounding", False),
        )
        _log("Recomputed FSDP2 FP8 all-gather scales")
    except Exception as e:
        if fatal:
            raise
        warning_rank_0(f"[MLPerf_WARMUP] FSDP2 FP8 recompute failed (non-fatal): {e}")


def _rewind_forward_step_counter(forward_step_func, iteration):
    """Rewind the diffusion forward-step RNG counter to ``iteration``, or warn if it cannot."""
    reset_forward_counter = getattr(forward_step_func, "reset_forward_step_count", None)
    if callable(reset_forward_counter):
        reset_forward_counter(iteration)
        _log("Reset diffusion forward-step RNG counter after warmup")
    else:
        warning_rank_0(
            "[MLPerf_WARMUP] forward_step_func has no reset_forward_step_count; "
            "per-step RNG counter not rewound"
        )


def _reset_fp8_te_spec(models):
    """Reset FP8 state for TransformerEngine spec modules.

    Recipe-agnostic: walks ``fp8_meta`` and only touches buffers that exist on
    the recipe-specific state object. Skips TE's ``reset_fp8_meta_tensors``
    helper because TE 2.8.0.dev0 unconditionally derefs ``.scale`` /
    ``.amax_history``, which crashes on ``Float8CurrentScalingRecipeState``
    (current/tensorwise scaling has no persistent state — see TE's
    ``fp8.py``: *"Per-tensor current quantization does not require state"*).
    """
    count = 0
    for m in models:
        for module in m.modules():
            if not hasattr(module, "fp8_initialized"):
                continue
            module.fp8_initialized = False
            count += 1
            if not hasattr(module, "fp8_meta"):
                continue
            meta = module.fp8_meta
            for key in ("scaling_fwd", "scaling_bwd"):
                if key not in meta:
                    continue
                tm = meta[key]
                if hasattr(tm, "amax_history"):
                    tm.amax_history.fill_(0.0)
                if hasattr(tm, "scale"):
                    tm.scale.fill_(1.0)
                if hasattr(tm, "scale_inv"):
                    tm.scale_inv.fill_(1.0)
    return count


def _seed_fp8_amax(models, seed_value=1.0):
    """Seed FP8 amax_history with a safe non-zero value to prevent scale=inf."""
    count = 0
    for m in models:
        for module in m.modules():
            if not hasattr(module, "fp8_meta"):
                continue
            meta = module.fp8_meta
            for key in ("scaling_fwd", "scaling_bwd"):
                if key not in meta:
                    continue
                tm = meta[key]
                if hasattr(tm, "amax_history"):
                    tm.amax_history.fill_(seed_value)
                    count += 1
    return count


def _reset_fp8_local_spec(models):
    """Reset FP8 state for local spec (tensorwise delayed-scaling) modules.

    Re-initialises per-module delayed-scaling buffers via the canonical
    ``_init_delayed_scaling_state`` helper.  The new buffers are separate
    objects from the ``_DelayedScalingRegistry``'s global tensors, so the
    pointer-check in ``_fast_update_scales`` / ``_fast_update_scales_with_history``
    will detect the mismatch and trigger ``registry.__init__(modules)`` on the
    next training step, which re-creates global tensors with
    ``_first_step = True`` and bootstraps weight amaxes from the restored weights.

    Buffers are moved to the module's device because ``_init_delayed_scaling_state``
    creates plain CPU tensors (bare ``torch.zeros`` / ``torch.tensor``).
    """
    from primus.backends.megatron.core.extensions.primus_turbo_float8_local import (
        _init_delayed_scaling_state,
    )

    _DELAYED_BUF_NAMES = (
        "scale_input",
        "scale_weight",
        "scale_grad",
        "amax_history_input",
        "amax_history_weight",
        "amax_history_grad",
        "staged_input_amax",
        "staged_grad_amax",
        "staged_weight_amax",
    )

    count = 0
    for m in models:
        for module in m.modules():
            if not getattr(module, "_use_delayed_scaling", False):
                continue
            device = module.weight.device
            _init_delayed_scaling_state(module)
            for buf_name in _DELAYED_BUF_NAMES:
                buf = module._buffers.get(buf_name)
                if buf is not None and buf.device != device:
                    module._buffers[buf_name] = buf.to(device)
            count += 1
    return count


def _neuter_optimizer(optimizer):
    """Set optimizer to no-op mode: betas=[1,1], weight_decay=0."""
    saved = []
    inner = getattr(optimizer, "optimizer", optimizer)
    _log(
        f"Neutering optimizer: type={type(optimizer).__name__}, "
        f"inner={type(inner).__name__}, "
        f"param_groups={len(inner.param_groups)}"
    )
    for group in inner.param_groups:
        state = {}
        for key in ("betas", "weight_decay", "bias_correction", "pre_mult_wd"):
            if key in group:
                state[key] = group[key]
        saved.append(state)

        if "betas" in group:
            group["betas"] = [1.0, 1.0]
        if "weight_decay" in group:
            group["weight_decay"] = 0.0
        if "bias_correction" in group:
            group["bias_correction"] = False
        if "pre_mult_wd" in group:
            group["pre_mult_wd"] = 0.0
    return saved


def _restore_optimizer(optimizer, saved):
    """Restore optimizer hyperparams (betas, weight_decay, etc.)."""
    inner = getattr(optimizer, "optimizer", optimizer)
    for group, state in zip(inner.param_groups, saved):
        for key, val in state.items():
            group[key] = val
    _log("Restored optimizer parameters")


def _restore_lr_scheduler(opt_param_scheduler, num_steps):
    """Guard: put the LR scheduler back at ``num_steps`` and rewrite the optimizer's lr and weight decay.

    The warmup passes ``_NoopScheduler`` to its ``train_step`` calls, so the count does not move. This
    puts the saved count back and re-derives lr and weight decay from it with ``step(0)``, which does
    not advance it, so the first real step starts from the schedule's values whatever touched the
    param groups during the warmup.
    """
    if opt_param_scheduler.num_steps != num_steps:
        warning_rank_0(
            f"[MLPerf_WARMUP] LR scheduler num_steps is {opt_param_scheduler.num_steps} after the warmup "
            f"but was {num_steps} before it: something stepped the scheduler during the warmup. "
            f"Restoring it to {num_steps}."
        )
    opt_param_scheduler.num_steps = num_steps
    opt_param_scheduler.step(0)


def _param_group_lrs(optimizer):
    """The distinct lr values in the optimizer's param groups, in group order.

    A decoupled lr gives some groups their own value, so the list can have more than one entry.
    """
    # ``param_groups`` is defined on a Megatron optimizer, aggregated over a ChainedOptimizer's
    # members and present on a bare torch optimizer; ``.optimizer`` is not (a ChainedOptimizer
    # with more than one member asserts on it).
    return list(dict.fromkeys(group.get("lr") for group in optimizer.param_groups))


def _reset_optimizer_state(optimizer):
    """Zero per-parameter step counters so Adam acts as if no steps occurred.

    Handles both flat ``MegatronOptimizer`` wrappers and ``ChainedOptimizer``
    which wraps several sub-optimizers.  Step counts live either in
    ``param_groups[i]["step"]`` (Apex / TE FusedAdam) or in
    ``optimizer.state[p]["step"]`` (stock PyTorch Adam).
    """

    def _reset_single(opt):
        inner = getattr(opt, "optimizer", opt)
        for group in inner.param_groups:
            if "step" in group:
                group["step"] = 0
        for state in inner.state.values():
            if isinstance(state, dict) and "step" in state:
                if isinstance(state["step"], torch.Tensor):
                    state["step"].zero_()
                else:
                    state["step"] = 0

    if hasattr(optimizer, "chained_optimizers"):
        for sub_opt in optimizer.chained_optimizers:
            _reset_single(sub_opt)
    else:
        _reset_single(optimizer)
    _log("Reset optimizer step counters")


# The per-bucket-group state Megatron's overlapped grad reduce calibrates on its first batch.
_CALIBRATION_ATTRIBUTES = (
    "is_first_batch",
    "golden_per_param_grad_ready_counts",
    "per_param_grad_ready_counts",
)


def _is_megatron_ddp(chunk) -> bool:
    """Whether ``chunk`` is Megatron's ``DistributedDataParallel``, the only wrapper with bucket groups.

    Megatron's own training code tells its wrappers apart the same way. Megatron-FSDP
    (``FullyShardedDataParallel``) and torch FSDP2 (``TorchFullyShardedDataParallel``, and Primus's
    ``PrimusTorchFullyShardedDataParallel`` that FSDP2 runs use instead) derive from
    ``_BaseDataParallel`` and do not subclass it. The import is not guarded: a Megatron that moved
    the class should fail here, not read as "no DDP".
    """
    from megatron.core.distributed import DistributedDataParallel

    return isinstance(chunk, DistributedDataParallel)


def _reset_ddp_grad_ready_calibration(models):
    """Put each DDP bucket group back into the uncalibrated state a run without warmup starts in.

    Megatron's gradient buffers learn, on their first batch, how many times each parameter
    registers a ready gradient; from the second batch on they issue a bucket's reduce-scatter
    only when that golden count is reached again. Warmup steps are batches like any other, so
    they consume the calibration, and the golden counts end up describing a synthetic step
    rather than the first real one. If the real step then registers a different number of
    times, the bucket either fires early (the next registration finds a collective already in
    flight) or never reaches the golden count and its reduce-scatter is never issued.

    Any outstanding collective is drained first: its handle belongs to a synthetic step whose
    gradients have been discarded, and leaving it in flight would hand the first real step a
    bucket that is busy for reasons it cannot see. The drain also clears ``param_gather_dispatched``
    as ``finish_grad_sync`` does.

    Two Megatron changes would otherwise turn this reset into a silent no-op, with the first real
    step running on the warmup's counts again, so both raise. A bucket group that lacks the
    calibration attributes raises. So does a chunk that is Megatron's ``DistributedDataParallel``
    with a trainable parameter but yields no bucket groups, dense and expert-parallel together,
    which is what a rename of the containers looks like from here. Other chunks have no bucket
    groups by design and are left alone: Megatron-FSDP, torch FSDP2, an unwrapped model, and a DDP
    chunk whose parameters are all frozen (its constructor skips them, so it builds no buffers).

    Returns the number of bucket groups reset.
    """
    drained = groups_reset = 0
    for m in models:
        groups = list(getattr(m, "bucket_groups", [])) + list(getattr(m, "expert_parallel_bucket_groups", []))
        if not groups and _is_megatron_ddp(m) and any(p.requires_grad for p in m.parameters()):
            raise RuntimeError(
                f"{type(m).__name__} is Megatron's DistributedDataParallel with trainable parameters "
                "but has no bucket groups "
                "(bucket_groups and expert_parallel_bucket_groups are both missing or empty): the "
                "DDP grad-ready calibration the warmup consumed cannot be reset, and the first real "
                "step would run on the warmup's counts. The Megatron version changed these "
                "attributes; update _reset_ddp_grad_ready_calibration."
            )
        for group in groups:
            missing = [name for name in _CALIBRATION_ATTRIBUTES if not hasattr(group, name)]
            if missing:
                raise RuntimeError(
                    f"{type(group).__name__} has no {missing}: the DDP grad-ready calibration the "
                    "warmup consumed cannot be reset. The Megatron version changed these "
                    "attributes; update _reset_ddp_grad_ready_calibration."
                )
            handle = getattr(group, "grad_reduce_handle", None)
            if handle is not None:
                handle.wait()
                group.grad_reduce_handle = None
                group.param_gather_dispatched = False
                drained += 1
            group.is_first_batch = True
            group.golden_per_param_grad_ready_counts = {}
            group.per_param_grad_ready_counts = {}
            groups_reset += 1
    _log(
        f"Reset DDP grad-ready calibration on {groups_reset} bucket groups "
        f"({drained} outstanding collectives drained)"
    )
    return groups_reset


@register_patch(
    "megatron.training.mlperf_warmup",
    backend="megatron",
    phase="before_train",
    description="MLPerf warmup: synthetic data steps before measured training",
    condition=_warmup_enabled,
    priority=95,
)
def patch_mlperf_warmup(ctx: PatchContext):
    """Install warmup hook on train_step at priority 95 (outermost wrapper)."""
    import megatron.training.training as mt

    if hasattr(mt.train_step, "_primus_warmup_hook"):
        return

    primus_args = get_args(ctx)
    warmup_steps = getattr(primus_args, "warmup_train_steps", 2)

    _lazy_state = {
        "initialized": False,
        "synthetic_iter": None,
        "use_fsdp2_fp8": False,
        "transformer_impl": "local",
    }

    _wrapped_chain = mt.train_step
    _warmup_done = [False]

    def _lazy_init():
        """One-time initialization on first train_step call, when Megatron args exist."""
        if _lazy_state["initialized"]:
            return

        from megatron.training import get_args as megatron_get_args

        megatron_args = megatron_get_args()

        from torch.utils.data import DataLoader

        from primus.backends.megatron.data.dataloader import MegatronDataloaderWrapper
        from primus.backends.megatron.data.synthetic.mock_datasets import (
            PreGeneratedMockFluxSchnellDataset,
        )

        image_size = getattr(primus_args, "image_size", 256)
        vae_latent_mode = getattr(primus_args, "vae_latent_mode", "resample")
        mbs = getattr(primus_args, "micro_batch_size", 64)

        mock_dataset = PreGeneratedMockFluxSchnellDataset(
            num_samples=max(mbs * 4, 256),
            image_size=image_size,
            vae_latent_mode=vae_latent_mode,
        )
        mock_loader = DataLoader(mock_dataset, batch_size=mbs, shuffle=False, drop_last=True)
        _lazy_state["synthetic_iter"] = MegatronDataloaderWrapper(mock_loader)

        _lazy_state["use_fsdp2_fp8"] = getattr(megatron_args, "use_fsdp2_fp8_all_gather", False)
        _lazy_state["transformer_impl"] = getattr(megatron_args, "transformer_impl", "local")
        _lazy_state["initialized"] = True
        _log(f"Lazy init complete (warmup_steps={warmup_steps})")

    def _hooked_train_step(
        forward_step_func,
        data_iterator,
        model,
        optimizer,
        opt_param_scheduler,
        config,
        forward_backward_func,
        iteration=None,
        **train_kwargs,  # pg_collection / p2p_communicator on newer Megatron
    ):
        if _warmup_done[0]:
            return _wrapped_chain(
                forward_step_func,
                data_iterator,
                model,
                optimizer,
                opt_param_scheduler,
                config,
                forward_backward_func,
                iteration=iteration,
                **train_kwargs,
            )

        from megatron.training import get_args as megatron_get_args

        megatron_args = megatron_get_args()
        if _is_resumed_training(megatron_args):
            # The warmup ends by zeroing the optimizer step counters and
            # consumed_train_samples, which is right for a fresh run and wrong
            # for one that has just loaded them from a checkpoint. Its job,
            # compiling and autotuning before the measured run, is not needed
            # to continue training, so a resumed run skips it.
            _warmup_done[0] = True
            mt.train_step = _wrapped_chain
            _log(f"Skipping synthetic warmup for resumed training at iteration={megatron_args.iteration}")
            # The FSDP2 FP8 all-gather cache was filled at wrap time, before
            # the checkpoint loaded; refresh it from the loaded weights.
            if getattr(megatron_args, "use_fsdp2_fp8_all_gather", False):
                _refresh_fsdp2_fp8_cache(
                    model if isinstance(model, (list, tuple)) else [model], megatron_args, fatal=True
                )
            return _wrapped_chain(
                forward_step_func,
                data_iterator,
                model,
                optimizer,
                opt_param_scheduler,
                config,
                forward_backward_func,
                iteration=iteration,
                **train_kwargs,
            )

        _lazy_init()

        models = model if isinstance(model, (list, tuple)) else [model]
        synthetic_iter = _lazy_state["synthetic_iter"]

        # ---- 1. Snapshot model parameters to CPU ----
        _log("Saving model parameters to CPU before warmup")
        saved_params = {}
        for m in models:
            for name, p in m.named_parameters():
                saved_params[name] = p.data.to("cpu", non_blocking=True)
        torch.cuda.synchronize()
        _log(f"Saved {len(saved_params)} parameter tensors")

        # ---- 2. Neuter optimizer ----
        saved_opt = _neuter_optimizer(optimizer)

        # ---- 3. Suppress training_log and eval during warmup ----
        saved_training_log = mt.training_log
        saved_eval = mt.evaluate_and_print_results
        mt.training_log = lambda *a, **k: None
        mt.evaluate_and_print_results = lambda *a, **k: None

        # ---- 3b. Save LR scheduler state, for the guard in _restore_lr_scheduler (NeMo never steps
        # the scheduler during warmup, and the warmup here does not either) ----
        saved_lr_num_steps = opt_param_scheduler.num_steps

        # ---- 4. Run warmup steps with synthetic data ----
        # The scheduler is not stepped (see _NoopScheduler); the real one only sees the first real step.
        noop_scheduler = _NoopScheduler()
        for step_idx in range(warmup_steps):
            _log(f"Warmup step {step_idx + 1}/{warmup_steps}")
            _wrapped_chain(
                forward_step_func,
                synthetic_iter,
                model,
                optimizer,
                noop_scheduler,
                config,
                forward_backward_func,
                iteration=iteration,
                **train_kwargs,
            )
        _log(f"Completed {warmup_steps} warmup steps")

        # The warmup's forward steps advanced the diffusion forward-step
        # counter, which seeds per-step RNG. Rewind it so the first real step
        # draws what an uninterrupted run without warmup, or a resumed run
        # (which skips the warmup), draws at the same iteration.
        _rewind_forward_step_counter(forward_step_func, megatron_args.iteration)

        # ---- 5. Restore optimizer ----
        _restore_optimizer(optimizer, saved_opt)
        _reset_optimizer_state(optimizer)

        # ---- 6. Restore model parameters from CPU ----
        restored = 0
        for m in models:
            for name, p in m.named_parameters():
                if name in saved_params:
                    p.data.copy_(saved_params[name])
                    restored += 1
        del saved_params
        _log(f"Restored {restored} parameter tensors from CPU snapshot")

        # ---- 7. FP8 reset (spec-aware) ----
        if _lazy_state["transformer_impl"] == "transformer_engine":
            te_count = _reset_fp8_te_spec(models)
            amax_count = _seed_fp8_amax(models)
            _log(f"FP8 TE reset: {te_count} modules, " f"seeded {amax_count} amax tensors")
        else:
            local_count = _reset_fp8_local_spec(models)
            _log(f"FP8 local spec reset: {local_count} modules")

        # ---- 8. FSDP2 FP8 all-gather recompute ----
        if _lazy_state["use_fsdp2_fp8"]:
            _refresh_fsdp2_fp8_cache(models, megatron_args)

        # ---- 9. Reload model params in optimizer (FSDP2 BF16 master weight) ----
        if hasattr(optimizer, "reload_model_params"):
            optimizer.reload_model_params()
            _log("Called optimizer.reload_model_params()")

        # ---- 10. Post-restore NaN check ----
        nan_params = 0
        for m in models:
            for name, p in m.named_parameters():
                if p.data.is_floating_point() and torch.isnan(p.data).any():
                    nan_params += 1
        _log(f"Post-restore parameter check: nan_params={nan_params}")

        # ---- 11. Zero gradients ----
        try:
            optimizer.zero_grad(set_to_none=True)
        except TypeError:
            optimizer.zero_grad()

        # ---- 11b. Undo the DDP grad-ready calibration the warmup steps consumed ----
        _reset_ddp_grad_ready_calibration(models)

        # ---- 12. Reset counters ----
        megatron_args.consumed_train_samples = 0
        megatron_args.skipped_train_samples = 0
        _restore_lr_scheduler(opt_param_scheduler, saved_lr_num_steps)
        # The lr the first real step runs at. Megatron's training_log reports the lr after that
        # step's scheduler.step, which is the next step's, so this line is the only place it shows.
        _log(
            f"Reset consumed_train_samples=0, skipped_train_samples=0, "
            f"lr_scheduler.num_steps={saved_lr_num_steps}, "
            f"param_group_lr={_param_group_lrs(optimizer)} (the first real step's)"
        )

        # ---- 13. Restore training_log and eval ----
        mt.training_log = saved_training_log
        mt.evaluate_and_print_results = saved_eval

        # ---- 13b. Invalidate the CudaPrefetchIterator that was built around
        # the SYNTHETIC iterator during warmup step 1.
        #
        # ``patch_grad_zero_and_data_prefetch`` builds a ``CudaPrefetchIterator``
        # the first time its ``_patched_train_step`` runs and caches it in a
        # closure-local ``_prefetch_state["iter"]``.  Because warmup step 1
        # is the first call into that train_step, the prefetch iterator gets
        # bound to ``synthetic_iter``.  ``MegatronDataloaderWrapper`` is
        # cyclic (never raises ``StopIteration``), so subsequent real
        # training steps would silently keep reading from the cycling
        # synthetic dataset instead of the actual training dataset -- model
        # overfits the mock samples and val_loss on real data stays stuck
        # at ~1.38 forever.
        #
        # Dropping the cached entry forces the next train_step to rebuild
        # the prefetch wrapper around its incoming ``data_iterator`` arg
        # (the real iterator).
        try:
            from primus.backends.megatron.patches.delayed_fp8_scaling_patches import (
                reset_prefetch_state,
            )

            evicted = reset_prefetch_state()
            if evicted is None:
                _log("  Prefetch reset: no cached iterator to evict")
            else:
                _log(
                    f"  Prefetch reset: evicted cached {type(evicted).__name__} "
                    f"(wrapped synthetic warmup iterator) -- next train_step "
                    f"will rebuild it around the real data_iterator"
                )
        except Exception as _e:
            _log(f"  Prefetch reset failed (non-fatal): {_e}")

        # ---- 14. Synchronize ----
        torch.cuda.synchronize()
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        # ---- 15. Execute first real step ----
        _log("Executing first real train_step with training data")
        result = _wrapped_chain(
            forward_step_func,
            data_iterator,
            model,
            optimizer,
            opt_param_scheduler,
            config,
            forward_backward_func,
            iteration=iteration,
            **train_kwargs,
        )

        # ---- 16. Self-remove ----
        _warmup_done[0] = True
        mt.train_step = _wrapped_chain
        _log("Self-removed warmup hook, train_step = inner wrapped chain")

        return result

    _hooked_train_step._primus_warmup_hook = True
    mt.train_step = _hooked_train_step

    _log(
        f"Installed MLPerf warmup hook (warmup_steps={warmup_steps}, "
        f"deferred init until first train_step)"
    )
    log_rank_0(f"[Patch:mlperf_warmup] Installed warmup hook " f"(warmup_steps={warmup_steps}, priority=95)")
