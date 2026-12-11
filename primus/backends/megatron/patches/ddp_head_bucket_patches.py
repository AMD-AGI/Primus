###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""DDP head buckets: a bucket ramp for the first-forward parameters, their param all-gathers dispatched after
the optimizer step, and (optionally) the head parameters stepped first.

**Head-bucket ramp** (``ddp_head_bucket_size: H``, ``ddp_head_bucket_ramp: r``). Megatron forms buckets
walking the parameters in reverse (backprop) order and closes one every ``bucket_size`` elements, so the
bucket holding the first layers is whatever remains at the end of that walk. With overlapped parameter gathers
that bucket's all-gather is waited on before the first layer runs, and the next bucket's gather has only the
head bucket's forward to hide behind; after backward the same buckets are the last reduce-scatters, exposed at
the end of the step. With H > 0 the first-forward parameters are cut into a ramp of buckets H, H*r, H*r^2, ...
until a bucket would reach ``bucket_size``, followed by full buckets, so the partial remainder lands at the
tail (gathered last, reduce-scattered first). Same parameters, same collectives, same arithmetic: only where
the bucket boundaries fall changes.

Megatron decides a boundary with one comparison per parameter, ``(param_end_index - bucket_start_index) >=
bucket_size``, in the functions that compute a buffer's parameter layout: ``DistributedOptimizer.
_compute_per_buffer_param_layout`` (distributed optimizer) and ``param_and_grad_buffer.
_compute_default_per_buffer_param_layout`` (otherwise). They are given a ``bucket_size`` that answers that
comparison from a decision precomputed per parameter, and the wrapper asserts it was consulted exactly once
per parameter, so a change to Megatron's loop fails loudly instead of bucketing silently wrong. LayerWise
(shard-aligned) buffers keep Megatron's layout.

**Param gathers after the optimizer** (``ddp_param_gather_after_optimizer: N``). With ``overlap_param_gather``
the first bucket group's all-gather is dispatched by the next forward's first pre-hook, and each later group
by the previous group's wait, so the communication stream idles from the end of the optimizer step until the
host reaches the forward. The first N bucket groups of each model chunk (dense and expert-parallel groups counted separately, in
forward order; -1 = all) are dispatched at the end of ``DistributedOptimizer.step_with_ready_grads``
instead. The bookkeeping is Megatron's: ``finish_grad_sync``
clears ``param_gather_dispatched`` before the step, ``start_param_sync`` sets it, and the forward pre-hook's
``finish_param_sync`` waits on the outstanding handle and dispatches the next group only if it is not
dispatched yet. With virtual pipeline stages and ``align_param_gather``, the interleaved schedule's
``param_sync_func`` asks for each chunk's gathers again before its first forward; a bucket group whose
after-the-step gather is still outstanding is skipped there (``skip_dispatched_after_step``).

**Head first** (``optimizer_head_first: N``, with the above). The head groups' gathers above still start only
after the whole optimizer step. With N > 0 the parameters of the first N bucket groups are stepped first,
their gathers dispatched, then the rest stepped, so the head gathers run under the rest of the step. Adam is
elementwise, so the update is unchanged; each param group's step counter still advances once per step. Needs
an optimizer that writes the model parameters itself (the precision-aware optimizer without FP8/NVFP4
main-param handling), so the head parameters are final before their gather. Composes with
``PRIMUS_FUSED_ADAM_CLIP=1``: both sub-steps clip with the step's device gradient norm. It helps when the first
forward's parameter all-gathers are exposed right after the optimizer step; where they are already hidden, the
second optimizer launch pass is pure cost, so it is opt-in.

**Checkpoints.** The ramp changes the bucket layout. Megatron's per-bucket distributed-optimizer checkpoint
format (``dist_ckpt_optim_fully_reshardable`` unset or false) records each bucket's size, so a checkpoint
saved with one ``ddp_head_bucket_size`` / ``ddp_head_bucket_ramp`` (or ``ddp_bucket_size``) fails to load with
another. Save with ``dist_ckpt_optim_fully_reshardable: true`` to resume across a change.

All three are off by default.
"""

import bisect
import functools
import warnings

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

# ------------------------------------------------------------------------------------------------------------
# Head-bucket ramp
# ------------------------------------------------------------------------------------------------------------


def head_cuts(total: int, head: int, ramp: float, bucket_size: int):
    """Forward-order cut points of the head ramp: cumulative sizes head, head*ramp, ... while each bucket
    stays below ``bucket_size`` (and inside ``total``). Returns an ascending list; its last entry ends the
    ramp."""
    cuts, size, at = [], float(head), 0
    while size < bucket_size and at + int(size) < total:
        at += int(size)
        cuts.append(at)
        size *= ramp
    return cuts


def close_after(numels, head: int, ramp: float, bucket_size: int):
    """Per parameter in Megatron's walk order (reverse of ``numels``' forward order): does its bucket close
    after it.

    Every boundary is a forward-order cut point: the head ramp, then every ``bucket_size`` after it, so the
    partial remainder bucket lands at the tail (gathered last, reduce-scattered first). Megatron's own walk
    would leave the remainder next to the ramp, where the following full-size gather cannot hide behind the
    small remainder's forward. Returns ``(decide, cuts)``; ``decide(walk_index)``.
    """
    total = sum(numels)
    cuts = head_cuts(total, head, ramp, bucket_size)
    ramp_end = cuts[-1] if cuts else 0
    at = ramp_end + bucket_size
    while at < total:
        cuts.append(at)
        at += bucket_size
    # Elements still unassigned toward the head before / after each parameter of the walk.
    before, after, rem = [], [], total
    for n in reversed(numels):
        before.append(rem)
        rem -= n
        after.append(rem)

    def decide(i: int) -> bool:
        # ``cuts`` ascends: is there one in [after, before)?
        b, a = before[i], after[i]
        j = bisect.bisect_left(cuts, a)
        return j < len(cuts) and cuts[j] < b

    return decide, cuts


class _HeadRampBucketSize:
    """Stands in for ``bucket_size`` in one layout computation: Megatron evaluates ``fill >= bucket_size``
    once per parameter in walk order, which Python answers with ``__le__`` here. The decision is precomputed
    per parameter, so the fill is not needed."""

    def __init__(self, decide, n_params: int):
        self._decide, self._n, self.calls = decide, n_params, 0

    def __le__(self, fill):
        i = self.calls
        assert (
            i < self._n
        ), "ddp_head_bucket: Megatron consulted bucket_size more often than once per parameter"
        self.calls += 1
        return self._decide(i)


def ramped_layout(compute, head: int, ramp: float, name: str):
    """Wrap a Megatron layout function ``compute(params, bucket_size, *rest)`` with the head ramp."""

    @functools.wraps(compute)
    def wrapper(params, bucket_size, *rest, **kw):
        if bucket_size is None or head <= 0 or not params:
            return compute(params, bucket_size, *rest, **kw)
        numels = [p.data.nelement() for p in params]
        decide, cuts = close_after(numels, head, ramp, int(bucket_size))
        stand_in = _HeadRampBucketSize(decide, len(params))
        layout = compute(params, stand_in, *rest, **kw)
        assert stand_in.calls == len(params), (
            f"ddp_head_bucket: bucket_size consulted {stand_in.calls} times for {len(params)} params "
            f"in {name}; "
            "Megatron's bucketing loop changed, update this patch"
        )
        sizes = layout.per_bucket_numel_unpadded
        log_rank_0(
            f"[Patch:megatron.ddp.head_bucket] {len(sizes)} buckets (walk order, last = first forward): "
            f"{[round(x / 1e6, 2) for x in sizes]} M elements; ramp and bucket cuts at "
            f"{[round(c / 1e6, 2) for c in cuts]} M"
        )
        return layout

    wrapper._primus_ddp_head_bucket = True
    return wrapper


def _head_bucket_enabled(ctx: PatchContext) -> bool:
    return int(getattr(get_args(ctx), "ddp_head_bucket_size", 0) or 0) > 0


@register_patch(
    "megatron.ddp.head_bucket",
    backend="megatron",
    phase="before_train",
    description="Cut the first-forward parameters into a ramp of small DDP buckets.",
    condition=_head_bucket_enabled,
)
def patch_ddp_head_bucket(ctx: PatchContext) -> None:
    import megatron.core.distributed.param_and_grad_buffer as pgb
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    args = get_args(ctx)
    head = int(args.ddp_head_bucket_size)
    ramp = float(getattr(args, "ddp_head_bucket_ramp", None) or 1.4)
    if ramp <= 1.0:
        raise ValueError(f"ddp_head_bucket_ramp must be > 1, got {ramp}")

    default = pgb._compute_default_per_buffer_param_layout
    if not getattr(default, "_primus_ddp_head_bucket", False):
        pgb._compute_default_per_buffer_param_layout = ramped_layout(
            default, head, ramp, "_compute_default_per_buffer_param_layout"
        )
    distopt = DistributedOptimizer.__dict__["_compute_per_buffer_param_layout"]
    distopt = distopt.__func__ if isinstance(distopt, staticmethod) else distopt
    if not getattr(distopt, "_primus_ddp_head_bucket", False):
        DistributedOptimizer._compute_per_buffer_param_layout = staticmethod(
            ramped_layout(distopt, head, ramp, "DistributedOptimizer._compute_per_buffer_param_layout")
        )
    log_rank_0(f"[Patch:megatron.ddp.head_bucket] head bucket {head} elements, ramp {ramp}")


# ------------------------------------------------------------------------------------------------------------
# Param gathers after the optimizer step, head first
# ------------------------------------------------------------------------------------------------------------


# Attributes of the inner optimizer set before ``step`` and cleared by it: TE FusedAdam under
# PRIMUS_FUSED_ADAM_CLIP (te_patches/fused_adam_clip_patches.py) takes the device gradient norm this way.
_CARRIED_STEP_STATE = ("_primus_clip_norm", "_primus_clip_max_norm", "_primus_grad_prescale")


def split_optimizer_step(opt, inner_step, head_ids, between, *args, partition=None, **kwargs):
    """One optimizer step as two: ``inner_step(*args, **kwargs)`` on the params whose ``id`` is in
    ``head_ids``, ``between()``, then ``inner_step(*args, **kwargs)`` on the rest; returns the second call's
    result. Adam is elementwise, so the result is the same as one full step. Each param group's step counter
    (TE FusedAdam keeps it per group and skips empty groups) advances once, as in one full step, and only if
    both halves returned: a step that raises leaves the counters as they were.

    Per-step state an optimizer consumes and clears in its ``step`` (``PRIMUS_FUSED_ADAM_CLIP``'s device
    gradient norm, clip value and gradient prescale, ``_CARRIED_STEP_STATE``) is restored before the second
    sub-step, so both halves see the same values, as one full step would.

    ``partition`` is an optional dict that keeps each group's head / rest param lists between calls (the
    groups' param lists do not change from step to step).
    """
    saved = [(pg, pg["params"], pg.get("step")) for pg in opt.param_groups]
    carried = {k: vars(opt)[k] for k in _CARRIED_STEP_STATE if k in vars(opt)}
    parts = []
    for pg, ps, _ in saved:
        cached = partition.get(id(pg)) if partition is not None else None
        if cached is None or cached[0] is not ps or cached[1] != len(ps):
            cached = (
                ps,
                len(ps),
                [p for p in ps if id(p) in head_ids],
                [p for p in ps if id(p) not in head_ids],
            )
            if partition is not None:
                partition[id(pg)] = cached
        parts.append(cached)
    done = False
    try:
        for (pg, _, _), part in zip(saved, parts):
            pg["params"] = part[2]
        inner_step(*args, **kwargs)
        between()
        for k, v in carried.items():
            setattr(opt, k, v)
        for (pg, _, st), part in zip(saved, parts):
            pg["params"] = part[3]
            if st is None:
                pg.pop("step", None)
            else:
                pg["step"] = st
        result = inner_step(*args, **kwargs)
        done = True
        return result
    finally:
        for pg, ps, st in saved:
            pg["params"] = ps
            if done and ps:
                pg["step"] = (st or 0) + 1
            elif st is None:
                pg.pop("step", None)
            else:
                pg["step"] = st


def head_first_unsupported_reason(config, inner) -> str:
    """Why :func:`split_optimizer_step` cannot split this optimizer's step, or ``""``.

    The split rewrites the inner optimizer's ``param_groups`` and per-group ``step`` between two calls, which
    is right for Transformer Engine's FusedAdam (a per-group step that skips empty groups). Torch Adam / AdamW
    keep a per-param step and are not supported, nor is an optimizer that keeps its step state elsewhere (e.g.
    the CPU-offload hybrid optimizer) or one that captures the step in a CUDA graph.
    """
    if getattr(config, "optimizer_cpu_offload", False):
        return "optimizer_cpu_offload (the hybrid CPU/GPU optimizer keeps its own step state)"
    if getattr(inner, "capturable", False) or getattr(config, "optimizer_cuda_graph", False):
        return "a capturable optimizer step (optimizer_cuda_graph)"
    try:
        from transformer_engine.pytorch.optimizers import FusedAdam
    except Exception:  # pylint: disable=broad-except
        return "an optimizer without Transformer Engine (only its FusedAdam is supported)"
    if not isinstance(inner, FusedAdam):
        return f"inner optimizer {type(inner).__name__} (supported: Transformer Engine FusedAdam)"
    return ""


def forward_groups(opt, k):
    """The first ``k`` (-1 = all) bucket groups of each model chunk in forward order, among the groups whose
    params ``opt`` steps. A chained MoE setup has one DistributedOptimizer for the dense buckets and one for
    the expert buckets of the same chunks; each dispatches only gathers of params it has updated.

    The result must be the same on every data-parallel rank. Ownership therefore comes from the optimizer's
    buffers (``opt.buffers``), never from ``model_param_gbuf_map``, which under the distributed optimizer holds
    only the params with a shard on this rank."""
    own = {id(b) for buf in opt.buffers for b in buf.buckets}
    out = []
    for chunk in opt.model_chunks:
        for chunk_groups in (chunk.bucket_groups, chunk.expert_parallel_bucket_groups):
            groups = [g for g in reversed(chunk_groups) if any(id(b) in own for b in g.buckets)]
            out += groups if k < 0 else groups[:k]
    return out


def head_shard_ids(opt, k):
    """ids of the optimizer's (shard) params whose model params are in the first ``k`` bucket groups."""
    head = set()
    for g in forward_groups(opt, k):
        head |= g.params
    ids = set()
    for models, shards in (
        (opt.model_float16_groups, opt.shard_float16_groups),
        (opt.model_fp32_groups, opt.shard_fp32_groups),
    ):
        for mg, sg in zip(models, shards):
            ids.update(id(s) for m, s in zip(mg, sg) if m in head and s is not None)
    return ids


_STALE = [0]


def finish_stale_gather(g):
    """Finish a param all-gather of the previous params that nothing waited on, as Megatron's force_sync path
    does, so that it is complete before the params are rewritten or gathered again. Megatron's evaluation and
    checkpoint paths force-sync, which waits on it, so this is not expected."""
    if g.param_gather_handle is None:
        return
    g.param_gather_handle.wait()
    g.param_gather_handle = None
    g._post_param_sync()
    g._primus_dispatched_after_step = False
    _STALE[0] += 1
    if _STALE[0] <= 3:
        log_rank_0(
            "[Patch:megatron.optimizer.param_gather_after_step] unexpected: finished a param gather that "
            f"nothing waited on ({_STALE[0]})"
        )


def dispatch_param_gathers(groups):
    """Start the param all-gather of every group not dispatched yet (Megatron's own ``start_param_sync``)."""
    for g in groups:
        if g.param_gather_dispatched:
            continue
        # A guard: the step has drained these already (``step_with_ready_grads``), so nothing is outstanding.
        finish_stale_gather(g)
        g.start_param_sync()
        g._primus_dispatched_after_step = True


_NEXT_DISPATCHED_WARNING = "The next bucket's parameter all-gather operation has already been"


def skip_dispatched_after_step(orig_start_param_sync):
    """``_ParamAndGradBucketGroup.start_param_sync`` that leaves a gather dispatched after the optimizer step.

    With ``align_param_gather`` (Megatron's default) and virtual pipeline stages, Megatron installs
    ``config.param_sync_func = [chunk.start_param_sync, ...]`` and the interleaved schedule calls it for every
    bucket group of chunks 0 and 1 at the start of each step (and of later chunks before their first
    microbatch), before any forward pre-hook has waited on a gather. Megatron's bucket ``start_param_sync``
    asserts that no gather is outstanding, so the groups dispatched at the end of the optimizer step would
    fail it. Those gathers already carry the updated parameters (they start after the step has written them),
    and the forward pre-hook waits on them, so a second dispatch has nothing to add: it is skipped. A forced
    (synchronous) sync and any group this patch did not dispatch go to Megatron unchanged.
    """

    @functools.wraps(orig_start_param_sync)
    def start_param_sync(self, force_sync: bool = False):
        if (
            not force_sync
            and self.param_gather_handle is not None
            and getattr(self, "_primus_dispatched_after_step", False)
        ):
            return
        self._primus_dispatched_after_step = False
        return orig_start_param_sync(self, force_sync=force_sync)

    start_param_sync._primus_param_gather_after_step = True
    return start_param_sync


def quiet_next_dispatched_warning(orig_finish_param_sync):
    """``finish_param_sync`` without Megatron's "next bucket already dispatched" warning when this patch
    dispatched the next group early on purpose. The warning stays on for every other group: it catches a
    forward order that differs from the registration order."""

    @functools.wraps(orig_finish_param_sync)
    def finish_param_sync(self, *a, **k):
        nxt = self.next_param_gather_bucket_group
        if nxt is not None and getattr(nxt, "_primus_dispatched_after_step", False):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=_NEXT_DISPATCHED_WARNING)
                return orig_finish_param_sync(self, *a, **k)
        return orig_finish_param_sync(self, *a, **k)

    finish_param_sync._primus_param_gather_after_step = True
    return finish_param_sync


def _gather_after_optimizer_enabled(ctx: PatchContext) -> bool:
    args = get_args(ctx)
    n = int(getattr(args, "ddp_param_gather_after_optimizer", 0) or 0)
    head_first = int(getattr(args, "optimizer_head_first", 0) or 0)
    if head_first < 0:
        raise ValueError(f"optimizer_head_first must be 0 (off) or a positive count, got {head_first}")
    if n == 0:
        if head_first > 0:
            raise ValueError("optimizer_head_first needs ddp_param_gather_after_optimizer (-1 or >= N)")
        return False
    if n < -1:
        raise ValueError(
            f"ddp_param_gather_after_optimizer must be -1 (all), 0 (off) or a positive count, got {n}"
        )
    if not getattr(args, "overlap_param_gather", False):
        raise ValueError("ddp_param_gather_after_optimizer needs overlap_param_gather: true")
    if getattr(args, "overlap_param_gather_with_optimizer_step", False):
        raise ValueError(
            "ddp_param_gather_after_optimizer and overlap_param_gather_with_optimizer_step both dispatch the "
            "param all-gathers in the optimizer step; use one"
        )
    if (getattr(args, "warmup_train_steps", 0) or 0) > 0:
        # The MLPerf warmup restores the parameters from a snapshot after its last optimizer step, while that
        # step's param all-gathers may still be writing into the parameter buffer.
        raise ValueError("ddp_param_gather_after_optimizer is not supported with warmup_train_steps > 0")
    if head_first > 0 and 0 < n < head_first:
        raise ValueError("optimizer_head_first: N needs ddp_param_gather_after_optimizer -1 or >= N")
    if head_first > 0:
        if getattr(args, "optimizer_cpu_offload", False):
            raise ValueError("optimizer_head_first is not supported with optimizer_cpu_offload")
        if not getattr(args, "use_precision_aware_optimizer", False):
            raise ValueError("optimizer_head_first needs use_precision_aware_optimizer: true")
    if getattr(args, "qk_clip", False):
        raise ValueError(
            "ddp_param_gather_after_optimizer is not supported with qk_clip: clip_qk rewrites the QKV weights "
            "after the optimizer step, while the early param all-gathers read them"
        )
    return True


@register_patch(
    "megatron.optimizer.param_gather_after_step",
    backend="megatron",
    phase="before_train",
    description="Dispatch the head bucket groups' param all-gathers at the end of the optimizer step.",
    condition=_gather_after_optimizer_enabled,
)
def patch_param_gather_after_step(ctx: PatchContext) -> None:
    from megatron.core.distributed import param_and_grad_buffer as pgb
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    args = get_args(ctx)
    n = int(args.ddp_param_gather_after_optimizer)
    head_first = int(getattr(args, "optimizer_head_first", 0) or 0)
    orig = DistributedOptimizer.step_with_ready_grads
    if getattr(orig, "_primus_param_gather_after_step", False):
        return

    def check_supported(self):
        if getattr(self.ddp_config, "reuse_grad_buf_for_mxfp8_param_ag", False):
            # The gather lands in the gradient buffer, which the next step's zero_grad_buffer clears.
            raise RuntimeError(
                "ddp_param_gather_after_optimizer: reuse_grad_buf_for_mxfp8_param_ag is not supported"
            )
        if head_first > 0 and not getattr(
            self.config, "use_precision_aware_optimizer_no_fp8_or_ds_fp8", False
        ):
            raise RuntimeError(
                "optimizer_head_first needs the precision-aware optimizer writing the model params itself "
                "(use_precision_aware_optimizer without FP8/NVFP4 main-param handling): otherwise the head "
                "params are copied back only after the whole step, after their gathers"
            )
        reason = head_first_unsupported_reason(self.config, self.optimizer) if head_first > 0 else ""
        if reason:
            raise RuntimeError(f"optimizer_head_first does not support {reason}")
        self._primus_param_gather_after_step_checked = True

    def step_with_ready_grads(self):
        overlap = self.ddp_config.overlap_param_gather and not self.ddp_config.use_megatron_fsdp
        if not overlap or self.is_stub_optimizer:
            return orig(self)
        if not getattr(self, "_primus_param_gather_after_step_checked", False):
            check_supported(self)
        # The step rewrites the params in place: an earlier gather still in flight (nothing waited on it) must
        # be complete first, or it could read or write them concurrently.
        for g in forward_groups(self, -1):
            finish_stale_gather(g)
        if head_first > 0:
            if getattr(self, "_primus_head_shard_ids", None) is None:
                self._primus_head_shard_ids = head_shard_ids(self, head_first)
                self._primus_head_groups = forward_groups(self, head_first)
                self._primus_head_partition = {}
            opt = self.optimizer
            own = vars(opt).get("step")  # an instance-level step (e.g. a compiled one) is restored as it was
            inner_step = opt.step
            opt.step = lambda *a, **kw: split_optimizer_step(
                opt,
                inner_step,
                self._primus_head_shard_ids,
                lambda: dispatch_param_gathers(self._primus_head_groups),
                *a,
                partition=self._primus_head_partition,
                **kw,
            )
            try:
                ok = orig(self)
            finally:
                if own is None:
                    del opt.step
                else:
                    opt.step = own
        else:
            ok = orig(self)
        if ok:
            dispatch_param_gathers(forward_groups(self, n))
        return ok

    step_with_ready_grads._primus_param_gather_after_step = True
    DistributedOptimizer.step_with_ready_grads = step_with_ready_grads
    group_cls = pgb._ParamAndGradBucketGroup
    if not getattr(group_cls.start_param_sync, "_primus_param_gather_after_step", False):
        group_cls.start_param_sync = skip_dispatched_after_step(group_cls.start_param_sync)
    if not getattr(group_cls.finish_param_sync, "_primus_param_gather_after_step", False):
        group_cls.finish_param_sync = quiet_next_dispatched_warning(group_cls.finish_param_sync)
    log_rank_0(
        "[Patch:megatron.optimizer.param_gather_after_step] dispatching "
        f"{'all' if n < 0 else n} bucket group(s) per model chunk after the step"
        + (f"; stepping the first {head_first} group(s)' params first" if head_first > 0 else "")
    )
