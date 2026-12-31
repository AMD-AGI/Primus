###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One-pass optimizer tail: Adam + BF16 writeback + MXFP4 weight de-oscillation.

``PRIMUS_OPTFUSE=1`` (default off) on gfx950. Requires ``PRIMUS_FUSED_ADAM_CLIP=1``,
``PRIMUS_FUSED_ADAM_BF16_WRITEBACK=1`` and the fused direct-QDQ de-oscillation
(``fp4`` + ``weight_deosc`` + ``weight_deosc_fusion`` + ``weight_deosc_direct_qdq``), and refuses
``PRIMUS_FUSED_ADAM_EXPERT_GRAD_SCALE=1`` and ``PRIMUS_FUSED_ADAM_TOKEN_GRAD_SCALE=1`` (its kernel
takes no gradient prescale) and ``optimizer_head_first`` (a step split in two halves). Every
requirement is checked when the patch is installed.

Stock tail (after the gradient norm): one Adam pass over the whole FP32 shard
(fused_adam_clip_kernel.cu, writes the BF16 model shard), then one
``weight_deosc_qdq`` launch per MXFP4 weight shard that re-reads the master and
reads/writes four state slabs (previous, previous_qdq, dist, dist_qdq).

Here every de-oscillated master shard is updated by ``optfuse_kernel.cu``
instead: Adam, writeback and de-oscillation in one pass, the arithmetic copied
expression for expression from both stock kernels (tests/unit_tests/backends/megatron/
test_optfuse_gpu.py compares the two paths bitwise).
The ``previous`` / ``previous_qdq`` snapshots are recomputed from the old master
(``previous == bf16(master)`` always holds after a stock call, and
``previous_qdq == QDQ(bf16(master))`` unless that call closed a period), so they
are only written on period-closing steps. A shard whose slabs are stale is
materialized before anything else reads them: a stock fallback step, the
checkpoint sidecar (``state_dict``) or an optimizer state reload. All other
tensors (embedding, output layer, norms, router, biases) keep the stock Adam.

The fused path is taken only on steps where the stock runner would call the
direct QDQ for every shard without a reset count: after the seeding step, and
never on a closing step selected for ``weight_deosc_log_freq`` logging.
"""

from __future__ import annotations

import os
from functools import wraps
from pathlib import Path

import torch

from primus.backends.megatron.patches._patch_guard import is_patched, mark_patched
from primus.backends.megatron.patches.turbo.utils import is_primus_turbo_can_patch
from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.gpu_arch import gfx_arch
from primus.core.utils.module_utils import log_rank_0

_PATCH_KEY = "megatron.optimizer.optfuse"
_EXTENSION_NAME = "primus_optfuse"
_META = 18  # int64 words per shard; words 16 and 17 are padding (kMeta in optfuse_kernel.cu)
_F = dict(
    grad=0,
    master=1,
    exp_avg=2,
    exp_avg_sq=3,
    model=4,
    prev=5,
    prevq=6,
    dist=7,
    distq=8,
    numel=9,
    rows=10,
    cols=11,
    start=12,
    first_tile_row=13,
    tile_begin=14,
    flags=15,
)
FLAG_CLOSE, FLAG_READ_PREVQ, FLAG_GROUPED, FLAG_VEC = 1, 2, 4, 8
_extension = None
# Deosc states (slotted objects) whose previous / previous_qdq slabs are stale,
# keyed by id; the state is kept referenced while it is listed. An entry leaves
# when its shard is materialized or its runner loads a checkpoint, so the dict
# holds at most one entry per de-oscillated shard of this process.
_STALE: dict = {}


def is_stale(state) -> bool:
    return id(state) in _STALE


def set_stale(state, stale: bool) -> None:
    if stale:
        _STALE[id(state)] = state
    else:
        _STALE.pop(id(state), None)


def enabled() -> bool:
    return os.environ.get("PRIMUS_OPTFUSE", "0") == "1"


def load_extension():
    global _extension
    if _extension is None:
        from torch.utils.cpp_extension import load

        source = Path(__file__).with_name("optfuse_kernel.cu")
        # No -std flag: torch adds the one its headers need (as fused_adam_clip_patches.py).
        _extension = load(
            name=_EXTENSION_NAME,
            sources=[str(source)],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
    return _extension


# ------------------------------------------------------------------------------------
# Geometry / metadata
# ------------------------------------------------------------------------------------
def tile_range(numel: int, rows: int, cols: int, start: int):
    """(first tile row, tile row count) exactly as weight_deosc_qdq's host code."""
    matrix_size = rows * cols
    trpm = (rows + 31) // 32
    first = (start // matrix_size) * trpm + ((start % matrix_size) // cols) // 32
    last_el = start + numel - 1
    last = (last_el // matrix_size) * trpm + ((last_el % matrix_size) // cols) // 32
    return first, last - first + 1


def _aligned(t: torch.Tensor, nbytes: int) -> bool:
    return t.data_ptr() % nbytes == 0


class ShardTask:
    """One de-oscillated FP32 master shard: tensors + 2-D geometry + flags."""

    __slots__ = (
        "key",
        "state",
        "master",
        "rows",
        "cols",
        "start",
        "grouped",
        "close",
        "grad",
        "exp_avg",
        "exp_avg_sq",
        "model",
    )

    def __init__(self, key, state, master, rows, cols, start, grouped, close):
        self.key, self.state, self.master = key, state, master
        self.rows, self.cols, self.start = int(rows), int(cols), int(start)
        self.grouped, self.close = bool(grouped), bool(close)
        self.grad = self.exp_avg = self.exp_avg_sq = self.model = None


def build_meta(tasks, materialize=False):
    """int64 metadata tensor [n * _META] and the total tile count."""
    rows_out = []
    tile_begin = 0
    for task in tasks:
        n = task.master.numel()
        first, count = tile_range(n, task.rows, task.cols, task.start)
        tiles = count * ((task.cols + 31) // 32)
        st = task.state
        word = [0] * _META
        word[_F["master"]] = task.master.data_ptr()
        word[_F["prev"]] = st.prev.data_ptr()
        word[_F["prevq"]] = st.prev_q.data_ptr()
        word[_F["dist"]] = st.dist_w.data_ptr()
        word[_F["distq"]] = st.dist_w_qdq.data_ptr()
        vec = (
            task.start % 4 == 0
            and all(_aligned(t, 16) for t in (task.master, st.dist_w, st.dist_w_qdq))
            and all(_aligned(t, 8) for t in (st.prev, st.prev_q))
        )
        if not materialize:
            word[_F["grad"]] = task.grad.data_ptr()
            word[_F["exp_avg"]] = task.exp_avg.data_ptr()
            word[_F["exp_avg_sq"]] = task.exp_avg_sq.data_ptr()
            word[_F["model"]] = 0 if task.model is None else task.model.data_ptr()
            for t in (task.grad, task.exp_avg, task.exp_avg_sq) + (
                () if task.model is None else (task.model,)
            ):
                vec = vec and _aligned(t, 4 * t.element_size())
        word[_F["numel"]] = n
        word[_F["rows"]] = task.rows
        word[_F["cols"]] = task.cols
        word[_F["start"]] = task.start
        word[_F["first_tile_row"]] = first
        word[_F["tile_begin"]] = tile_begin
        flags = (FLAG_GROUPED if task.grouped else 0) | (FLAG_VEC if vec else 0)
        if not materialize:
            flags |= FLAG_CLOSE if task.close else 0
            flags |= 0 if is_stale(st) else FLAG_READ_PREVQ
        word[_F["flags"]] = flags
        rows_out.extend(word)
        tile_begin += tiles
    device = tasks[0].master.device
    return torch.tensor(rows_out, dtype=torch.int64, device=device), tile_begin


def _check_task(task):
    st, n = task.state, task.master.numel()
    if task.cols % 32:
        raise RuntimeError("optfuse: cols must be divisible by 32")
    for name in ("prev", "prev_q", "dist_w", "dist_w_qdq"):
        t = getattr(st, name)
        if t.numel() != n or not t.is_contiguous():
            raise RuntimeError(f"optfuse: deosc state {name} does not match its master shard")
    if not task.master.is_contiguous() or task.master.dtype != torch.float32:
        raise RuntimeError("optfuse: master shards must be contiguous FP32")


def launch_adam_deosc(
    tasks,
    lr,
    beta1,
    beta2,
    eps,
    step,
    mode,
    bias_correction,
    weight_decay,
    grad_norm,
    max_norm,
    scale_rounding_mode,
    ratio_threshold,
    deosc_eps,
    cache=None,
):
    """One launch for all ``tasks`` (same Adam hyper-parameters). AdamW only (``mode`` 1)."""
    if int(mode) != 1:
        # Plain Adam (L2 decay added to the gradient) is not bit-identical to the stock kernel
        # here: multi_tensor_adam sends it to the stock path, and nothing else may launch it.
        raise RuntimeError("optfuse: AdamW only (mode 1); plain Adam takes the stock path")
    for task in tasks:
        _check_task(task)
        n = task.master.numel()
        for t in (task.grad, task.exp_avg, task.exp_avg_sq):
            if t.numel() != n or not t.is_contiguous():
                raise RuntimeError("optfuse: Adam tensors must match the master shard")
    moment_dtype = tasks[0].exp_avg.dtype
    grad_dtype = tasks[0].grad.dtype
    for task in tasks:
        if task.exp_avg.dtype != moment_dtype or task.exp_avg_sq.dtype != moment_dtype:
            raise RuntimeError("optfuse: mixed moment dtypes")
        if task.grad.dtype != grad_dtype:
            raise RuntimeError("optfuse: mixed gradient dtypes")
        if task.model is not None and task.model.dtype != torch.bfloat16:
            raise RuntimeError("optfuse: BF16 writeback destinations only")
    key = None
    if cache is not None:
        # Every pointer and geometry word build_meta writes, so a reallocated slab never
        # reuses metadata that points at freed memory.
        key = tuple(
            (
                t.master.data_ptr(),
                t.grad.data_ptr(),
                t.exp_avg.data_ptr(),
                t.exp_avg_sq.data_ptr(),
                0 if t.model is None else t.model.data_ptr(),
                t.state.prev.data_ptr(),
                t.state.prev_q.data_ptr(),
                t.state.dist_w.data_ptr(),
                t.state.dist_w_qdq.data_ptr(),
                t.master.numel(),
                t.rows,
                t.cols,
                t.start,
                t.grouped,
                t.close,
                is_stale(t.state),
            )
            for t in tasks
        )
        hit = cache.get(key)
    else:
        hit = None
    if hit is None:
        hit = build_meta(tasks)
        if cache is not None:
            cache[key] = hit
    meta, total_tiles = hit
    load_extension().adam_deosc(
        meta,
        len(tasks),
        total_tiles,
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
        int(step),
        int(mode),
        int(bias_correction),
        float(weight_decay),
        0 if moment_dtype == torch.float32 else 1,
        0 if grad_dtype == torch.float32 else 1,
        grad_norm,
        float(max_norm),
        int(scale_rounding_mode),
        float(ratio_threshold),
        float(deosc_eps),
    )
    for task in tasks:
        # Slabs hold this step's snapshots only after a closing step.
        set_stale(task.state, not task.close)


def materialize(tasks, scale_rounding_mode):
    """Write previous / previous_qdq of stale shards (stock-equivalent values)."""
    tasks = [t for t in tasks if is_stale(t.state)]
    if not tasks:
        return
    for task in tasks:
        _check_task(task)
    meta, total_tiles = build_meta(tasks, materialize=True)
    load_extension().materialize(meta, len(tasks), total_tiles, int(scale_rounding_mode))
    for task in tasks:
        set_stale(task.state, False)


# ------------------------------------------------------------------------------------
# Megatron / Primus integration
# ------------------------------------------------------------------------------------
def _wd():
    from primus.backends.megatron.core.optimizer import weight_deosc

    return weight_deosc


def _iter_runner_shards(runner, dist_opt):
    """(key, main, model_param, start) in the order WeightDeOscRunner.run visits them."""
    for shard_group, model_group in zip(
        dist_opt.shard_fp32_from_float16_groups, dist_opt.model_float16_groups
    ):
        for main, model in zip(shard_group, model_group):
            if main is None or model is None or id(model) not in runner._eligible_ids:
                continue
            rng = dist_opt._get_model_param_range_map(model)["param"]
            if rng.end <= rng.start:
                continue
            yield runner._stable_key(dist_opt, model, rng.start, rng.end), main, model, rng.start


def _all_tasks(runner, dist_opt):
    tasks = []
    if not runner._eligible_ids:
        return tasks
    for key, main, model, start in _iter_runner_shards(runner, dist_opt):
        state = runner._state.get(key)
        if state is None:
            continue
        shape = tuple(model.shape)
        tasks.append(ShardTask(key, state, main, shape[-2], shape[-1], start, len(shape) == 3, False))
    return tasks


def materialize_runner(runner, dist_opt):
    if dist_opt is None:
        return
    tasks = [t for t in _all_tasks(runner, dist_opt) if is_stale(t.state)]
    if tasks:
        materialize(tasks, _wd()._forward_scale_rounding_mode())


def plan_step(runner, dist_opt):
    """{master data_ptr: ShardTask} when this step can be fused for every shard, else None."""
    cfg = runner.config
    if not (cfg.enable and runner._use_direct_qdq and runner._use_fusion):
        return None
    if not runner._direct_states_ready or not runner._eligible_ids:
        return None
    if runner._global_step + 1 < cfg.start_step:
        return None
    collect = bool(cfg.log_freq > 0 and (runner._period_index + 1) % cfg.log_freq == 0)
    plan = {}
    for key, main, model, start in _iter_runner_shards(runner, dist_opt):
        state = runner._state.get(key)
        if state is None or state.step < 0:
            return None  # seeding step: stock
        shape = tuple(model.shape)
        if len(shape) not in (2, 3):
            return None
        close = state.step + 1 >= cfg.period
        if close and collect:
            return None  # stock path keeps the reset count
        plan[main.data_ptr()] = ShardTask(
            key, state, main, shape[-2], shape[-1], start, len(shape) == 3, close
        )
    return plan or None


def _install() -> None:
    from transformer_engine.pytorch.optimizers import FusedAdam

    wd = _wd()
    Runner = wd.WeightDeOscRunner
    if is_patched(Runner, _PATCH_KEY):
        log_rank_0(f"[Patch:{_PATCH_KEY}] already installed; skipping.")
        return
    if not is_patched(FusedAdam, "megatron.optimizer.te_fused_adam_clip"):
        raise RuntimeError("PRIMUS_OPTFUSE requires the PRIMUS_FUSED_ADAM_CLIP Adam to be installed first")
    load_extension()

    original_init = FusedAdam.__init__
    original_step = FusedAdam.step
    original_run = Runner.run
    original_track = Runner._track_direct
    original_state_dict = Runner.state_dict

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        stock_mta = self.multi_tensor_adam
        self._primus_optfuse_link = None
        self._primus_optfuse_plan = None
        self._primus_optfuse_done = {}
        self._primus_optfuse_cache = {}
        self._primus_optfuse_unfused = False

        def multi_tensor_adam(
            chunk_size,
            noop_flag,
            tensor_lists,
            lr,
            beta1,
            beta2,
            epsilon,
            step,
            mode,
            bias_correction,
            weight_decay,
        ):
            plan = self._primus_optfuse_plan
            if plan and int(mode) != 1:
                # Plain Adam: the whole step takes the stock path (see launch_adam_deosc). Stale
                # snapshots are rebuilt from the master before Adam moves it, as when no plan is made.
                materialize_runner(*self._primus_optfuse_link)
                self._primus_optfuse_plan = plan = None
                self._primus_optfuse_unfused = True
            if not plan or len(tensor_lists) != 4:
                return stock_mta(
                    chunk_size,
                    noop_flag,
                    tensor_lists,
                    lr,
                    beta1,
                    beta2,
                    epsilon,
                    step,
                    mode,
                    bias_correction,
                    weight_decay,
                )
            if float(self._primus_grad_prescale) != 1.0:
                # Install refuses the switches that set one; the fused kernel applies none.
                raise RuntimeError(
                    "PRIMUS_OPTFUSE=1 cannot apply a gradient prescale "
                    f"({float(self._primus_grad_prescale)}); set PRIMUS_OPTFUSE=0"
                )
            fused, rest = [], []
            for i, p in enumerate(tensor_lists[1]):
                (fused if p.data_ptr() in plan else rest).append(i)
            if rest:
                stock_mta(
                    chunk_size,
                    noop_flag,
                    [[lst[i] for i in rest] for lst in tensor_lists],
                    lr,
                    beta1,
                    beta2,
                    epsilon,
                    step,
                    mode,
                    bias_correction,
                    weight_decay,
                )
            if fused:
                writeback = self._primus_bf16_writeback_by_param_ptr
                tasks = []
                for i in fused:
                    master = tensor_lists[1][i]
                    task = plan[master.data_ptr()]
                    if task.master is not master and task.master.data_ptr() != master.data_ptr():
                        raise RuntimeError("optfuse: master shard mismatch")
                    task.grad = tensor_lists[0][i]
                    task.exp_avg = tensor_lists[2][i]
                    task.exp_avg_sq = tensor_lists[3][i]
                    task.model = writeback.get(master.data_ptr())
                    tasks.append(task)
                runner, _ = self._primus_optfuse_link
                launch_adam_deosc(
                    tasks,
                    lr,
                    beta1,
                    beta2,
                    epsilon,
                    step,
                    mode,
                    bias_correction,
                    weight_decay,
                    self._primus_clip_norm,
                    self._primus_clip_max_norm,
                    wd._forward_scale_rounding_mode(),
                    runner.config.ratio_threshold,
                    runner._EPS,
                    cache=self._primus_optfuse_cache,
                )
                for task in tasks:
                    self._primus_optfuse_done[task.key] = task.close

        self.multi_tensor_adam = multi_tensor_adam

    @wraps(original_step)
    def step(self, *args, **kwargs):
        link = getattr(self, "_primus_optfuse_link", None)
        plan = None
        if link is not None:
            runner, dist_opt = link
            if self._primus_clip_norm is not None:
                plan = plan_step(runner, dist_opt)
            # Fuse only shards whose BF16 model copy the kernel writes itself: Megatron's
            # copy after the step would otherwise write bf16 of the snapped master.
            writeback = self._primus_bf16_writeback_by_param_ptr
            if plan is not None and any(ptr not in writeback for ptr in plan):
                plan = None
            if plan is None:
                # Stale snapshots are rebuilt from the master before Adam moves it.
                materialize_runner(runner, dist_opt)
        self._primus_optfuse_plan = plan
        self._primus_optfuse_done = {}
        self._primus_optfuse_unfused = False
        try:
            result = original_step(self, *args, **kwargs)
        finally:
            self._primus_optfuse_plan = None
            if link is not None:
                link[0]._primus_optfuse_done = self._primus_optfuse_done
        if (
            plan is not None
            and not self._primus_optfuse_unfused
            and len(self._primus_optfuse_done) != len(plan)
        ):
            raise RuntimeError(
                f"optfuse: {len(plan) - len(self._primus_optfuse_done)} planned deosc "
                "shards were not in the Adam tensor lists"
            )
        return result

    @wraps(original_run)
    def run(self, dist_opt):
        dist_opt.optimizer._primus_optfuse_link = (self, dist_opt)
        self._primus_optfuse_dist_opt = dist_opt
        try:
            result = original_run(self, dist_opt)
        except BaseException:
            self._primus_optfuse_done = {}
            raise
        done = self._primus_optfuse_done
        self._primus_optfuse_done = {}
        if done:
            raise RuntimeError(f"optfuse: {len(done)} fused deosc shards were not tracked")
        return result

    @wraps(original_track)
    def track_direct(self, key, main, shape, start, collect_reset_count):
        done = self._primus_optfuse_done
        if done and key in done:
            close = done.pop(key)
            state = self._state[key]
            state.step = 0 if close else state.step + 1
            return None, main.numel(), close
        if is_stale(self._state[key]):
            # step() materializes every stale shard before Adam on any step it does not fuse,
            # so this cannot happen; rebuilding here would read the already-updated master.
            raise RuntimeError(f"optfuse: deosc snapshots of {key} are stale at the stock tracker")
        return original_track(self, key, main, shape, start, collect_reset_count)

    @wraps(original_state_dict)
    def state_dict(self):
        materialize_runner(self, self._primus_optfuse_dist_opt)
        return original_state_dict(self)

    original_load_state_dict = Runner.load_state_dict

    @wraps(original_load_state_dict)
    def load_state_dict(self, sd):
        if sd:
            # The loaded snapshots replace this runner's states wholesale, in new slabs.
            for state in self._state.values():
                set_stale(state, False)
            if self._primus_optfuse_dist_opt is not None:
                self._primus_optfuse_dist_opt.optimizer._primus_optfuse_cache.clear()
        return original_load_state_dict(self, sd)

    FusedAdam.__init__ = init
    FusedAdam.step = step
    Runner.run = run
    Runner._track_direct = track_direct
    Runner.state_dict = state_dict
    Runner.load_state_dict = load_state_dict
    # Set per runner by run() and FusedAdam.step(); None until the first step.
    Runner._primus_optfuse_done = None
    Runner._primus_optfuse_dist_opt = None
    mark_patched(Runner, _PATCH_KEY)

    # Anything that rewrites the FP32 masters outside the step must see
    # materialized snapshots first (stock deosc state is relative to them).
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    def _materialize_before(name):
        original = getattr(DistributedOptimizer, name)

        @wraps(original)
        def wrapped(self, *args, **kwargs):
            runner = getattr(self, "_primus_weight_deosc_runner", None)
            if runner is not None:
                materialize_runner(runner, self)
                # Reloads can reallocate the slabs the cached metadata points at.
                self.optimizer._primus_optfuse_cache.clear()
            return original(self, *args, **kwargs)

        setattr(DistributedOptimizer, name, wrapped)

    for name in (
        "load_state_dict",
        "load_parameter_state",
        "load_parameter_state_from_dp_zero",
        "reload_model_params",
    ):
        _materialize_before(name)

    log_rank_0(
        f"[Patch:{_PATCH_KEY}] enabled: Adam + BF16 writeback + MXFP4 weight de-oscillation "
        "run as one pass over each de-oscillated master shard (deosc snapshots recomputed)"
    )


@register_patch(
    _PATCH_KEY,
    backend="megatron",
    phase="before_train",
    description="Fuse Adam, BF16 writeback and MXFP4 weight de-oscillation into one pass",
    priority=95,  # after te_fused_adam_clip (39) and weight_deosc (50)
    condition=lambda ctx: enabled(),
)
def patch_optfuse(ctx: PatchContext) -> None:
    if os.environ.get("PRIMUS_FUSED_ADAM_CLIP", "0") != "1":
        raise RuntimeError("PRIMUS_OPTFUSE=1 requires PRIMUS_FUSED_ADAM_CLIP=1")
    if os.environ.get("PRIMUS_FUSED_ADAM_BF16_WRITEBACK", "0") != "1":
        raise RuntimeError("PRIMUS_OPTFUSE=1 requires PRIMUS_FUSED_ADAM_BF16_WRITEBACK=1")
    for name in ("PRIMUS_FUSED_ADAM_EXPERT_GRAD_SCALE", "PRIMUS_FUSED_ADAM_TOKEN_GRAD_SCALE"):
        if os.environ.get(name, "0") == "1":
            raise RuntimeError(
                f"PRIMUS_OPTFUSE=1 does not support {name}=1 (its kernel applies no gradient prescale)"
            )
    if gfx_arch() != "gfx950":
        raise RuntimeError(f"PRIMUS_OPTFUSE=1 requires gfx950, got {gfx_arch() or 'no GPU'!r}")
    args = get_args(ctx)
    for name in ("fp4", "weight_deosc", "weight_deosc_fusion", "weight_deosc_direct_qdq"):
        if not getattr(args, name, False):
            raise RuntimeError(f"PRIMUS_OPTFUSE=1 requires {name}: true")
    if int(getattr(args, "optimizer_head_first", 0) or 0) > 0:
        raise RuntimeError(
            "PRIMUS_OPTFUSE=1 does not support optimizer_head_first (it steps Adam in two halves; "
            "set optimizer_head_first: 0)"
        )
    if not is_primus_turbo_can_patch(ctx):
        raise RuntimeError(
            "PRIMUS_OPTFUSE=1 requires the Primus-Turbo patches (its de-oscillation operators)"
        )
    _install()
