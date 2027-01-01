###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Validation pass and warm-up of the MLPerf Flux run.

``evaluate`` runs the objective in eval mode (t = timestep_id / 8) over a validation source that it rewinds first, so
the same source serves every evaluation. The source is never a state provider: its position means nothing between
evaluations and restoring a mid-evaluation position would skip samples. Every data-parallel rank reads its own slice;
the loss sum and the sample count are all-reduced together in one packed fp64 tensor (one collective, one host read per evaluation; the sums were two fp32 all-reduces before) and the count must equal ``expected_samples`` exactly.

Noise of an evaluation comes from its own generator, seeded from ``(seed, dp_rank, evaluation index)``: it differs from
one evaluation to the next, is reproducible, and never advances the training generator (native draws it from the
global RNG, which an evaluation therefore shifts).

``warmup`` runs the training and evaluation steps once (kernels, compile caches, allocator) on synthetic batches (it
reads no sample of either dataset: the clock starts before any part of the system touches the data) and **undoes** them: gradients are dropped without an optimizer step, so weights, optimizer state and
the LR schedule are untouched by construction, and the global RNGs are restored.

With ``precompile`` (``TrainerLoop.precompile_scope``) the passes run once more inside the scope when a callback puts the model in the forward of
later steps (the A6W4 -> FP8 switch: its FP8 forward and gather payloads), so the compiled graphs and kernels of those steps are built here, before the
clock starts, and the switch step does not stall on them; the scope puts the model back when the second pass ends. The second pass trains at
least twice when it trains at all: with delayed FP8 scales a compiled block has two FP8 training graphs (the first forward after a reset and every later
one, after the first recipe step, which ``after_train_step`` takes), so one training step would leave the second to be compiled in the timed run.
"""

from __future__ import annotations

import random
from typing import Any, Callable, Mapping, Optional

import numpy as np
import torch

from primus.backends.diffusion.diffusers.engine import objective_loss

_EVAL_SEED_TAG = 0x45564C  # "EVL"


def eval_generator(seed: int, dp_rank: int, index: int) -> torch.Generator:
    """The generator of the ``index``-th evaluation of data-parallel rank ``dp_rank``."""
    words = np.random.SeedSequence([int(seed) & ((1 << 63) - 1), int(dp_rank), int(index), _EVAL_SEED_TAG])
    return torch.Generator().manual_seed(int(words.generate_state(1, dtype=np.uint64)[0] % (1 << 63)))


def evaluate(
    engine: Any,
    objective: Any,
    source: Any,
    *,
    expected_samples: int,
    generator: Optional[torch.Generator] = None,
    after_batch: Optional[Callable[[], None]] = None,
) -> float:
    """The mean validation loss over every sample of ``source`` (all ranks), checked against ``expected_samples``.

    ``after_batch`` is called with no argument after each batch's forward, before the next batch's: the hook of a callback whose state
    advances per evaluation batch (the delayed quantization scales of the A6W4 forward switch, which step after each batch as the
    native evaluation's do). It never sees a loss and adds no collective."""
    device = engine.config.device
    # [sum of loss x samples, samples] in fp64: one all-reduce and one host read for the whole evaluation
    acc = torch.zeros(2, device=device, dtype=torch.float64)
    local: list = []

    def loss_fn(outputs, batch):
        res = objective.compute_loss(outputs.model, batch, generator=generator)
        local.append(res.loss.detach().float())
        return res.loss, res.metrics

    source.rewind()
    try:
        for batch in source:
            n = int(batch["mean"].shape[0])
            local.clear()
            # the loss is captured above: the engine's per-batch data-parallel mean (a host read and an all-reduce per
            # batch) is not needed
            engine.infer_batch(batch, loss_fn, reduce_loss=False)
            acc[0] += local[0].to(device=device, dtype=torch.float64) * float(n)
            acc[1] += float(n)
            if after_batch is not None:
                after_batch()
    finally:
        source.close()
    group = engine.get_data_parallel_group()
    if group is not None:
        torch.distributed.all_reduce(acc, group=group)
    total, count = acc.tolist()
    samples = int(count)
    if samples <= 0:
        raise RuntimeError("Validation did not consume any samples.")
    if samples != expected_samples:
        raise RuntimeError(f"MLPerf FLUX validation consumed {samples} samples; expected {expected_samples}.")
    return total / count


def synthetic_batch(
    model: Any, n: int, *, text_len: int, latent_size: int, seed: int = 0
) -> Mapping[str, Any]:
    """A batch of ``n`` random samples in the layout of the ``flux_precomputed`` source, built from the model config
    alone (no dataset is touched: the MLPerf clock starts before any part of the system reads the data).

    ``mean`` / ``logvar`` ``[n, in_channels / 4, latent_size, latent_size]``, T5 ``[n, text_len, joint_attention_dim]``,
    CLIP ``[n, pooled_projection_dim]``, ``timestep`` ids cycling through 0..7; all bfloat16 like the source.
    """
    c = model.config
    g = torch.Generator().manual_seed(seed)

    def f(*shape):
        return torch.randn(*shape, generator=g).to(torch.bfloat16)

    ch = c.in_channels // 4
    raw = {
        "t5_encodings": f(n, text_len, c.joint_attention_dim),
        "clip_encodings": f(n, c.pooled_projection_dim),
        "mean": f(n, ch, latent_size, latent_size),
        "logvar": f(n, ch, latent_size, latent_size) * 0.5,
    }
    latents, conditioning = model.conditioning_adapter().adapt(raw)
    return {
        "requires_posterior_sampling": True,
        "latents": latents,
        "conditioning": conditioning,
        "mean": raw["mean"],
        "logvar": raw["logvar"],
        "timestep": torch.arange(n) % 8,
    }


def warmup(
    engine: Any,
    objective: Any,
    *,
    train_batch_size: int,
    eval_batch_size: int,
    train_steps: int,
    val_steps: int,
    eval_tail: int = 0,
    text_len: int = 256,
    latent_size: int = 32,
    precompile: Optional[Callable[[], Any]] = None,
    after_train_step: Optional[Callable[[], None]] = None,
) -> None:
    """``train_steps`` forward/backward passes (+ the gradient-norm clip, as native) at ``train_batch_size``,
    ``val_steps`` evaluation forwards at ``eval_batch_size`` plus one at ``eval_tail`` samples (a different last-batch
    shape), all on synthetic batches; nothing is kept. ``precompile``: a context manager factory that yields whether the model
    is in the forward of later steps (see the module docstring); the passes then run again inside it, with at least two training
    steps when ``train_steps`` is not 0. ``after_train_step`` is called with no argument after each training step of that second
    pass, where an optimizer step would have run (the hook of a callback that advances state per step, here the FP8 scaling recipe).
    """
    if not (train_steps or val_steps):
        return
    py_state, cpu_state = random.getstate(), torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    gen = torch.Generator().manual_seed(0)
    loss_fn = objective_loss(objective, gen)
    model = engine.module

    def make(n):
        return synthetic_batch(model, n, text_len=text_len, latent_size=latent_size)

    params = [p for g in engine.optimizer.param_groups for p in g["params"]]
    max_norm = engine.config.max_grad_norm if engine.config.max_grad_norm is not None else float("inf")

    def passes(n_train: int, after_step: Optional[Callable[[], None]] = None) -> None:
        with engine.train_mode():
            train_batch = make(train_batch_size) if n_train else None
            for _ in range(n_train):
                engine.optimizer_zero_grad()
                engine.forward_backward_batch(train_batch, loss_fn)
                torch.nn.utils.clip_grad_norm_(params, max_norm)
                if after_step is not None:
                    after_step()
        if val_steps:
            batch = make(eval_batch_size)
            for _ in range(val_steps):
                engine.infer_batch(batch, loss_fn)
            if eval_tail and eval_tail != eval_batch_size:
                engine.infer_batch(make(eval_tail), loss_fn)

    try:
        passes(train_steps)
        if precompile is not None:
            with precompile() as switched:
                if switched:
                    # delayed FP8 scales: Turbo passes the readiness of each operand as Python bools, so a compiled block guards on them and
                    # has two FP8 training graphs (the first forward after a reset, every later one); two forwards with a recipe step
                    # between them build both
                    passes(max(train_steps, 2) if train_steps else 0, after_train_step)
        for module in model.modules():
            reset = getattr(module, "reset_fp8_meta_tensors", None)
            if callable(reset):
                reset()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    finally:
        engine.optimizer_zero_grad()
        random.setstate(py_state)
        torch.random.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        # the RNG states are put back, and so is an objective's early draw (``noise_ahead``): the warm-up drew it from
        # the generator above, which the run never uses, so it would only be dropped at the first real step and counted
        reset = getattr(objective, "reset_noise_ahead", None)
        if callable(reset):
            reset()
