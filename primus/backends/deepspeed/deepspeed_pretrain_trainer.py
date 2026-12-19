###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""DeepSpeedPretrainTrainer: HF causal-LM pre-training on the DeepSpeed engine.

Parallelism is data parallel with ZeRO stage 0-3 (``zero_stage``), plus optional
expert parallelism through DeepSpeed AutoEP (``autoep_enabled``,
``expert_parallel_size``).
Iteration logs use the Megatron backend's line format so the same tooling
(log parsers, benchmark scripts) works for both backends:

  iteration  N/ T | consumed samples: ... | elapsed time per iteration (ms): inst/avg |
  compute per GPU (TFLOP/s/GPU): inst (avg A)  | tokens/s/GPU inst/harmonic mean: inst/hm | ...

Averages skip the first ``log_avg_skip_iterations`` iterations (warm-up),
like the Megatron backend's ``log_avg_skip_iterations``.
"""

from __future__ import annotations

import time
from typing import Any, List, Optional

from primus.core.trainer.base_trainer import BaseTrainer
from primus.core.utils.module_utils import log_rank_0


def _plain(obj: Any) -> Any:
    """Recursively turn SimpleNamespace/dict trees into plain dicts.

    The runtime may hand nested backend args back as SimpleNamespace (e.g. after
    patch phases / param merging); AutoConfig and deepspeed.initialize need dicts.
    """
    from types import SimpleNamespace

    if isinstance(obj, SimpleNamespace):
        obj = vars(obj)
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_plain(v) for v in obj)
    return obj


def _force_even_routing_hook(_mod, _inp, out):
    """AutoEP router output (top_scores[T,K], selected_experts[T,K], num_tokens_per_expert[E]) ->
    Primus "even" routing: slot[t, k] = (t*K + k) % E, top-k magnitudes carried over in descending order."""
    import torch

    top_scores, selected, counts = out[0], out[1], out[2]
    T, K = selected.shape
    E = counts.numel()
    slot = (torch.arange(T * K, device=selected.device).view(T, K) % E).to(selected.dtype)
    vals, _ = torch.sort(top_scores, dim=1, descending=True)
    new_counts = torch.bincount(slot.reshape(-1).long(), minlength=E).to(counts.dtype)
    return (vals, slot, new_counts)  # AutoEP's router returns a plain tuple


def prepare_replay(d: dict, n_micro: int, mbs: int, seq: int, eod: int, vocab: int, source: str = "replay"):
    """Megatron batch dump (``megatron.dump_batches``) -> (input_ids, shift_labels) int64 [n, mbs, seq].

    Positions Megatron excludes from the loss get label -100. With ``eod_mask_loss`` that is every
    position whose *input* token is EOD. Dumps that also recorded Megatron's ``loss_mask`` are checked
    against that rule, so a replay never silently trains on different targets. Returns
    ``(x, y, loss_mask_checked)``.
    """
    import torch

    x, y = d["input_ids"], d["labels"]
    if y is None:
        raise ValueError(f"{source}: no labels recorded")
    if x.shape[0] < n_micro or tuple(x.shape[1:]) != (mbs, seq):
        raise ValueError(f"{source}: have {tuple(x.shape)}, need >= {n_micro} micro-batches of [{mbs}, {seq}]")
    x = x[:n_micro].to(torch.int64)
    y = y[:n_micro].to(torch.int64)
    ignore = x == eod
    mask = d.get("loss_mask")
    if mask is not None:
        mask = mask[:n_micro]
        if tuple(mask.shape) != tuple(x.shape):
            raise ValueError(f"{source}: loss_mask shape {tuple(mask.shape)} != input_ids {tuple(x.shape)}")
        diff = (mask == 0) != ignore
        if bool(diff.any()):
            k = int(diff.nonzero()[0, 0])
            raise ValueError(
                f"{source}: Megatron loss_mask differs from the EOD rule (input == {eod}) at "
                f"{int(diff.sum())} positions (first in micro-batch {k}); the replay would train on "
                "different targets"
            )
    y = y.masked_fill(ignore, -100)
    if int(x.max()) >= vocab:
        raise ValueError(f"replay token id {int(x.max())} >= model vocab_size {vocab}")
    return x, y, mask is not None


class _RandomSTE:
    """Megatron ``RandomSTE`` semantics: forward returns the given random logits exactly
    (fp32), backward passes the gradient straight through to the real logits."""

    _fn = None

    @classmethod
    def apply(cls, logits, random_logits):
        if cls._fn is None:
            import torch

            class _Fn(torch.autograd.Function):
                @staticmethod
                def forward(ctx, x, r):
                    ctx.x_dtype = x.dtype
                    return r.clone()

                @staticmethod
                def backward(ctx, g):
                    return g.to(ctx.x_dtype), None

            cls._fn = _Fn
        return cls._fn.apply(logits, random_logits)


class DeepSpeedPretrainTrainer(BaseTrainer):
    def __init__(self, backend_args: Any = None, **kwargs):
        super().__init__(backend_args=backend_args, **kwargs)
        self.engine = None
        self.hf_config = None
        self.device = None
        self._flops_per_iter: float = 0.0

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    def setup(self):
        args = self.backend_args
        log_rank_0(
            f"[DeepSpeedPretrainTrainer] world_size={self.world_size} zero_stage={args.zero_stage} "
            f"mbs={args.micro_batch_size} gbs={args.global_batch_size} "
            f"grad_accum={args.gradient_accumulation_steps} seq={args.seq_length}"
        )

    def init(self):
        import deepspeed
        import torch

        from primus.backends.deepspeed.argument_builder import lr_at_step
        from primus.backends.deepspeed.model_builder import (
            build_hf_config,
            build_hf_model,
            count_parameters,
            hf_checkpoint_revision,
            num_floating_point_operations,
            weight_decay_param_groups,
        )

        args = self.backend_args
        args.ds_config = _plain(args.ds_config)
        if getattr(args, "hf_config", None) is not None:
            args.hf_config = _plain(args.hf_config)
        torch.cuda.set_device(self.local_rank)
        self.device = torch.device("cuda", self.local_rank)
        deepspeed.init_distributed(dist_backend="nccl")

        # Same seed on every rank -> identical initial weights (ZeRO-0/1/2 also
        # broadcast from rank 0). Data seeds are offset per rank in train().
        torch.manual_seed(int(args.seed))
        torch.cuda.manual_seed(int(args.seed))

        self.hf_config = build_hf_config(args)
        counts = count_parameters(self.hf_config)
        log_rank_0(
            f"[DeepSpeedPretrainTrainer] model={type(self.hf_config).__name__} "
            f"params total={counts['total_b']:.2f}B active={counts['active_b']:.2f}B "
            f"attn={args.attn_implementation} experts={getattr(args, 'experts_implementation', None)}"
        )
        if getattr(args, "hf_model_name_or_path", None):
            log_rank_0(
                f"[DeepSpeedPretrainTrainer] hf checkpoint {args.hf_model_name_or_path} "
                f"revision={hf_checkpoint_revision(args.hf_model_name_or_path) or 'unknown'} "
                f"load_weights={bool(getattr(args, 'hf_load_pretrained_weights', False))}"
            )

        t0 = time.time()
        model = build_hf_model(self.hf_config, args, self.device, args.ds_config)
        log_rank_0(f"[DeepSpeedPretrainTrainer] model built in {time.time() - t0:.1f}s")

        param_groups = weight_decay_param_groups(model, args.weight_decay)
        optimizer = None
        if args.optimizer_impl == "torch":
            optimizer = torch.optim.AdamW(
                param_groups,
                lr=float(args.lr),
                betas=(float(args.adam_beta1), float(args.adam_beta2)),
                eps=float(args.adam_eps),
                fused=True,
            )

        def _lr_lambda(step: int) -> float:
            # LambdaLR multiplies the optimizer's base lr (= args.lr).
            return lr_at_step(step, args) / float(args.lr)

        def _scheduler(opt):
            return torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

        t0 = time.time()
        self.engine, _, _, _ = deepspeed.initialize(
            model=model,
            model_parameters=param_groups,
            optimizer=optimizer,
            lr_scheduler=_scheduler,
            config=args.ds_config,
        )
        if args.autoep_enabled:
            n_ep = sum(1 for m in self.engine.module.modules() if type(m).__name__ == "AutoEPMoELayer")
            if n_ep == 0:
                raise RuntimeError("[DeepSpeedPretrainTrainer] AutoEP enabled but no MoE layer was replaced")
            log_rank_0(
                f"[DeepSpeedPretrainTrainer] AutoEP: replaced {n_ep} MoE layers, "
                f"ep_size={args.expert_parallel_size}, config={args.ds_config['expert_parallel']}"
            )
            if getattr(args, "autoep_turbo_deepep", False):
                from primus.backends.deepspeed.turbo_moe import enable_turbo_moe

                n = enable_turbo_moe(
                    self.engine.module,
                    num_cu=int(args.turbo_deepep_num_cu),
                    grouped_gemm=bool(args.autoep_turbo_grouped_gemm),
                    grouped_gemm_impl=getattr(args, "autoep_grouped_gemm_impl", "turbo"),
                )
                log_rank_0(
                    f"[DeepSpeedPretrainTrainer] AutoEP: Primus-Turbo DeepEP dispatch/combine on {n} layers "
                    f"(num_cu={args.turbo_deepep_num_cu}, grouped GEMM={bool(args.autoep_turbo_grouped_gemm)}, "
                    f"impl={getattr(args, 'autoep_grouped_gemm_impl', 'turbo')})"
                )
            if getattr(args, "autoep_compile_non_moe", False):
                t1 = time.time()
                self.engine.compile()
                log_rank_0(f"[DeepSpeedPretrainTrainer] AutoEP regional torch.compile set up in {time.time() - t1:.1f}s")
        self._setup_benchmark_hooks(args)
        log_rank_0(
            f"[DeepSpeedPretrainTrainer] deepspeed {deepspeed.__version__} engine ready in "
            f"{time.time() - t0:.1f}s (optimizer={type(self.engine.optimizer).__name__})"
        )

        self._flops_per_iter = num_floating_point_operations(
            self.hf_config, int(args.global_batch_size), int(args.seq_length)
        )

    def train(self):
        if self.engine is None:
            raise RuntimeError("init() must be called before train()")
        import torch
        import torch.distributed as dist

        args = self.backend_args
        engine = self.engine
        mbs, seq = int(args.micro_batch_size), int(args.seq_length)
        gbs, gas = int(args.global_batch_size), int(args.gradient_accumulation_steps)
        vocab = int(self.hf_config.vocab_size)
        train_iters = int(args.train_iters)
        skip = int(args.log_avg_skip_iterations)
        log_interval = max(1, int(args.log_interval))

        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(args.seed) + 1000 * self.rank)

        tokens_per_gpu_iter = gbs * seq / self.world_size
        flops_per_gpu_iter = self._flops_per_iter / self.world_size
        iter_times: List[float] = []
        replay = None
        if getattr(args, "mock_data_replay_dir", None):
            replay = self._load_replay(args, train_iters * gas, mbs, seq)
        stats = getattr(self, "_routing_stats", None)
        te_ce = None
        if getattr(args, "loss_impl", "hf") == "te_fused":
            from transformer_engine.pytorch.cross_entropy import parallel_cross_entropy as te_ce

            log_rank_0("[DeepSpeedPretrainTrainer] loss: Transformer Engine fused cross-entropy (bf16 logits, in-place grad)")

        engine.train()
        torch.cuda.synchronize()
        log_rank_0(f"[DeepSpeedPretrainTrainer] training for {train_iters} iterations")

        prof = self._make_profiler(args)
        prof_start, prof_end = int(args.profile_step_start), int(args.profile_step_end)

        for it in range(1, train_iters + 1):
            if prof is not None and it == prof_start:
                prof.start()
            t_start = time.time()
            loss_sum = torch.zeros((), device=self.device, dtype=torch.float32)
            for mi in range(gas):
                if replay is not None:
                    # Exact Megatron micro-batch; labels already shifted (Megatron convention).
                    k = (it - 1) * gas + mi
                    input_ids, shift_labels = replay[0][k], replay[1][k]
                else:
                    # Mock data: uniform random tokens; next-token targets, last position ignored.
                    input_ids = torch.randint(0, vocab, (mbs, seq), device=self.device, generator=gen)
                    shift_labels = torch.nn.functional.pad(input_ids[:, 1:], (0, 1), value=-100)
                if te_ce is not None:
                    # Megatron cross_entropy_fusion_impl "te": fused CE on bf16 logits, fp32 math,
                    # gradient written in place (no fp32 logits copy).
                    logits = engine(input_ids=input_ids).logits
                    loss = te_ce(logits, shift_labels, reduce_loss=True, ignore_idx=-100, overwrite_input=True).reshape(())
                    del logits
                else:
                    loss = engine(input_ids=input_ids, labels=shift_labels, shift_labels=shift_labels).loss
                engine.backward(loss)
                engine.step()
                loss_sum += loss.detach().float()
            if stats is not None:
                stats.step_end()
            torch.cuda.synchronize()
            dt = time.time() - t_start

            if prof is not None and it == prof_end - 1:
                prof.stop()
                self._report_profile(prof, args)
                prof = None

            if it > skip:
                iter_times.append(dt)

            if it % log_interval == 0 or it == train_iters:
                loss = loss_sum / gas
                dist.all_reduce(loss, op=dist.ReduceOp.AVG)
                avg_dt = sum(iter_times) / len(iter_times) if iter_times else dt
                grad_norm = engine.get_global_grad_norm()
                grad_norm = float(grad_norm) if grad_norm is not None else float("nan")
                lr = engine.get_lr()[0]
                self._log_iteration(
                    it, train_iters, gbs, dt, avg_dt, tokens_per_gpu_iter, flops_per_gpu_iter,
                    lr, loss.item(), grad_norm,
                )

        if stats is not None:
            stats.flush()
        if prof is not None:  # train_iters < profile_step_end
            prof.stop()
            self._report_profile(prof, args)
        log_rank_0("[DeepSpeedPretrainTrainer] training finished")

    # ------------------------------------------------------------------ #
    # benchmark controls (like-for-like comparison with the Megatron backend)
    # ------------------------------------------------------------------ #
    def _setup_benchmark_hooks(self, args: Any) -> None:
        """Forced uniform routing and routing-balance stats on the AutoEP routers (opt-in)."""
        import torch

        self._routing_stats = None
        force = bool(getattr(args, "moe_router_force_load_balancing", False))
        stats_on = bool(getattr(args, "moe_routing_stats", False))
        if not (force or stats_on):
            return
        layers = [(n, m) for n, m in self.engine.module.named_modules() if type(m).__name__ == "AutoEPMoELayer"]
        if not layers:
            raise RuntimeError("[DeepSpeedPretrainTrainer] routing controls need AutoEP layers; none found")

        if force:
            # Megatron RandomSTE: forward = N(0,1) fp32 logits (rank-specific stream), backward = identity.
            # With moe_router_force_bias_dir, Megatron's per-layer shared bias (RandomSTEShared, cached
            # when moe_router_force_biased < 0) is added on top: same skewed routing distribution as the
            # Megatron run that dumped it. The router upcasts the gate output to fp32 right after the gate,
            # so returning fp32 keeps the draws exact (no bf16 ties at the top-k boundary).
            import re

            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(args.seed) + 7919 * (self.rank + 1))
            biases = self._load_router_biases(args)

            def _make_random_logits(bias):
                def _random_logits(_mod, _inp, out):
                    r = torch.randn(out.shape, generator=gen, device=out.device, dtype=torch.float32)
                    if bias is not None:
                        r = r + bias
                    return _RandomSTE.apply(out, r)

                return _random_logits

            for name, layer in layers:
                bias = None
                if biases is not None:
                    m = re.search(r"layers\.(\d+)\.", name + ".")
                    if m is None:
                        raise RuntimeError(f"cannot derive layer index from AutoEP module name {name!r}")
                    layer_number = int(m.group(1)) + 1  # Megatron layer_number is 1-based
                    if layer_number not in biases:
                        raise RuntimeError(f"no Megatron router bias for layer_number {layer_number}")
                    bias = biases[layer_number].to(self.device, torch.float32)
                layer.router.gate.register_forward_hook(_make_random_logits(bias))
            kind = "biased (Megatron per-layer bias)" if biases is not None else "uniform"
            if getattr(args, "moe_router_force_load_balancing_type", "uniform") == "even":
                # Primus Megatron "even" (PrimusTopKRouter._force_even_routing): after the random-logit
                # routing, token t's k-th slot goes to expert (t*topk + k) % E -- topk consecutive experts,
                # i.e. all on one EP rank -- carrying the real top-k score magnitudes (descending) so the
                # router still receives gradients.
                for _, layer in layers:
                    layer.router.register_forward_hook(_force_even_routing_hook)
                kind = "even (Primus round-robin, all top-k experts on one EP rank)"
            log_rank_0(f"[DeepSpeedPretrainTrainer] forced {kind} routing (random fp32 logits + STE) on {len(layers)} layers")

        if stats_on:
            from primus.core.utils.moe_routing_stats import MoERoutingStats

            stats = MoERoutingStats(
                num_experts=int(layers[0][1].num_experts),
                ep_size=int(args.expert_parallel_size),
                log_fn=log_rank_0,
            )

            def _make_hook(name):
                def _record(mod, _inp, out):
                    if mod.training:
                        # RouterOutput(top_scores, selected_experts, num_tokens_per_expert[E_global]),
                        # counts over this rank's tokens.
                        stats.record(name, out[2])

                return _record

            for name, layer in layers:
                layer.router.register_forward_hook(_make_hook(name))
            self._routing_stats = stats
            log_rank_0(f"[DeepSpeedPretrainTrainer] routing balance stats on {len(layers)} layers")

    def _load_router_biases(self, args: Any):
        """Megatron RandomSTEShared per-layer biases {layer_number: tensor[E]} dumped by the Megatron patch."""
        import os

        import torch

        d = getattr(args, "moe_router_force_bias_dir", None)
        if not d:
            return None
        biases = torch.load(os.path.join(d, "rank0.pt"), map_location="cpu")
        if not biases:
            raise ValueError(f"{d}/rank0.pt has no router biases")
        log_rank_0(f"[DeepSpeedPretrainTrainer] loaded Megatron router biases for {len(biases)} layers from {d} "
                   f"(std {float(torch.stack(list(biases.values())).float().std()):.3f})")
        return {int(k): v for k, v in biases.items()}

    def _load_replay(self, args: Any, n_micro: int, mbs: int, seq: int):
        """Exact Megatron micro-batches for this rank: (input_ids, shift_labels) on the GPU, [n, mbs, seq]."""
        import os

        import torch

        path = os.path.join(args.mock_data_replay_dir, f"rank{self.rank}.pt")
        x, y, checked = prepare_replay(
            torch.load(path, map_location="cpu"), n_micro, mbs, seq,
            eod=int(args.mock_data_eod_token), vocab=int(self.hf_config.vocab_size), source=path,
        )
        log_rank_0(
            f"[DeepSpeedPretrainTrainer] replaying {n_micro} Megatron micro-batches per rank from "
            f"{args.mock_data_replay_dir} (loss mask: "
            f"{'matches the recorded Megatron loss_mask' if checked else 'EOD rule; no loss_mask recorded'})"
        )
        return x.to(self.device), y.to(self.device)

    # ------------------------------------------------------------------ #
    # profiling (Megatron names: profile, profile_step_start/end, profile_ranks)
    # ------------------------------------------------------------------ #
    def _profile_dir(self, args: Any) -> str:
        import os

        return getattr(args, "profile_dir", None) or os.path.join(
            os.environ.get("PRIMUS_WORKSPACE", "./output"), "profile"
        )

    def _make_profiler(self, args: Any):
        """torch.profiler over iterations [profile_step_start, profile_step_end) on profile_ranks."""
        if not getattr(args, "profile", False) or self.rank not in list(args.profile_ranks):
            return None
        import torch

        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        return torch.profiler.profile(activities=acts, record_shapes=bool(args.profile_record_shapes))

    def _report_profile(self, prof: Any, args: Any) -> None:
        import os

        out = self._profile_dir(args)
        os.makedirs(out, exist_ok=True)
        trace = os.path.join(out, f"trace_rank{self.rank}_iter{args.profile_step_start}-{args.profile_step_end - 1}.json")
        prof.export_chrome_trace(trace)
        table = prof.key_averages().table(sort_by="self_device_time_total", row_limit=int(args.profile_table_rows))
        with open(os.path.join(out, f"kernels_rank{self.rank}.txt"), "w") as f:
            f.write(table)
        print(f"[DeepSpeedPretrainTrainer] rank {self.rank} profile -> {trace}\n{table}", flush=True)

    def cleanup(self, on_error: bool = False):
        self.engine = None

    # ------------------------------------------------------------------ #
    # logging
    # ------------------------------------------------------------------ #
    def _log_iteration(
        self,
        it: int,
        total: int,
        gbs: int,
        dt: float,
        avg_dt: float,
        tokens_per_gpu_iter: float,
        flops_per_gpu_iter: float,
        lr: float,
        loss: float,
        grad_norm: float,
    ):
        import torch

        free, total_mem = torch.cuda.mem_get_info(self.device)
        used = total_mem - free
        max_alloc = torch.cuda.max_memory_allocated(self.device)
        gb = 1024**3
        line = (
            f"iteration {it:8d}/{total:8d} | consumed samples: {it * gbs:12d} | "
            f"elapsed time per iteration (ms): {dt * 1000:.1f}/{avg_dt * 1000:.1f} | "
            f"compute per GPU (TFLOP/s/GPU): {flops_per_gpu_iter / dt / 1e12:.1f} "
            f"(avg {flops_per_gpu_iter / avg_dt / 1e12:.1f})  | "
            f"tokens/s/GPU inst/harmonic mean: {tokens_per_gpu_iter / dt:.1f}/{tokens_per_gpu_iter / avg_dt:.1f} | "
            f"learning rate: {lr:.6E} | global batch size: {gbs:5d} | lm loss: {loss:.6E} | "
            f"grad norm: {grad_norm:.3f} | "
            f"mem usage/free/total/usage_ratio: {used / gb:.2f}GB/{free / gb:.2f}GB/{total_mem / gb:.2f}GB/"
            f"{100 * used / total_mem:.2f}% | max allocated: {max_alloc / gb:.2f}GB"
        )
        log_rank_0(line)

    # ------------------------------------------------------------------ #
    @property
    def flops_per_iteration(self) -> Optional[float]:
        return self._flops_per_iter or None
