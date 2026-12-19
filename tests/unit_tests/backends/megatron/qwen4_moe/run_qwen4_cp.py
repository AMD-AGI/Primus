#!/usr/bin/env python3
###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Qwen4-MoE full model, packed THD: context parallelism and dynamic batching acceptance.

Every rank first runs the whole packed batch with CP switched off (the CP=1 reference), then
the same batch as ``micro_batch_size=1`` (one sequence per forward, gradients accumulated: the
fixed-batch baseline dynamic batching must match), then its contiguous all-gather CP shard
(``--allgather-cp`` layout, trailing pad segment, gradients summed over CP as DDP does).

    torchrun --nproc_per_node=4 run_qwen4_cp.py --mode tiny
    torchrun --nproc_per_node=4 run_qwen4_cp.py --mode ckpt --hf /path/Qwen4-35B-A3B --layers 4 --tokens 32768

Acceptance: CP vs CP=1 grad norm within 2%, and log-prob mean |diff| <= 0.01 (tiny) or <= the
same run's packed-vs-micro-batch-1 log-prob mean |diff| (ckpt: real bf16 weights put the run-to-run
floor near 0.01, so CP is held to the packing noise instead); packed vs micro-batch 1 loss and grad
norm within 1%. Prints one ``QWEN4_CP_RESULT {json}`` line on rank 0.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

LOGPROB_TOL = 0.01
CP_GRAD_TOL = 0.02
BATCHING_TOL = 0.01

_CP_MODULES = (
    "primus.backends.megatron.core.transformer.qwen4_moe.attention",
    "primus.backends.megatron.core.transformer.qwen4_moe.gdn",
    "primus.backends.megatron.core.transformer.qwen4_moe.ple",
    "primus.backends.megatron.core.models.qwen4_moe.qwen4_moe_block",
)


@contextlib.contextmanager
def cp_disabled():
    """Run the model as CP=1 on the full stream even though Megatron CP is initialised."""
    import importlib

    saved = []
    for name in _CP_MODULES:
        mod = importlib.import_module(name)
        saved.append((mod, mod.cp_state))
        mod.cp_state = lambda: (1, 0, None)
    try:
        yield
    finally:
        for mod, fn in saved:
            mod.cp_state = fn


def init_dist() -> tuple[int, int]:
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group(backend="nccl")
    world = dist.get_world_size()
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1, context_parallel_size=world
    )
    model_parallel_cuda_manual_seed(1234)
    return dist.get_rank(), world


def _common(cp: int) -> dict:
    return dict(
        normalization="RMSNorm",
        layernorm_epsilon=1e-6,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=cp,
        sequence_parallel=False,
        moe_router_topk_scaling_factor=None,
        moe_router_score_function="softmax",
        moe_router_pre_softmax=False,
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_router_dtype="fp32",
        moe_shared_expert_gate=True,
        moe_shared_expert_overlap=False,
        moe_token_dispatcher_type="alltoall",
        moe_grouped_gemm=True,
        moe_permute_fusion=False,
        bias_activation_fusion=False,
        apply_rope_fusion=False,
        perform_initialization=True,
    )


def tiny_config(cp: int, ple_dir: str):
    from primus.backends.megatron.core.models.qwen4_moe.qwen4_moe_transformer_config import (
        Qwen4MoeTransformerConfig,
    )

    return Qwen4MoeTransformerConfig(
        num_layers=4,
        hidden_size=128,
        ffn_hidden_size=64,
        num_attention_heads=4,
        num_query_groups=2,
        kv_channels=64,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        hc_count=4,
        hc_lowrank=16,
        ple_layer_ids=[2],
        ple_embed_dim=256,
        heads_per_ngram=8,
        split_ngram_parts=4,
        ngram_eos_token_id=TINY_EOS,
        ple_hf_checkpoint=ple_dir,
        indexer_budget=32,
        indexer_compress_ratio=4,
        indexer_n_heads=2,
        indexer_head_dim=32,
        num_moe_experts=8,
        moe_router_topk=2,
        moe_ffn_hidden_size=64,
        moe_shared_expert_intermediate_size=64,
        init_method_std=0.02,
        **_common(cp),
    )


TINY_VOCAB = 512
TINY_EOS = TINY_VOCAB - 1


def write_fake_ple_checkpoint(path: str, cfg_heads: int = 16, width: int = 16, shards: int = 4) -> None:
    """A safetensors index holding only layer 1's n-gram table and hash metadata."""
    from safetensors.torch import save_file

    g = torch.Generator().manual_seed(7)
    vocab = torch.tensor([61 + 2 * h for h in range(cfg_heads)], dtype=torch.int64)
    offsets = torch.cat([vocab.new_zeros(1), vocab.cumsum(0)[:-1]])
    rows_per_shard = -(-int(vocab.sum()) // shards)
    prefix = "model.language_model.layers.1.ple.ple_embedding"
    tensors = {
        f"{prefix}.layer_multipliers": torch.randint(1, 1 << 20, (3,), generator=g, dtype=torch.int64) * 2 + 1,
        f"{prefix}.ngram_heads_vocab_sizes": vocab,
        f"{prefix}.ngram_heads_offsets": offsets,
    }
    for s in range(shards):
        tensors[f"{prefix}.ngram_embedding.shard_{s}.weight"] = (
            torch.randn(rows_per_shard, width, generator=g) * 0.5
        ).to(torch.bfloat16)
    save_file(tensors, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {k: "model.safetensors" for k in tensors}}, f)


def ckpt_config(cp: int, hf: str, layers: int):
    from primus.backends.megatron.core.models.qwen4_moe.qwen4_moe_transformer_config import (
        Qwen4MoeTransformerConfig,
    )

    with open(os.path.join(hf, "config.json")) as f:
        t = json.load(f)["text_config"]
    return Qwen4MoeTransformerConfig(
        num_layers=layers,
        layer_types=list(t["layer_types"][:layers]),
        full_attention_interval=t["full_attention_interval"],
        hidden_size=t["hidden_size"],
        ffn_hidden_size=t["moe_intermediate_size"],
        num_attention_heads=t["num_attention_heads"],
        num_query_groups=t["num_key_value_heads"],
        kv_channels=t["head_dim"],
        partial_rotary_factor=t["partial_rotary_factor"],
        rope_theta=float(t["rope_parameters"]["rope_theta"]),
        linear_conv_kernel_dim=t["linear_conv_kernel_dim"],
        linear_key_head_dim=t["linear_key_head_dim"],
        linear_value_head_dim=t["linear_value_head_dim"],
        linear_num_key_heads=t["linear_num_key_heads"],
        linear_num_value_heads=t["linear_num_value_heads"],
        linear_output_gate_type=t["output_gate_type"],
        hc_count=t["hc_count"],
        hc_lowrank=t["hc_lowrank"],
        ple_layer_ids=[i for i in t["ple_layer_ids"] if i <= layers],
        ple_embed_dim=t["ple_embed_dim"],
        ple_conv_kernel_size=t["ple_conv_kernel_size"],
        ngram_size=t["ngram_size"],
        heads_per_ngram=t["heads_per_ngram"],
        split_ngram_parts=t["split_ngram_parts"],
        ngram_eos_token_id=t["eos_token_id"],
        ple_hf_checkpoint=hf,
        indexer_budget=t["indexer_budget"],
        indexer_compress_ratio=t["indexer_compress_ratio"],
        indexer_n_heads=t["indexer_n_heads"],
        indexer_head_dim=t["indexer_head_dim"],
        indexer_kv_heads=t["indexer_kv_heads"],
        num_moe_experts=t["num_experts"],
        moe_router_topk=t["num_experts_per_tok"],
        moe_ffn_hidden_size=t["moe_intermediate_size"],
        moe_shared_expert_intermediate_size=t["shared_expert_intermediate_size"],
        init_method_std=t["initializer_range"],
        **_common(cp),
    ), int(t["vocab_size"]), int(t["eos_token_id"])


def build_model(cfg, vocab: int):
    from primus.backends.megatron.core.models.qwen4_moe.qwen4_moe_layer_specs import (
        get_qwen4_moe_runtime_decoder_spec,
    )
    from primus.backends.megatron.core.models.qwen4_moe.qwen4_moe_model import Qwen4MoeModel

    pg = ProcessGroupCollection.use_mpu_process_groups()
    model = Qwen4MoeModel(
        cfg, get_qwen4_moe_runtime_decoder_spec(cfg), vocab, max_sequence_length=1 << 20, pg_collection=pg
    )
    return model.cuda()


@torch.no_grad()
def randomize_tiny(model) -> None:
    """Identical, non-degenerate weights on every rank (zero-init norms/convs would hide bugs)."""
    g = torch.Generator(device="cuda").manual_seed(11)
    for name, p in sorted(model.named_parameters()):
        if name.endswith(("A_log", "dt_bias")):
            continue
        p.copy_((torch.randn(p.shape, generator=g, device="cuda", dtype=torch.float32) * 0.05).to(p.dtype))


def make_batch(lengths, total: int, vocab: int, eos: int, seed: int = 0):
    """Packed tokens/labels/mask over ``total`` rows; rows past ``sum(lengths)`` are a pad segment."""
    g = torch.Generator().manual_seed(seed)
    used = sum(lengths)
    assert used <= total, (used, total)
    tokens = torch.zeros(total, dtype=torch.long)
    labels = torch.zeros(total, dtype=torch.long)
    mask = torch.zeros(total, dtype=torch.float32)
    cu = [0]
    for n in lengths:
        seq = torch.randint(0, vocab - 1, (n,), generator=g)
        seq[torch.rand(n, generator=g) < 0.02] = eos
        lo = cu[-1]
        tokens[lo : lo + n] = seq
        labels[lo : lo + n - 1] = seq[1:]
        mask[lo : lo + n - 1] = 1.0
        cu.append(lo + n)
    if cu[-1] < total:
        cu.append(total)
    return tokens.cuda(), labels.cuda(), mask.cuda(), cu


def packed_params(cu_host):
    cu = torch.tensor(cu_host, dtype=torch.int32, device="cuda")
    max_len = max(b - a for a, b in zip(cu_host[:-1], cu_host[1:]))
    p = PackedSeqParams(
        qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=max_len, max_seqlen_kv=max_len
    )
    p.cu_seqlens_host = list(cu_host)
    return p


def token_loss(model, tokens, labels, cu_host):
    out = model(tokens.unsqueeze(0), None, None, labels=labels.unsqueeze(0), packed_seq_params=packed_params(cu_host))
    return out.reshape(-1).float()


def grad_sq_norm(model, group=None) -> float:
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if group is not None:
        for g in grads:
            dist.all_reduce(g, group=group)
    return float(sum(g.float().pow(2).sum() for g in grads)) ** 0.5


class Probe:
    """``--dump``: per-token relative error of every layer's output streams and the QSA
    indexer's selection overlap, CP vs the CP=1 reference."""

    def __init__(self, model, group, cp: int):
        self.group, self.cp, self.phase = group, cp, None
        self.ref, self.layer_rel, self.sel_ref, self.sel_overlap = {}, {}, {}, {}
        for layer in model.decoder.layers:
            i = int(layer.layer_idx)
            layer.register_forward_hook(lambda m, a, o, i=i: self._layer(i, o))
            if not layer.is_linear_attention:
                layer.self_attn.indexer.register_forward_hook(lambda m, a, o, i=i: self._sel(i, o))

    def _gather(self, x):
        out = x.new_empty((x.shape[0] * self.cp, *x.shape[1:]))
        dist.all_gather_into_tensor(out, x.contiguous(), group=self.group)
        return out

    @torch.no_grad()
    def _layer(self, i, out):
        h = (out[0] if isinstance(out, tuple) else out).detach()[:, 0]
        if self.phase == "ref":
            self.ref[i] = h.clone()
        elif self.phase == "cp":
            full, ref = self._gather(h).float(), self.ref.pop(i).float()
            self.layer_rel[i] = ((full - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-6)).cpu()

    @torch.no_grad()
    def _sel(self, i, out):
        if self.phase == "ref":
            self.sel_ref[i] = out.clone()
        elif self.phase == "cp":
            full, ref = self._gather(out), self.sel_ref.pop(i)
            T, B = ref.shape
            rows = torch.arange(T, device=ref.device).unsqueeze(1).expand(T, B)
            vr, vc = ref >= 0, full >= 0
            hit = torch.isin((rows * T + full.long())[vc], (rows * T + ref.long())[vr]).float()
            hits = torch.zeros(T, device=ref.device).index_add_(0, rows[vc], hit)
            denom = torch.maximum(vr.sum(1), vc.sum(1)).clamp_min(1).float()
            self.sel_overlap[i] = (hits / denom).cpu()


def diagnose(probe, cfg, cu, total, s, mask, ref_lp, ref2_lp, mb1_lp, cp_lp) -> dict:
    """Bucketed CP diffs vs the noise floors (CP=1 rerun and packed vs micro-batch 1)."""
    from primus.backends.megatron.core.transformer.qwen4_moe.qsa_indexer import packed_positions

    cu_t = torch.tensor(cu)
    pos = packed_positions(cu_t, total, "cpu")
    row = torch.arange(total)
    seq = torch.bucketize(row, cu_t[1:], right=True)
    since_boundary = torch.where(row >= s, row % s, torch.full_like(row, 1 << 30))
    valid = mask.cpu() > 0
    d_cp = (cp_lp - ref_lp).abs().cpu()
    budget = int(cfg.indexer_budget)
    buckets = {
        "all": valid,
        "pos<budget": valid & (pos < budget),
        "pos>=budget": valid & (pos >= budget),
        "<64 after shard boundary": valid & (since_boundary < 64),
        ">=64 after shard boundary": valid & (since_boundary >= 64),
        "seq straddles a boundary": valid & torch.isin(seq, seq[row % s == 0][1:]),
    }
    floors = {"cp1_rerun": (ref2_lp - ref_lp).abs().cpu(), "mb1_vs_packed": (mb1_lp - ref_lp).abs().cpu()}

    def stat(d, m):
        return {"n": int(m.sum()), "mean": float(d[m].mean()) if m.any() else None,
                "max": float(d[m].max()) if m.any() else None}

    out = {"logprob": {k: {"cp": stat(d_cp, m), **{f: stat(v, m) for f, v in floors.items()}} for k, m in buckets.items()}}
    out["layer_rel_err"] = {
        str(i): {k: float(r[m].mean()) for k, m in buckets.items() if m.any()} for i, r in sorted(probe.layer_rel.items())
    }
    for i, ov in probe.sel_overlap.items():
        same = valid & (ov >= 1.0)
        out[f"indexer_layer{i}"] = {
            "mean_overlap": float(ov[valid].mean()),
            "tokens_with_any_change": int((valid & (ov < 1.0)).sum()),
            "changed_tokens_pos>=budget": int((valid & (ov < 1.0) & (pos >= budget)).sum()),
            "logprob_cp_mad_same_selection": stat(d_cp, same),
            "logprob_cp_mad_changed_selection": stat(d_cp, valid & (ov < 1.0)),
        }
    top = torch.topk(torch.where(valid, d_cp, torch.zeros_like(d_cp)), 20).indices
    out["top_tokens"] = [
        {"row": int(r), "seq": int(seq[r]), "pos": int(pos[r]), "since_boundary": int(since_boundary[r]),
         "diff": float(d_cp[r]), "ref_logprob": float(ref_lp[r]),
         "layer_rel": {str(i): float(v[r]) for i, v in probe.layer_rel.items()},
         "overlap": {str(i): float(v[r]) for i, v in probe.sel_overlap.items()}}
        for r in top.tolist()
    ]
    return out


def run(args) -> dict:
    rank, cp = init_dist()
    tmp = None
    if args.mode == "tiny":
        tmp = tempfile.mkdtemp(prefix=f"qwen4_ple_{rank}_")
        write_fake_ple_checkpoint(tmp)
        cfg, vocab, eos = tiny_config(cp, tmp), TINY_VOCAB, TINY_EOS
        total = args.tokens or 384
        lengths = [70, 5, 45, 120, 9, 100]
    else:
        cfg, vocab, eos = ckpt_config(cp, args.hf, args.layers)
        total = args.tokens
        lengths = [5000, 3100, 9000, 700, 2500, 6100, 17, 4300]
    if args.lengths:
        lengths = [int(x) for x in args.lengths.split(",")]
    if total % cp or total < sum(lengths):
        raise ValueError(f"{total} packed tokens: need a multiple of CP={cp} holding {sum(lengths)}")

    model = build_model(cfg, vocab)
    if args.mode == "tiny":
        randomize_tiny(model)
        for layer in model.decoder.layers:
            if layer.ple is not None:
                layer.ple.ple_embedding.load_table()
    else:
        from primus.backends.megatron.core.models.qwen4_moe.qwen4_moe_hf_loader import (
            load_qwen4_moe_hf_checkpoint,
        )

        load_qwen4_moe_hf_checkpoint([model], args.hf)
    model.train()

    tokens, labels, mask, cu = make_batch(lengths, total, vocab, eos)
    n_tok = float(mask.sum())

    def zero():
        for p in model.parameters():
            p.grad = None

    group = parallel_state.get_context_parallel_group()
    probe = Probe(model, group, cp) if args.dump else None

    def phase(name):
        if probe is not None:
            probe.phase = name

    with cp_disabled():
        phase("ref")
        ref_tl = token_loss(model, tokens, labels, cu)
        phase(None)
        ref_loss = (ref_tl * mask).sum() / n_tok
        ref_loss.backward()
        ref_gn = grad_sq_norm(model)
        ref_logprob = -ref_tl.detach()
        zero()
        ref2_logprob = None
        if probe is not None:
            with torch.no_grad():
                ref2_logprob = -token_loss(model, tokens, labels, cu)

        mb_loss = 0.0
        mb_logprob = torch.zeros_like(ref_logprob)
        for lo, hi in zip(cu[:-1], cu[1:]):
            if float(mask[lo:hi].sum()) == 0:
                continue
            tl = token_loss(model, tokens[lo:hi], labels[lo:hi], [0, hi - lo])
            mb_logprob[lo:hi] = -tl.detach()
            part = (tl * mask[lo:hi]).sum() / n_tok
            part.backward()
            mb_loss += float(part)
        mb_gn = grad_sq_norm(model)
        zero()

    s = total // cp
    rows = slice(rank * s, (rank + 1) * s)
    phase("cp")
    tl = token_loss(model, tokens[rows], labels[rows], cu)
    phase(None)
    loss_local = (tl * mask[rows]).sum() / n_tok
    loss_local.backward()
    cp_gn = grad_sq_norm(model, group)
    logprob = torch.empty(total, device="cuda")
    dist.all_gather_into_tensor(logprob, (-tl.detach()).contiguous(), group=group)
    cp_loss = loss_local.detach().clone()
    dist.all_reduce(cp_loss, group=group)

    valid = mask > 0
    diff = (logprob - ref_logprob).abs()[valid]
    res = {
        "mode": args.mode,
        "cp": cp,
        "tokens": total,
        "lengths": lengths,
        "ref_loss": float(ref_loss),
        "mb1_loss": mb_loss,
        "cp_loss": float(cp_loss),
        "ref_grad_norm": ref_gn,
        "mb1_grad_norm": mb_gn,
        "cp_grad_norm": cp_gn,
        "logprob_mean_abs_diff": float(diff.mean()),
        "logprob_max_abs_diff": float(diff.max()),
        "mb1_logprob_mean_abs_diff": float((mb_logprob - ref_logprob).abs()[valid].mean()),
        "mb1_logprob_max_abs_diff": float((mb_logprob - ref_logprob).abs()[valid].max()),
        "batching_loss_rel": abs(mb_loss - float(ref_loss)) / abs(float(ref_loss)),
        "batching_grad_rel": abs(mb_gn - ref_gn) / ref_gn,
        "cp_grad_rel": abs(cp_gn - ref_gn) / ref_gn,
    }
    res["logprob_tol"] = LOGPROB_TOL if args.mode == "tiny" else res["mb1_logprob_mean_abs_diff"]
    res["pass_cp"] = res["logprob_mean_abs_diff"] <= res["logprob_tol"] and res["cp_grad_rel"] <= CP_GRAD_TOL
    res["pass_batching"] = res["batching_loss_rel"] <= BATCHING_TOL and res["batching_grad_rel"] <= BATCHING_TOL
    if probe is not None and rank == 0:
        os.makedirs(args.dump, exist_ok=True)
        torch.save(
            {"cu": cu, "s": s, "budget": int(cfg.indexer_budget), "mask": mask.cpu(), "ref": ref_logprob.cpu(),
             "ref2": ref2_logprob.cpu(), "mb1": mb_logprob.cpu(), "cp": logprob.cpu(),
             "layer_rel": probe.layer_rel, "sel_overlap": probe.sel_overlap, "result": res},
            os.path.join(args.dump, f"{args.mode}_cp{cp}.pt"),
        )
        try:
            diag = diagnose(probe, cfg, cu, total, s, mask, ref_logprob, ref2_logprob, mb_logprob, logprob)
            print("QWEN4_CP_DIAG " + json.dumps(diag), flush=True)
        except Exception:
            import traceback

            traceback.print_exc()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("tiny", "ckpt"), default="tiny")
    ap.add_argument("--hf", default=os.environ.get("QWEN4_HF_CHECKPOINT"))
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=0, help="packed tokens over all CP ranks")
    ap.add_argument("--dump", default=None, help="write per-token/per-layer CP diagnostics here")
    ap.add_argument("--lengths", default=None, help="comma-separated packed sequence lengths")
    args = ap.parse_args()
    if args.mode == "ckpt" and (not args.hf or not args.tokens):
        ap.error("--mode ckpt needs --hf and --tokens")
    res = run(args)
    if dist.get_rank() == 0:
        print("QWEN4_CP_RESULT " + json.dumps(res), flush=True)
    ok = res["pass_cp"] and res["pass_batching"]
    dist.barrier()
    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
