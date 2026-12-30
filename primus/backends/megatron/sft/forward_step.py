###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Forward step function for Megatron SFT training.

This module contains the forward_step function used in supervised fine-tuning,
following the Megatron-Bridge pattern for loss computation while staying
compatible with newer Megatron-LM forward-step entrypoints.
"""

from functools import partial
from typing import Any, Callable, Iterator, Tuple

import torch

from primus.backends.megatron.sft.supervised_head import supervised_rows_kwargs
from primus.backends.megatron.training import token_count

_PRE_FORWARD_CANARY_DONE = False


def _image_inputs(batch, nonblocking: bool = False) -> dict:
    """``{"pixel_values", "image_grid_thw"}`` of an image-QA batch (``sft/image_qa_dataset.py``),
    or ``{}`` for a text batch. Each sample carries at most one image: ``image_patches`` ``[b]``
    (its patch count, 0 for no image) and ``image_grid_thw`` ``[b, 3]``. In the fixed layout the
    default collate stacks ``pixel_values`` ``[b, max_patches, dim]`` (zero-padded): the padding
    is dropped and the images are concatenated in batch order, which is the order the model
    fills the image placeholders (batch-major, as HF). In the variable-length layout
    (``collate_image_qa``) ``pixel_values`` are already that concatenation, ``[patches, dim]``.
    ``nonblocking`` (``sft_nonblocking_batch``): the patches go to the GPU without waiting for it
    (:func:`_move_to_runtime_device`); in the fixed layout the padded batch is copied as the data
    loader pinned it and the padding is dropped on the device."""
    pv = batch.get("pixel_values")
    if pv is None:
        return {}
    counts = batch["image_patches"].reshape(-1).tolist()
    grid = batch["image_grid_thw"].reshape(-1, 3)
    keep = [i for i, n in enumerate(counts) if n]
    if not keep:
        return {"pixel_values": None, "image_grid_thw": None}
    if pv.dim() == 2:
        if pv.shape[0] != int(sum(counts)):
            raise ValueError(
                f"image_qa: pixel_values has {pv.shape[0]} rows, image_patches sum to {int(sum(counts))}"
            )
        pixel_values = _move_to_runtime_device(pv, nonblocking)
    elif nonblocking:
        on_device = _move_to_runtime_device(pv, True)
        pixel_values = torch.cat([on_device[i, : int(counts[i])] for i in keep], dim=0)
    else:
        pixel_values = _move_to_runtime_device(torch.cat([pv[i, : int(counts[i])] for i in keep], dim=0))
    return {
        "pixel_values": pixel_values,
        "image_grid_thw": grid[keep].long().cpu(),
    }


def _unwrap_to_base(m: Any) -> Any:
    """Strip DDP / Float16Module / ``.module`` wrappers down to the unwrapped
    GPT/Megatron model object so we can introspect ``decoder.layers[0]``.

    Stops as soon as no ``module`` attribute is exposed. This mirrors
    Megatron's ``unwrap_model`` semantics but avoids importing it here so
    forward_step has no extra dependency."""
    seen = set()
    cur = m
    while True:
        # Avoid infinite loops if some module proxies its own attribute.
        if id(cur) in seen:
            break
        seen.add(id(cur))
        nxt = getattr(cur, "module", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return cur


def _pre_forward_canary(model: Any) -> None:
    """One-shot dump (rank-0 only) of base-model weight stats RIGHT BEFORE
    the very first ``model(...)`` call hits the GPU forward graph.

    The pre-wrap canary in ``megatron_sft_trainer._create_model_provider_with_lora``
    already proved (a) ``dist_checkpointing.load`` mutates the base params
    in place to real Llama-2 values and (b) LoRA wrap preserves both
    ``sum`` and ``data_ptr`` of every base param. Despite that, iter-1 LM
    loss is still 13.65 == random-init forward. The only remaining
    explanation is that something **after** the pre-wrap hook (``model.cuda()``
    / ``Float16Module`` wrap / DDP wrap / ``model.train()``) silently swaps
    the underlying tensor storage of the base params. This probe lets us
    see what the forward graph actually executes against."""
    global _PRE_FORWARD_CANARY_DONE
    if _PRE_FORWARD_CANARY_DONE:
        return
    _PRE_FORWARD_CANARY_DONE = True

    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            return
    except Exception:
        pass

    try:
        base = _unwrap_to_base(model)
        layer0 = base.decoder.layers[0]

        def _stat(name: str, getter):
            try:
                t = getter()
                if t is None:
                    print(f"[PRE-FORWARD canary] {name}: None", flush=True)
                    return
                tf = t.detach().float()
                print(
                    f"[PRE-FORWARD canary] {name}: "
                    f"sum={tf.sum().item():.6f} "
                    f"abs_max={tf.abs().max().item():.6f} "
                    f"shape={tuple(t.shape)} dtype={t.dtype} "
                    f"device={t.device} ptr={t.data_ptr()}",
                    flush=True,
                )
            except Exception as e:
                print(f"[PRE-FORWARD canary] {name}: ERR {type(e).__name__}: {e}", flush=True)

        # The pre-wrap canary stored these references on the unwrapped GPT
        # model. After LoRA wrap, the original linears live inside
        # ``LoRALinear.to_wrap``. Try the wrapped path first, then fall
        # back to the unwrapped path (covers the no-LoRA case too).
        def _qkv_w():
            attn = layer0.self_attention.linear_qkv
            return getattr(attn, "to_wrap", attn).weight

        def _qkv_lnw():
            attn = layer0.self_attention.linear_qkv
            tgt = getattr(attn, "to_wrap", attn)
            return getattr(tgt, "layer_norm_weight", None)

        def _proj_w():
            proj = layer0.self_attention.linear_proj
            return getattr(proj, "to_wrap", proj).weight

        def _fc1_w():
            fc1 = layer0.mlp.linear_fc1
            return getattr(fc1, "to_wrap", fc1).weight

        def _fc1_lnw():
            fc1 = layer0.mlp.linear_fc1
            tgt = getattr(fc1, "to_wrap", fc1)
            return getattr(tgt, "layer_norm_weight", None)

        def _fc2_w():
            fc2 = layer0.mlp.linear_fc2
            return getattr(fc2, "to_wrap", fc2).weight

        _stat("L0.attn.linear_qkv.weight", _qkv_w)
        _stat("L0.attn.linear_qkv.layer_norm_weight", _qkv_lnw)
        _stat("L0.attn.linear_proj.weight", _proj_w)
        _stat("L0.mlp.linear_fc1.weight", _fc1_w)
        _stat("L0.mlp.linear_fc1.layer_norm_weight", _fc1_lnw)
        _stat("L0.mlp.linear_fc2.weight", _fc2_w)
        _stat("final_layernorm.weight", lambda: base.decoder.final_layernorm.weight)
        _stat("embedding.word_embeddings.weight", lambda: base.embedding.word_embeddings.weight)
        _stat("output_layer.weight", lambda: base.output_layer.weight)

        # Also probe whether the same Parameter object is reachable via
        # DDP-wrapped path ``model.module....`` (which is what autograd
        # actually backprops through). If the canary above and this one
        # disagree on data_ptr / abs_max, that's the smoking gun: the
        # outer wrapper is forwarding through a *different* tensor.
        try:
            cur = model
            depth = 0
            chain = [f"{type(cur).__name__}"]
            while hasattr(cur, "module") and depth < 6:
                cur = cur.module
                depth += 1
                chain.append(f".module={type(cur).__name__}")
            print(f"[PRE-FORWARD canary] wrap-chain (depth={depth}): " f"{''.join(chain)}", flush=True)
            wrapped_layer0 = cur.decoder.layers[0]
            wqkv = wrapped_layer0.self_attention.linear_qkv
            wt = getattr(wqkv, "to_wrap", wqkv).weight
            wtf = wt.detach().float()
            print(
                f"[PRE-FORWARD canary] (via outer wrapper) "
                f"L0.attn.linear_qkv.weight: "
                f"sum={wtf.sum().item():.6f} "
                f"abs_max={wtf.abs().max().item():.6f} "
                f"ptr={wt.data_ptr()}",
                flush=True,
            )
        except Exception as e:
            print(f"[PRE-FORWARD canary] outer-wrapper probe ERR " f"{type(e).__name__}: {e}", flush=True)

    except Exception as e:
        print(f"[PRE-FORWARD canary] OUTER ERR {type(e).__name__}: {e}", flush=True)


def _move_to_runtime_device(tensor: torch.Tensor, nonblocking: bool = False) -> torch.Tensor:
    """Move tensors to CUDA when available, keep CPU for unit tests. ``nonblocking``
    (``sft_nonblocking_batch``): the copy is queued behind the kernels already launched instead
    of waited for -- ``.cuda()`` returns only when the stream has drained, which at the first
    copy of a step is the previous step's optimizer. It takes pinned memory and
    ``non_blocking=True``: the data loader pins its batches, anything else is pinned here
    (PyTorch's pinned allocator keeps the block until the copy has run). Same values."""
    if torch.cuda.is_available():
        if nonblocking and tensor.device.type == "cpu" and tensor.numel():
            return tensor.pin_memory().cuda(non_blocking=True)
        return tensor.cuda()
    return tensor


def _sft_get_cp_group():
    """CP process group, or None when context parallelism is off."""
    from primus.backends.megatron.core.transformer.deepseek_v4_cp import get_cp_group

    return get_cp_group()


def _empty_loss_result(device: torch.device | None = None) -> Tuple[torch.Tensor, torch.Tensor, dict]:
    """Build a no-op loss tuple with the expected Megatron shape."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    return (
        torch.tensor(0.0, device=device),
        torch.tensor(0, device=device, dtype=torch.int),
        {},
    )


def _build_packed_seq_params(
    cu_seqlens: torch.Tensor,
    num_segments: torch.Tensor,
    max_sub_seqlen: torch.Tensor | None,
    seq_len: int,
    device: torch.device,
):
    """Stitch per-sample cu_seqlens into a batch-global PackedSeqParams.

    ``cu_seqlens`` is shaped ``[batch, MAX_SEGMENTS+1]`` where each row encodes
    sub-sequence boundaries inside one packed sample (padded to a fixed length).
    Megatron's attention path expects a single 1-D ``cu_seqlens_q`` covering
    the whole batch, so we shift each sample's offsets by ``b * seq_len`` and
    concatenate the valid prefixes.
    """
    from megatron.core.packed_seq_params import PackedSeqParams

    cu_seqlens_cpu = cu_seqlens.detach().cpu()
    num_segments_cpu = num_segments.detach().cpu()
    batch_size = cu_seqlens_cpu.size(0)

    pieces = []
    pieces.append(torch.tensor([0], dtype=torch.int32))
    for b in range(batch_size):
        n = int(num_segments_cpu[b].item())
        if n <= 0:
            continue
        # Take cu_seqlens[1..n] (excluding leading 0) and shift by b*seq_len.
        valid = cu_seqlens_cpu[b, 1 : n + 1].to(torch.int32) + b * seq_len
        pieces.append(valid)

    global_cu = torch.cat(pieces).to(device=device, dtype=torch.int32)

    if max_sub_seqlen is not None:
        max_seqlen_q = int(max_sub_seqlen.detach().cpu().max().item())
    else:
        diffs = global_cu[1:] - global_cu[:-1]
        max_seqlen_q = int(diffs.max().item()) if diffs.numel() > 0 else seq_len

    return PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=global_cu,
        cu_seqlens_kv=global_cu,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_kv=max_seqlen_q,
    )


LOSS_AVERAGES = ("micro_batch", "token", "sample")


def check_loss_average(args) -> str:
    """``sft_loss_average`` (docs/04-technical-guides/native-sft-lora.md, "Loss averaging"), checked
    against the settings it needs; returns it."""
    per_token = bool(getattr(args, "calculate_per_token_loss", False))
    # unset: what calculate_per_token_loss gives (the behavior before the option)
    average = getattr(args, "sft_loss_average", None) or ("token" if per_token else "micro_batch")
    if average not in LOSS_AVERAGES:
        raise ValueError(f"sft_loss_average: {average!r}, expected one of {', '.join(LOSS_AVERAGES)}")
    if (average == "micro_batch") == per_token:
        need = "false" if average == "micro_batch" else "true"
        raise ValueError(f"sft_loss_average: {average} needs calculate_per_token_loss: {need}")
    if average == "sample":
        # Megatron scales these for a token count under calculate_per_token_loss; the sample mean
        # divides by a sample count, so they would be weighted wrong
        extra = [
            name
            for name, on in (
                ("moe_aux_loss_coeff", float(getattr(args, "moe_aux_loss_coeff", 0) or 0) > 0),
                ("moe_z_loss_coeff", float(getattr(args, "moe_z_loss_coeff", 0) or 0) > 0),
                ("mtp_num_layers", int(getattr(args, "mtp_num_layers", 0) or 0) > 0),
                ("enable_packed_sequences", bool(getattr(args, "enable_packed_sequences", False))),
            )
            if on
        ]
        if extra:
            raise ValueError(f"sft_loss_average: sample does not support {', '.join(extra)}")
    return average


def masked_loss(losses: torch.Tensor, loss_mask: torch.Tensor, average: str = "micro_batch", cp_group=None):
    """The masked loss of one micro-batch, as Megatron's loss function returns it: ``(loss, count,
    report)``. ``losses`` are the per-token losses and ``loss_mask`` the supervised tokens
    (``[batch, seq]``, or flat). ``micro_batch`` / ``token``: ``loss`` is the summed token loss and
    ``count`` the token count (Megatron divides by it per micro-batch, or by its global sum).
    ``sample``: ``loss`` is the sum over samples of each sample's mean token loss and ``count`` the
    number of samples with a supervised token, so Megatron's per-token path divides by the global
    sample count. ``report`` is ``[summed token loss, token count]`` in every mode (the logged
    ``lm loss``). With context parallelism (``cp_group``), each rank holds a shard of the sequence:
    counts and reports are summed over the group and ``loss`` is scaled by its size, to cancel the
    averaging Megatron's DDP does over the data-parallel-with-context-parallel group."""
    mask = loss_mask.float()
    losses = losses.float().view(mask.shape)
    token_loss = losses * mask
    tokens = mask.sum().to(torch.int)
    report = torch.stack([token_loss.sum().detach(), tokens.float()])
    if cp_group is not None:
        torch.distributed.all_reduce(report, group=cp_group)
    if average == "sample":
        rows = mask.view(mask.shape[0], -1) if mask.dim() > 1 else mask.view(1, -1)
        sums = token_loss.view(rows.shape).sum(1)
        counts = rows.sum(1).detach()
        if cp_group is not None:
            torch.distributed.all_reduce(counts, group=cp_group)  # a sample's tokens on every shard
        loss = (sums / counts.clamp(min=1)).sum()
        count = (counts > 0).sum().to(torch.int)
    else:
        loss = token_loss.sum()
        count = report[1].to(torch.int)
    if cp_group is not None:
        loss = loss * cp_group.size()
    return loss, count, report


def create_sft_forward_step() -> Callable:
    """
    Create and return the forward_step function for SFT training.

    This follows the Megatron-Bridge pattern where:
    1. Model is called with labels and returns per-token losses
    2. Loss function applies masking to focus on response tokens
    3. Returns (loss, num_tokens, metrics_dict) for proper DP averaging

    Returns:
        forward_step function compatible with Megatron's pretrain loop
    """

    def forward_step(data_iterator: Iterator, model, return_schedule_plan: bool = False) -> Tuple:
        """
        Forward step for SFT training.

        Args:
            data_iterator: Iterator over training data batches
            model: Megatron GPT model
            return_schedule_plan: Whether to return a schedule plan for
                newer Megatron pipeline schedulers

        Returns:
            Tuple of (output_tensor, loss_function)
            - output_tensor: Per-token losses from model
            - loss_function: Lambda that computes final loss with masking
        """
        from megatron.training import get_args

        args = get_args()

        # Handle case where data_iterator is None (e.g., during eval without valid dataset)
        if data_iterator is None:
            return None, lambda output: _empty_loss_result()

        # Get batch from iterator
        try:
            batch = next(data_iterator)
        except StopIteration:
            # Return None and a no-op loss function for iteration completion
            return None, lambda output: _empty_loss_result()

        # Extract tensors from batch. sft_nonblocking_batch: with copies the host does not wait
        # for (and, further down, the model's own reads of the token ids from their host copy)
        nonblocking = bool(getattr(args, "sft_nonblocking_batch", False))
        to_device = partial(_move_to_runtime_device, nonblocking=nonblocking)
        tokens = to_device(batch["input_ids"]).long()
        labels = to_device(batch["labels"]).long()
        loss_mask = to_device(batch["loss_mask"]).float()
        packed_seq_params = batch.get("packed_seq_params")

        # Ensure proper shapes [batch, seq]
        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)
        if labels.dim() == 1:
            labels = labels.unsqueeze(0)
        if loss_mask.dim() == 1:
            loss_mask = loss_mask.unsqueeze(0)

        batch_size, seq_len = tokens.size()
        lengths = batch.get("length")
        if lengths is not None and getattr(model, "training", True):
            # a data path that gives the samples' own lengths (image_qa): the log's unpadded throughput
            consumed = getattr(args, "consumed_train_samples", 0) or 0
            token_count.add(tokens.numel(), int(lengths.sum()), consumed)
        images = _image_inputs(batch, nonblocking)
        if images.get("pixel_values") is not None and (
            getattr(args, "use_legacy_models", False) or return_schedule_plan
        ):
            # those paths call the model without the images: refuse instead of training on the
            # placeholders' raw token ids
            raise NotImplementedError(
                "image-QA SFT (pixel_values) runs through the model's own forward only: not with "
                "use_legacy_models or a schedule plan (overlap_moe_expert_parallel_comm)"
            )

        # Sequence-packing attention isolation:
        #   The "correct" way to keep attention from leaking across packed
        #   sub-samples is to forward `PackedSeqParams(qkv_format='thd', cu_seqlens=...)`
        #   to the model. TE then dispatches to its varlen / flash-attention thd
        #   kernel.
        #
        #   However on the current ROCm + aiter image this thd kernel hangs /
        #   SIGABRTs (rank-7 abort during the very first forward).
        #
        #   Default behaviour: DISABLE the thd path. Datasets still emit
        #   ``cu_seqlens`` (we just ignore them here) so the loss / metrics
        #   plumbing keeps working. Attention falls back to plain causal across
        #   the whole packed sequence -- this means a sub-sample CAN attend to
        #   tokens of an earlier sub-sample. ``loss_mask`` already restricts the
        #   loss to response tokens, so this is the same "implicit multi-turn"
        #   regime used by LLaMA-Factory / TRL packing: throughput +20x with a
        #   small accuracy hit.
        #
        #   Set ``use_packed_attention: true`` in the YAML to re-enable the thd
        #   path once the backend supports it.
        use_packed_attention = bool(getattr(args, "use_packed_attention", False))
        if use_packed_attention and packed_seq_params is None and "cu_seqlens" in batch:
            packed_seq_params = _build_packed_seq_params(
                batch["cu_seqlens"],
                batch["num_segments"],
                batch.get("max_sub_seqlen"),
                seq_len,
                tokens.device,
            )

        # position_ids selection:
        #   * use_packed_attention=True: dataset-provided per-segment position
        #     ids (each sub-segment restarts at 0) match the strict-isolation
        #     thd attention path -- RoPE computes relative distance inside each
        #     segment independently.
        #   * use_packed_attention=False: attention runs causal across the
        #     whole packed sequence, so we want a SINGLE continuous position
        #     stream (0..seq_length-1). Per-segment ids would confuse RoPE
        #     because tokens in different sub-samples could share the same
        #     position id, making relative-distance computation meaningless.
        if use_packed_attention and "position_ids" in batch:
            position_ids = to_device(batch["position_ids"]).long()
            if position_ids.dim() == 1:
                position_ids = position_ids.unsqueeze(0)
        else:
            position_ids = torch.arange(seq_len, dtype=torch.long, device=tokens.device)
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        # ---- context parallel: contiguous sequence sharding -------------------
        # V4's dense branch consumes a CONTIGUOUS shard plus a boundary window (see
        # deepseek_v4_cp.py), not Megatron's load-balanced 2-chunk ring layout, so we slice
        # directly instead of calling get_batch_on_this_cp_rank. position_ids stay GLOBAL --
        # slicing the 0..seq_len-1 stream is exactly what RoPE and the window-validity mask
        # need on this rank.
        cp_group = _sft_get_cp_group()
        if cp_group is not None and images:
            raise NotImplementedError("image-QA SFT (pixel_values) needs context_parallel_size 1")
        if cp_group is not None:
            cp_size, cp_rank = cp_group.size(), cp_group.rank()
            if seq_len % cp_size != 0:
                raise RuntimeError(
                    f"seq_length={seq_len} must be divisible by context_parallel_size={cp_size}."
                )
            l_local = seq_len // cp_size
            sl = slice(cp_rank * l_local, (cp_rank + 1) * l_local)
            tokens = tokens[:, sl].contiguous()
            labels = labels[:, sl].contiguous()
            loss_mask = loss_mask[:, sl].contiguous()
            position_ids = position_ids[:, sl].contiguous()

        # attention_mask: None for causal mask (standard GPT autoregressive)
        attention_mask = None

        loss_average = getattr(args, "sft_loss_average", None) or "micro_batch"

        # Create loss function following Megatron-Bridge pattern
        def loss_func(loss_mask: torch.Tensor, output_tensor: torch.Tensor, model=None) -> Tuple:
            """
            Masked next-token loss function.

            This function applies the loss mask to focus training only on
            response tokens (where mask=1), ignoring instruction tokens (mask=0).

            Args:
                loss_mask: Binary mask [batch, seq] where 1=compute loss, 0=ignore
                output_tensor: Per-token losses from model [batch, seq] or [batch*seq]

            Returns:
                Tuple of (loss, num_tokens, metrics_dict):
                - loss: Summed loss for backpropagation
                - num_tokens: Number of non-masked tokens for proper averaging (the
                  number of samples under sft_loss_average: sample)
                - metrics_dict: Dictionary with reporting metrics for logging

            Note:
                This follows Megatron's standard loss function signature.
                The training loop will use num_tokens to properly average loss
                across different micro-batches and data-parallel ranks.
            """
            # Mask to the response tokens and average as sft_loss_average says (masked_loss): the
            # count is the divisor Megatron uses (tokens, or samples for "sample"); the reported
            # [loss, tokens] gives the token-weighted lm loss across micro-batches and DP ranks.
            # Under context parallelism the counts and the report are summed over the CP group and
            # the loss scaled by its size (masked_loss).
            loss, count, reporting_loss = masked_loss(
                output_tensor, loss_mask, loss_average, _sft_get_cp_group()
            )
            return (loss, count, {"lm loss": reporting_loss})

        _pre_forward_canary(model)

        if getattr(args, "use_legacy_models", False):
            output_tensor = model(tokens, position_ids, attention_mask, labels=labels)
            return output_tensor, partial(loss_func, loss_mask, model=model)

        if return_schedule_plan:
            if not hasattr(model, "build_schedule_plan"):
                raise AttributeError(
                    "Megatron SFT forward_step received return_schedule_plan=True, "
                    "but the model does not implement build_schedule_plan()."
                )

            schedule_plan = model.build_schedule_plan(
                tokens,
                position_ids,
                attention_mask,
                labels=labels,
                loss_mask=loss_mask,
            )
            return schedule_plan, partial(loss_func, loss_mask, model=model)

        model_kwargs = {
            "labels": labels,
            "loss_mask": loss_mask,
            **images,
        }
        if packed_seq_params is not None:
            model_kwargs["packed_seq_params"] = packed_seq_params
        if cp_group is None:
            # sft_supervised_rows_head: the LM head and the loss on the supervised positions only;
            # the row index comes from the host copy of the mask (no device sync)
            base = _unwrap_to_base(model)
            host_mask = batch["loss_mask"].reshape(batch_size, seq_len)
            model_kwargs.update(supervised_rows_kwargs(args, base, host_mask, to_device))
            if nonblocking and getattr(base, "takes_host_input_ids", False):
                # a model that reads the token ids on the host (Muse Spark's image merge) gets
                # the data loader's copy: nothing is read back from the device
                model_kwargs["host_input_ids"] = batch["input_ids"].reshape(batch_size, seq_len)

        output_tensor = model(tokens, position_ids, attention_mask, **model_kwargs)

        return output_tensor, partial(loss_func, loss_mask, model=model)

    return forward_step
