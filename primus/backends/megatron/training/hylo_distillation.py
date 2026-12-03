###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Native Megatron runtime for HyLo Enhanced-ILD and pure-KL SFT (``model_type: hylo``).

``registry.py`` builds the student with ``hylo_builder`` and trains it with this module's
``forward_step`` and ``train_valid_test_datasets_provider``; ``patches/hylo_patches.py`` checks the
run's settings and gives the SFT trainer ``create_sft_forward_step``.

Native HyLo supports TP=PP=CP=1 without activation recompute. Each data-parallel rank owns a frozen
teacher, which keeps the layer mapping identical to the reference Hugging Face implementation.
"""

from __future__ import annotations

import functools
import math
from argparse import Namespace
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, Iterable, Optional

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

from primus.core.utils.module_utils import log_rank_0

_KL_CHUNK = 4096
_RUNTIME: Optional["HyLoRuntime"] = None


def unset(value) -> bool:
    """True for a config value left empty: ``None`` or a blank/``null``/``none`` string."""
    return value is None or (isinstance(value, str) and value.strip().lower() in ("", "null", "none"))


def hybrid_pretrain_module() -> ModuleType:
    """Megatron-LM's hybrid-model training script, whose ``get_batch`` and dataset provider HyLo uses.

    Megatron-core 0.19 moved them to ``pretrain_hybrid``; its ``pretrain_mamba`` only forwards there.
    """
    import pretrain_mamba

    if hasattr(pretrain_mamba, "train_valid_test_datasets_provider"):
        return pretrain_mamba
    import pretrain_hybrid

    return pretrain_hybrid


# get_batch's order before Megatron-core 0.19; from 0.19 it returns its module's BATCH_KEYS order.
_LEGACY_BATCH_KEYS = ("tokens", "labels", "loss_mask", "attention_mask", "position_ids")


def hybrid_batch_getter():
    """``data_iterator -> (tokens, labels, loss_mask, attention_mask, position_ids)`` from the hybrid
    script's ``get_batch``."""
    module = hybrid_pretrain_module()
    keys = tuple(getattr(module, "BATCH_KEYS", _LEGACY_BATCH_KEYS))

    def get(data_iterator):
        batch = dict(zip(keys, module.get_batch(data_iterator)))
        return tuple(batch[key] for key in _LEGACY_BATCH_KEYS)

    return get


def _unwrap(model: Any) -> Any:
    from primus.backends.megatron.sft.forward_step import _unwrap_to_base

    return _unwrap_to_base(model)


def _tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output:
        return _tensor(output[0])
    raise TypeError(f"cannot extract tensor from {type(output).__name__}")


def _token_mean(distance: torch.Tensor, token_mask: Optional[torch.Tensor]) -> torch.Tensor:
    if token_mask is None:
        return distance.mean()
    if tuple(token_mask.shape) != tuple(distance.shape):
        raise ValueError(
            f"token_mask {tuple(token_mask.shape)} does not match the per-token distances "
            f"{tuple(distance.shape)} (sequence, batch)"
        )
    weights = token_mask.to(device=distance.device, dtype=torch.float32)
    total = (distance.float() * weights).sum()
    return (total / weights.sum().clamp_min(1.0)).to(distance.dtype)


def enhanced_ild_loss(
    student_hidden: Iterable[torch.Tensor],
    teacher_hidden: Iterable[torch.Tensor],
    student_mixer: Iterable[torch.Tensor],
    teacher_mixer: Iterable[torch.Tensor],
    token_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """HyLo Enhanced-ILD: sum layer hidden L2 and token-mixer-output L2.

    Each term is a mean over tokens. ``token_mask`` (sequence, batch) limits those means to real
    tokens; without it every position counts, as on packed data.
    """
    sh, th = list(student_hidden), list(teacher_hidden)
    sm, tm = list(student_mixer), list(teacher_mixer)
    if not sh or len(sh) != len(th) or len(sm) != len(tm) or len(sh) != len(sm):
        raise RuntimeError(
            "Enhanced-ILD capture mismatch: "
            f"student_hidden={len(sh)}, teacher_hidden={len(th)}, "
            f"student_mixer={len(sm)}, teacher_mixer={len(tm)}"
        )
    hidden_loss = sum(
        _token_mean(torch.norm(a - b.detach(), p=2, dim=-1), token_mask) for a, b in zip(sh, th)
    )
    mixer_loss = sum(_token_mean(torch.norm(a - b.detach(), p=2, dim=-1), token_mask) for a, b in zip(sm, tm))
    return hidden_loss + mixer_loss, {
        "hylo hidden ild": hidden_loss.detach(),
        "hylo mixer ild": mixer_loss.detach(),
    }


def masked_chunked_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    loss_mask: Optional[torch.Tensor] = None,
    *,
    chunk_size: int = _KL_CHUNK,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute summed KL(teacher || student) without materializing softmaxes globally."""
    student = student_logits.reshape(-1, student_logits.shape[-1])
    teacher = teacher_logits.reshape(-1, teacher_logits.shape[-1])
    if student.shape != teacher.shape:
        raise ValueError(f"student logits {tuple(student.shape)} != teacher {tuple(teacher.shape)}")
    if loss_mask is None:
        mask = torch.ones(student.shape[0], device=student.device, dtype=torch.float32)
    else:
        mask = loss_mask.reshape(-1).to(device=student.device, dtype=torch.float32)
    total = torch.zeros((), device=student.device, dtype=torch.float32)
    for start in range(0, student.shape[0], chunk_size):
        stop = min(start + chunk_size, student.shape[0])
        s = student[start:stop].float()
        t = teacher[start:stop].float()
        per_token = F.kl_div(
            F.log_softmax(s, dim=-1),
            F.softmax(t, dim=-1),
            reduction="none",
        ).sum(dim=-1)
        total = total + (per_token * mask[start:stop]).sum()
    return total, mask.sum().detach().to(torch.int)


@functools.lru_cache(maxsize=None)
def _fla_kl_kernel():
    try:
        import triton
        from fla.modules.fused_kl_div import MAX_FUSED_SIZE, STATIC_WARPS, kl_div_kernel
    except ImportError:
        return None
    return triton, kl_div_kernel, MAX_FUSED_SIZE, STATIC_WARPS


class _FusedMaskedKL(torch.autograd.Function):
    """Summed masked KL(teacher || student) in FLA's single-pass Triton kernel (HyLo's ``fused_kl``).

    The kernel writes dKL/d(student logits) while computing the loss, so no softmax is kept for backward.
    """

    @staticmethod
    def forward(ctx, student, teacher, mask):
        triton, kernel, max_fused, warps = _fla_kl_kernel()
        n, v = student.shape
        grad = student.detach().contiguous().clone()
        teacher = teacher.detach().contiguous()
        if teacher.dtype != grad.dtype:
            teacher = teacher.to(grad.dtype)
        loss = torch.empty(n, dtype=torch.float32, device=student.device)
        kernel[(n,)](
            logits=grad,
            target_logits=teacher,
            loss=loss,
            s_logits=grad.stride(0),
            s_loss=loss.stride(0),
            reduction="none",
            N=n,
            V=v,
            BV=min(max_fused, triton.next_power_of_2(v)),
            num_warps=warps,
        )
        if mask is not None:
            loss = loss * mask
        ctx.save_for_backward(grad, mask)
        return loss.sum()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        grad, mask = ctx.saved_tensors
        scale = grad_output if mask is None else mask.unsqueeze(-1) * grad_output
        # In place: another full-vocabulary copy would double the backward's peak memory.
        return grad.mul_(scale), None, None


def masked_fused_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    loss_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``masked_chunked_kl`` through FLA's fused KL kernel; off GPU, the chunked loop itself."""
    if not student_logits.is_cuda:
        return masked_chunked_kl(student_logits, teacher_logits, loss_mask)
    if _fla_kl_kernel() is None:
        raise RuntimeError(
            "hylo_kl_impl: fused needs flash-linear-attention's fla.modules.fused_kl_div.kl_div_kernel, "
            "which failed to import; install FLA or set hylo_kl_impl: chunked"
        )
    student = student_logits.reshape(-1, student_logits.shape[-1])
    teacher = teacher_logits.reshape(-1, teacher_logits.shape[-1])
    if student.shape != teacher.shape:
        raise ValueError(f"student logits {tuple(student.shape)} != teacher {tuple(teacher.shape)}")
    if loss_mask is None:
        mask, count = None, torch.tensor(student.shape[0], device=student.device, dtype=torch.int)
    else:
        mask = loss_mask.reshape(-1).to(device=student.device, dtype=torch.float32)
        count = mask.sum().detach().to(torch.int)
    return _FusedMaskedKL.apply(student, teacher, mask), count


_KL_IMPLS = ("fused", "chunked")


@functools.lru_cache(maxsize=None)
def _log_kl_impl(impl: str, dtype: torch.dtype) -> None:
    how = "FLA's fused kl_div_kernel" if impl == "fused" else "the chunked PyTorch loop"
    log_rank_0(f"[HyLo] KL(teacher || student) with {how}, on {dtype} logits")


def teacher_kl(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, loss_mask: Optional[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """KL(teacher || student) summed over ``loss_mask`` with the configured ``hylo_kl_impl``."""
    from megatron.training import get_args

    args = get_args()
    impl = getattr(args, "hylo_kl_impl", "fused")
    if impl not in _KL_IMPLS:
        raise ValueError(f"hylo_kl_impl must be one of {_KL_IMPLS}, got {impl!r}")
    _log_kl_impl(impl if student_logits.is_cuda else "chunked", student_logits.dtype)
    if impl == "fused":
        return masked_fused_kl(student_logits, teacher_logits, loss_mask)
    return masked_chunked_kl(
        student_logits,
        teacher_logits,
        loss_mask,
        chunk_size=int(getattr(args, "hylo_kl_chunk_size", _KL_CHUNK)),
    )


def _kl_loss_result(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, loss_mask: Optional[torch.Tensor]
):
    from megatron.training import get_args

    loss, count = teacher_kl(student_logits, teacher_logits.detach(), loss_mask)
    weighted_loss = loss * float(getattr(get_args(), "hylo_kl_weight", 1.0))
    return _loss_result(weighted_loss, count, {"hylo kl": loss.detach()})


def _logits_kwargs(stage: str) -> dict:
    """Keeps Float16Module's bf16/fp16 logits for the fused KL, which upcasts them in-kernel.

    Its loss is the one on fp32 copies of those logits, and the gradient reaches the output layer in
    model precision either way, so this only skips two full-vocabulary fp32 copies.
    """
    if stage == "ild":
        return {}
    from megatron.training import get_args

    args = get_args()
    fused = getattr(args, "hylo_kl_impl", "fused") == "fused"
    half = getattr(args, "fp16", False) or getattr(args, "bf16", False)
    if fused and half and torch.cuda.is_available():
        return {"fp32_output": False}
    return {}


@dataclass
class _Capture:
    layer_inputs: list[torch.Tensor] = field(default_factory=list)
    hidden: list[torch.Tensor] = field(default_factory=list)
    mixer: list[torch.Tensor] = field(default_factory=list)
    final: list[torch.Tensor] = field(default_factory=list)

    def clear(self) -> None:
        self.layer_inputs.clear()
        self.hidden.clear()
        self.mixer.clear()
        self.final.clear()

    def ild_hidden(self) -> list[torch.Tensor]:
        """Layer outputs, the last after the final norm, like Hugging Face ``hidden_states[1:]``."""
        if not self.final:
            return list(self.hidden)
        return [*self.hidden[:-1], self.final[-1]]


class HyLoRuntime:
    """Own the frozen teacher and hook state for one Megatron process.

    Only Enhanced-ILD (stage ``ild``) reads the captures, so the pure-KL stage installs no hooks.
    """

    def __init__(self, teacher: torch.nn.Module, stage: str):
        self.teacher = teacher
        self.stage = stage
        self.teacher_capture = _Capture()
        self.student_capture = _Capture()
        self._student_hooked: set[int] = set()
        self._handles: list[Any] = []
        if stage == "ild":
            self._install_teacher_hooks()

    def _install_teacher_hooks(self) -> None:
        decoder = _unwrap(self.teacher).decoder
        self._hook_final(getattr(decoder, "final_layernorm", None), self.teacher_capture)
        for layer in decoder.layers:
            self._handles.append(
                layer.register_forward_pre_hook(
                    lambda _m, args, kwargs, cap=self.teacher_capture: self._capture_input(cap, args, kwargs),
                    with_kwargs=True,
                )
            )
            self._handles.append(
                layer.register_forward_hook(
                    lambda _m, _args, out, cap=self.teacher_capture: cap.hidden.append(_tensor(out))
                )
            )
            # Without grad and in eval mode, Megatron's bias-dropout-add adds the residual into
            # the attention output in place, so keep a copy of the attention output alone.
            self._handles.append(
                layer.self_attention.register_forward_hook(
                    lambda _m, _args, out, cap=self.teacher_capture: cap.mixer.append(_tensor(out).clone())
                )
            )

    @staticmethod
    def _capture_input(cap: _Capture, args: tuple, kwargs: dict):
        value = kwargs.get("hidden_states", args[0] if args else None)
        if value is not None:
            cap.layer_inputs.append(value)
        return args, kwargs

    def _hook_final(self, norm: Optional[torch.nn.Module], cap: _Capture) -> None:
        if norm is not None:
            self._handles.append(
                norm.register_forward_hook(lambda _m, _args, out: cap.final.append(_tensor(out)))
            )

    def ild_captures(self) -> tuple[list, list, list, list]:
        """``enhanced_ild_loss`` arguments: student and teacher hidden, then mixer outputs."""
        if bool(self.student_capture.final) != bool(self.teacher_capture.final):
            raise RuntimeError(
                "Enhanced-ILD needs the final norm output of both models or neither, got "
                f"student={len(self.student_capture.final)}, teacher={len(self.teacher_capture.final)}"
            )
        return (
            self.student_capture.ild_hidden(),
            self.teacher_capture.ild_hidden(),
            self.student_capture.mixer,
            self.teacher_capture.mixer,
        )

    def install_student_hooks(self, model: torch.nn.Module) -> None:
        if self.stage != "ild":
            return
        base = _unwrap(model)
        if id(base) in self._student_hooked:
            return
        self._student_hooked.add(id(base))
        stack = base.decoder
        self._hook_final(getattr(stack, "final_norm", None), self.student_capture)
        mixer_slots = []
        mlp_slots = []
        for idx, (symbol, layer) in enumerate(zip(stack.layer_type_list, stack.layers)):
            value = getattr(symbol, "value", str(symbol))
            if value in ("M", "*"):
                mixer_slots.append((idx, layer, value))
            elif value == "-":
                mlp_slots.append((idx, layer))
        if len(mixer_slots) != len(mlp_slots) or any(
            mlp_idx != mixer_idx + 1 for (mixer_idx, _, _), (mlp_idx, _) in zip(mixer_slots, mlp_slots)
        ):
            raise RuntimeError(
                "HyLo requires each mixer slot to be followed by its MLP slot, got pattern "
                f"{''.join(getattr(s, 'value', str(s)) for s in stack.layer_type_list)}"
            )
        for dense_idx, (_idx, layer, value) in enumerate(mixer_slots):
            self._handles.append(
                layer.register_forward_pre_hook(self._student_teacher_force_hook(dense_idx), with_kwargs=True)
            )
            mixer_module = layer.self_attention if value == "*" else layer.mixer
            self._handles.append(mixer_module.register_forward_hook(self._capture_student_mixer))
        for _idx, layer in mlp_slots:
            self._handles.append(
                layer.register_forward_hook(
                    lambda _m, _args, out, cap=self.student_capture: cap.hidden.append(_tensor(out))
                )
            )

    def _capture_student_mixer(self, module: torch.nn.Module, _args, out) -> None:
        # As for the teacher: without grad or in eval mode, bias-dropout-add adds the residual in place.
        out = _tensor(out)
        if module.training and torch.is_grad_enabled():
            self.student_capture.mixer.append(out)
        else:
            self.student_capture.mixer.append(out.clone())

    def _student_teacher_force_hook(self, dense_idx: int):
        def hook(_module, args, kwargs):
            if dense_idx >= len(self.teacher_capture.layer_inputs):
                raise RuntimeError(f"missing teacher layer input {dense_idx}")
            forced = self.teacher_capture.layer_inputs[dense_idx].detach()
            if "hidden_states" in kwargs:
                kwargs = dict(kwargs)
                kwargs["hidden_states"] = forced
                return args, kwargs
            if not args:
                raise RuntimeError("student mixer received no hidden_states")
            return (forced, *args[1:]), kwargs

        return hook

    def clear(self) -> None:
        self.teacher_capture.clear()
        self.student_capture.clear()

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._student_hooked.clear()


def _load_teacher_envelope(checkpoint: str) -> dict:
    from primus.backends.megatron.checkpoint.hybrid_upcycle import (
        resolve_checkpoint_file,
    )

    envelope = torch.load(resolve_checkpoint_file(checkpoint), map_location="cpu", weights_only=False)
    if not isinstance(envelope, dict):
        raise ValueError(f"teacher checkpoint {checkpoint} is not a mapping")
    return envelope


def _load_teacher_state(teacher: torch.nn.Module, envelope: dict) -> None:
    state = envelope.get("model", envelope)
    result = teacher.load_state_dict(state, strict=False)
    bad_missing = [key for key in result.missing_keys if not key.endswith("_extra_state")]
    bad_unexpected = [key for key in result.unexpected_keys if not key.endswith("_extra_state")]
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            f"teacher checkpoint mismatch; missing={bad_missing[:8]}, unexpected={bad_unexpected[:8]}"
        )


def set_teacher_yarn(config: Any, factor: float, original_max_position_embeddings: int) -> None:
    """Hugging Face ``rope_type: yarn``, which HyLo's ``train_distill.py`` gives the teacher.

    With ``yarn_mscale`` 1 and ``yarn_mscale_all_dim`` 0, Megatron's attention
    scales cos and sin by ``0.1 * ln(factor) + 1``, Hugging Face's attention factor.
    """
    config.yarn_rotary_scaling_factor = factor
    config.yarn_original_max_position_embeddings = original_max_position_embeddings
    config.yarn_beta_fast = 32.0
    config.yarn_beta_slow = 1.0
    config.yarn_mscale = 1.0
    config.yarn_mscale_all_dim = 0.0
    config.yarn_correction_range_round_to_int = True


# The teacher runs in this run's process groups and precision, whatever its checkpoint was saved with.
_RUN_FIELDS = (
    "tensor_model_parallel_size",
    "pipeline_model_parallel_size",
    "context_parallel_size",
    "sequence_parallel",
    "fp16",
    "bf16",
    "params_dtype",
)


def teacher_args_from_checkpoint(args: Any, saved: Any) -> Namespace:
    """The teacher checkpoint's saved args, with this run's parallel layout and precision, and any
    field its Megatron predates taken from this run.

    The teacher is built dense, so its saved ``moe_*`` fields are only the defaults of the Megatron that
    wrote it; newer Megatron rejects some of them (deprecated knobs), so those come from this run too.
    Other saved runtime fields, such as ``seq_length`` and the fusion flags, are kept.
    """
    kept = {
        name: value
        for name, value in vars(saved).items()
        if not name.startswith("moe_") and name not in _RUN_FIELDS
    }
    changed = [
        name
        for name in _RUN_FIELDS
        if hasattr(saved, name) and hasattr(args, name) and getattr(saved, name) != getattr(args, name)
    ]
    if changed:
        log_rank_0(f"[HyLo] the teacher takes this run's {', '.join(changed)}, not its checkpoint's")
    return Namespace(**{**vars(args), **kept})


def _build_teacher(args, pre_process, post_process, pg_collection):
    from megatron.core.models.gpt import GPTModel
    from megatron.core.models.gpt.gpt_layer_specs import (
        get_gpt_layer_with_transformer_engine_spec,
    )
    from megatron.core.transformer.module import Float16Module
    from megatron.training.arguments import core_transformer_config_from_args

    envelope = _load_teacher_envelope(args.hylo_teacher_checkpoint)
    teacher_args = envelope.get("args")
    if teacher_args is None:
        raise ValueError("teacher checkpoint has no saved Megatron args")
    saved_rope_factor = getattr(teacher_args, "rope_scaling_factor", None)
    teacher_args = teacher_args_from_checkpoint(args, teacher_args)
    teacher_config = core_transformer_config_from_args(teacher_args)
    requested_layers = getattr(args, "hylo_teacher_num_layers", None)
    if requested_layers is not None and int(requested_layers) != teacher_config.num_layers:
        raise ValueError(
            f"teacher checkpoint has {teacher_config.num_layers} layers, "
            f"recipe requests {requested_layers}"
        )
    teacher_config.multi_latent_attention = False
    rope_scaling = getattr(args, "hylo_teacher_use_rope_scaling", None)
    if rope_scaling is None:
        rope_scaling = teacher_args.use_rope_scaling
    position_embedding_type = teacher_args.position_embedding_type
    yarn_factor = getattr(args, "hylo_teacher_yarn_factor", None)
    if not unset(yarn_factor):
        set_teacher_yarn(
            teacher_config,
            float(yarn_factor),
            int(args.hylo_teacher_yarn_original_max_position_embeddings),
        )
        position_embedding_type, rope_scaling = "yarn", False
    if rope_scaling and saved_rope_factor is None:
        # A missing field would take this run's Megatron default (8.0), not the teacher's factor.
        raise ValueError(
            "the teacher uses rope scaling but its checkpoint args have no rope_scaling_factor; "
            "re-convert it with native_loader_llama.py or set hylo_teacher_use_rope_scaling: false"
        )
    spec = get_gpt_layer_with_transformer_engine_spec(
        num_experts=None,
        moe_grouped_gemm=False,
        qk_layernorm=False,
        multi_latent_attention=False,
    )
    teacher = GPTModel(
        config=teacher_config,
        transformer_layer_spec=spec,
        vocab_size=teacher_args.padded_vocab_size,
        max_sequence_length=teacher_args.max_position_embeddings,
        pre_process=pre_process,
        post_process=post_process,
        fp16_lm_cross_entropy=teacher_args.fp16_lm_cross_entropy,
        parallel_output=False,
        share_embeddings_and_output_weights=not teacher_args.untie_embeddings_and_output_weights,
        position_embedding_type=position_embedding_type,
        rotary_percent=teacher_args.rotary_percent,
        rotary_base=teacher_args.rotary_base,
        rope_scaling=bool(rope_scaling),
        rope_scaling_factor=getattr(teacher_args, "rope_scaling_factor", 8.0),
        pg_collection=pg_collection,
    )
    _load_teacher_state(teacher, envelope)
    teacher.requires_grad_(False)
    if torch.cuda.is_available():
        teacher.cuda(torch.cuda.current_device())
    if args.fp16 or args.bf16:
        teacher = Float16Module(teacher_config, teacher)
    teacher.eval()
    return teacher


def hylo_builder(args, pre_process, post_process, vp_stage=None, config=None, pg_collection=None):
    """The hybrid student, built as ``model_type: mamba`` builds it, and the frozen dense teacher
    the forward steps run beside it. A new model gets a new teacher."""
    global _RUNTIME
    from primus.backends.megatron.core.models.registry import MODEL_FAMILIES

    mamba = MODEL_FAMILIES["mamba"]
    student = mamba.resolve(mamba.builder)(
        args, pre_process, post_process, vp_stage, config=config, pg_collection=pg_collection
    )
    if _RUNTIME is not None:
        _RUNTIME.remove_hooks()
    teacher = _build_teacher(args, pre_process, post_process, pg_collection)
    _RUNTIME = HyLoRuntime(teacher, str(args.hylo_distill_stage).lower())
    return student


def validate_hylo_args(args: Any) -> None:
    """Reject settings native HyLo does not support, and set the warmup ``hylo_warmup_ratio`` asks for."""
    if int(getattr(args, "tensor_model_parallel_size", 1)) != 1:
        raise ValueError("native HyLo currently requires tensor_model_parallel_size=1")
    if int(getattr(args, "pipeline_model_parallel_size", 1)) != 1:
        raise ValueError("native HyLo currently requires pipeline_model_parallel_size=1")
    if int(getattr(args, "context_parallel_size", 1)) != 1:
        raise ValueError("native HyLo currently requires context_parallel_size=1")
    if not unset(getattr(args, "recompute_granularity", None)):
        raise ValueError("native HyLo does not support activation recompute; unset recompute_granularity")
    stage = str(getattr(args, "hylo_distill_stage", "")).lower()
    if stage not in ("ild", "sft"):
        raise ValueError("hylo_distill_stage must be 'ild' or 'sft'")
    if unset(getattr(args, "hylo_teacher_checkpoint", None)):
        raise ValueError("hylo_teacher_checkpoint is required")
    if not unset(getattr(args, "hylo_teacher_yarn_factor", None)) and unset(
        getattr(args, "hylo_teacher_yarn_original_max_position_embeddings", None)
    ):
        raise ValueError("hylo_teacher_yarn_factor needs hylo_teacher_yarn_original_max_position_embeddings")
    ce_weight = getattr(args, "hylo_ce_weight", None)
    if not unset(ce_weight) and float(ce_weight) != 0.0:
        raise ValueError("HyLo distillation has no cross-entropy term; hylo_ce_weight must be 0")
    if getattr(getattr(args, "lora", None), "enabled", False):
        raise ValueError("native HyLo does not support LoRA")
    if stage == "sft":
        _check_kl_args(args)
    if not unset(getattr(args, "hylo_order_data_dir", None)):
        _check_replay_args(args)
    _derive_warmup(args)


def _check_kl_args(args: Any) -> None:
    impl = getattr(args, "hylo_kl_impl", None)
    impl = "fused" if unset(impl) else str(impl).lower()
    if impl not in _KL_IMPLS:
        raise ValueError(f"hylo_kl_impl must be one of {_KL_IMPLS}, got {args.hylo_kl_impl!r}")
    args.hylo_kl_impl = impl
    if impl == "fused" and torch.cuda.is_available() and _fla_kl_kernel() is None:
        raise ValueError(
            "hylo_kl_impl: fused needs flash-linear-attention's fused_kl_div; install FLA or set hylo_kl_impl: chunked"
        )
    chunk_size = getattr(args, "hylo_kl_chunk_size", None)
    if not unset(chunk_size) and int(chunk_size) <= 0:
        raise ValueError(f"hylo_kl_chunk_size must be positive, got {chunk_size}")
    weight = getattr(args, "hylo_kl_weight", None)
    if not unset(weight) and float(weight) <= 0:
        raise ValueError(f"hylo_kl_weight must be positive, got {weight}")


def _check_replay_args(args: Any) -> None:
    """Replay serves one recorded micro-batch per data-parallel rank per optimizer step."""
    if getattr(args, "stage", None) == "sft":
        raise ValueError("hylo_order_data_dir replays pretraining batches; the SFT trainer would not read it")
    if not unset(getattr(args, "rampup_batch_size", None)):
        raise ValueError("hylo_order_data_dir does not support rampup_batch_size")
    # TP=PP=CP=1, so every rank is a data-parallel rank.
    if args.global_batch_size != args.micro_batch_size * args.world_size:
        raise ValueError(
            "hylo_order_data_dir replays one recorded micro-batch per rank per step; "
            f"global_batch_size={args.global_batch_size} must be micro_batch_size x data-parallel size "
            f"({args.micro_batch_size} x {args.world_size})"
        )


def _derive_warmup(args: Any) -> None:
    """Sets ``lr_warmup_iters`` from ``hylo_warmup_ratio`` the way the Hugging Face Trainer does,
    ``ceil(train_iters * ratio)``, below Megatron's ``lr_warmup_steps < lr_decay_steps`` bound."""
    ratio = getattr(args, "hylo_warmup_ratio", None)
    if unset(ratio):
        return
    if not unset(getattr(args, "lr_warmup_fraction", None)):
        raise ValueError("set hylo_warmup_ratio or lr_warmup_fraction, not both")
    if unset(getattr(args, "train_iters", None)):
        raise ValueError("hylo_warmup_ratio needs train_iters")
    train_iters = int(args.train_iters)
    decay_iters = int(getattr(args, "lr_decay_iters", None) or train_iters)
    warmup = max(0, min(math.ceil(train_iters * float(ratio)), decay_iters - 1))
    previous = getattr(args, "lr_warmup_iters", None)
    if previous not in (None, warmup):
        log_rank_0(f"[HyLo] hylo_warmup_ratio {ratio} sets lr_warmup_iters to {warmup}, not {previous}")
    args.lr_warmup_iters = warmup


def train_valid_test_datasets_provider(train_val_test_num_samples, vp_stage=None):
    """The hybrid script's datasets, or with ``hylo_order_data_dir`` set, a reference HyLo run's
    recorded batches (``HyLoOrderDataset``) in its order. Replay builds no validation or test set."""
    from megatron.core import parallel_state
    from megatron.training import get_args, print_rank_0

    from primus.backends.megatron.training.hylo_order_dataset import HyLoOrderDataset

    args = get_args()
    if unset(getattr(args, "hylo_order_data_dir", None)):
        return hybrid_pretrain_module().train_valid_test_datasets_provider(
            train_val_test_num_samples, vp_stage=vp_stage
        )
    train_ds = HyLoOrderDataset(
        args.hylo_order_data_dir,
        seq_length=args.seq_length,
        micro_batch_size=args.micro_batch_size,
        data_parallel_size=parallel_state.get_data_parallel_world_size(),
    )
    if len(train_ds) < args.train_iters * args.global_batch_size:
        raise ValueError(
            f"{args.hylo_order_data_dir} has {train_ds.steps} recorded steps, "
            f"fewer than train_iters={args.train_iters}"
        )
    print_rank_0(f"> HyLo-order dataset: {train_ds.steps} steps from {args.hylo_order_data_dir}")
    return train_ds, None, None


def sft_real_tokens(tokens: torch.Tensor, loss_mask: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Real-token mask, (sequence, batch), of an SFT micro-batch, from its (batch, sequence) tensors.

    The SFT dataset pads each sample at its end with ``pad_id``, so its real tokens run through the
    later of its last token that is not ``pad_id`` and its last supervised token: the pad token can
    be the EOS the dataset appends to a supervised response. ``loss_mask`` is in label space,
    ``loss_mask[i]`` weighting the target at ``i + 1``. Prompt and template tokens count, as
    HyLo's ``attention_mask`` and the packed data do.
    """
    supervised_inputs = F.pad(loss_mask[..., :-1], (1, 0)) > 0
    real = ((tokens != pad_id) | supervised_inputs).to(torch.int32)
    real_from_here = torch.flip(torch.cumsum(torch.flip(real, dims=[-1]), dim=-1), dims=[-1])
    return (real_from_here > 0).transpose(0, 1)


@functools.lru_cache(maxsize=1)
def _sft_pad_id() -> int:
    from megatron.training import get_tokenizer

    from primus.backends.megatron.sft.preprocessing import _resolve_pad_token_id

    return _resolve_pad_token_id(get_tokenizer())


def _ild_count(loss: torch.Tensor) -> torch.Tensor:
    # Enhanced-ILD is already a per-token mean, and Megatron divides each
    # micro-batch loss by this count, so one micro-batch counts once.
    return torch.ones((), dtype=torch.int, device=loss.device)


def _loss_result(loss: torch.Tensor, tokens: torch.Tensor, metrics: dict[str, torch.Tensor]):
    report = {
        name: torch.cat([value.detach().float().view(1), tokens.detach().float().view(1)])
        for name, value in metrics.items()
    }
    return loss, tokens, report


def forward_step(data_iterator, model, return_schedule_plan=False):
    """Megatron forward step on a hybrid-script batch: the frozen teacher, then the student."""
    if return_schedule_plan:
        raise NotImplementedError("HyLo distillation does not support schedule plans")
    assert _RUNTIME is not None
    tokens, labels, loss_mask, attention_mask, position_ids = hybrid_batch_getter()(data_iterator)
    _RUNTIME.install_student_hooks(model)
    _RUNTIME.clear()
    logits_kwargs = _logits_kwargs(_RUNTIME.stage)
    with torch.no_grad():
        teacher_logits = _RUNTIME.teacher(tokens, position_ids, attention_mask, labels=None, **logits_kwargs)
    student_logits = model(tokens, position_ids, attention_mask, labels=None, **logits_kwargs)

    def loss_func(_output):
        if _RUNTIME.stage == "ild":
            loss, parts = enhanced_ild_loss(*_RUNTIME.ild_captures())
            return _loss_result(loss, _ild_count(loss), {"hylo ild": loss.detach(), **parts})
        return _kl_loss_result(student_logits, teacher_logits, loss_mask)

    return student_logits, loss_func


def create_sft_forward_step():
    """SFT forward step for the exact HyLo objectives, in place of the SFT trainer's."""
    from primus.backends.megatron.sft.forward_step import _empty_loss_result

    def forward_step(data_iterator, model, return_schedule_plan=False):
        if return_schedule_plan:
            raise NotImplementedError("HyLo SFT does not support schedule plans")
        assert _RUNTIME is not None
        if data_iterator is None:
            return None, lambda _output: _empty_loss_result()
        try:
            batch = next(data_iterator)
        except StopIteration:
            return None, lambda _output: _empty_loss_result()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokens = batch["input_ids"].to(device=device, dtype=torch.long)
        loss_mask = batch["loss_mask"].to(device=device, dtype=torch.float32)
        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)
            loss_mask = loss_mask.unsqueeze(0)
        position_ids = torch.arange(tokens.shape[1], device=device).unsqueeze(0).expand_as(tokens)
        _RUNTIME.install_student_hooks(model)
        _RUNTIME.clear()
        logits_kwargs = _logits_kwargs(_RUNTIME.stage)
        with torch.no_grad():
            teacher_logits = _RUNTIME.teacher(tokens, position_ids, None, labels=None, **logits_kwargs)
        student_logits = model(tokens, position_ids, None, labels=None, **logits_kwargs)

        def loss_func(_output):
            real = sft_real_tokens(tokens, loss_mask, _sft_pad_id())
            if _RUNTIME.stage == "ild":
                loss, parts = enhanced_ild_loss(*_RUNTIME.ild_captures(), token_mask=real)
                return _loss_result(loss, _ild_count(loss), {"hylo ild": loss.detach(), **parts})
            # KL over every real target, prompt and template included, as HyLo and the packed data do.
            kl_mask = F.pad(real.transpose(0, 1)[..., 1:].to(loss_mask.dtype), (0, 1))
            return _kl_loss_result(student_logits, teacher_logits, kl_mask)

        return student_logits, loss_func

    return forward_step
