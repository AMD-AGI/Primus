###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""MapAnything wrapped for the Primus vision trainer.

The core model and loss modules live in the in-tree ``mapanything`` package
(with encoder / multi-view transformer / head building blocks provided by
``uniception``). This class handles checkpoint/HF loading, fp32 criterion
evaluation, view-count loss scaling, and submodule parameter groups.
"""

from __future__ import annotations

import copy
import gc
import math
from typing import Any

import torch
import torch.distributed as dist

from primus.backends.vision.models.interface import VisionModelForTraining
from primus.core.utils.module_utils import log_rank_0

_PRETRAINED_SKIP = {"", "none", "null", "random"}

_IGNORE_KEYS = frozenset(
    {
        "depthmap",
        "dataset",
        "label",
        "instance",
        "idx",
        "true_shape",
        "rng",
        "data_norm_type",
    }
)

_DEFAULT_TRAIN_CRITERION = (
    "ConfAndExcludeTopNPercentPixelLoss("
    "FactoredGeometryScaleRegr3DPlusNormalGMLoss("
    "RobustRegressionLoss(alpha=0.5, scaling_c=0.05), "
    "norm_mode='avg_dis', depth_type_for_loss='depth_along_ray', "
    "loss_in_log=True, flatten_across_image_only=True, "
    "compute_absolute_pose_loss=True, compute_pairwise_relative_pose_loss=True, "
    "convert_predictions_to_view0_frame=False, compute_world_frame_points_loss=True, "
    "apply_normal_and_gm_loss_to_synthetic_data_only=True, "
    "cam_frame_points_loss_weight=0.1, depth_loss_weight=0.1, "
    "ray_directions_loss_weight=0.1, pose_quats_loss_weight=0.1, "
    "pose_trans_loss_weight=0.1, scale_loss_weight=0.1, "
    "world_frame_points_loss_weight=1, normal_loss_weight=0.3, gm_loss_weight=0.3), "
    "conf_alpha=0.2, top_n_percent=5, apply_to_real_data_only=True, "
    "conf_loss_set_indices=[0], exclude_loss_set_indices=[1, 2]) "
    "+ 0.03 * NonAmbiguousMaskLoss(BCELoss())"
)

_DEFAULT_EVAL_CRITERION = (
    "ExcludeTopNPercentPixelLoss("
    "FactoredGeometryScaleRegr3DPlusNormalGMLoss("
    "RobustRegressionLoss(alpha=0.5, scaling_c=0.05), "
    "norm_mode='avg_dis', depth_type_for_loss='depth_along_ray', "
    "loss_in_log=True, flatten_across_image_only=True, "
    "compute_absolute_pose_loss=True, compute_pairwise_relative_pose_loss=True, "
    "convert_predictions_to_view0_frame=False, compute_world_frame_points_loss=True, "
    "apply_normal_and_gm_loss_to_synthetic_data_only=True, "
    "cam_frame_points_loss_weight=0.1, depth_loss_weight=0.1, "
    "ray_directions_loss_weight=0.1, pose_quats_loss_weight=0.1, "
    "pose_trans_loss_weight=0.1, scale_loss_weight=0.1, "
    "world_frame_points_loss_weight=1, normal_loss_weight=0.3, gm_loss_weight=0.3), "
    "top_n_percent=5, apply_to_real_data_only=True, loss_set_indices=[0, 1, 2]) "
    "+ 0.03 * NonAmbiguousMaskLoss(BCELoss())"
)


def _resolve_special_floats(value: Any) -> Any:
    """Recursively convert ``'inf'`` / ``'-inf'`` strings in nested configs to floats."""
    if isinstance(value, dict):
        return {k: _resolve_special_floats(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve_special_floats(v) for v in value]
    if isinstance(value, str):
        low = value.strip().lower()
        if low == "inf":
            return math.inf
        if low == "-inf":
            return -math.inf
    return value


def _default_encoder_config() -> dict[str, Any]:
    return {
        "encoder_str": "dinov2",
        "name": "dinov2_large",
        "data_norm_type": "dinov2",
        "size": "large",
        "with_registers": False,
        "uses_torch_hub": True,
        "gradient_checkpointing": False,
    }


def _default_info_sharing_config() -> dict[str, Any]:
    return {
        "model_type": "alternating_attention",
        "model_return_type": "intermediate_features",
        "custom_positional_encoding": None,
        "module_args": {
            "name": "aat_24_layers_ifr",
            "indices": [11, 17],
            "norm_intermediate": True,
            "size": "24_layers",
            "depth": 24,
            "distinguish_ref_and_non_ref_views": True,
            "gradient_checkpointing": False,
        },
    }


def _default_pred_head_config() -> dict[str, Any]:
    return {
        "type": "dpt+pose",
        "feature_head": {
            "feature_dim": 256,
            "hooks": [0, 1, 2, 3],
            "checkpoint_gradient": False,
        },
        "regressor_head": {
            "output_dim": 6,
            "checkpoint_gradient": False,
        },
        "pose_head": {
            "num_resconv_block": 2,
            "rot_representation_dim": 4,
        },
        "scale_head": {
            "output_dim": 1,
        },
        "adaptor_type": "raydirs+depth+pose+confidence+mask",
        "dpt_adaptor": {
            "name": "raydirs+depth+pose+confidence+mask+scale",
            "ray_directions_mode": "linear",
            "ray_directions_normalize_to_unit_sphere": True,
            "ray_directions_normalize_to_unit_image_plane": False,
            "ray_directions_vmin": -math.inf,
            "ray_directions_vmax": math.inf,
            "ray_directions_clamp_min_of_z_dir": False,
            "ray_directions_z_dir_min": -math.inf,
            "depth_mode": "exp",
            "depth_vmin": 0,
            "depth_vmax": math.inf,
            "confidence_type": "exp",
            "confidence_vmin": 1,
            "confidence_vmax": math.inf,
        },
        "pose_adaptor": {
            "name": "raydirs+depth+pose+confidence+mask+scale",
            "cam_trans_mode": "linear",
            "cam_trans_vmin": -math.inf,
            "cam_trans_vmax": math.inf,
            "quaternions_mode": "linear",
            "quaternions_normalize": True,
            "quaternions_vmin": -math.inf,
            "quaternions_vmax": math.inf,
        },
        "scale_adaptor": {
            "name": "raydirs+depth+pose+confidence+mask+scale",
            "mode": "exp",
            "vmin": 1.0e-8,
            "vmax": math.inf,
        },
        "gradient_checkpointing": False,
    }


def _default_geometric_input_config() -> dict[str, Any]:
    return {
        "ray_dirs_encoder_config": {
            "name": "ray_dirs_encoder",
            "in_chans": 3,
            "encoder_str": "dense_rep_encoder",
            "apply_pe": False,
        },
        "depth_encoder_config": {
            "name": "depth_encoder",
            "in_chans": 1,
            "encoder_str": "dense_rep_encoder",
            "apply_pe": False,
        },
        "cam_rot_encoder_config": {
            "name": "cam_rot_quats_encoder",
            "in_chans": 4,
            "encoder_str": "global_rep_encoder",
        },
        "cam_trans_encoder_config": {
            "name": "cam_trans_encoder",
            "in_chans": 3,
            "encoder_str": "global_rep_encoder",
        },
        "scale_encoder_config": {
            "name": "scale_encoder",
            "in_chans": 1,
            "encoder_str": "global_rep_encoder",
        },
        "overall_prob": 0.9,
        "dropout_prob": 0.05,
        "ray_dirs_prob": 0.5,
        "depth_prob": 0.5,
        "cam_prob": 0.5,
        "sparse_depth_prob": 0.5,
        "sparsification_removal_percent": 0.9,
        "depth_scale_norm_all_prob": 0.05,
        "pose_scale_norm_all_prob": 0.05,
    }


def _deep_merge(base: dict[str, Any], override: dict[str, Any] | None) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    if not override:
        return merged
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _build_criterion(expr: str):
    from primus.backends.vision.mapanything.train import losses as ma_losses

    namespace = {name: getattr(ma_losses, name) for name in dir(ma_losses) if not name.startswith("_")}
    return eval(expr, {"__builtins__": {}}, namespace)  # noqa: S307 - same criterion expression as upstream


def _load_checkpoint(model: torch.nn.Module, path: str) -> None:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        incoming = load_file(path)
    elif path.endswith((".pth", ".pt", ".ckpt")):
        incoming = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(incoming, dict):
            if "model" in incoming and isinstance(incoming["model"], dict):
                incoming = incoming["model"]
            elif "state_dict" in incoming and isinstance(incoming["state_dict"], dict):
                incoming = incoming["state_dict"]
    else:
        raise ValueError(f"Unsupported MapAnything checkpoint format: {path}")

    current = model.state_dict()
    matched = 0
    for key, value in current.items():
        loaded = incoming.get(key)
        if loaded is not None and loaded.shape == value.shape:
            current[key] = loaded
            matched += 1
    model.load_state_dict(current, strict=False)
    print(f"[Primus:Vision] loaded {matched}/{len(current)} MapAnything tensors from {path}", flush=True)
    del incoming, current
    gc.collect()


def _mapanything_aiter_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Zero-copy aiter flash_attn wrapper for MapAnything's (B, H, N, D) SDPA calls.

    UniCeption produces q/k/v via permute from (B, N, H, D) and immediately does
    ``out.transpose(1, 2).reshape(B, N, C)`` after SDPA. Avoiding redundant
    ``.contiguous()`` copies on stride-1-last-dim inputs and on ``out.transpose(1, 2)``
    eliminates 4 full-tensor copies per attention layer while staying on aiter.
    """
    import aiter

    orig_dtype = q.dtype
    if orig_dtype not in (torch.float16, torch.bfloat16):
        q = q.to(torch.bfloat16)
        k = k.to(torch.bfloat16)
        v = v.to(torch.bfloat16)
    q_b = q.transpose(1, 2)
    k_b = k.transpose(1, 2)
    v_b = v.transpose(1, 2)
    if q_b.stride(-1) != 1:
        q_b = q_b.contiguous()
    if k_b.stride(-1) != 1:
        k_b = k_b.contiguous()
    if v_b.stride(-1) != 1:
        v_b = v_b.contiguous()
    out = aiter.flash_attn_func(
        q_b,
        k_b,
        v_b,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        return_lse=torch.is_grad_enabled(),
    )
    if isinstance(out, tuple):
        out = out[0]
    out = out.transpose(1, 2)
    if out.dtype != orig_dtype:
        out = out.to(orig_dtype)
    return out


def _prewarm_aiter_flash_attn() -> None:
    """Compile aiter mha_fwd/mha_bwd on rank 0 first so 8-rank DDP has no JIT lock race."""
    if not torch.cuda.is_available():
        return
    try:
        import aiter

        if not hasattr(aiter, "flash_attn_func"):
            return

        def _warmup_one():
            dev = torch.device("cuda", torch.cuda.current_device())
            q = torch.zeros(1, 16, 2, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
            k = torch.zeros(1, 16, 2, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
            v = torch.zeros(1, 16, 2, 64, device=dev, dtype=torch.bfloat16, requires_grad=True)
            out = aiter.flash_attn_func(
                q,
                k,
                v,
                dropout_p=0.0,
                softmax_scale=None,
                causal=False,
                window_size=(-1, -1),
                return_lse=True,
            )
            if isinstance(out, tuple):
                out = out[0]
            out.sum().backward()

        if dist.is_available() and dist.is_initialized():
            if dist.get_rank() == 0:
                try:
                    _warmup_one()
                except Exception as exc:
                    log_rank_0(f"[Primus:Vision] aiter prewarm failed: {exc}")
            dist.barrier()
        else:
            try:
                _warmup_one()
            except Exception as exc:
                log_rank_0(f"[Primus:Vision] aiter prewarm failed: {exc}")
    except Exception:
        pass


def _try_install_dinov2_aiter_attention(mapanything_model: torch.nn.Module) -> None:
    """Route DINOv2 encoder attention through native (B, N, H, D) zero-copy aiter when requested."""
    import os

    if os.environ.get("VISION_ATTN_BACKEND", "aiter").strip().lower() != "aiter":
        return
    try:
        import aiter

        if not hasattr(aiter, "flash_attn_func"):
            return
        encoder = getattr(mapanything_model, "encoder", None)
        dino_model = getattr(encoder, "model", None)
        blocks = getattr(dino_model, "blocks", None)
        if not blocks:
            return

        for blk in blocks:
            attn = getattr(blk, "attn", None)
            if attn is None or getattr(attn, "_primus_mapanything_aiter", False):
                continue
            # UniCeption's _AttentionWrapper wraps the original DINOv2 Attention in .attn
            inner = getattr(attn, "attn", attn)
            if not (hasattr(inner, "qkv") and hasattr(inner, "proj") and hasattr(inner, "num_heads")):
                continue
            orig_fwd = attn.forward

            def _make_fwd(_inner, _orig):
                def _dino_aiter_fwd(x, attn_bias=None):
                    if attn_bias is not None or not x.is_cuda or x.ndim != 3:
                        return _orig(x, attn_bias=attn_bias)
                    B, N, C = x.shape
                    head_dim = C // _inner.num_heads
                    if head_dim > 256:
                        return _orig(x, attn_bias=attn_bias)
                    qkv = _inner.qkv(x).reshape(B, N, 3, _inner.num_heads, head_dim)
                    q, k, v = qkv.unbind(2)
                    orig_dtype = q.dtype
                    if orig_dtype not in (torch.float16, torch.bfloat16):
                        q = q.to(torch.bfloat16)
                        k = k.to(torch.bfloat16)
                        v = v.to(torch.bfloat16)
                    out = aiter.flash_attn_func(
                        q,
                        k,
                        v,
                        dropout_p=0.0,
                        softmax_scale=None,
                        causal=False,
                        window_size=(-1, -1),
                        return_lse=torch.is_grad_enabled(),
                    )
                    if isinstance(out, tuple):
                        out = out[0]
                    if out.dtype != orig_dtype:
                        out = out.to(orig_dtype)
                    out = out.reshape(B, N, C)
                    out = _inner.proj(out)
                    if hasattr(_inner, "proj_drop"):
                        out = _inner.proj_drop(out)
                    return out

                return _dino_aiter_fwd

            attn.forward = _make_fwd(inner, orig_fwd)
            attn._primus_mapanything_aiter = True
    except Exception:
        pass


def _try_install_aiter_attention() -> None:
    """Route UniCeption's transformer attention through zero-copy aiter when requested."""
    import os

    if os.environ.get("VISION_ATTN_BACKEND", "aiter").strip().lower() != "aiter":
        return
    try:
        import aiter
        import uniception.models.utils.transformer_blocks as uc_blocks

        from primus.backends.vision.attention import _FunctionalWithAttention

        if not hasattr(aiter, "flash_attn_func"):
            return
        if not (hasattr(uc_blocks, "F") and hasattr(uc_blocks.F, "scaled_dot_product_attention")):
            return
        if getattr(uc_blocks.F, "_primus_mapanything_aiter", False):
            return

        _prewarm_aiter_flash_attn()
        original_sdpa = uc_blocks.F.scaled_dot_product_attention

        def wrapped_sdpa(
            query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs
        ):
            if (
                attn_mask is None
                and dropout_p == 0.0
                and not is_causal
                and scale is None
                and not kwargs
                and query.is_cuda
                and query.ndim == 4
                and query.shape[-1] <= 256
            ):
                try:
                    return _mapanything_aiter_attention(query, key, value)
                except Exception:
                    pass
            return original_sdpa(
                query,
                key,
                value,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                is_causal=is_causal,
                scale=scale,
                **kwargs,
            )

        proxy = _FunctionalWithAttention(uc_blocks.F, wrapped_sdpa)
        proxy._primus_mapanything_aiter = True
        uc_blocks.F = proxy
    except Exception:
        pass


def _build_mapanything_instance(config: dict[str, Any]):
    from primus.backends.vision.mapanything.models.mapanything.model import MapAnything

    pretrained = str(config.get("pretrained") or "").strip()
    is_local_ckpt = pretrained.endswith((".safetensors", ".pth", ".pt", ".ckpt"))
    is_hf_repo = pretrained.lower() not in _PRETRAINED_SKIP and not is_local_ckpt

    def _construct():
        if is_hf_repo:
            model = MapAnything.from_pretrained(pretrained)
            # Apply optional geometric_input_config overrides (e.g. aug_training probabilities)
            if config.get("geometric_input_config"):
                model.geometric_input_config = _deep_merge(
                    model.geometric_input_config,
                    _resolve_special_floats(config["geometric_input_config"]),
                )
            return model

        encoder_cfg = _deep_merge(
            _default_encoder_config(),
            _resolve_special_floats(config.get("encoder_config")),
        )
        info_sharing_cfg = _deep_merge(
            _default_info_sharing_config(),
            _resolve_special_floats(config.get("info_sharing_config")),
        )
        pred_head_cfg = _deep_merge(
            _default_pred_head_config(),
            _resolve_special_floats(config.get("pred_head_config")),
        )
        geom_cfg = _deep_merge(
            _default_geometric_input_config(),
            _resolve_special_floats(config.get("geometric_input_config")),
        )
        model = MapAnything(
            name=str(config.get("model_name", "mapanything")),
            encoder_config=encoder_cfg,
            info_sharing_config=info_sharing_cfg,
            pred_head_config=pred_head_cfg,
            geometric_input_config=geom_cfg,
            pretrained_checkpoint_path=config.get("pretrained_checkpoint_path"),
            load_specific_pretrained_submodules=bool(
                config.get("load_specific_pretrained_submodules", False)
            ),
            specific_pretrained_submodules=config.get("specific_pretrained_submodules"),
            torch_hub_force_reload=bool(config.get("torch_hub_force_reload", False)),
            use_register_tokens_from_encoder=bool(config.get("use_register_tokens_from_encoder", False)),
            info_sharing_mlp_layer_str=str(config.get("info_sharing_mlp_layer_str", "mlp")),
        )
        if is_local_ckpt:
            _load_checkpoint(model, pretrained)
        return model

    # Avoid multi-rank download races when fetching from HuggingFace or torch.hub.
    if dist.is_available() and dist.is_initialized():
        rank = dist.get_rank()
        if rank == 0:
            model = _construct()
        dist.barrier()
        if rank != 0:
            model = _construct()
        return model
    return _construct()


class MapAnythingForTraining(VisionModelForTraining):
    """Primus training wrapper around ``MapAnything``."""

    def __init__(self, config: dict[str, Any]):
        super().__init__()
        self.config = config
        self.eval_mode = False
        _try_install_aiter_attention()

        self.mapanything = _build_mapanything_instance(config)
        _try_install_dinov2_aiter_attention(self.mapanything)
        train_expr = str(config.get("train_criterion") or _DEFAULT_TRAIN_CRITERION)
        eval_expr = str(config.get("eval_criterion") or _DEFAULT_EVAL_CRITERION)
        self.train_criterion = _build_criterion(train_expr)
        self.eval_criterion = _build_criterion(eval_expr)

        self._frozen = [str(name) for name in (config.get("freeze_params") or []) if str(name).strip()]
        self._base_lr = float(config.get("base_lr", 1.0e-4))
        self._weight_decay = float(config.get("weight_decay", 0.05))
        self._submodule_configs = copy.deepcopy(config.get("submodule_configs") or {})
        self._scale_loss_by_views = bool(config.get("scale_loss_by_views", True))
        # Optional geometric input encoders are randomly dropped per batch during training.
        self.find_unused_parameters = True

    def block_classes(self) -> tuple[type, ...]:
        classes: list[type] = []
        try:
            from uniception.models.utils.transformer_blocks import (
                CrossAttentionBlock,
                SelfAttentionBlock,
            )

            classes.extend([SelfAttentionBlock, CrossAttentionBlock])
        except Exception:
            pass
        # Also detect DINOv2 encoder block class dynamically if present.
        encoder = getattr(self.mapanything, "encoder", None)
        if encoder is not None:
            for module in encoder.modules():
                if type(module).__name__ in {"Block", "NestedTensorBlock"} and type(module) not in classes:
                    classes.append(type(module))
        return tuple(classes)

    def param_groups(self) -> list[dict]:
        from primus.backends.vision.mapanything.utils.train_tools import (
            get_parameter_groups,
        )

        for name, param in self.mapanything.named_parameters():
            if any(token in name for token in self._frozen):
                param.requires_grad = False

        groups, _, _ = get_parameter_groups(
            self.mapanything,
            lr=self._base_lr,
            weight_decay=self._weight_decay,
            submodule_configs=self._submodule_configs,
            warn_not_in_submodule=False,
        )
        if not groups:
            raise RuntimeError(
                "MapAnything has no trainable parameters. Check freeze_params / submodule_configs."
            )
        return groups

    def export_state_dict(self) -> dict[str, torch.Tensor]:
        return self.mapanything.state_dict()

    def _move_views(self, batch: list[dict[str, Any]], device: torch.device) -> list[dict[str, Any]]:
        moved: list[dict[str, Any]] = []
        for view in batch:
            item: dict[str, Any] = {}
            for key, value in view.items():
                if key not in _IGNORE_KEYS and torch.is_tensor(value):
                    item[key] = value.to(device, non_blocking=True)
                else:
                    item[key] = value
            moved.append(item)
        return moved

    def forward(self, batch) -> torch.Tensor:
        device = next(self.parameters()).device
        views = self._move_views(batch, device)
        preds = self.mapanything(views)
        criterion = self.eval_criterion if self.eval_mode else self.train_criterion
        with torch.amp.autocast(device_type=device.type, enabled=False):
            loss, loss_details = criterion(views, preds)
        n_views = len(views)
        if self._scale_loss_by_views and n_views > 2:
            loss = loss * (2.0 / n_views)

        images = views[0]["img"]
        metrics: dict[str, torch.Tensor | float] = {
            "num_images": float(images.shape[0] * n_views),
            "loss": loss.detach(),
        }
        # Keep only top-level summary terms (not 60+ per-view GPU scalars) to avoid per-key D2H syncs.
        if isinstance(loss_details, dict):
            for key, value in loss_details.items():
                if not isinstance(value, (int, float)):
                    continue
                if "_view" in key or "view_" in key:
                    continue
                metrics[key] = float(value)
            # Positive geometric regression score without the confidence term.
            pts3d = float(metrics.get("FactoredGeometryScaleRegr3DPlusNormalGMLoss_pts3d_avg", 0.0))
            depth = float(metrics.get("FactoredGeometryScaleRegr3DPlusNormalGMLoss_depth_along_ray_avg", 0.0))
            rays = float(metrics.get("FactoredGeometryScaleRegr3DPlusNormalGMLoss_ray_directions_avg", 0.0))
            p_rot = float(metrics.get("FactoredGeometryScaleRegr3DPlusNormalGMLoss_pose_quats_avg", 0.0))
            p_trans = float(metrics.get("FactoredGeometryScaleRegr3DPlusNormalGMLoss_pose_trans_avg", 0.0))
            mask = float(metrics.get("NonAmbiguousMaskLoss_mask_avg", 0.0))
            metrics["geom_loss_no_conf"] = (
                pts3d + 0.1 * depth + 0.1 * rays + 0.1 * p_rot + 0.1 * p_trans + 0.03 * mask
            )
            metrics["pts3d"] = pts3d
            metrics["depth"] = depth
            metrics["pose_t"] = p_trans
            metrics["mask"] = mask
        self.last_metrics = metrics
        return loss


def build_mapanything_model(model_config: dict[str, Any]) -> MapAnythingForTraining:
    return MapAnythingForTraining(model_config)
