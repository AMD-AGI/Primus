###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""WorldMirror wrapped for the Primus vision trainer.

The network and the loss modules live in the in-tree ``worldmirror`` package.
This class samples the conditioning flags, runs the loss container, and exposes
the stage-1 and stage-2 parameter groups. It does not start Lightning.
"""

from __future__ import annotations

import gc
import random

import torch

from primus.backends.vision.models.interface import VisionModelForTraining

_PRETRAINED_SKIP = {"random"}
# Learning-rate groups pick parameters whose names contain one of these (VGGT-initialised modules are the backbone).
_DEFAULT_PRETRAINED_PARAMS = ("visual_geometry_transformer.patch_embed",)
_DEFAULT_NEW_PARAMS = ("norm_head", "gs_head", "gs_renderer", "depth_embed", "ray_embed", "pose_embed")
_GROUP_DEFAULTS = {
    "pretrained": 2.0e-5,
    "backbone": 1.0e-4,
    "new": 2.0e-4,
}


def _enabled(config: dict, key: str, default: bool) -> bool:
    value = config.get(key, default)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _load_checkpoint(model, path: str) -> None:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        incoming = load_file(path)
    elif path.endswith(".ckpt") or path.endswith(".pt") or path.endswith(".pth"):
        incoming = torch.load(path, map_location="cpu")
        if isinstance(incoming, dict) and "state_dict" in incoming:
            incoming = incoming["state_dict"]
            incoming = {key.replace("model.", "", 1): value for key, value in incoming.items()}
    else:
        raise ValueError(f"Unsupported WorldMirror checkpoint format: {path}")

    current = model.state_dict()
    matched = 0
    for key, value in current.items():
        loaded = incoming.get(key)
        if loaded is not None and loaded.shape == value.shape:
            current[key] = loaded
            matched += 1
    model.load_state_dict(current, strict=False)
    print(f"[Primus:Vision] loaded {matched}/{len(current)} WorldMirror tensors from {path}", flush=True)
    del incoming, current
    gc.collect()


class WorldMirrorForTraining(VisionModelForTraining):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        # The trainer sets this during eval only: PSNR/SSIM/LPIPS on the target views, not on every train step.
        self.nvs_metrics_enabled = False
        # The trainer sets this during eval when the config fixes the [depth, rays, camera] flags.
        self.eval_condition_flags = None
        import primus.backends.vision.worldmirror.src.models.layers.attention as wm_attention
        from primus.backends.vision.attention import install_aiter_attention

        install_aiter_attention(wm_attention)
        from primus.backends.vision.worldmirror.src.models.models.worldmirror import (
            WorldMirror,
        )
        from primus.backends.vision.worldmirror.training.losses.camera import CameraLoss
        from primus.backends.vision.worldmirror.training.losses.container import (
            LossContainer,
        )
        from primus.backends.vision.worldmirror.training.losses.depth import DepthLoss
        from primus.backends.vision.worldmirror.training.losses.normal import NormalLoss
        from primus.backends.vision.worldmirror.training.losses.point import PointLoss

        enable_cam = _enabled(config, "enable_cam", True)
        enable_pts = _enabled(config, "enable_pts", True)
        enable_depth = _enabled(config, "enable_depth", True)
        enable_norm = _enabled(config, "enable_norm", True)
        enable_gs = _enabled(config, "enable_gs", False)
        enable_cond = _enabled(config, "enable_cond", True)
        self.enable_cond = enable_cond
        self._frozen = [str(name) for name in (config.get("freeze_params") or [])]
        self._group_lrs = {
            "pretrained": float(config.get("pretrained_lr", _GROUP_DEFAULTS["pretrained"])),
            "backbone": float(config.get("backbone_lr", _GROUP_DEFAULTS["backbone"])),
            "new": float(config.get("new_lr", _GROUP_DEFAULTS["new"])),
        }
        self._pretrained_names = list(config.get("pretrained_params") or _DEFAULT_PRETRAINED_PARAMS)
        self._new_names = list(config.get("new_params") or _DEFAULT_NEW_PARAMS)
        flags = dict(
            img_size=int(config.get("img_size", 518)),
            patch_size=int(config.get("patch_size", 14)),
            embed_dim=int(config.get("embed_dim", 1024)),
            gs_dim=int(config.get("gs_dim", 256)),
            enable_cam=enable_cam,
            enable_pts=enable_pts,
            enable_depth=enable_depth,
            enable_norm=enable_norm,
            enable_gs=enable_gs,
            enable_cond=enable_cond,
        )
        pretrained = str(config.get("pretrained") or "").strip()
        if not pretrained or pretrained.lower() in {"none", "null"}:
            raise ValueError(
                "WorldMirror needs model.config.pretrained: a checkpoint file, a Hugging Face repo id, "
                "or 'random' to start from random weights."
            )
        if pretrained.lower() in _PRETRAINED_SKIP:
            self.wm = _construct_worldmirror(WorldMirror, flags)
        elif pretrained.endswith((".safetensors", ".ckpt", ".pt", ".pth")):
            self.wm = _construct_worldmirror(WorldMirror, flags)
            _load_checkpoint(self.wm, pretrained)
        else:
            self.wm = _construct_worldmirror(WorldMirror, flags)
            _load_hub_weights(self.wm, pretrained)

        # Official stage 2 replaces the criterion with the four render losses.
        # Stage 1 keeps camera, point, depth, and normal, and drops the render terms.
        loss_preset = (
            str(config.get("loss_preset") or ("render" if enable_gs else "geometry")).strip().lower()
        )
        losses = []
        weights = []
        if loss_preset != "render":
            losses.extend(
                [
                    CameraLoss(),
                    PointLoss(gamma=1.0, alpha=0.2, gradient_loss_fn="normal", valid_range=0.98),
                    DepthLoss(gamma=1.0, alpha=0.2, gradient_loss_fn="grad", valid_range=0.98),
                    NormalLoss(loss_type="AL", real_weight=1.0, pseudo_weight=1.0, ignore_datasets=[]),
                ]
            )
            weights.extend([5.0, 1.0, 1.0, 1.0])
        if loss_preset != "geometry":
            from primus.backends.vision.worldmirror.training.losses.render import (
                GSDepthLoss,
                RenderDepthLoss,
                RenderMSELoss,
                RenderPerceptualLoss,
            )

            losses.extend(
                [
                    GSDepthLoss(gamma=1.0, alpha=0.2, gradient_loss_fn="grad", valid_range=0.98),
                    RenderMSELoss(mask_mode="target_mask"),
                    RenderPerceptualLoss(mask_mode="target_mask"),
                    RenderDepthLoss(
                        depth_head_sup=True,
                        depth_conf_mask=True,
                        gamma=1.0,
                        alpha=0.2,
                        gradient_loss_fn="grad",
                        valid_range=0.98,
                        mask_mode="context_mask + target_mask",
                    ),
                ]
            )
            weights.extend([0.1, 1.0, 0.05, 0.1])
        self.criterion = LossContainer(
            enable_cam=enable_cam,
            enable_pts=enable_pts,
            enable_depth=enable_depth,
            enable_norm=enable_norm,
            enable_gs=enable_gs,
            losses=losses,
            weights=weights,
        )
        self.find_unused_parameters = True

    def block_classes(self) -> tuple[type, ...]:
        from primus.backends.vision.worldmirror.src.models.layers.block import Block

        return (Block,)

    def param_groups(self) -> list[dict]:
        for name, param in self.wm.named_parameters():
            param.requires_grad = not any(token in name for token in self._frozen)
        pretrained, backbone, new = [], [], []
        for name, param in self.wm.named_parameters():
            if not param.requires_grad:
                continue
            if any(token in name for token in self._new_names):
                new.append(param)
            elif any(token in name for token in self._pretrained_names):
                pretrained.append(param)
            else:
                backbone.append(param)
        groups = []
        for group_name, params in (("pretrained", pretrained), ("backbone", backbone), ("new", new)):
            if params:
                groups.append(
                    {
                        "name": group_name,
                        "params": params,
                        "lr": self._group_lrs[group_name],
                        "weight_decay": 0.1,
                    }
                )
        if not groups:
            raise RuntimeError("WorldMirror has no trainable parameters. Check freeze_params.")
        return groups

    def export_state_dict(self) -> dict[str, torch.Tensor]:
        return self.wm.state_dict()

    def _condition_flags(self) -> list[int]:
        if not self.enable_cond:
            return [0, 0, 0]
        if self.eval_condition_flags is not None:
            return [int(flag) for flag in self.eval_condition_flags]
        return [random.randint(0, 1) for _ in range(3)]

    def forward(self, batch) -> torch.Tensor:
        from primus.backends.vision.worldmirror.training.utils.misc import (
            compose_batches_from_list,
        )

        device = next(self.parameters()).device
        if isinstance(batch, dict):
            views = batch
        else:
            views = compose_batches_from_list(batch, device=device)
        predictions = self.wm(views, cond_flags=self._condition_flags(), is_inference=False)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float32):
            loss, loss_dict = self.criterion(views, predictions)
        images = views["img"]
        metrics: dict[str, torch.Tensor | float] = {"num_images": float(images.shape[0] * images.shape[1])}
        for key, value in loss_dict.items():
            if torch.is_tensor(value):
                metrics[key] = value.detach()
            elif isinstance(value, (int, float)):
                # The render losses report plain floats (render_mse, render_lpips).
                metrics[key] = float(value)
        if self.nvs_metrics_enabled and "rendered_colors" in predictions:
            metrics.update(self._novel_view_metrics(views, predictions))
        metrics["loss"] = loss.detach()
        self.last_metrics = metrics
        return loss

    def _novel_view_metrics(self, views, predictions) -> dict[str, float]:
        """PSNR, SSIM and LPIPS on the target (novel) views of each batch item.

        Uses the same renders as the loss: the Gaussian head renders every view with the ground-truth cameras,
        so these are the novel-view renders the 3DGS head is trained to produce. Views with ``is_target`` set
        are the novel views. Runs in float32 even under bf16 autocast, since SSIM's variances are small.
        """
        from primus.backends.vision.models.nvs_metrics import novel_view_metrics

        rendered = predictions["rendered_colors"]  # [B, V, H, W, 3]
        gt = predictions["gt_colors"]
        valid_all = predictions.get("valid_masks")
        B, V = rendered.shape[:2]
        if "is_target" not in views:
            return {}
        is_target = torch.as_tensor(views["is_target"]).bool().to(rendered.device).reshape(B, V)
        lpips_module = None
        for fn in getattr(self.criterion, "losses", []):
            if getattr(fn, "name", "") == "RenderPerceptualLoss":
                lpips_module = fn.lpips
        preds, gts, valids = [], [], []
        for b in range(B):
            idx = is_target[b].nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            preds.append(rendered[b, idx].permute(0, 3, 1, 2))
            gts.append(gt[b, idx].permute(0, 3, 1, 2))
            if valid_all is not None:
                valids.append(valid_all[b, idx][:, None])
        if not preds:
            return {}
        with torch.amp.autocast(device_type=rendered.device.type, enabled=False):
            return novel_view_metrics(
                torch.cat(preds),
                torch.cat(gts),
                torch.cat(valids) if valids else None,
                lpips_module,
            )


def _construct_worldmirror(model_cls, flags: dict):
    try:
        return model_cls(**flags)
    except ModuleNotFoundError as exc:
        if getattr(exc, "name", "") == "gsplat" or "gsplat" in str(exc):
            raise RuntimeError(
                "WorldMirror's Gaussian head needs the gsplat package. "
                "Set VISION_BUILD_GSPLAT=1 so the install hook builds it."
            ) from exc
        raise


def _load_hub_weights(model, repo_id: str) -> None:
    from pathlib import Path

    from huggingface_hub import snapshot_download

    folder = Path(snapshot_download(repo_id=repo_id))
    matches = list(folder.glob("*.safetensors")) or list(folder.glob("*.bin")) or list(folder.glob("*.pt"))
    if not matches:
        raise FileNotFoundError(f"No weight file in Hugging Face repo {repo_id}")
    _load_checkpoint(model, str(matches[0]))


def build_worldmirror_model(model_config: dict) -> WorldMirrorForTraining:
    return WorldMirrorForTraining(model_config)
