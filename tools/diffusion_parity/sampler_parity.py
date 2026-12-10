#!/usr/bin/env python3
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
"""Sampler parity on real Wan 2.1 weights: ``FlowMatchSampler`` against the stock diffusers ``WanPipeline``.

Three comparisons, written to one JSON file:

ODE      ``FlowMatchSampler(kind="ode")`` against ``WanPipeline`` with its scheduler swapped to
         ``FlowMatchEulerDiscreteScheduler(shift=...)``, with the same noise, the same prompt embeddings, the same
         steps and guidance. The pipeline is built without a tokenizer, text encoder or VAE and called with
         ``prompt_embeds``, ``negative_prompt_embeds`` and ``latents`` (nothing is patched). Reported as the relative
         L2 error of the final latents (the pipeline's output is the reference), in fp32 (exact equality is the strong
         variant) and in bf16, next to the noise floors: a repeat of each side and the bf16-versus-fp32 gap of the pipeline.
SDE      one stochastic trajectory is recorded and ``engine.compute_log_probs`` scores it again:
         ``fp32``            fp32 model, no autocast (a pure consistency check);
         ``bf16_autocast``   fp32 weights with bf16 autocast, recorded and replayed through the same engine;
         ``bf16_rollout``    recorded by a bf16-cast copy of the model (the rollout side of an RL loop), replayed by the
                             engine with bf16 autocast (the trainer side).
         Reported per step as the absolute difference of the per-step log-probabilities.

Wan 2.1 ships a UniPC scheduler; the sampler is an Euler substitute (see ``samplers/flow_match.py``). The pipeline here
is the Euler variant too, so this is a like-for-like check of the Euler loop, not a comparison with the released
UniPC configuration.

Gates (``--strict`` exits 1 when one fails; without it they are only recorded): ODE bf16 relative L2 <= 1e-2, ODE fp32
bit-equal (the stronger variant, recorded), SDE fp32 replay max abs difference <= 1e-3 per step. Tolerances are the
proposed values; the noise floors above are what to read them against.

    python tools/diffusion_parity/sampler_parity.py --out sampler_parity.json
    python tools/diffusion_parity/sampler_parity.py --tiny --device cpu --out /tmp/x.json   # CPU dry run, random tiny Wan

Needs one GPU (about 40 GB) for the real weights; ``--tiny`` needs none.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import glob
import json
import os
import sys
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch  # noqa: E402

DEFAULT_WEIGHTS = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"  # hub id; resolved from the local hub cache only
DEFAULT_PROMPT = "A red fox runs through fresh snow in a pine forest, soft morning light."
DEFAULT_NEGATIVE = "blurry, low quality, static, overexposed, worst quality, deformed"

#: tolerances (proposed values; the report reads them against the measured floors)
GATE_ODE_BF16_REL_L2 = 1e-2
GATE_SDE_FP32_MAX_ABS = 1e-3

#: a random tiny Wan for the CPU dry run: 16 latent channels (the pipeline default), small width and text dim
TINY_WAN_CONFIG = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=2,
    attention_head_dim=16,
    in_channels=16,
    out_channels=16,
    text_dim=24,
    freq_dim=16,
    ffn_dim=48,
    num_layers=2,
)
TINY_TEXT_LEN = 16


# ----------------------------------------------------------------------------- helpers
def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    """``||a - b|| / ||b||`` in float64 (``b`` is the reference)."""
    a, b = a.detach().double().cpu(), b.detach().double().cpu()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().double().cpu() - b.detach().double().cpu()).abs().max())


def resolve_snapshot(path: str) -> str:
    """A diffusers pipeline directory: ``path`` itself, the only snapshot of a hub cache entry, or a hub id
    that is already in the local hub cache (nothing is downloaded)."""
    if not os.path.exists(path) and path.count("/") == 1 and not path.startswith((".", "/")):
        try:
            from huggingface_hub import snapshot_download

            path = snapshot_download(path, local_files_only=True)
        except Exception as exc:  # not cached, or huggingface_hub missing
            raise FileNotFoundError(
                f"{path} is not a directory and not in the local hub cache: {exc}"
            ) from exc
    if os.path.isfile(os.path.join(path, "model_index.json")) or os.path.isdir(
        os.path.join(path, "transformer")
    ):
        return path
    snaps = sorted(glob.glob(os.path.join(path, "snapshots", "*")))
    snaps = [s for s in snaps if os.path.isdir(os.path.join(s, "transformer"))]
    if not snaps:
        raise FileNotFoundError(f"no Wan diffusers snapshot (a directory with transformer/) under {path}")
    return snaps[-1]


def missing_weight_files(snapshot: str) -> List[str]:
    """Files of the real run that are not on disk (the transformer shards, the text encoder, its tokenizer)."""
    need = [
        "transformer/config.json",
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        "text_encoder/config.json",
        "text_encoder/model.safetensors.index.json",
        "tokenizer/tokenizer_config.json",
        "scheduler/scheduler_config.json",
    ]
    out = [f for f in need if not os.path.exists(os.path.join(snapshot, f))]
    for index in (
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        "text_encoder/model.safetensors.index.json",
    ):
        p = os.path.join(snapshot, index)
        if os.path.exists(p):
            with open(p) as f:
                shards = sorted(set(json.load(f)["weight_map"].values()))
            out += [
                os.path.join(os.path.dirname(index), s)
                for s in shards
                if not os.path.exists(os.path.join(snapshot, os.path.dirname(index), s))
            ]
    return out


def _cond(embeds: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {"encoder_hidden_states": embeds}


@contextlib.contextmanager
def strict_fp32():
    """No TF32 anywhere: the fp32 variant is meant to be exact."""
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev


# ----------------------------------------------------------------------------- stock pipeline
def build_stock_pipeline(transformer, shift: float):
    """``WanPipeline`` around ``transformer`` with an Euler flow-matching scheduler; no tokenizer, text encoder or VAE
    (prompt embeddings and latents are passed in, and the output is requested as latents)."""
    from diffusers import FlowMatchEulerDiscreteScheduler, WanPipeline

    pipe = WanPipeline(
        tokenizer=None,
        text_encoder=None,
        vae=None,
        transformer=transformer,
        scheduler=FlowMatchEulerDiscreteScheduler(shift=shift),
    )
    pipe.set_progress_bar_config(disable=True)
    return pipe


def run_stock(pipe, noise, embeds, neg_embeds, *, steps, guidance, height, width, frames) -> torch.Tensor:
    """The pipeline's final latents (float32: the pipeline keeps its state in float32)."""
    with torch.no_grad():
        out = pipe(
            prompt_embeds=embeds,
            negative_prompt_embeds=neg_embeds,
            latents=noise,
            height=height,
            width=width,
            num_frames=frames,
            num_inference_steps=steps,
            guidance_scale=guidance,
            output_type="latent",
            return_dict=True,
        )
    return out.frames.detach().float().cpu()


def run_primus_ode(model, noise, embeds, neg_embeds, *, steps, shift, guidance) -> torch.Tensor:
    """The sampler's final float32 state (the last recorded latent; the returned ``latents`` is rounded to the
    model dtype and would add a bf16 rounding of its own)."""
    from primus.backends.diffusion.diffusers.samplers.config import SamplerConfig
    from primus.backends.diffusion.diffusers.samplers.flow_match import FlowMatchSampler

    sampler = FlowMatchSampler(SamplerConfig(kind="ode", shift=shift, guidance_scale=guidance))
    with torch.no_grad():
        out = sampler.sample(
            model.predict,
            noise,
            _cond(embeds),
            num_steps=steps,
            negative_conditioning=_cond(neg_embeds),
            guidance_scale=guidance,
            record_trajectory=True,
        )
    return out.trajectory.latents[-1].detach().float().cpu()


# ----------------------------------------------------------------------------- ODE
def ode_parity(
    primus_model, stock_model, noise, embeds, neg_embeds, args, dtype: torch.dtype
) -> Tuple[Dict[str, Any], torch.Tensor]:
    """One dtype variant; returns the report and the pipeline's final latents. The models are cast to ``dtype``; the noise is rounded to ``dtype`` once and fed to both sides
    (the pipeline widens it to float32, the sampler keeps a float32 state: the same start)."""
    device = args.device
    p, s = (
        copy.deepcopy(primus_model).to(device, dtype).eval(),
        copy.deepcopy(stock_model).to(device, dtype).eval(),
    )
    n = noise.to(device, dtype)
    e, ne = embeds.to(device, dtype), neg_embeds.to(device, dtype)
    kw = dict(steps=args.steps, guidance=args.guidance)
    pipe = build_stock_pipeline(s, args.shift)
    geo = dict(height=args.height, width=args.width, frames=args.frames)
    t0 = time.time()
    ref = run_stock(pipe, n, e, ne, **kw, **geo)
    ref_again = run_stock(pipe, n, e, ne, **kw, **geo)
    # noise floor of the reference: the same stock pipeline with the math SDPA kernel (a different reduction order)
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        ref_math = run_stock(pipe, n, e, ne, **kw, **geo)
    mine = run_primus_ode(p, n, e, ne, steps=args.steps, shift=args.shift, guidance=args.guidance)
    mine_again = run_primus_ode(p, n, e, ne, steps=args.steps, shift=args.shift, guidance=args.guidance)
    res = {
        "dtype": str(dtype).replace("torch.", ""),
        "rel_l2": rel_l2(mine, ref),
        "max_abs": max_abs(mine, ref),
        "bit_equal": bool(torch.equal(mine, ref)),
        "stock_repeat_rel_l2": rel_l2(ref_again, ref),
        "primus_repeat_rel_l2": rel_l2(mine_again, mine),
        "stock_math_sdpa_rel_l2": rel_l2(ref_math, ref),
        "stock_math_sdpa_max_abs": max_abs(ref_math, ref),
        "ref_norm": float(ref.double().norm()),
        "seconds": round(time.time() - t0, 1),
    }
    del p, s, pipe
    return res, ref


# ----------------------------------------------------------------------------- SDE
def _step_report(replay: torch.Tensor, recorded: torch.Tensor) -> Dict[str, Any]:
    d = (replay.detach().double().cpu() - recorded.detach().double().cpu()).abs()  # [B, steps]
    return {
        "max_abs": float(d.max()),
        "max_abs_per_step": [float(x) for x in d.max(dim=0).values],
        "recorded_mean_per_step": [float(x) for x in recorded.detach().double().cpu().mean(dim=0)],
        "recorded_abs_max": float(recorded.detach().abs().max()),
    }


def sde_parity(primus_model, noise, embeds, neg_embeds, args, mode: str) -> Dict[str, Any]:
    """Record an SDE trajectory and score it again with ``engine.compute_log_probs``. ``mode``: ``fp32``,
    ``bf16_autocast`` or ``bf16_rollout`` (see the module docstring)."""
    from primus.backends.diffusion.diffusers.engine import DiffusersEngine, EngineConfig
    from primus.backends.diffusion.diffusers.samplers.config import SamplerConfig
    from primus.backends.diffusion.diffusers.samplers.flow_match import FlowMatchSampler

    device = args.device
    sampler = FlowMatchSampler(
        SamplerConfig(
            kind="sde", noise_level=args.noise_level, shift=args.shift, guidance_scale=args.guidance
        )
    )
    autocast = None if mode == "fp32" else torch.bfloat16
    engine = DiffusersEngine(
        copy.deepcopy(primus_model), EngineConfig(device=device, autocast_dtype=autocast), sampler=sampler
    )
    engine.initialize()
    # the engine's weights are float32 (fp32 and bf16-autocast variants): the prompt embeds (bf16 from the text encoder)
    # are cast to that dtype here, in the harness
    cond = _cond(embeds.to(device, torch.float32))
    neg = _cond(neg_embeds.to(device, torch.float32))
    gen = torch.Generator().manual_seed(args.seed + 1)
    kw = dict(
        num_steps=args.sde_steps,
        negative_conditioning=neg,
        guidance_scale=args.guidance,
        generator=gen,
        record_trajectory=True,
    )
    t0 = time.time()
    if mode == "bf16_rollout":
        rollout = copy.deepcopy(primus_model).to(device, torch.bfloat16).eval()
        bcond, bneg = _cond(embeds.to(device, torch.bfloat16)), _cond(neg_embeds.to(device, torch.bfloat16))
        kw["negative_conditioning"] = bneg
        with torch.no_grad():
            traj = sampler.sample(rollout.predict, noise.to(device, torch.bfloat16), bcond, **kw).trajectory
        del rollout
    else:
        out = engine.sample(noise.to(device), cond, **kw)
        traj = out.trajectory
    recorded = torch.stack(traj.log_probs, dim=1)
    with torch.no_grad():
        replay = engine.compute_log_probs(traj, cond, negative_conditioning=neg)
    res = _step_report(replay, recorded)
    res.update(
        mode=mode, steps=args.sde_steps, noise_level=args.noise_level, seconds=round(time.time() - t0, 1)
    )
    del engine
    return res


# ----------------------------------------------------------------------------- inputs
def tiny_inputs(args) -> Tuple[Any, Any, torch.Tensor, torch.Tensor]:
    """A random tiny Wan (and its stock twin) with random prompt embeddings, for the CPU dry run."""
    from diffusers import WanTransformer3DModel

    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    torch.manual_seed(args.seed)
    primus_model = PrimusWanTransformer(**TINY_WAN_CONFIG).eval()
    stock_model = WanTransformer3DModel(**TINY_WAN_CONFIG).eval()
    stock_model.load_state_dict(primus_model.state_dict())
    g = torch.Generator().manual_seed(args.seed + 7)
    d = TINY_WAN_CONFIG["text_dim"]
    return (
        primus_model,
        stock_model,
        torch.randn(1, TINY_TEXT_LEN, d, generator=g),
        torch.randn(1, TINY_TEXT_LEN, d, generator=g),
    )


def real_models(snapshot: str):
    from diffusers import WanTransformer3DModel

    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    primus_model = PrimusWanTransformer.load(
        {"load_from_pretrained_path": snapshot}, torch_dtype=torch.float32
    ).eval()
    stock_model = WanTransformer3DModel.from_pretrained(
        snapshot, subfolder="transformer", torch_dtype=torch.float32
    ).eval()
    return primus_model, stock_model


def load_text_pipeline(snapshot: str, dtype: torch.dtype):
    """Stock ``WanPipeline`` with only the tokenizer, text encoder and scheduler (no transformer, no VAE).

    ``from_pretrained`` when the snapshot has ``model_index.json``; otherwise the pipeline is built from its components,
    each loaded by subfolder (the hub cache entry on the node ships no ``model_index.json``)."""
    from diffusers import FlowMatchEulerDiscreteScheduler, WanPipeline

    if os.path.exists(os.path.join(snapshot, "model_index.json")):
        return WanPipeline.from_pretrained(snapshot, vae=None, transformer=None, torch_dtype=dtype)
    from transformers import AutoTokenizer, UMT5EncoderModel

    tok_dir = os.path.join(snapshot, "tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(tok_dir) if os.path.isdir(tok_dir) else None
    text_encoder = UMT5EncoderModel.from_pretrained(snapshot, subfolder="text_encoder", torch_dtype=dtype)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(snapshot, subfolder="scheduler")
    return WanPipeline(
        tokenizer=tokenizer, text_encoder=text_encoder, transformer=None, vae=None, scheduler=scheduler
    )


def encode_prompts(
    snapshot: str, prompt: str, negative: str, device: str
) -> Tuple[torch.Tensor, torch.Tensor]:
    """UMT5 embeddings of the two prompts as the stock pipeline makes them (padded to 512, bf16), on the CPU. The
    text encoder is released before the transformers load."""
    pipe = load_text_pipeline(snapshot, torch.bfloat16)
    pipe.to(device)
    with torch.no_grad():
        e, ne = pipe.encode_prompt(
            prompt=prompt,
            negative_prompt=negative,
            do_classifier_free_guidance=True,
            device=torch.device(device),
            max_sequence_length=512,
        )
    out = e.detach().cpu(), ne.detach().cpu()
    del pipe
    if device != "cpu":
        torch.cuda.empty_cache()
    return out


def scheduler_shift(snapshot: str) -> float:
    with open(os.path.join(snapshot, "scheduler", "scheduler_config.json")) as f:
        return float(json.load(f).get("flow_shift", 3.0))


# ----------------------------------------------------------------------------- driver
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--weights", default=DEFAULT_WEIGHTS, help="Wan 2.1 T2V 1.3B diffusers directory or hub cache entry"
    )
    ap.add_argument("--out", required=True, help="JSON result file")
    ap.add_argument(
        "--tiny", action="store_true", help="random tiny Wan and embeddings instead of real weights (dry run)"
    )
    ap.add_argument("--device", default=None, help="cuda (default when available) or cpu")
    ap.add_argument("--steps", type=int, default=10, help="ODE steps")
    ap.add_argument("--sde-steps", type=int, default=10)
    ap.add_argument("--noise-level", type=float, default=0.7, help="SDE noise scale")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--frames", type=int, default=17)
    ap.add_argument(
        "--shift",
        type=float,
        default=None,
        help="flow shift (default: the snapshot's flow_shift, 3.0 for --tiny)",
    )
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE)
    ap.add_argument("--skip-sde", action="store_true")
    ap.add_argument(
        "--skip-bf16-rollout",
        action="store_true",
        help="skip the bf16-rollout versus autocast-replay SDE variant",
    )
    ap.add_argument("--strict", action="store_true", help="exit 1 when a gate fails")
    args = ap.parse_args(argv)
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.height % 16 or args.width % 16:
        ap.error("height and width must be multiples of 16 (the pipeline's check)")
    if (args.frames - 1) % 4:
        ap.error("frames must be 4k+1")
    return args


def run(args: argparse.Namespace) -> Dict[str, Any]:
    import diffusers

    t_start = time.time()
    meta: Dict[str, Any] = {
        "tool": "sampler_parity",
        "tiny": bool(args.tiny),
        "device": args.device,
        "torch": torch.__version__,
        "diffusers": diffusers.__version__,
        "steps": args.steps,
        "sde_steps": args.sde_steps,
        "noise_level": args.noise_level,
        "guidance": args.guidance,
        "seed": args.seed,
        "geometry": [args.height, args.width, args.frames],
        "gates": {"ode_bf16_rel_l2": GATE_ODE_BF16_REL_L2, "sde_fp32_max_abs": GATE_SDE_FP32_MAX_ABS},
    }
    result: Dict[str, Any] = {"meta": meta, "status": "error"}
    try:
        if args.tiny:
            primus_model, stock_model, embeds, neg_embeds = tiny_inputs(args)
            args.shift = args.shift if args.shift is not None else 3.0
            meta["weights"] = "random tiny Wan"
        else:
            snapshot = resolve_snapshot(args.weights)
            missing = missing_weight_files(snapshot)
            if missing:
                raise FileNotFoundError(f"missing weight files under {snapshot}: {missing}")
            meta["weights"] = snapshot
            args.shift = args.shift if args.shift is not None else scheduler_shift(snapshot)
            embeds, neg_embeds = encode_prompts(snapshot, args.prompt, args.negative_prompt, args.device)
            primus_model, stock_model = real_models(snapshot)
        meta["shift"] = args.shift
        latent_shape = (1, TINY_WAN_CONFIG["in_channels"] if args.tiny else primus_model.config.in_channels,
                        (args.frames - 1) // 4 + 1, args.height // 8, args.width // 8)  # fmt: skip
        noise = torch.randn(
            latent_shape, generator=torch.Generator().manual_seed(args.seed), dtype=torch.float32
        )
        meta["latent_shape"] = list(latent_shape)
        meta["tf32"] = {
            "matmul": torch.backends.cuda.matmul.allow_tf32,
            "cudnn": torch.backends.cudnn.allow_tf32,
        }

        ode: Dict[str, Any] = {}
        with strict_fp32():
            meta["fp32_variant_tf32"] = {"matmul": torch.backends.cuda.matmul.allow_tf32}
            ode["fp32"], ref32 = ode_parity(
                primus_model, stock_model, noise, embeds, neg_embeds, args, torch.float32
            )
        ode["bf16"], ref16 = ode_parity(
            primus_model, stock_model, noise, embeds, neg_embeds, args, torch.bfloat16
        )
        ode["floor"] = {
            "stock_bf16_vs_fp32_rel_l2": rel_l2(ref16, ref32),
            "note": "precision noise of the reference itself; the bf16 gate reads against it",
        }
        result["ode"] = ode

        if not args.skip_sde:
            sde: Dict[str, Any] = {}
            with strict_fp32():
                sde["fp32"] = sde_parity(primus_model, noise, embeds, neg_embeds, args, "fp32")
            sde["bf16_autocast"] = sde_parity(primus_model, noise, embeds, neg_embeds, args, "bf16_autocast")
            if not args.skip_bf16_rollout:
                sde["bf16_rollout"] = sde_parity(
                    primus_model, noise, embeds, neg_embeds, args, "bf16_rollout"
                )
            result["sde"] = sde

        gates = {
            "ode_bf16_rel_l2": result["ode"]["bf16"]["rel_l2"] <= GATE_ODE_BF16_REL_L2,
            "ode_fp32_bit_equal": result["ode"]["fp32"]["bit_equal"],
        }
        if "sde" in result:
            gates["sde_fp32_max_abs"] = result["sde"]["fp32"]["max_abs"] <= GATE_SDE_FP32_MAX_ABS
        result["gates"] = gates
        result["status"] = "ok"
    except Exception as exc:  # noqa: BLE001  the JSON must say why a run produced no numbers
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
    meta["seconds"] = round(time.time() - t_start, 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    return result


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    result = run(args)
    if result["status"] != "ok":
        print(result["error"], file=sys.stderr)
        return 2
    print(
        json.dumps(
            {"gates": result["gates"], "ode": {k: v for k, v in result["ode"].items() if k != "floor"}},
            indent=1,
        )
    )
    if args.strict and not all(result["gates"].values()):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
