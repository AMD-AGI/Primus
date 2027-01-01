###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Lockstep trajectory of the diffusers Wan path against the native Wan. CLI: arguments only, no environment variables.

    export PYTHONPATH=<repo>/tools:<repo>:$PYTHONPATH   # tools/ is not a package root by default
    python -m diffusion_parity.wan_trajectory --weights <diffusers dir> --data <encoded dataset> \\
        --steps 50 --seed 10007 --variants hf,native_sdpa,native_perturbed --out <out_dir>/<run_id>

H is built through the real trainer path (``DiffusersTrainer.setup()`` / ``init()``: ``PrimusWanTransformer.load``
in fp32, ``EngineConfig.from_sections``, ``FlowMatchingObjective``, the ``latents`` source, ``TrainerLoop``), so the
H variant is what a YAML run trains. The native variants (``NativeWanVariant``) receive each step's batch and ``(noise, sigma)``
draw from the :class:`LockstepCallback`. ``--variants`` lists the variants; ``hf`` drives the loop and is always present.
``native_sdpa`` is N (native, SDPA forced to the FLASH kernel), ``native_sdpa_eff`` is N' (native, SDPA forced to the EFFICIENT
kernel: the noise-floor control; the fallback, because aiter attention cannot run on fp32 master weights).
``native_aiter`` is kept for bf16-parameter models.

Output in ``--out``: ``metrics.jsonl`` (the logged step set of ``trajectory.py``), ``meta.json``. The run stops with a non-zero exit code when
a hard precondition fails (H1 identical inputs, H2 identical LR, H3 step-1 forward agreement, H4 finite/no skipped step).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence

import torch
from diffusion_parity import wan as parity
from diffusion_parity.trajectory import (
    LockstepCallback,
    LockstepMismatch,
    LoopVariant,
    MetricsLog,
    PreviewSource,
)

#: Native environment switches the harness reaches indirectly. Any of them set aborts the run.
FORBIDDEN_ENV = (
    "FLUX_ATTN_FLYDSL", "BENCHMARK_DENOISER_ONLY", "FLUX_FUSED_ADAMW", "FLUX_LOCAL_ADAMW", "FP32_MASTER_WEIGHTS",
    "FSDP2_REDUCE_DTYPE", "FSDP_ALL_GATHER_BACKEND", "FSDP_ALL_GATHER_IMPL", "FSDP_SDMA_MODULES",
    "FLUX_FP8_ALL_GATHER", "FLUX_FSDP_RS_MAX_BUFFERS", "FLUX_FSDP_RS_STREAM", "FLUX_FSDP_FWD_PREFETCH",
    "TORCH_COMPILE_MODE", "FLUX_BATCH_PREFETCH", "FLUX_STEP_TIMING", "FLUX_LIGHT_LOG", "FLUX_FP4_PASSES",
    "FLUX_FP4_DEOSC",
)  # fmt: skip
VARIANT_NAMES = ("hf", "native_sdpa", "native_perturbed", "native_sdpa_eff", "native_aiter")
#: variant -> (native attention backend, forced SDPA kernel). N = native SDPA forced to FLASH, N' = native SDPA forced to
#: EFFICIENT (fallback: aiter attention cannot run on fp32 master weights, see NativeWanVariant).
BACKEND = {
    "native_sdpa": ("sdpa", "flash"),
    "native_perturbed": (
        "sdpa",
        "flash",
    ),  # N~: N with theta0 perturbed by +-half a bf16 ulp (the floor variant)
    "native_sdpa_eff": ("sdpa", "efficient"),
    "native_aiter": ("flash_attn_aiter", None),
}
# perturbation check: N~ with its own perturbation seed
PERTURBED_SEED_VARIANT = re.compile(r"^native_perturbed_s(\d+)$")
# perturbation check report-only eval looks (pass with --extra-eval-steps)
EXTRA_EVAL_PERTURB = (25, 75, 125, 150, 175)
H3_LOSS_REL = 2e-3
H3_COS_FAIL, H3_COS_OK = 0.9995, 0.9999


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--weights", required=True, help="diffusers directory (a pipeline dir resolves its transformer/)"
    )
    p.add_argument("--data", required=True, help="encoded latents dataset (hf `latents` source)")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=10007)
    p.add_argument(
        "--variants", default="hf,native_sdpa,native_perturbed", help=f"comma list of {VARIANT_NAMES}"
    )
    p.add_argument("--warmup", type=int, default=10, help="LR warmup steps (then constant lr)")
    p.add_argument("--out", required=True, help="output directory (metrics.jsonl, meta.json)")
    p.add_argument(
        "--ac", choices=("off", "on"), default="off", help="activation checkpointing, in all variants"
    )
    p.add_argument("--fp32-diag", action="store_true", help="fp32 diagnostic: no autocast in any variant")
    p.add_argument(
        "--crop-frames",
        type=int,
        default=0,
        help="fp32 diagnostic: crop the latents to this many latent frames (0 = no)",
    )
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument(
        "--perturb-seeds",
        default="",
        help="perturbation check: comma list of seeds; each adds a variant native_perturbed_s<seed> (N~ with that perturbation seed). "
        "The plain native_perturbed variant keeps seed --seed + 1",
    )
    p.add_argument(
        "--extra-eval-steps",
        default="",
        help="comma list of extra report-only eval steps (same evaluator, eval set and training: it never touches "
        "the training RNG)",
    )
    p.add_argument(
        "--objective-profile",
        choices=("generic", "wan_reference"),
        default="generic",
        help="own-sampler lockstep: primus_diffusion_objective.profile of the H variant (generic keeps the generic sampler)",
    )
    p.add_argument(
        "--own-samplers",
        action="store_true",
        help="own-sampler lockstep: the native variants draw timestep, noise, xt, target and weight with the native functions from the "
        "per-step state S_s (needs --objective-profile wan_reference); gate D0 compares them to H's every step",
    )
    p.add_argument(
        "--native-foreach",
        action="store_true",
        help="the native variants use foreach AdamW (H's construction)",
    )
    args = p.parse_args(argv)
    args.perturb_seed_list = parse_int_list(args.perturb_seeds, "--perturb-seeds")
    args.extra_eval_list = parse_int_list(args.extra_eval_steps, "--extra-eval-steps")
    if len(set(args.perturb_seed_list)) != len(args.perturb_seed_list):
        p.error(f"--perturb-seeds has duplicates: {args.perturb_seed_list}")
    if args.own_samplers and args.objective_profile != "wan_reference":
        p.error("--own-samplers needs --objective-profile wan_reference")
    return args


def parse_int_list(text: str, flag: str) -> List[int]:
    try:
        return [int(x) for x in text.split(",") if x.strip()]
    except ValueError:
        raise SystemExit(f"{flag} must be a comma list of integers, got {text!r}") from None


def variant_names_for(args: argparse.Namespace) -> List[str]:
    """``--variants`` plus one ``native_perturbed_s<seed>`` variant per ``--perturb-seeds`` entry not already listed."""
    names = [a.strip() for a in args.variants.split(",") if a.strip()]
    for seed in args.perturb_seed_list:
        n = f"native_perturbed_s{seed}"
        if n not in names:
            names.append(n)
    return names


def is_known_variant(name: str) -> bool:
    return name in VARIANT_NAMES or bool(PERTURBED_SEED_VARIANT.match(name))


def backend_of(name: str):
    """(attention backend, forced SDPA kernel) of a native variant."""
    return BACKEND["native_perturbed"] if PERTURBED_SEED_VARIANT.match(name) else BACKEND[name]


def perturb_seed_of(name: str, seed: int) -> Optional[int]:
    """The theta0 perturbation seed of a variant (None: the variant is not perturbed)."""
    if name == "native_perturbed":
        return seed + 1
    m = PERTURBED_SEED_VARIANT.match(name)
    return int(m.group(1)) if m else None


def check_env() -> Dict[str, Optional[str]]:
    """Abort when a forbidden native switch is set; return the filtered environment for meta.json."""
    bad = [k for k in FORBIDDEN_ENV if k in os.environ]
    if bad:
        raise SystemExit(f"forbidden environment variables are set: {bad}")
    keys = FORBIDDEN_ENV + ("AITER_JIT_DIR", "HIP_VISIBLE_DEVICES", "AITER_GPU_ARCHS", "PYTHONPATH")
    return {k: os.environ.get(k) for k in keys}


def _times() -> Dict[str, str]:
    now = datetime.now(timezone.utc)
    helsinki = now + timedelta(hours=2)  # EET in winter; the report converts DST dates itself
    return {
        "utc": now.strftime("%F %T"),
        "node_cst": (now - timedelta(hours=6)).strftime("%F %T"),
        "finnish": helsinki.strftime("%F %T"),
    }


def sections_for(args: argparse.Namespace) -> Dict[str, Any]:
    """The YAML-shaped config of the H variant (examples/diffusion/configs/MI355X/wan2.1_t2v_1.3b_diffusers-pretrain.yaml
    values, with like-for-like settings): no resilience guard, no checkpoints, no export."""
    return {
        "model": {
            "name": "wan",
            "impl": "diffusers",
            "config": {"load_from_pretrained_path": args.weights, "subfolder": "transformer"},
        },
        "training": {
            "steps": args.steps,
            "gradient_accumulation_steps": 1,
            "save_steps": 0,
            "seed": args.seed,
        },
        "data": {"source": "latents", "path": args.data},
        "optimizer": {
            "lr": args.lr,
            "weight_decay": 0.01,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "max_grad_norm": 1.0,
        },
        "lr_scheduler": {"type": "linear_warmup", "warmup_steps": args.warmup},
        "primus_diffusion_objective": (
            {"profile": "wan_reference"}
            if args.objective_profile == "wan_reference"
            else {"timestep_scheme": "logit_normal", "shift": 3.0, "weighting": "none"}
        ),
        # the example sets no data seed (default 0); the lockstep pins it to the run seed, as the sampler seed
        "primus_diffusion_data": {"batch_size": 1, "seed": args.seed, "split": "train"},
    }


def build_trainer(args: argparse.Namespace):
    """H through the trainer's own ``setup()`` / ``init()`` (the path ``python -m primus ... train`` takes)."""
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.trainer import DiffusersTrainer

    builder = DiffusersArgBuilder()
    builder.update(sections_for(args))
    backend_args = builder.finalize()
    trainer = DiffusersTrainer.__new__(
        DiffusersTrainer
    )  # skip the Primus runtime constructor, as the repo's tests do
    trainer.backend_args, trainer.loop, trainer.engine = backend_args, None, None
    trainer.setup()
    trainer.init()
    return trainer


def eval_steps_for(total: int, extra: Sequence[int] = ()) -> set:
    """Steps at which the single-evaluator eval loss is logged (0, 10, 50, 100, 200 and the last), plus the
    report-only ``extra`` looks (perturbation check)."""
    return (
        {s for s in (0, 10, 50, 100, 200) if s <= total}
        | {total}
        | {int(s) for s in extra if 0 <= s <= total}
    )


def wan_reference_eval_sigmas(n: int = 3, seed: int = 54321) -> tuple:
    """own-sampler lockstep eval draws: ``n`` fixed sigmas from the native T2V sampler (``randint(0, 1000)`` on the shift-5 grid)."""
    from primus.backends.diffusion.diffusers.objectives.profiles import (
        wan_reference_grid,
    )

    idx = torch.randint(0, 1000, (n,), generator=torch.Generator().manual_seed(seed))
    return tuple(float(x) for x in wan_reference_grid().sigmas[idx])


def build_evaluator(args, engine, loop, autocast, n_samples: int = 4, sigmas=(0.25, 0.5, 0.75)):
    """``fn(native_named_state) -> mean loss`` on a fixed eval set (first ``n_samples`` of the val split x ``sigmas``, fixed
    noise), always through the same forward code: one extra native model that the variant's parameters are loaded into.
    """
    from primus.backends.diffusion.diffusers.data.config import DataConfig
    from primus.backends.diffusion.diffusers.data.latents import (
        LatentsSource,
        resolve_adapter,
    )
    from primus.backends.diffusion.diffusers.engine.engine import _to_device

    cfg = DataConfig(batch_size=1, seed=0, shuffle=False, prefetch=0, read_threads=1, split="val")
    src = LatentsSource(args.data, cfg, 0, 1, adapter=resolve_adapter(engine.module, "auto", False))
    it = iter(src)
    items = []
    g = torch.Generator().manual_seed(12345)
    for _ in range(n_samples):
        bd = _to_device(next(it), engine.config.device, engine._dtype())
        x0 = bd["latents"]
        noise = torch.randn(x0.shape, generator=g, dtype=torch.float32).to(x0.device, x0.dtype)
        for sg in sigmas:
            xt = ((1 - sg) * x0.float() + sg * noise.float()).to(x0.dtype)
            items.append(
                (
                    xt,
                    torch.full((1,), sg, dtype=torch.float32, device=x0.device),
                    noise - x0,
                    bd["conditioning"],
                )
            )
    del it, src
    evaluator = parity.build_native_from_diffusers(engine.module)
    evaluator.eval()
    names = dict(evaluator.named_parameters())

    @torch.no_grad()
    def fn(state):
        for k, v in state.items():
            names[k].copy_(v)
        losses = []
        from diffusion_parity.wan_census import run_native

        for xt, sg, target, cond in items:
            ctx = (
                torch.autocast(engine.config.device.split(":")[0], dtype=autocast)
                if autocast
                else contextlib.nullcontext()
            )
            with ctx:
                loss, _ = run_native(
                    evaluator, xt, sg, target, cond, bf16=False, kernel=None if args.fp32_diag else "flash"
                )
            losses.append(float(loss))
        return sum(losses) / len(losses)

    return fn


class WanLockstep(LockstepCallback):
    """Adds the step-1 hard precondition H3: ``r(1) <= 2e-3`` between H and every native variant, and the T0 cosine."""

    def __init__(self, *a, t0: Optional[Dict[str, Any]] = None, enforce_h3: bool = True, **kw):
        super().__init__(*a, **kw)
        self.t0 = t0 if t0 is not None else {}
        self.enforce_h3 = enforce_h3
        self.h3_notes: List[str] = []
        self.a2a: Dict[str, Dict[str, float]] = {}
        self.perturbed = {
            a.name for a in self.variants if getattr(a, "perturbed", False)
        }  # theta0 differs: no H3

    def on_train_begin(self, trainer) -> None:
        super().on_train_begin(trainer)
        # perturbation check A2a: what the perturbation did, before step 1
        for name, theta in self.theta0_variant.items():
            stats = parity.perturbation_stats(self.theta0, theta)
            self.a2a[name] = stats
            self.log.write({"kind": "a2a", "variant": name, **stats})

    def on_step_end(self, trainer, step, metrics) -> None:
        n_rows = len(self.log.rows)
        super().on_step_end(trainer, step, metrics)
        if step != 1:
            return
        rows = [r for r in self.log.rows[n_rows:] if r.get("kind") == "step"]
        h = next(r for r in rows if r["variant"] == self.h.name)
        for r in rows:
            if r["variant"] == self.h.name or r["variant"] in self.perturbed:
                continue
            rel = abs(h["loss"] - r["loss"]) / abs(r["loss"])
            self.log.write(
                {"kind": "h3", "variant": r["variant"], "r1": rel, "t0": self.t0.get(r["variant"])}
            )
            if self.enforce_h3 and rel > H3_LOSS_REL:
                self._fail(
                    f"H3: step-1 loss r(1)={rel:.3e} between hf and {r['variant']} exceeds {H3_LOSS_REL}"
                )
        for name, rep in self.t0.items():
            if not self.enforce_h3:
                continue
            if rep["output_cosine"] < H3_COS_FAIL:
                self._fail(f"H3: T0 output cosine hf vs {name} = {rep['output_cosine']:.6f} < {H3_COS_FAIL}")
            if rep["output_cosine"] < H3_COS_OK:
                self.h3_notes.append(
                    f"T0 cosine hf vs {name} = {rep['output_cosine']:.6f} in [{H3_COS_FAIL}, {H3_COS_OK}): "
                    "record as bf16 accumulation only with a clean per-block profile"
                )


def run(args: argparse.Namespace, enforce_h3: bool = True) -> Dict[str, Any]:
    """Build H and the native variants, run the lockstep loop, return the summary (also written to meta.json)."""
    env = check_env()
    variant_names = variant_names_for(args)
    unknown = [a for a in variant_names if not is_known_variant(a)]
    if unknown or "hf" not in variant_names:
        raise SystemExit(
            f"--variants must be a subset of {VARIANT_NAMES} (or native_perturbed_s<seed>) that contains hf, got {variant_names}"
        )
    natives = [a for a in variant_names if a != "hf"]
    os.makedirs(args.out, exist_ok=True)
    meta: Dict[str, Any] = {"args": vars(args), "env": env, "start": _times(), "status": "running"}
    meta_path = os.path.join(args.out, "meta.json")

    def write_meta():
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, indent=1, default=repr)

    write_meta()
    t_start = time.time()
    meta.update(
        torch=torch.__version__,
        cuda=torch.cuda.is_available(),
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    )
    for mod in ("diffusers", "transformers", "aiter"):
        try:
            meta[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            meta[mod] = None

    trainer = build_trainer(args)
    engine, loop = trainer.engine, trainer.loop
    meta["wallclock_s"] = {"build_h": time.time() - t_start}
    autocast = None if args.fp32_diag else torch.bfloat16
    if (
        args.fp32_diag
    ):  # fp32 diagnostic: a real fp32 run (also no TF32 in matmul or MIOpen conv); the full shape needs --ac on
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    meta["tf32"] = {
        "matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }  # fmt: skip
    engine.config.autocast_dtype = (
        autocast  # trainer.init() sets bf16; the fp32 diagnostic removes it from every variant
    )
    if args.ac == "on":
        engine.module.enable_gradient_checkpointing()
    meta["h"] = {
        "resolved_sections": sections_for(args), "engine_config": repr(engine.config), "dtype": str(next(engine.module.parameters()).dtype),
        "attention": "stock diffusers dispatch (no primus_diffusion_attention section)", "autocast": str(autocast),
        "gradient_checkpointing": args.ac == "on", "optimizer": type(engine.optimizer).__name__,
        "objective": type(loop.objective).__name__, "device": engine.config.device,
    }  # fmt: skip

    t1 = time.time()
    total = max(args.steps, args.warmup)  # create_lr_scheduler clamps warmup to the total; keep hf's schedule
    if args.own_samplers:
        from diffusion_parity.wan_own_sampler import NativeWanOwnSamplerVariant

        variant_cls = NativeWanOwnSamplerVariant
    else:
        variant_cls = parity.NativeWanVariant
    variants = [
        variant_cls(
            n, engine.module, attention_backend=backend_of(n)[0], lr=args.lr, warmup_steps=args.warmup, total_steps=total,
            sdpa_kernel=None if args.fp32_diag else backend_of(n)[1],  # no fp32 FLASH kernel exists
            autocast_dtype=autocast, fused=not args.native_foreach, activation_checkpointing=args.ac == "on",
            perturb_seed=perturb_seed_of(n, args.seed),
        )
        for n in natives
    ]  # fmt: skip
    meta["wallclock_s"]["build_native_variants"] = time.time() - t1
    if torch.cuda.is_available():
        meta["mem_after_build_gb"] = torch.cuda.memory_allocated() / 2**30

    log = MetricsLog(os.path.join(args.out, "metrics.jsonl"))
    h_variant = LoopVariant("hf", engine, to_common=_to_native_names)
    seed_variants = any(PERTURBED_SEED_VARIANT.match(n) for n in natives)
    if "native_sdpa" in variant_names:
        ref = "native_sdpa"
    else:
        ref = (
            "hf" if seed_variants else (natives[0] if natives else "hf")
        )  # perturbation check: every N~ draw is scored against H
    pairs = [
        (n, ref) for n in variant_names if n != ref
    ]  # H vs N, N~ vs N (the floor), N' vs N (informative)
    pairs += [("hf", n) for n in natives if n != ref and ref != "hf"]
    if args.own_samplers:
        from diffusion_parity.wan_own_sampler import OwnSamplerLockstep

        cb = OwnSamplerLockstep(
            h_variant, variants, engine, loop.objective, log, total_steps=args.steps, pairs=pairs,
            enforce_h3=enforce_h3, own_seed=args.seed,
        )  # fmt: skip
    else:
        cb = WanLockstep(
            h_variant,
            variants,
            engine,
            loop.objective,
            log,
            total_steps=args.steps,
            pairs=pairs,
            enforce_h3=enforce_h3,
        )
    cb.attach(loop)
    eval_sigmas = wan_reference_eval_sigmas() if args.own_samplers else (0.25, 0.5, 0.75)
    cb.evaluator = build_evaluator(args, engine, loop, autocast, sigmas=eval_sigmas)
    cb.eval_steps = eval_steps_for(args.steps, args.extra_eval_list)

    def t0_check(batch):
        """T0: step-1 forward of H and each native variant on the first batch with the step-1 draw (before any update)."""
        from primus.backends.diffusion.diffusers.engine.engine import _to_device

        g = torch.Generator().manual_seed(0)
        g.set_state(loop.generator.get_state())
        bd = _to_device(batch, engine.config.device, engine._dtype())
        xt, sigma, _ = cb._noise_batch(bd, g)
        text = bd["conditioning"]["encoder_hidden_states"]
        kernels = {
            "hf": _attention_kernels(lambda: engine.module.predict(xt, sigma, bd["conditioning"]), engine)
        }
        for variant in [a for a in variants if not a.perturbed]:
            kernels[variant.name] = _attention_kernels(
                lambda variant=variant: _native_forward(variant, xt, sigma, text),
                engine,
                variant.attention_context,
            )
        meta["attention_kernels_step1"] = kernels
        log.write({"kind": "kernels", "kernels": kernels})
        for variant in [a for a in variants if not a.perturbed]:
            with variant.attention_context(), engine._autocast():
                rep = parity.compare(engine.module, variant.native, xt, sigma, text, text_len=text.shape[1])
            cb.t0[variant.name] = {
                "output_max_abs": rep.output_max_abs,
                "output_cosine": rep.output_cosine,
                "block_max_rel": rep.block_max_rel,
            }
            log.write({"kind": "t0", "variant": variant.name, "output_max_abs": rep.output_max_abs, "output_cosine": rep.output_cosine,
                       "block_max_rel": rep.block_max_rel, "latent_dtype": str(bd["latents"].dtype), "latent_shape": list(bd["latents"].shape),
                       "text_shape": list(text.shape), "text_dtype": str(text.dtype)})  # fmt: skip
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    crop = args.crop_frames

    def crop_batch(b):
        return {**b, "latents": b["latents"][:, :, :crop].contiguous()} if crop else b

    loop.data = PreviewSource(
        loop.data, on_first=t0_check if variants else None, transform=crop_batch if crop else None
    )

    status = "ok"
    try:
        t2 = time.time()
        loop.run(resume=False)
        meta["wallclock_s"]["loop"] = time.time() - t2
    except LockstepMismatch as exc:
        status = f"abort: {exc}"
    except BaseException as exc:  # noqa: BLE001
        status = f"error: {type(exc).__name__}: {exc}"
        meta["traceback"] = traceback.format_exc()
        print(meta["traceback"], file=sys.stderr, flush=True)
    finally:
        log.close()
        cb.detach()
    meta.update(
        status=status, end=_times(), t0=cb.t0, h3_notes=cb.h3_notes, mismatches=cb.mismatches,
        variants={a.name: a.info() for a in variants}, peak_mem_gb_process=(torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0),
        top_tensors=cb.top, steps_done=loop.step, a2a=cb.a2a, variant_names=variant_names, d0_checks=getattr(cb, "d0_checks", None),
    )  # fmt: skip
    write_meta()
    return meta


_KERNEL_WORDS = ("attn", "flash", "fmha", "sdpa", "efficient", "mha", "aotriton")


def _native_forward(variant, xt, sigma, text):
    return parity.native_predict(variant.native, xt, sigma, text)


def _attention_kernels(fn, engine, ctx=None) -> List[str]:
    """Names of the attention kernels one forward launches (a profiler sample; empty on CPU)."""
    if not torch.cuda.is_available():
        return []
    import contextlib

    from torch.profiler import ProfilerActivity, profile

    with torch.no_grad(), ctx() if ctx else contextlib.nullcontext(), engine._autocast():
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
    names = {e.key for e in prof.key_averages() if any(w in e.key.lower() for w in _KERNEL_WORDS)}
    return sorted(names)[:12]


def _to_native_names(state):
    from primus.backends.diffusion.utils.checkpoint_convert import (
        wan_diffusers_to_native,
    )

    return wan_diffusers_to_native(state)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        meta = run(args)
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001
        traceback.print_exc()
        path = os.path.join(args.out, "meta.json")
        if os.path.exists(path):  # do not leave "running" behind
            with open(path) as fh:
                meta = json.load(fh)
            meta.update(status=f"error: {type(exc).__name__}: {exc}", end=_times())
            with open(path, "w") as fh:
                json.dump(meta, fh, indent=1)
        return 1
    print(f"[trajectory] status: {meta['status']}", flush=True)
    return 0 if meta["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
