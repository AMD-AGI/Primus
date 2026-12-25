###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""One quantized-linear-vs-BF16 case in a fresh process (``python -m ...gate_worker <mode> <model> <options json>``).

The parent (``test_quantized_linear_vs_bf16.py``) runs every case through this worker, so a Primus-Turbo kernel fault
(``hipErrorIllegalAddress`` kills the CUDA context) fails only that case and cannot poison the next one. Prints one
``GATE {json}`` line with the measured numbers (the parent asserts the tolerances) or ``GATE_SKIP <reason>`` with
exit code 77 when this Turbo / GPU cannot run the mode at all. Any other exception or crash is a failure.
"""

import copy
import json
import sys

import torch
import torch.nn.functional as F

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
    objective_loss,
)
from primus.backends.diffusion.diffusers.interface import Capabilities  # noqa: E402
from primus.backends.diffusion.diffusers.objectives.flow_matching import (  # noqa: E402
    FlowMatchingObjective,
)
from primus.backends.diffusion.diffusers.protocols import ExtensionPoints  # noqa: E402
from primus.backends.diffusion.diffusers.quantization import (  # noqa: E402
    precision as prec,
)
from primus.backends.diffusion.diffusers.quantization.hook import (  # noqa: E402
    QuantizationBuildHook,
    apply_precision,
)
from primus.backends.diffusion.diffusers.quantization.swap import MARK  # noqa: E402
from primus.backends.diffusion.diffusers.quantization.turbo import (  # noqa: E402
    TurboBackend,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

SECTION = "primus_diffusion_precision"
TRAIN_STEPS = 30
GATE_WAN_CONFIG = dict(
    tm.WAN_CONFIG,
    num_attention_heads=4,
    attention_head_dim=64,
    in_channels=16,
    out_channels=16,
    text_dim=256,
    freq_dim=256,
    ffn_dim=512,
)


def _gate_wan_batch(batch_size=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(batch_size, 16, 2, 8, 8, generator=g),
        torch.rand(batch_size, generator=g),
        {"encoder_hidden_states": torch.randn(batch_size, 5, 256, generator=g)},
    )


MODELS = {
    "tiny-wan": (tm.tiny_wan, tm.wan_batch),
    "tiny-qwen": (tm.tiny_qwen_image, tm.qwen_batch),
    "gate-wan": (lambda seed=0: (torch.manual_seed(seed), tm.TinyWan(**GATE_WAN_CONFIG))[1], _gate_wan_batch),
}

#: mode id -> (options, models it runs on)
MODES = {
    "fp8-tensorwise": (
        {"linear": "fp8", "fp8_granularity": "tensorwise"},
        ("tiny-wan", "tiny-qwen", "gate-wan"),
    ),
    "mxfp8": ({"linear": "mxfp8"}, ("tiny-wan", "tiny-qwen", "gate-wan")),
    "mxfp4-bwd-fp8": ({"linear": "mxfp4", "mxfp4_backward": "fp8"}, ("gate-wan",)),
    "mxfp4-bwd-mxfp4": ({"linear": "mxfp4", "mxfp4_backward": "mxfp4"}, ("gate-wan",)),
    "mxfp4-bwd-bf16": ({"linear": "mxfp4", "mxfp4_backward": "bf16"}, ("gate-wan",)),
}


def _load(opts):
    options.load({SECTION: dict(opts)})


def _cos(a, b):
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def _unsupported(mode, exc, stage=""):
    print(
        f"GATE_SKIP Primus-Turbo cannot run {mode} here ({stage}): {type(exc).__name__}: {str(exc)[:1500]}",
        flush=True,
    )
    sys.exit(SKIP_EXIT)


def _record(mode, model_name, **values):
    line = json.dumps(dict(mode=mode, model=model_name, **{k: round(v, 5) for k, v in values.items()}))
    print("GATE " + line, flush=True)


def _cuda(batch):
    x, t, cond = batch
    return x.cuda(), t.cuda(), {k: v.cuda() if torch.is_tensor(v) else v for k, v in cond.items()}


def _forward_backward(model, batch, target):
    x, t, cond = _cuda(batch)
    x = x.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.predict(x, t, cond)
    F.mse_loss(out.float(), target).backward()
    return out.detach(), x.grad.detach()


def run(mode, model_name, opts):
    make, make_batch = MODELS[model_name]
    _load(opts)
    p = prec.Precision.from_options()
    torch.manual_seed(0)

    ref = make().cuda()
    ref.capabilities = Capabilities(
        fp8=True, mx=True
    )  # the fixtures declare less; the gate exercises every mode
    quant = copy.deepcopy(ref)
    batch = make_batch()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        target = torch.randn_like(ref.predict(*_cuda(batch)).float())

    backend = TurboBackend()
    try:
        backend.check(p)  # the only skip: this Turbo / GPU does not support the mode at all
    except RuntimeError as exc:
        _unsupported(mode, exc, "capability probe")
    report = apply_precision(quant, p, backend)  # anything raised from here on is a failure
    assert report.total > 0, f"nothing was swapped on {model_name}: {report.summary()}"
    swapped = {n for n, m in quant.named_modules() if getattr(m, MARK, None)}

    # ---- forward and backward against BF16
    out_ref, dx_ref = _forward_backward(ref, batch, target)
    out_q, dx_q = _forward_backward(quant, batch, target)
    torch.cuda.synchronize()
    ref_g = {n: p_.grad for n, p_ in ref.named_parameters() if p_.grad is not None}
    q_g = {n: p_.grad for n, p_ in quant.named_parameters() if p_.grad is not None}
    # grad-free parameters (Qwen-Image's dropped text stream) have an all-zero reference gradient: not comparable
    names = [
        n
        for n in ref_g
        if n.rsplit(".", 1)[0] in swapped and n.endswith("weight") and n in q_g and ref_g[n].abs().sum() > 0
    ]
    assert names, "no swapped weight received a gradient"
    dw_cos = _cos(
        torch.cat([ref_g[n].flatten() for n in names]), torch.cat([q_g[n].flatten() for n in names])
    )
    dw_min = min(_cos(ref_g[n], q_g[n]) for n in names)
    fwd_cos, fwd_rel, dx_cos = _cos(out_q, out_ref), _rel(out_q, out_ref), _cos(dx_q, dx_ref)

    # ---- fixed-seed training run through the engine, BF16 vs swapped
    gaps = _train_gap(mode, make, make_batch, opts)
    _record(
        mode, model_name, swapped=report.total, kept=report.kept, fwd_cos=fwd_cos, fwd_rel=fwd_rel,
        dx_cos=dx_cos, dw_cos=dw_cos, dw_cos_min_layer=dw_min, loss_gap_last10=gaps["last10"],
        loss_gap_max=gaps["max"], loss_first=gaps["first"], loss_last=gaps["last"],
    )  # fmt: skip


def _train_gap(mode, make, make_batch, opts):
    def run(with_hook):
        ext = ExtensionPoints()
        if with_hook:
            _load(opts)
            ext.add_model_build_hook(QuantizationBuildHook())
        else:
            options.reset_for_tests()
        model = make()
        model.capabilities = Capabilities(fp8=True, mx=True)
        eng = DiffusersEngine(
            model, EngineConfig(lr=2e-3, device="cuda", autocast_dtype=torch.bfloat16), extension_points=ext
        )
        eng.initialize()
        obj = FlowMatchingObjective()
        losses = []
        gen = torch.Generator().manual_seed(0)
        for step in range(TRAIN_STEPS):
            x0, _, cond = make_batch(seed=step % 4)
            gen.manual_seed(1000 + step)  # the same noise and timesteps in both runs
            out = eng.train_batch({"latents": x0, "conditioning": cond}, objective_loss(obj, gen))
            losses.append(out["loss"])
        return losses

    ref = run(False)
    quant = run(True)
    rel = [abs(q - r) / max(abs(r), 1e-12) for q, r in zip(quant, ref)]
    first, last = sum(quant[:5]) / 5, sum(quant[-5:]) / 5
    return {"last10": sum(rel[-10:]) / 10, "max": max(rel), "first": first, "last": last}


SKIP_EXIT = 77


def main():
    mode, model_name, opts = sys.argv[1], sys.argv[2], json.loads(sys.argv[3])
    run(mode, model_name, opts)


if __name__ == "__main__":
    main()
