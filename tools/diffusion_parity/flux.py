###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Parity harness: the diffusers-path Flux against the native (BFL-port) Flux. Read-only use of the native code.

The native ``Flux`` is built from a diffusers-layout model's weights (``models/flux/convert.diffusers_to_native``) and
driven through ``Flux.forward`` with identical packed latents, ids, T5/CLIP encodings and timesteps.

The native module is imported only inside the functions below, after :func:`assert_native_flags_off` has checked that
no ``FLUX_*`` fusion/precision environment variable is set and, once imported, that every module-level fusion flag is
False: the comparison is against the *reference* BF16 math, not against a fused or quantized variant.

Two native quirks the harness accounts for:

* the harness pins the native attention backend to ``sdpa`` (restored afterwards) and wraps both sides in the same
  ``torch.nn.attention.sdpa_kernel`` context, so both run the same SDPA kernel (``pinned_attention``);
* the native attention casts fp32 inputs to bf16 (``dtype=`` in ``math.attention``), so for fp32 comparisons
  :func:`fp32_attention` swaps ``math.backend_attention`` for plain fp32 SDPA while the comparison runs (a runtime patch
  of the imported module, no native file is edited);
* native builds RoPE tables in the dtype of the ids; diffusers always uses fp32 (computed in fp64). Pass
  ``ids_dtype=torch.bfloat16`` to reproduce the native MLPerf table dtype.
"""

from __future__ import annotations

import contextlib
import importlib
import os
from dataclasses import dataclass, field
from typing import Dict, Optional

import torch
from diffusion_parity.finite import is_finite

from primus.backends.diffusion.diffusers.models.flux.convert import (
    diffusers_to_native,
    native_to_diffusers,
)

_OFF = ("", "0", "off", "false", "none")


def assert_native_flags_off() -> None:
    """Raise if any ``FLUX_*`` / ``PRIMUS_FLUX_*`` variable is on in the environment, or (once the native modules are
    imported) if a native fusion flag is on: native reads them once at import."""
    on = [
        k
        for k, v in os.environ.items()
        if k.startswith(("FLUX_", "PRIMUS_FLUX_")) and v.strip().lower() not in _OFF
    ]
    if on:
        raise RuntimeError(f"native Flux parity needs every fusion flag off, but these are set: {sorted(on)}")
    import sys

    layers = sys.modules.get("primus.backends.diffusion.models.flux.layers")
    if layers is not None:
        bad = [
            n
            for n in (
                "FUSED_NORM_ROPE",
                "FUSED_DGELU_LEGPACK",
                "FUSED_DGELU_MLP",
                "FWD_GELU_PACK",
                "GATE_DGATE",
                "ATTN_REGION",
                "LN_MOD_BWD",
            )
            if getattr(layers, n, False)
        ]
        attn = sys.modules.get("primus.backends.diffusion.attention.attention")
        if attn is not None and getattr(attn, "_FLUX_ATTN_FLYDSL", False):
            bad.append("_FLUX_ATTN_FLYDSL")
        if attn is not None and getattr(attn, "_ATTENTION_BACKEND", "auto") not in ("auto", "sdpa"):
            bad.append(f"_ATTENTION_BACKEND={attn._ATTENTION_BACKEND}")
        if bad:
            raise RuntimeError(f"native Flux module flags are on (imported with FLUX_* set?): {bad}")


def native_params_from_diffusers(cfg, qk_norm_eps: Optional[float]):
    """``FluxParams`` of the native model matching a diffusers ``FluxTransformer2DModel.config``."""
    assert_native_flags_off()
    from primus.backends.diffusion.models.flux.model import FluxParams

    if cfg.patch_size != 1:
        raise ValueError("the native Flux has no patch_size other than 1")
    heads, hdim = cfg.num_attention_heads, cfg.attention_head_dim
    out = FluxParams(
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels or cfg.in_channels,
        vec_in_dim=cfg.pooled_projection_dim,
        context_in_dim=cfg.joint_attention_dim,
        hidden_size=heads * hdim,
        mlp_ratio=4.0,
        num_heads=heads,
        depth=cfg.num_layers,
        depth_single_blocks=cfg.num_single_layers,
        axes_dim=list(cfg.axes_dims_rope),
        theta=10000,
        qkv_bias=True,
        guidance_embed=bool(cfg.guidance_embeds),
        qk_norm_eps=qk_norm_eps,
    )
    assert_native_flags_off()  # the import above ran the native modules' flag reads
    return out


def model_qk_norm_eps(model) -> Optional[float]:
    return model.transformer_blocks[0].attn.norm_q.eps


def build_native_from_diffusers(model):
    """A native ``Flux`` holding the same weights (and the same QK-norm epsilon) as a diffusers-layout Flux model."""
    from primus.backends.diffusion.models.flux.model import Flux

    param = next(model.parameters())
    params = native_params_from_diffusers(model.config, model_qk_norm_eps(model))
    with torch.device("cpu" if param.device.type == "meta" else param.device):
        native = Flux(params)
    native = native.to(param.dtype)
    native.load_state_dict(
        diffusers_to_native({k: v.detach() for k, v in model.state_dict().items()}), strict=True
    )
    return native.eval() if not model.training else native


@contextlib.contextmanager
def fp32_attention():
    """Replace the native attention backend by fp32 SDPA (the native one casts fp32 inputs to bf16)."""
    from primus.backends.diffusion.models.flux import math as native_math

    saved = native_math.backend_attention

    def sdpa(q, k, v, dtype=None, **_):
        out = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return out.transpose(1, 2).contiguous()

    native_math.backend_attention = sdpa
    try:
        yield
    finally:
        native_math.backend_attention = saved


@contextlib.contextmanager
def pinned_attention(sdpa_backends=None):
    """Pin the native attention backend to ``sdpa`` and run under one ``sdpa_kernel`` context (``sdpa_backends``: a list
    of ``SDPBackend``, ``None`` = torch's default choice) for both sides; restore the backend afterwards."""
    native_attention = importlib.import_module("primus.backends.diffusion.attention.attention")

    previous = native_attention.get_attention_backend()
    native_attention.set_attention_backend("sdpa")
    try:
        if sdpa_backends is None:
            yield
        else:
            from torch.nn.attention import sdpa_kernel

            with sdpa_kernel(sdpa_backends):
                yield
    finally:
        native_attention.set_attention_backend(previous)
    assert native_attention.get_attention_backend() == previous


def _ctx(latents, sdpa_backends):
    stack = contextlib.ExitStack()
    stack.enter_context(pinned_attention(sdpa_backends))
    if latents.dtype == torch.float32:
        stack.enter_context(fp32_attention())
    return stack


def native_predict(
    native,
    latents,
    timestep,
    conditioning,
    guidance=None,
    ids_dtype: torch.dtype = torch.float32,
):
    """Run the native Flux on packed ``latents [B,N,C]``, ``timestep [B]`` in [0,1] and the same conditioning dict."""
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
        flux_ids,
    )

    txt = conditioning["encoder_hidden_states"]
    img_ids, txt_ids = conditioning.get("img_ids"), conditioning.get("txt_ids")
    if img_ids is None or txt_ids is None:
        hw = PrimusFluxTransformer._grid(latents.shape[1], conditioning)
        img_ids, txt_ids = flux_ids(*hw, txt.shape[1], latents.device, ids_dtype)
    bsz = latents.shape[0]
    return native(
        img=latents,
        img_ids=img_ids.to(ids_dtype).expand(bsz, -1, -1),
        txt=txt,
        txt_ids=txt_ids.to(ids_dtype).expand(bsz, -1, -1),
        timesteps=timestep,
        y=conditioning["pooled_projections"],
        guidance=guidance,
    )


# ---------------------------------------------------------------------------------------------- lockstep diagnostic
class GlobalRngObjective:
    """Lockstep diagnostic: run an objective with ``generator=None`` whatever the loop passes, so it draws from the
    global RNGs exactly as native does (``eps`` / ``noise`` from the device RNG, ``t`` from the CPU RNG).

    Normally the loop passes its per-rank CPU generator and, on a GPU, the noise is drawn on the CPU and moved to the
    device: statistically equal to native's device draws, not bitwise. With this wrapper both variants can draw the same
    numbers, **under these conditions**:

    1. *Seed.* Native re-seeds CPU and CUDA at its first ``forward_step`` with ``seed + 100 * dp_rank``
       (``flux_pretrain_trainer.py``); use ``seed_global_rngs(seed, dp_rank)``.
    2. *Warm-up.* Native's train warm-up advances the RNG there; the diffusers MLPerf warm-up restores every RNG. Run the native
       variant without train warm-up steps, or re-seed the diffusers variant after the same number of draws.
    3. *Evaluation.* Native eval draws from the global RNG (advancing it); diffusers eval uses its own generator. After the first
       evaluation inside the compared window the streams diverge.
    4. *Not in MLPerf mode.* The MLPerf callback requires a ``FluxMLPerfObjective`` and refuses this wrapper: lockstep is a
       non-MLPerf-mode diagnostic.

    The draws are not checkpointed. A report must state which device each variant draws on."""

    def __init__(self, objective):
        self.objective = objective

    def compute_loss(self, model, batch, *, generator=None):
        return self.objective.compute_loss(model, batch, generator=None)

    def __getattr__(
        self, name
    ):  # everything else (dtype, timesteps, sample_labels, ...) is the wrapped objective's
        if name == "objective":  # not set yet (copy / unpickle): do not recurse
            raise AttributeError(name)
        return getattr(self.objective, name)


def seed_global_rngs(seed: int, dp_rank: int = 0) -> None:
    """Seed the CPU and every device RNG as native's first ``forward_step`` does: ``seed + 100 * dp_rank``."""
    torch.manual_seed(seed + 100 * dp_rank)


@dataclass
class ParityReport:
    output_max_abs: float
    output_cosine: float
    output_rel: float
    double_img_rel: list = field(default_factory=list)
    double_txt_rel: list = field(default_factory=list)
    single_rel: list = field(default_factory=list)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().float(), b.detach().float()
    return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()


def _capture(blocks, run):
    outs = [None] * len(blocks)
    handles = [
        b.register_forward_hook(lambda m, i, o, k=k: outs.__setitem__(k, o)) for k, b in enumerate(blocks)
    ]
    try:
        run()
    finally:
        for h in handles:
            h.remove()
    return outs


def compare(
    model,
    native,
    latents,
    timestep,
    conditioning,
    guidance=None,
    ids_dtype=torch.float32,
    sdpa_backends=None,
) -> ParityReport:
    """Whole-model and per-block forward comparison (no grad). ``model`` is the diffusers-path model."""
    holder: Dict[str, torch.Tensor] = {}
    with torch.no_grad(), _ctx(latents, sdpa_backends):
        d_double = _capture(
            list(model.transformer_blocks) + list(model.single_transformer_blocks),
            lambda: holder.__setitem__("d", model.predict(latents, timestep, conditioning, guidance)),
        )
        n_double = _capture(
            list(native.double_blocks) + list(native.single_blocks),
            lambda: holder.__setitem__(
                "n", native_predict(native, latents, timestep, conditioning, guidance, ids_dtype)
            ),
        )
    nd = len(native.double_blocks)
    rep_img = [_rel(d_double[i][1], n_double[i][0]) for i in range(nd)]  # diffusers returns (txt, img)
    rep_txt = [_rel(d_double[i][0], n_double[i][1]) for i in range(nd)]
    rep_single = [  # diffusers splits the joint sequence; native returns it whole
        _rel(torch.cat(d_double[i], dim=1), n_double[i]) for i in range(nd, len(n_double))
    ]
    d, n = holder["d"].float(), holder["n"].float()
    cos = torch.nn.functional.cosine_similarity(d.flatten(), n.flatten(), dim=0).item()
    return ParityReport((d - n).abs().max().item(), cos, _rel(d, n), rep_img, rep_txt, rep_single)


@dataclass
class GradReport:
    input_rel: float
    param_max_rel: float
    worst_param: str


def compare_grads(
    model,
    native,
    latents,
    timestep,
    conditioning,
    guidance=None,
    ids_dtype=torch.float32,
    sdpa_backends=None,
) -> GradReport:
    """Backward of ``mean(out.float()**2)`` through both models: input gradient and every parameter gradient
    (native gradients are converted to the diffusers layout), as relative errors."""
    x_d = latents.detach().clone().requires_grad_(True)
    x_n = latents.detach().clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    native.zero_grad(set_to_none=True)
    with _ctx(latents, sdpa_backends):
        model.predict(x_d, timestep, conditioning, guidance).float().pow(2).mean().backward()
        native_predict(native, x_n, timestep, conditioning, guidance, ids_dtype).float().pow(
            2
        ).mean().backward()
    native_grads = {k: p.grad for k, p in native.named_parameters() if p.grad is not None}
    converted = native_to_diffusers(
        native_grads, model.config.num_attention_heads * model.config.attention_head_dim
    )
    worst, worst_name = 0.0, ""
    for name, p in model.named_parameters():
        ref = converted.get(name)
        if p.grad is None or ref is None:
            if (p.grad is None) != (ref is None):
                return GradReport(_rel(x_d.grad, x_n.grad), float("inf"), name)
            continue
        r = _rel(p.grad, ref)
        if not is_finite(worst):
            continue  # a parameter whose gradient is not finite is the worst one and stays recorded
        if not is_finite(r) or r > worst:
            worst, worst_name = r, name
    return GradReport(_rel(x_d.grad, x_n.grad), worst, worst_name)


# ---- reference experiment: which implementation is closer to fp32 truth? --------------------------------------
class _SplitLinear(torch.nn.Module):
    """``F.linear`` computed as separate GEMMs over row chunks of ``weight`` (views, no copy), concatenated."""

    def __init__(self, lin: torch.nn.Linear, sizes):
        super().__init__()
        self.weights = list(lin.weight.split(sizes, dim=0))
        self.biases = list(lin.bias.split(sizes, dim=0)) if lin.bias is not None else [None] * len(sizes)

    def forward(self, x):
        return torch.cat(
            [torch.nn.functional.linear(x, w, b) for w, b in zip(self.weights, self.biases)], dim=-1
        )


def split_native_linears(native) -> None:
    """In place: every native ``qkv`` / single ``linear1`` runs as separate GEMMs (the unfused diffusers shapes)."""
    h = native.hidden_size
    for blk in native.double_blocks:
        blk.img_attn.qkv = _SplitLinear(blk.img_attn.qkv, [h] * 3)
        blk.txt_attn.qkv = _SplitLinear(blk.txt_attn.qkv, [h] * 3)
    for blk in native.single_blocks:
        blk.linear1 = _SplitLinear(blk.linear1, [h, h, h, blk.linear1.weight.shape[0] - 3 * h])


def _flat_native(outs, nd):
    flat = []
    for i, o in enumerate(outs):
        flat += [o[0], o[1]] if i < nd else [o]
    return [t.detach().float() for t in flat]


def _flat_diffusers(outs, nd):
    flat = []
    for i, o in enumerate(outs):
        flat += [o[1], o[0]] if i < nd else [torch.cat(o, dim=1)]
    return [t.detach().float() for t in flat]


def _cos(a, b) -> float:
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def reference_experiment(model, latents, timestep, conditioning, sdpa_backends=None) -> Dict[str, object]:
    """Compare a bf16 diffusers-layout ``model`` and the native model, both against an fp32 reference built from the
    same bf16-rounded weights.

    * R: native fp32 (weights upcast), fp32 SDPA, fp32 inputs and ids. The truth.
    * D: diffusers-path bf16. N: native bf16. Np_dup: native bf16 on a duplicated batch of 2 (different GEMM shapes).
      Np_split: native bf16 with qkv / linear1 as separate GEMMs. All with fp32 ids and the same SDPA kernel.

    Returns per-block relative errors against R (double blocks contribute img then txt, then the single blocks), the final
    output cosines against R, and cos(D, N), cos(N, Np_dup), cos(N, Np_split)."""
    nd = model.config.num_layers
    d_blocks = list(model.transformer_blocks) + list(model.single_transformer_blocks)
    res: Dict[str, object] = {}
    outs: Dict[str, torch.Tensor] = {}
    flats: Dict[str, list] = {}

    def run_native(name, native, lat, t, cond, batch_slice=None):
        holder = {}
        blocks = list(native.double_blocks) + list(native.single_blocks)
        with torch.no_grad(), _ctx(lat, sdpa_backends):
            got = _capture(blocks, lambda: holder.__setitem__("o", native_predict(native, lat, t, cond)))
        flat = _flat_native(got, nd)
        out = holder["o"].float()
        if batch_slice is not None:
            flat, out = [x[batch_slice] for x in flat], out[batch_slice]
        outs[name], flats[name] = out, flat

    holder = {}
    with torch.no_grad(), _ctx(latents, sdpa_backends):
        got = _capture(
            d_blocks, lambda: holder.__setitem__("o", model.predict(latents, timestep, conditioning))
        )
    outs["D"], flats["D"] = holder["o"].float(), _flat_diffusers(got, nd)

    native = build_native_from_diffusers(model)
    run_native("N", native, latents, timestep, conditioning)
    dup = lambda x: torch.cat([x, x], dim=0)  # noqa: E731
    run_native(
        "Np_dup",
        native,
        dup(latents),
        dup(timestep),
        {k: dup(v) for k, v in conditioning.items()},
        slice(0, 1),
    )
    split_native_linears(native)
    run_native("Np_split", native, latents, timestep, conditioning)
    del native

    ref = build_native_from_diffusers(model).float()
    up = lambda x: x.float()  # noqa: E731
    run_native("R", ref, up(latents), up(timestep), {k: up(v) for k, v in conditioning.items()})
    del ref

    for name in ("D", "N", "Np_dup", "Np_split"):
        res[f"rel_blocks_{name}"] = [_rel(a, b) for a, b in zip(flats[name], flats["R"])]
        res[f"cos_{name}_R"] = _cos(outs[name], outs["R"])
    res["cos_D_N"] = _cos(outs["D"], outs["N"])
    res["cos_N_Np_dup"] = _cos(outs["N"], outs["Np_dup"])
    res["cos_N_Np_split"] = _cos(outs["N"], outs["Np_split"])
    return res
