###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Full-size (12B schnell) bf16 forward parity against the native Flux on one GPU. Skipped without CUDA/HIP.

A CUDA P1 check (init on CUDA vs native built and initialized on CUDA, bit-exact) and the full-size forward checks.
Random TorchTitan init, then the zero-initialized layers (modulation, final layer) get small noise so the output is not
identically zero. Native fusion flags are off (asserted by the harness). Needs one GPU."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("triton")

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")]

from diffusion_parity import flux as parity  # noqa: E402

from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)


def _inputs(dev, dtype, seed=1):
    g = torch.Generator(device=dev).manual_seed(seed)
    latents = torch.randn(1, 256, 64, device=dev, generator=g).to(dtype)
    t = torch.rand(1, device=dev, generator=g).to(dtype)
    cond = {
        "encoder_hidden_states": torch.randn(1, 256, 4096, device=dev, generator=g).to(dtype),
        "pooled_projections": torch.randn(1, 768, device=dev, generator=g).to(dtype),
    }
    return latents, t, cond


TINY = dict(
    in_channels=16,
    num_layers=1,
    num_single_layers=1,
    attention_head_dim=16,
    num_attention_heads=2,
    joint_attention_dim=32,
    pooled_projection_dim=16,
    axes_dims_rope=(4, 6, 6),
)


@pytest.mark.parametrize("arch", [TINY, None], ids=["tiny", "full12B"])
def test_cuda_init_is_bit_exact_against_native_on_cuda(arch):
    """The trainer path: ``load`` builds and initializes on CUDA with the CUDA generator, as native does
    (registrations/flux.py: construct on the device, ``torch.cuda.manual_seed(initial_seed)``, ``init_weights``).
    """
    from primus.backends.diffusion.diffusers.models.flux import convert
    from primus.backends.diffusion.models.flux.model import Flux

    dev = torch.device("cuda")
    config = {"variant": "schnell", "seed": 11, "init_device": "cuda"}
    if arch:
        config["arch"] = arch
    model = PrimusFluxTransformer.load(config)
    with torch.device(dev):
        native = Flux(parity.native_params_from_diffusers(model.config, None))
    torch.cuda.manual_seed(11)
    native.init_weights()
    got = model.state_dict()
    bad = []
    for k, v in native.state_dict().items():
        for dk, dv in convert.convert_native_tensor(
            k, v, model.config.num_attention_heads * model.config.attention_head_dim
        ):
            if not torch.equal(got[dk], dv):
                bad.append(dk)
    assert next(iter(got.values())).is_cuda and not bad, bad[:5]


def _summarize(name, rels, nd):
    img, txt, single = rels[0 : 2 * nd : 2], rels[1 : 2 * nd : 2], rels[2 * nd :]
    mean = lambda x: sum(x) / len(x)  # noqa: E731
    return (
        f"{name}: double_img mean {mean(img):.3e} (first {img[0]:.3e}, last {img[-1]:.3e}), "
        f"double_txt mean {mean(txt):.3e}, single mean {mean(single):.3e} (first {single[0]:.3e}, last {single[-1]:.3e})"
    )


@pytest.mark.parametrize("eps", [None, 1e-6], ids=["epsNone", "eps1e-6"])
def test_full_size_forward_matches_native(eps):
    """fp32: the two implementations are the same function (tight). bf16: judged against an fp32 reference built from
    the same bf16-rounded weights: the diffusers path must be no further from the truth than twice the native one.
    """
    dev = torch.device("cuda")
    model = PrimusFluxTransformer.load(
        {"variant": "schnell", "seed": 0, "init_device": "cuda", "qk_norm_eps": eps}
    )
    g = torch.Generator(device=dev).manual_seed(1)
    with torch.no_grad():
        for p in model.parameters():
            if not p.any():  # the zero-initialized modulation / final layers
                p.copy_(torch.randn(p.shape, device=dev, generator=g) * 0.02)
    model.eval()
    native = parity.build_native_from_diffusers(model)
    rep = parity.compare(model, native, *_inputs(dev, torch.float32))
    print(
        f"FULLSIZE fp32 eps={eps} cos={rep.output_cosine:.10f} rel={rep.output_rel:.3e} maxabs={rep.output_max_abs:.3e}"
    )
    assert rep.output_rel < 1e-4 and rep.output_cosine > 0.999999, rep
    del native
    model = model.to(torch.bfloat16)
    nd = model.config.num_layers
    # informational: bf16 RoPE-table ids (the native MLPerf dtype) against the native model, same SDPA kernel
    native = parity.build_native_from_diffusers(model)
    for ids_dtype in (torch.float32, torch.bfloat16):
        r = parity.compare(model, native, *_inputs(dev, torch.bfloat16), ids_dtype=ids_dtype)
        print(
            f"FULLSIZE bf16 D-vs-N eps={eps} ids={ids_dtype} cos={r.output_cosine:.8f} rel={r.output_rel:.3e}"
        )
    del native
    res = parity.reference_experiment(model, *_inputs(dev, torch.bfloat16))
    for name in ("D", "N", "Np_dup", "Np_split"):
        print(
            f"FULLSIZE bf16 eps={eps} cos({name},R)={res[f'cos_{name}_R']:.8f}  "
            + _summarize(name, res[f"rel_blocks_{name}"], nd)
        )
    print(
        f"FULLSIZE bf16 eps={eps} cos(D,N)={res['cos_D_N']:.8f} cos(N,Np_dup)={res['cos_N_Np_dup']:.8f} "
        f"cos(N,Np_split)={res['cos_N_Np_split']:.8f}"
    )
    ratios = [d / max(n, 1e-12) for d, n in zip(res["rel_blocks_D"], res["rel_blocks_N"])]
    print(
        f"FULLSIZE bf16 eps={eps} per-block rel(D,R)/rel(N,R): max {max(ratios):.3f} mean {sum(ratios) / len(ratios):.3f}"
    )
    assert 1 - res["cos_D_R"] <= 2 * (1 - res["cos_N_R"]), res["cos_D_R"]
    bad = [i for i, (d, n) in enumerate(zip(res["rel_blocks_D"], res["rel_blocks_N"])) if d > 2 * n + 1e-3]
    assert not bad, bad
