###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The MoE layer of a Nucleus-Image block and its output dtype (``models/nucleus_image/moe_dtype.py``,
``primus_diffusion_moe.output_dtype``).

Default ``stock``: the layers are the stock ones and return what the stock layer returns; on a GPU bf16-autocast run that is fp32, which
turns the residual stream fp32 from the first MoE block on. ``compute``: the layer returns the dtype the dense FFN returns (the autocast
compute dtype), so a MoE block keeps the residual stream in the dtype of a dense block's.

CPU autocast keeps ``layer_norm`` in bf16, so the fp32 pre-MLP norm of a GPU run does not appear on CPU. ``GpuLikeAutocast`` adds the two CUDA
autocast rules that decide the residual dtype (``layer_norm`` on the fp32 list, ``scatter_add`` on the promote list; the torch autocast
reference) to CPU bf16 autocast. The first test is the control: it must reproduce the fp32 residual of a GPU (CUDA or ROCm) bf16-autocast run on the stock layers
(blocks after the first MoE block receive fp32), otherwise the emulation proves nothing."""

import contextlib

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from diffusers.models.transformers.transformer_nucleusmoe_image import (  # noqa: E402
    NucleusMoELayer,
)
from torch.overrides import TorchFunctionMode  # noqa: E402

from primus.backends.diffusion.diffusers.models.nucleus_image import (  # noqa: E402
    moe_dtype,
)
from primus.backends.diffusion.diffusers.models.nucleus_image import (  # noqa: E402
    token_choice as ntc,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_worker,
)

BF16, FP32 = torch.bfloat16, torch.float32


class GpuLikeAutocast(TorchFunctionMode):
    """Two CUDA autocast rules on CPU, active while CPU autocast is enabled: ``layer_norm`` runs in fp32, ``scatter_add`` promotes ``self`` and
    ``src`` to the widest dtype. Nothing else of CUDA autocast is emulated (``linear`` and ``matmul`` are bf16 on CPU autocast as well).
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs, args = dict(kwargs or {}), list(args)
        if torch.is_autocast_enabled("cpu"):
            name = getattr(func, "__name__", "")
            if name == "layer_norm" and args and isinstance(args[0], torch.Tensor):
                args[0] = args[0].float()
            elif name == "scatter_add" and func is torch.Tensor.scatter_add:
                src = kwargs.get("src") if len(args) < 4 else args[3]
                wide = torch.promote_types(args[0].dtype, src.dtype)
                args[0] = args[0].to(wide)
                if len(args) > 3:
                    args[3] = src.to(wide)
                else:
                    kwargs["src"] = src.to(wide)
        return func(*args, **kwargs)


def _load(**sections):
    from primus.backends.diffusion.diffusers import components, options

    components.load_all()
    options.load(sections)
    options.validate()


def _model(load=True, router="expert_choice", output_dtype="stock"):
    from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
        PrimusNucleusMoEImageTransformer as M,
    )

    _load(primus_diffusion_moe={"router": router, "output_dtype": output_dtype})
    model = M.load({"arch": dict(ep_worker.ARCH), "seed": 0}) if load else M(**dict(ep_worker.ARCH))
    if router == "token_choice":
        model.to_token_choice(top_k=2)
    return model


def _pair(router="expert_choice", output_dtype="compute"):
    """``(stock, built)``: the same weights, the stock layers (built directly) and the model ``load`` builds for ``output_dtype``."""
    built = _model(router=router, output_dtype=output_dtype)
    stock = _model(load=False, router=router)
    stock.load_state_dict(built.state_dict())
    return stock, built


def _block_dtypes(model, gpu_like=True):
    """The dtype of every block's output in one forward under bf16 autocast."""
    seen = {}
    for i, block in enumerate(model.transformer_blocks):
        block.register_forward_hook(lambda m, a, o, i=i: seen.__setitem__(i, o.dtype))
    batch = ep_worker._batch(0)
    cond = batch["conditioning"]
    mode = GpuLikeAutocast() if gpu_like else contextlib.nullcontext()
    with torch.no_grad(), torch.autocast("cpu", dtype=BF16), mode:
        out = model.predict(batch["latents"], torch.tensor([0.5]), cond)
    return [seen[i] for i in range(len(seen))], out.dtype


def test_control_the_stock_layers_turn_the_residual_fp32_under_gpu_like_autocast():
    """The mechanism of a GPU bf16-autocast run: block 0 (dense) keeps bf16, the first MoE block returns fp32, the stream stays fp32 after it."""
    blocks, out = _block_dtypes(_model(load=False))
    assert blocks == [BF16, FP32, FP32, FP32], blocks


@pytest.mark.parametrize("router", ["expert_choice", "token_choice"])
def test_the_default_gives_the_stock_dtypes_under_gpu_like_autocast(router):
    """``output_dtype`` unset (and ``stock``): nothing is swapped and the run has the dtypes of the stock layers, fp32 residual included."""
    for given in (None, "stock"):
        if given is None:
            _load(primus_diffusion_moe={"router": router})
            from primus.backends.diffusion.diffusers.models.nucleus_image.model import (
                PrimusNucleusMoEImageTransformer as M,
            )

            model = M.load({"arch": dict(ep_worker.ARCH), "seed": 0})
            if router == "token_choice":
                model.to_token_choice(top_k=2)
        else:
            model = _model(router=router, output_dtype=given)
        blocks, out = _block_dtypes(model)
        assert blocks == [BF16, FP32, FP32, FP32], (given, blocks)
        moe = [b.img_mlp for b in list(model.transformer_blocks)[1:]]
        if router == "expert_choice":
            assert all(type(m) is NucleusMoELayer for m in moe)  # the stock class, not swapped
        else:
            assert all(type(m) is ntc.NucleusTokenChoiceMoE and not m.cast_output for m in moe)


@pytest.mark.parametrize("router", ["expert_choice", "token_choice"])
def test_a_moe_block_keeps_the_dense_blocks_dtype_under_gpu_like_autocast_with_output_dtype_compute(router):
    blocks, out = _block_dtypes(_model(router=router, output_dtype="compute"))
    assert blocks == [BF16] * ep_worker.LAYERS, blocks
    assert out == BF16


def test_output_dtype_is_validated():
    from primus.backends.diffusion.diffusers.distributed.ep import EpConfig

    _load(primus_diffusion_moe={"output_dtype": "fp32"})
    with pytest.raises(
        ValueError,
        match=r"primus_diffusion_moe.output_dtype must be one of \('stock', 'compute'\), got 'fp32'",
    ):
        EpConfig.from_options()
    with pytest.raises(ValueError, match=r"output_dtype must be one of"):
        moe_dtype.output_dtype_is_compute()
    _load(primus_diffusion_moe={"output_dtype": "COMPUTE"})
    assert EpConfig.from_options().output_dtype == "compute" and moe_dtype.output_dtype_is_compute()


@pytest.mark.parametrize("router", ["expert_choice", "token_choice"])
def test_the_native_cpu_autocast_run_is_bit_for_bit_unchanged(router):
    """CPU autocast already returns bf16 from every block (no fp32 norm): the cast is the identity, the swap changes no number."""
    batch = ep_worker._batch(0)

    def run(model):
        with torch.no_grad(), torch.autocast("cpu", dtype=BF16):
            return model.predict(batch["latents"], torch.tensor([0.5]), batch["conditioning"])

    stock, fixed = _pair(router, "compute")
    assert torch.equal(run(stock), run(fixed))


def test_without_autocast_the_layer_is_the_identity_in_fp32_and_in_bf16():
    stock, fixed = _pair()
    temb = torch.randn(1, 64)
    for dtype in (FP32, BF16):
        a, b = stock.to(dtype).transformer_blocks[1].img_mlp, fixed.to(dtype).transformer_blocks[1].img_mlp
        x = torch.randn(1, 16, 64, dtype=dtype)
        with torch.no_grad():
            got, want = b(x, x, timestep=temb.to(dtype)), a(x, x, timestep=temb.to(dtype))
        assert got.dtype == dtype and torch.equal(got, want)


def test_the_cast_rounds_the_fp32_output_once_to_the_autocast_dtype():
    """Layer level on GPU-like autocast: fp32 inputs (the pre-MLP norm), bf16 out, equal to the stock fp32 out rounded to bf16."""
    stock, fixed = _pair()
    x = torch.randn(1, 16, 64)
    temb = torch.randn(1, 64)
    with torch.no_grad(), torch.autocast("cpu", dtype=BF16), GpuLikeAutocast():
        want = stock.transformer_blocks[1].img_mlp(x, x, timestep=temb)
        got = fixed.transformer_blocks[1].img_mlp(x, x, timestep=temb)
    assert want.dtype == FP32 and got.dtype == BF16
    assert torch.equal(got, want.to(BF16))


def test_load_swaps_every_stock_layer_and_keeps_the_state_dict():
    stock, fixed = _pair()
    layers = [b.img_mlp for b in fixed.transformer_blocks if hasattr(b.img_mlp, "experts")]
    assert len(layers) == ep_worker.LAYERS - 1
    assert all(type(m) is moe_dtype.NucleusExpertChoiceMoE and isinstance(m, NucleusMoELayer) for m in layers)
    assert not any(type(m) is NucleusMoELayer for m in fixed.modules())
    assert fixed.state_dict().keys() == stock.state_dict().keys()
    assert fixed.ep_plan() == layers  # still in the plan
    # the token-choice swap works from the subclass and replaces it
    fixed.to_token_choice(top_k=2)
    assert all(type(b.img_mlp) is ntc.NucleusTokenChoiceMoE for b in list(fixed.transformer_blocks)[1:])
    assert moe_dtype.swap_expert_choice_layers(fixed) == 0  # nothing stock left to swap


def test_to_compute_dtype():
    x = torch.randn(2, 3)
    assert moe_dtype.to_compute_dtype(x) is x
    with torch.autocast("cpu", dtype=BF16):
        assert moe_dtype.to_compute_dtype(x).dtype == BF16
        b = x.to(BF16)
        assert moe_dtype.to_compute_dtype(b) is b
    with torch.autocast("cpu", enabled=False):
        assert moe_dtype.to_compute_dtype(x) is x


def test_to_token_choice_sets_the_cast_from_the_option_and_a_retarget_follows_it():
    """A token-choice checkpoint that ``load`` swaps is retargeted by the YAML again: the layers take the cast from the option each time."""
    model = _model(router="token_choice", output_dtype="compute")
    layers = [m for m in model.modules() if isinstance(m, ntc.NucleusTokenChoiceMoE)]
    assert layers and all(m.cast_output for m in layers)
    _load(primus_diffusion_moe={"router": "token_choice", "output_dtype": "stock"})
    model.to_token_choice(top_k=2)  # already token choice: retarget
    assert not any(m.cast_output for m in layers)
