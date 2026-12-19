###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``flux_last_block_image_only``: the last single block computes its MLP, out-projection, gate and residual on the
image rows only (the model reads only those), its attention still over every token. This is dead-code
elimination of the block's text-row output, which the model discards downstream; the loss and the image rows are
mathematically equivalent. The image rows' forward is bitwise equal and the gradients differ only in reduction
order, when the token-axis blocks of the block's GEMMs line up (the weight-gradient GEMMs scale 32 tokens per block
under an MX format and 128 under FP8 blockwise, so ``text_len x micro_batch`` must be a multiple of that block,
which the model enforces).

CPU: the key is off by default (the config field and the reference yaml), a block without the marker runs the
full path and never reaches the image-only one (same outputs and gradients as before the key existed), with
the marker set the image rows equal the full block's and the text rows come back as the input's (stand-in
modules; the real block needs a GPU), the model holds the last block as one submodule only (``state_dict()`` and
``sharded_state_dict()`` keys the same with the key on and off), refuses a text length that breaks the token
blocks of the format (32 under an MX format, 128 under FP8 blockwise) and the config refuses the key without a
single block.

GPU (MXFP6 linears, MXFP4 backward): one single block at the Flux hidden size and micro-batch, the image-only
path against the full block with a zero gradient on the text rows (what the model's output slice sends back):
- the image rows of the output bitwise equal (the same kernels on fewer rows);
- the text rows of the output are the input's, detached;
- the input gradient within 1e-4 (relative, in norm) and every weight gradient within 1e-3: the same rows, so the
  weight gradients differ at most in the order they sum the nonzero rows in. At this shape (text length x micro-batch
  a multiple of 32) all of them come out bitwise equal.
"""

import functools
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.unit_tests.backends.megatron.conftest import requires_mxfp6

# The hybrid_plan fixture imports Primus-Turbo, whose own import queries the device and raises RuntimeError on a
# host without a GPU: skip there.
try:
    import primus.backends.megatron.core.extensions.primus_turbo_mxfp6_local  # noqa: F401
except RuntimeError as exc:
    if torch.cuda.is_available():  # a GPU is present: this is an import regression, not a missing device
        raise
    pytest.skip(f"Primus-Turbo does not import on a host without a GPU: {exc}", allow_module_level=True)


@pytest.fixture(autouse=True)
def _hybrid_plan(hybrid_plan):
    """The recipe's opt-in: tilescale is planned where Turbo's FLYDSL_HYBRID backend is the resolved one; without it
    Turbo plans AITER's layout and the GPU test below would not run the recipe's GEMMs.
    """


def test_default_off():
    from primus.backends.megatron.core.models.diffusion.flux.config import FluxConfig

    assert FluxConfig.__dataclass_fields__["flux_last_block_image_only"].default is False


def test_reference_yaml_is_off():
    import pathlib

    import yaml

    import primus

    path = pathlib.Path(primus.__file__).parent / "configs/models/megatron/diffusion/flux_base.yaml"
    assert yaml.safe_load(path.read_text())["flux_last_block_image_only"] is False


def test_trainer_forwards_the_key_with_default_off():
    import inspect

    from primus.backends.megatron import flux_pretrain_trainer

    src = inspect.getsource(flux_pretrain_trainer)
    assert (
        'config_params["flux_last_block_image_only"] = getattr(params, "flux_last_block_image_only", False)'
        in src
    )


def _tiny_flux_config(**overrides):
    from primus.backends.megatron.core.models.diffusion.flux.config import FluxConfig

    defaults = dict(
        num_joint_layers=1,
        num_single_layers=2,
        hidden_size=16,
        num_attention_heads=2,
        ffn_hidden_size=64,
        in_channels=4,
        context_dim=16,
        vec_in_dim=16,
        model_channels=16,
        axes_dim=(2, 2, 4),
        transformer_impl="local",
        params_dtype=torch.float32,
        use_cpu_initialization=True,
    )
    defaults.update(overrides)
    return FluxConfig(**defaults)


class TestModelHoldsTheBlockOnce:
    """The model finds the last block through ``self.transformer``; keeping a second reference as an attribute
    would register it as a submodule again, so ``state_dict()`` would hold it twice and a distributed
    checkpoint saved with the key off would not load with it on."""

    @pytest.fixture(autouse=True)
    def setup_parallel(self, init_parallel_state):
        pass

    @pytest.fixture
    def models(self, monkeypatch):
        from primus.backends.megatron.core.models.diffusion.flux.model import Flux

        for var in (
            "NVTE_FLASH_ATTN",
            "NVTE_FUSED_ATTN",
            "NVTE_UNFUSED_ATTN",
        ):  # the model sets its backend itself
            monkeypatch.delenv(var, raising=False)

        def build(on):
            torch.manual_seed(0)
            return Flux(_tiny_flux_config(flux_last_block_image_only=on))

        return build(False), build(True)

    def test_state_dict_keys_are_the_same(self, models):
        off, on = models
        assert list(on.state_dict()) == list(off.state_dict())
        assert not [k for k in on.state_dict() if "image_only" in k]

    def test_sharded_state_dict_keys_are_the_same(self, models):
        def signature(model):
            return {
                k: (
                    type(v).__name__,
                    v.key,
                    tuple(getattr(v, "global_shape", ())),
                    tuple(getattr(v, "global_offset", ())),
                    v.replica_id,
                )
                for k, v in model.sharded_state_dict().items()
            }

        off, on = models
        assert signature(on) == signature(off)

    def test_the_submodule_tree_is_the_same(self, models):
        off, on = models
        assert [n for n, _ in on.named_modules(remove_duplicate=False)] == [
            n for n, _ in off.named_modules(remove_duplicate=False)
        ]
        assert list(on._modules) == list(off._modules)

    def test_only_a_flag_is_kept(self, models):
        off, on = models
        assert on._last_block_image_only is True and off._last_block_image_only is False
        assert (
            on.transformer.layers[-1].image_only_txt_rows == 0
            and off.transformer.layers[-1].image_only_txt_rows == 0
        )

    def test_marking_reaches_the_last_block_only(self, models):
        _, on = models
        on._mark_last_block_image_only(8, 4)
        assert [layer.image_only_txt_rows for layer in on.transformer.layers[-2:]] == [0, 8]
        on.transformer.layers[-1].image_only_txt_rows = 0


class TestAlignmentUnderMxFormats:
    """The weight-gradient GEMMs scale the token axis in blocks, 32 tokens under an MX format and 128 under FP8
    blockwise: ``text_len x micro_batch`` must be a multiple of that block."""

    @staticmethod
    def _model(**cfg):
        from primus.backends.megatron.core.models.diffusion.flux.model import Flux

        layers = [SimpleNamespace(image_only_txt_rows=0) for _ in range(2)]
        return (
            SimpleNamespace(config=SimpleNamespace(**cfg), transformer=SimpleNamespace(layers=layers)),
            Flux._mark_last_block_image_only,
        )

    @pytest.mark.parametrize(
        "cfg",
        [
            dict(fp6="mxfp6"),
            dict(fp4="e2m1"),
            dict(fp8="e4m3", fp8_recipe="mxfp8"),
        ],
    )
    def test_misaligned_text_length_is_refused(self, cfg):
        model, mark = self._model(**cfg)
        with pytest.raises(ValueError, match=r"multiple of 32.*text_len=255, micro_batch=1"):
            mark(model, 255, 1)
        with pytest.raises(ValueError, match=r"text_len=7, micro_batch=3"):
            mark(model, 7, 3)
        assert model.transformer.layers[-1].image_only_txt_rows == 0

    @pytest.mark.parametrize("txt,batch", [(256, 32), (7, 32), (16, 2), (32, 1)])
    def test_aligned_text_length_is_marked(self, txt, batch):
        model, mark = self._model(fp6="mxfp6")
        mark(model, txt, batch)
        assert model.transformer.layers[-1].image_only_txt_rows == txt
        assert model.transformer.layers[0].image_only_txt_rows == 0

    @pytest.mark.parametrize("txt,batch", [(32, 1), (64, 1), (16, 2), (96, 1), (255, 1), (7, 3)])
    def test_blockwise_fp8_takes_128_token_blocks(self, txt, batch):
        model, mark = self._model(fp8="e4m3", fp8_recipe="blockwise")
        with pytest.raises(ValueError, match=rf"multiple of 128.*text_len={txt}, micro_batch={batch}"):
            mark(model, txt, batch)
        assert model.transformer.layers[-1].image_only_txt_rows == 0

    @pytest.mark.parametrize("txt,batch", [(128, 1), (256, 1), (64, 2), (16, 8), (4, 32), (512, 32)])
    def test_blockwise_fp8_aligned_text_length_is_marked(self, txt, batch):
        model, mark = self._model(fp8="e4m3", fp8_recipe="blockwise")
        mark(model, txt, batch)
        assert model.transformer.layers[-1].image_only_txt_rows == txt

    @pytest.mark.parametrize(
        "cfg",
        [
            dict(),
            dict(fp6=None, fp4=None),
            dict(fp8="e4m3", fp8_recipe="tensorwise"),
            dict(fp8="e4m3", fp8_recipe="delayed"),
            dict(fp8=None, fp8_recipe="mxfp8"),
            dict(fp8=None, fp8_recipe="blockwise"),
        ],
    )
    def test_without_a_blocked_format_any_text_length_is_marked(self, cfg):
        model, mark = self._model(**cfg)
        mark(model, 7, 3)
        assert model.transformer.layers[-1].image_only_txt_rows == 7

    def test_token_block_size(self):
        from megatron.core.enums import Fp8Recipe

        from primus.backends.megatron.core.models.diffusion.flux.config import (
            token_block_size,
        )

        assert token_block_size(SimpleNamespace(fp6="mxfp6")) == 32
        assert token_block_size(SimpleNamespace(fp4="e2m1")) == 32
        assert token_block_size(SimpleNamespace(fp8="e4m3", fp8_recipe="mxfp8")) == 32
        assert token_block_size(SimpleNamespace(fp8="e4m3", fp8_recipe="blockwise")) == 128
        # Megatron's recipe enum compares equal to its string
        assert token_block_size(SimpleNamespace(fp8="e4m3", fp8_recipe=Fp8Recipe.mxfp8)) == 32
        assert token_block_size(SimpleNamespace(fp8="e4m3", fp8_recipe=Fp8Recipe.blockwise)) == 128
        for cfg in (
            SimpleNamespace(),
            SimpleNamespace(fp8="e4m3", fp8_recipe="tensorwise"),
            SimpleNamespace(fp8="e4m3", fp8_recipe="delayed"),
            SimpleNamespace(fp8=None, fp8_recipe="blockwise"),
        ):
            assert token_block_size(cfg) is None

    def test_the_block_matches_the_recipes_scaling_block(self):
        # the config module imports without Primus-Turbo, so it holds the recipe's block size as a literal; fp8_utils
        # needs a GPU to import, so its constant is read from the source
        import ast
        import pathlib

        import primus
        from primus.backends.megatron.core.models.diffusion.flux.config import (
            FP8_BLOCKWISE_TOKEN_BLOCK,
        )

        source = (pathlib.Path(primus.__file__).parent / "backends/megatron/core/fp8_utils.py").read_text()
        values = [
            ast.literal_eval(node.value)
            for node in ast.parse(source).body
            if isinstance(node, ast.Assign)
            and any(getattr(t, "id", None) == "SCALING_BLOCK_SIZE" for t in node.targets)
        ]
        assert values == [FP8_BLOCKWISE_TOKEN_BLOCK]


class TestNeedsASingleBlock:
    def test_the_key_with_no_single_layer_is_refused(self):
        # the last single block is the one the key acts on; Flux's config refuses a model without one
        with pytest.raises(ValueError, match="num_single_layers must be positive"):
            _tiny_flux_config(num_single_layers=0, flux_last_block_image_only=True)
        assert _tiny_flux_config(num_single_layers=1, flux_last_block_image_only=True)


class _AdaLN:
    """Stand-in for AdaLN: fixed shift / scale / gate, the fused ops as plain tensor arithmetic."""

    def __init__(self, hidden):
        g = torch.Generator().manual_seed(3)
        self.shift, self.scale, self.gate = (
            torch.randn(1, 1, hidden, generator=g).double() for _ in range(3)
        )

    def __call__(self, emb):
        return self.shift, self.scale, self.gate

    def modulated_layernorm(self, x, shift, scale):
        return torch.nn.functional.layer_norm(x, x.shape[-1:]) * (1 + scale) + shift

    def scale_add(self, residual, x, gate):
        return residual + gate * x


class _Attention:
    """Every output row depends on every input row, as attention's does; skip_output_proj returns the context."""

    def __init__(self, hidden):
        g = torch.Generator().manual_seed(4)
        self.linear_proj_weight = torch.randn(hidden, hidden, generator=g).double() * 0.1
        self.linear_proj = lambda o: (o @ self.linear_proj_weight, None)
        self.calls = []

    def __call__(self, x, attention_mask=None, rotary_pos_emb=None, skip_output_proj=False):
        self.calls.append(skip_output_proj)
        ctx = x + x.mean(dim=0, keepdim=True)
        return ctx if skip_output_proj else self.linear_proj(ctx)


def _stand_in_block(hidden, image_only_txt_rows):
    import types

    from primus.backends.megatron.core.models.diffusion.flux.layer_spec import (
        FluxSingleTransformerBlock as Block,
    )

    g = torch.Generator().manual_seed(5)
    w_mlp = torch.randn(hidden, hidden, generator=g).double() * 0.1
    block = types.SimpleNamespace(
        adaln=_AdaLN(hidden),
        self_attention=_Attention(hidden),
        mlp=lambda x: (torch.tanh(x @ w_mlp), torch.zeros(hidden).double()),
        image_only_txt_rows=image_only_txt_rows,
    )
    block.forward_image_rows_calls = 0

    def image_rows(self, *args):
        self.forward_image_rows_calls += 1
        return Block._forward_image_rows(self, *args)

    block._forward_image_rows = types.MethodType(image_rows, block)
    block.forward = types.MethodType(Block.forward, block)
    return block


def _run(block, x0, dy):
    x = x0.clone().requires_grad_(True)
    out, _ = block.forward(x, None, timestep_emb=torch.zeros(1, x0.shape[-1]).double())
    out.backward(dy)
    return out.detach(), x.grad


class TestStandInBlock:
    S, T, B, H = 12, 5, 2, 16

    def _data(self):
        g = torch.Generator().manual_seed(6)
        x = torch.randn(self.S, self.B, self.H, generator=g).double()
        dy = torch.randn(self.S, self.B, self.H, generator=g).double()
        dy[: self.T] = 0  # the model's output slice sends nothing back to the text rows
        return x, dy

    def test_marker_zero_runs_the_full_path_only(self):
        x, dy = self._data()
        block = _stand_in_block(self.H, 0)
        out, _ = _run(block, x, dy)
        assert block.forward_image_rows_calls == 0
        assert block.self_attention.calls == [
            False
        ]  # the attention ran with its output projection, as before
        assert out.shape == x.shape

    def test_image_rows_equal_the_full_block_and_text_rows_are_the_input(self):
        x, dy = self._data()
        full_out, full_dx = _run(_stand_in_block(self.H, 0), x, dy)
        block = _stand_in_block(self.H, self.T)
        out, dx = _run(block, x, dy)
        assert block.forward_image_rows_calls == 1
        assert block.self_attention.calls == [True]  # the out-projection runs on the image rows only
        torch.testing.assert_close(out[self.T :], full_out[self.T :], rtol=1e-12, atol=1e-12)
        assert torch.equal(out[: self.T], x[: self.T])
        # The attention still reads the text rows, so their input gradient is the full block's.
        torch.testing.assert_close(dx, full_dx, rtol=1e-10, atol=1e-10)

    def test_text_rows_send_no_gradient_back_through_the_detached_output(self):
        x, _ = self._data()
        block = _stand_in_block(self.H, self.T)
        xg = x.clone().requires_grad_(True)
        out, _ = block.forward(xg, None, timestep_emb=torch.zeros(1, self.H).double())
        out[: self.T].sum().backward()
        assert xg.grad is None or not xg.grad.any()


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


def _rnd(*shape, seed, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16).cuda()


@requires_mxfp6
class TestImageOnlyBlockGPU:
    @pytest.fixture(autouse=True)
    def setup(self, init_parallel_state, monkeypatch):
        from primus.backends.megatron.core.extensions import primus_turbo_local_spec

        monkeypatch.setattr(
            primus_turbo_local_spec, "get_args", lambda: SimpleNamespace(enable_turbo_attention_float8=False)
        )
        yield
        torch._dynamo.reset()

    @staticmethod
    def _build_single(hidden, heads):
        """A Flux single block on the MXFP6 linears with the recipe's backward in MXFP4 and its opt-in backend."""
        from megatron.core.transformer.spec_utils import build_module

        from primus.backends.megatron.core.models.diffusion.flux.config import (
            FluxConfig,
        )
        from primus.backends.megatron.core.models.diffusion.flux.layer_spec import (
            get_flux_layer_spec,
        )

        config = FluxConfig(
            num_joint_layers=1,
            num_single_layers=1,
            hidden_size=hidden,
            num_attention_heads=heads,
            ffn_hidden_size=4 * hidden,
            axes_dim=(16, 56, 56),
            transformer_impl="local",
            fp6="mxfp6",
            params_dtype=torch.bfloat16,
            bf16=True,
            activation_func=functools.partial(F.gelu, approximate="tanh"),
            mxfp6_fused_mlp=True,
            mxfp6_bwd_fp4_dgrad=True,
            mxfp6_bwd_fp4_wgrad=True,
            mxfp6_default_backend="flydsl_hybrid",
        )
        specs = get_flux_layer_spec(config, backend=None).layer_specs
        spec = next(s for s in specs if s.module.__name__ != "MMDiTLayer")
        torch.manual_seed(0)
        mod = build_module(spec, config=config, layer_number=1).cuda().bfloat16()
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for p in mod.parameters():  # AdaLN starts at zero; every gate must be live here
                p.copy_((torch.randn(p.shape, generator=g) * 0.02).to(p.dtype))
        return mod

    def test_image_rows_bitwise_and_gradients(self):
        s, b, hidden, heads = 512, 32, 3072, 24
        t = s // 2  # the text rows lead the stream
        block = self._build_single(hidden, heads)
        x0 = _rnd(s, b, hidden, seed=90)
        emb = _rnd(b, hidden, seed=91)
        freqs = (torch.rand(s, b, 1, 64, generator=torch.Generator().manual_seed(92)) * 20).repeat_interleave(
            2, -1
        )
        dy = _rnd(s, b, hidden, seed=93)
        dy[:t] = 0  # the model's output slice sends nothing back to the text rows

        def run(image_only):
            block.image_only_txt_rows = t if image_only else 0
            block.zero_grad(set_to_none=True)
            x = x0.clone().requires_grad_(True)
            out, _ = block(x, None, rotary_pos_emb=freqs.cuda(), timestep_emb=emb)
            out.backward(dy)
            grads = {n: p.grad.clone() for n, p in block.named_parameters() if p.grad is not None}
            return out.detach(), x.grad, grads

        full = run(False)
        img = run(True)
        block.image_only_txt_rows = 0
        assert torch.equal(img[0][t:], full[0][t:])
        assert torch.equal(img[0][:t], x0[:t])
        # The input gradient has no reduction over tokens: the image rows run the same dgrad and attention-backward
        # kernels, the text rows' gradient is the full block's. It comes out bitwise equal here; the bound leaves
        # room for a few elements one bf16 step apart.
        assert _rel(img[1], full[1]) < 1e-4
        assert set(img[2]) == set(full[2])
        # The weight gradients sum the nonzero rows in an order the kernels may differ in; also bitwise here.
        for name, g in full[2].items():
            assert _rel(img[2][name], g) < 1e-3, name
