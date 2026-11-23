###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""``flux_last_block_image_only``: the last single block computes its MLP, out-projection, gate and residual on the
image rows only (the model reads only those), its attention still over every token. This is dead-code
elimination of the block's text-row output, which the model discards downstream; the loss and the image rows are
mathematically equivalent, and only the weight gradients' reduction order differs.

CPU: the key is off by default (the config field and the reference yaml), a block without the marker runs the
full path and never reaches the image-only one (same outputs and gradients as before the key existed), and with
the marker set the image rows equal the full block's and the text rows come back as the input's (stand-in
modules; the real block needs a GPU).

GPU (MXFP6, the single block's measured keys, MXFP4 backward): one single block at the Flux 12B shapes, the image-only
path against the full block with a zero gradient on the text rows (what the model's output slice sends back):
- the image rows of the output bitwise equal (the same kernels on fewer rows, the two-segment GEMM included);
- the text rows of the output are the input's, detached;
- every gradient within GEMM-order tolerance (the weight gradients sum the same nonzero rows in another order).
"""

import warnings
from types import SimpleNamespace

import pytest
import torch

from tests.unit_tests.backends.megatron.conftest import requires_mxfp6

gc = pytest.importorskip(
    "tests.unit_tests.backends.megatron.test_mxfp6_gated_cat_fusions",
    reason="needs a Primus-Turbo with the MXFP6 op layer",
)


@pytest.fixture(autouse=True)
def _hybrid_plan(hybrid_plan):
    """The recipe's opt-in: tilescale (and so the two-segment GEMM) is planned where Turbo's FLYDSL_HYBRID backend is the
    resolved one; without it Turbo plans AITER's layout and these Functions' tilescale packs would not match.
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
    assert '"flux_last_block_image_only": getattr(params, "flux_last_block_image_only", False)' in src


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
        _mxfp6_shared_pack=False,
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

    def _cat_8192(self):
        try:
            from primus_turbo.pytorch.kernels.gemm.gemm_fp6_impl import (
                mxfp6_cat_supported,
            )
        except ImportError:
            return False
        return mxfp6_cat_supported(8192, 3072, 3072, 12288, 32, ("tilescale", "tilescale"))

    def test_image_rows_bitwise_and_gradients(self):
        s, b, hidden, heads = gc.CAT[0], gc.CAT[1], gc.CAT[2], 24
        t = s // 2  # the text rows lead the stream
        if not self._cat_8192():
            pytest.skip("this Primus-Turbo has no two-segment GEMM at the 8192 image rows")
        block = gc.TestFluxModulesGPU._build("single", hidden, heads, gc.SINGLE_KEYSETS["cat"])
        x0 = gc._rnd(s, b, hidden, seed=90)
        emb = gc._rnd(b, hidden, seed=91)
        freqs = (torch.rand(s, b, 1, 64, generator=torch.Generator().manual_seed(92)) * 20).repeat_interleave(
            2, -1
        )
        dy = gc._rnd(s, b, hidden, seed=93)
        dy[:t] = 0  # the model's output slice sends nothing back to the text rows

        def run(image_only):
            block.image_only_txt_rows = t if image_only else 0
            block.zero_grad(set_to_none=True)
            x = x0.clone().requires_grad_(True)
            out, _ = block(x, None, rotary_pos_emb=freqs.cuda(), timestep_emb=emb)
            out.backward(dy)
            grads = {n: p.grad.clone() for n, p in block.named_parameters() if p.grad is not None}
            return out.detach(), x.grad, grads

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            full = run(False)
            img = run(True)
        assert not [
            w for w in rec if "two-segment GEMM" in str(w.message)
        ], "the image rows fell back off the cat GEMM"
        block.image_only_txt_rows = 0
        assert torch.equal(img[0][t:], full[0][t:])
        assert torch.equal(img[0][:t], x0[:t])
        assert _rel(img[1], full[1]) < 2e-2
        assert set(img[2]) == set(full[2])
        for name, g in full[2].items():
            assert _rel(img[2][name], g) < 2e-2, name
