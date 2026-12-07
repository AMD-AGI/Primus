###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""torch_compile.coordinate_descent_tuning / torch_compile.combo_kernels: a key set to true turns the
Inductor option on when the torch_compile patch applies; a key left false (the default) leaves PyTorch's
setting alone."""

from types import SimpleNamespace

import pytest
import torch
import torch._inductor.config as inductor_config

from primus.backends.megatron.patches import torch_compile_patches as P


@pytest.fixture
def inductor(monkeypatch):
    for name in P.INDUCTOR_OPTIONS:
        monkeypatch.setattr(inductor_config, name, False)
    return inductor_config


def test_defaults_leave_inductor_untouched(inductor, monkeypatch):
    monkeypatch.setattr(inductor, "combo_kernels", True)  # e.g. TORCHINDUCTOR_COMBO_KERNELS=1
    cfg = SimpleNamespace(enable=True, coordinate_descent_tuning=False, combo_kernels=False)
    assert P.apply_inductor_options(cfg) == []
    assert inductor.combo_kernels is True and inductor.coordinate_descent_tuning is False
    assert P.apply_inductor_options(None) == []


@pytest.mark.parametrize("name", P.INDUCTOR_OPTIONS)
def test_key_turns_option_on(inductor, name):
    cfg = SimpleNamespace(enable=True, **{name: True})
    assert P.apply_inductor_options(cfg) == [name]
    assert getattr(inductor, name) is True
    other = [n for n in P.INDUCTOR_OPTIONS if n != name]
    assert all(getattr(inductor, n) is False for n in other)


def test_patch_applies_options(inductor, monkeypatch):
    training = pytest.importorskip("megatron.training.training")
    monkeypatch.setattr(training, "setup_model_and_optimizer", training.setup_model_and_optimizer)
    args = SimpleNamespace(
        torch_compile=SimpleNamespace(enable=True, coordinate_descent_tuning=True, combo_kernels=True)
    )
    ctx = SimpleNamespace(extra={"module_config": SimpleNamespace(params=args)})
    P.patch_setup_model_and_optimizer_for_torch_compile(ctx)
    assert inductor.coordinate_descent_tuning is True and inductor.combo_kernels is True


def test_yaml_defaults_off():
    import pathlib

    import yaml

    path = pathlib.Path(P.__file__).parents[3] / "configs/modules/megatron/torch_compile.yaml"
    cfg = yaml.safe_load(path.read_text())["torch_compile"]
    assert cfg["coordinate_descent_tuning"] is False and cfg["combo_kernels"] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_compiled_graph_with_both_options(inductor):
    """A graph with independent small reductions (what combo kernels group) compiles and matches eager."""

    def f(x, w, b):
        y = torch.nn.functional.layer_norm(x, (x.shape[-1],), w, b)
        return y.sum(0), (x * 2).sum(0), x.float().pow(2).mean(-1)

    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(64, 256, device="cuda", generator=g)
    w, b = torch.randn(256, device="cuda", generator=g), torch.randn(256, device="cuda", generator=g)
    ref = f(x, w, b)
    P.apply_inductor_options(SimpleNamespace(coordinate_descent_tuning=True, combo_kernels=True))
    torch._dynamo.reset()
    try:
        got = torch.compile(f)(x, w, b)
    finally:
        torch._dynamo.reset()
    for r, o in zip(ref, got):
        torch.testing.assert_close(o, r, rtol=1e-5, atol=1e-4)
