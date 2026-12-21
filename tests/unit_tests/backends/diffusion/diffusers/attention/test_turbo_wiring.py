###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Turbo attention wiring on CPU: the override seam, fallbacks, processors, hooks, CP plumbing.

The kernels themselves need a GPU and Primus-Turbo; those checks are in
separate GPU tests.
"""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.attention import turbo  # noqa: E402
from primus.backends.diffusion.diffusers.attention import base, cp  # noqa: E402
from primus.backends.diffusion.diffusers.attention import (  # noqa: E402
    diffusers_backend as db,
)
from primus.backends.diffusion.diffusers.interface import Capabilities  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


def sdpa_orig(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, window_size=None,
              return_lse=False, _parallel_config=None, **kw):  # fmt: skip
    return "orig"


def make(kernel=None, **kw):
    calls = []

    def k(q, k_, v, softmax_scale=None, causal=False):
        calls.append((softmax_scale, causal))
        return "kernel"

    fn = db.make_override(
        sdpa_orig, "flash", True, kernel=kernel or k, override_name="t", log_prefix="[t]", **kw
    )
    return fn, calls


Q = torch.zeros(1, 4, 2, 8)


def test_plain_call_runs_kernel():
    fn, calls = make()
    assert fn(Q, Q, Q, scale=0.5, is_causal=True) == "kernel" and calls == [(0.5, True)]


@pytest.mark.parametrize(
    "kwargs",
    [{"attn_mask": torch.zeros(1)}, {"dropout_p": 0.1}, {"window_size": (4, 4)}, {"return_lse": True}],
)
def test_unsupported_calls_fall_back(kwargs):
    fn, calls = make()
    assert fn(Q, Q, Q, **kwargs) == "orig" and not calls


def test_cp_without_cp_kernel_falls_back_and_with_it_runs():
    fn, calls = make()
    assert fn(Q, Q, Q, _parallel_config=object()) == "orig"  # no cp kernel -> original path
    seen = {}

    def cpk(q, k, v, softmax_scale=None, causal=False, parallel_config=None):
        seen["pc"] = parallel_config
        return "cp"

    cfg = type(
        "C",
        (),
        {
            "context_parallel_config": type(
                "X", (), {"_ulysses_mesh": 1, "_ring_mesh": 1, "ulysses_degree": 2}
            )()
        },
    )()
    fn2, _ = make(cp_kernel=cpk)
    assert fn2(Q, Q, Q, _parallel_config=cfg) == "cp" and seen["pc"] is cfg
    # uneven heads for the ulysses degree -> falls back
    odd = torch.zeros(1, 4, 3, 8)
    assert fn2(odd, odd, odd, _parallel_config=cfg) == "orig"


def test_shape_dtype_guard():
    assert (
        db._unsupported_shape(torch.zeros(1, 4, 2, 8), torch.zeros(1, 4, 2, 8), None, False) is not None
    )  # fp32
    bf = torch.zeros(1, 4, 2, 8, dtype=torch.bfloat16)
    assert db._unsupported_shape(bf, bf, bf, False) is None
    gqa = torch.zeros(1, 4, 1, 8, dtype=torch.bfloat16)
    assert "grouped" in db._unsupported_shape(bf, gqa, gqa, False)


def test_install_rebinds_and_uninstalls(monkeypatch):
    from diffusers.models.attention_dispatch import AttentionBackendName
    from diffusers.models.attention_dispatch import _AttentionBackendRegistry as reg

    name = AttentionBackendName.FLASH  # registered in the pinned diffusers; a KeyError here is a real break
    orig = reg._backends[name]
    monkeypatch.setattr(db, "_cp_kernel_if_available", lambda fp8, det: None)
    try:
        ok = db.install_override(
            kernel=lambda *a, **k: "k", override_name=db.OVERRIDE_FLASH, log_prefix="[t]", description="t", probe=lambda: None,
            configured_backend="flash",
        )  # fmt: skip
        assert ok and getattr(reg._backends[name], db.MARKER) == db.OVERRIDE_FLASH
        assert reg._backends[name]._primus_orig_fn is orig
        # a second, different override is refused as a whole
        assert not db.install_override(
            kernel=lambda *a, **k: "k", override_name=db.OVERRIDE_FP8, log_prefix="[t]", description="t", probe=lambda: None,
        )  # fmt: skip
        assert db.uninstall_turbo_attention() >= 1
        assert reg._backends[name] is orig
    finally:
        db.uninstall_turbo_attention()


def test_install_rejects_unknown_mode_and_missing_turbo():
    with pytest.raises(ValueError, match="unknown turbo attention mode"):
        db.install_turbo_attention("bogus")
    try:
        import primus_turbo.pytorch.ops  # noqa: F401

        pytest.skip("Primus-Turbo imports here")
    except (ImportError, RuntimeError):  # RuntimeError: Turbo initializes CUDA at import
        with pytest.raises((ImportError, RuntimeError)):
            db.install_turbo_attention("flash")  # probe fails before anything is rebound


def test_fp8_guards():
    bf = lambda s: torch.zeros(1, s, 2, 8, dtype=torch.bfloat16)  # noqa: E731
    assert db._unsupported_fp8(bf(128), bf(128), bf(128), False) is None
    assert db._unsupported_fp8(bf(100), bf(128), bf(128), False) is None  # unaligned queries are padded
    assert "key length" in db._unsupported_fp8(bf(128), bf(100), bf(100), False)  # unaligned keys fall back
    assert "causal" in db._unsupported_fp8(bf(100), bf(128), bf(128), True)
    half = lambda s: torch.zeros(1, s, 2, 8, dtype=torch.float16)  # noqa: E731
    assert db._unsupported_fp8(half(128), half(128), half(128), False) is not None  # fp8 backward needs bf16
    assert db._unsupported_shape(half(128), half(128), half(128), False) is None  # plain flash takes fp16


def test_pad_to_block():
    t = torch.ones(1, 100, 2, 4)
    padded, real = db.pad_to_block(t)
    assert padded.shape[1] == 128 and real == 100 and padded[:, 100:].abs().sum() == 0
    same, real = db.pad_to_block(torch.ones(1, 128, 2, 4))
    assert same.shape[1] == 128 and real == 128


def test_override_names_do_not_collide_with_automodel():
    from primus.backends.automodel.attention import fp8 as am_fp8

    assert db.OVERRIDE_FP8 != am_fp8.OVERRIDE_NAME and db.MARKER == "_primus_attn_override"


def test_hook_raises_when_install_refused(clean_options, monkeypatch):
    clean_options.declare("primus_diffusion_attention", "backend", "deterministic")
    clean_options.load({"primus_diffusion_attention": {"backend": "fp8"}})
    monkeypatch.setattr(db, "install_turbo_attention", lambda *a, **k: False)
    with pytest.raises(RuntimeError, match="could not be installed"):
        turbo.AttentionBuildHook().apply(object(), None)


def test_hook_order_convention():
    LORA_ORDER = 250  # engine.engine.LORA_ORDER; the engine is not imported here
    assert turbo.ATTENTION_HOOK_ORDER < 200 < LORA_ORDER < cp.CP_HOOK_ORDER < 300


def test_turbo_processor_falls_back_to_sdpa_on_cpu():
    q, k, v = (torch.randn(2, 5, 3, 8) for _ in range(3))
    ref = base.SDPAProcessor()(q, k, v)
    for mode in db.MODES:
        torch.testing.assert_close(turbo.TurboProcessor(mode)(q, k, v), ref)
    with pytest.raises(ValueError):
        turbo.TurboProcessor("bogus")


def test_processors_registered():
    turbo.register_processors()
    assert {"flash", "fp8"} <= set(base.available_processors())
    assert isinstance(base.get_processor("flash"), turbo.TurboProcessor)


def test_attention_hook_applies_only_when_configured(clean_options, monkeypatch):
    hook = turbo.AttentionBuildHook()
    clean_options.declare("primus_diffusion_attention", "backend", "deterministic")
    assert not hook.applies(None, None)
    clean_options.load({"primus_diffusion_attention": {"backend": "flash"}})
    assert hook.applies(None, None)
    seen = {}
    monkeypatch.setattr(
        db, "install_turbo_attention", lambda mode, **kw: seen.update(mode=mode, **kw) or True
    )

    class M:
        def set_attention_backend(self, name):
            seen["set"] = name

    hook.apply(M(), None)
    assert seen == {"mode": "flash", "deterministic": False, "configured_backend": "flash", "set": "flash"}
    clean_options.load({"primus_diffusion_attention": {"backend": "bogus"}})
    with pytest.raises(ValueError, match="must be one of"):
        hook.apply(M(), None)


def test_cp_plan_resolution():
    model = tm.tiny_wan()
    assert cp.resolve_plan(model)  # the stock _cp_plan through the hook

    class NoPlan(tm.TinyQwenImage):
        _cp_plan = None

        def cp_plan(self):
            return None

    with pytest.raises(cp.ContextParallelUnsupported, match="no context-parallel plan"):
        cp.resolve_plan(NoPlan(**tm.QWEN_CONFIG))


def test_model_without_stock_plan_supplies_its_own():
    class Mochi(tm.TinyQwenImage):
        _cp_plan = None

        def cp_plan(self):
            return {"blocks.0": {"hidden_states": object()}}

    assert "blocks.0" in cp.resolve_plan(Mochi(**tm.QWEN_CONFIG))


def test_cp_mesh_none_without_process_group():
    assert cp.build_cp_mesh(2, 1) is None


def test_enable_cp_degree_one_is_noop_and_capability_checked():
    model = tm.tiny_wan()
    assert cp.enable_context_parallel(model, 1) is model

    class NoCp(tm.TinyWan):
        capabilities = Capabilities()

    with pytest.raises(cp.ContextParallelUnsupported, match="does not declare"):
        cp.enable_context_parallel(NoCp(**tm.WAN_CONFIG), 2)


def test_cp_mean_without_dist_is_identity():
    v = torch.tensor(3.0)
    assert cp.cp_mean(v) is v


def test_cp_hook_applies_from_the_parallel_layout():
    """parallelism.sp_size / ring_degree is the one CP setting: the hook reads the layout, not attention options."""
    from primus.backends.diffusion.diffusers.distributed.mesh import (
        ParallelDims,
        ParallelMesh,
    )
    from primus.backends.diffusion.diffusers.distributed.state import set_parallel_mesh

    hook = cp.ContextParallelBuildHook()
    assert not hook.applies(None, None) and cp.cp_degrees() == (1, 1)  # no layout
    set_parallel_mesh(ParallelMesh(ParallelDims(1, 1, 1), None))
    assert not hook.applies(None, None)
    set_parallel_mesh(ParallelMesh(ParallelDims(1, 1, 4, cp_ring=2), None))
    assert hook.applies(None, None) and cp.cp_degrees() == (2, 2)
    set_parallel_mesh(ParallelMesh(ParallelDims(1, 1, 2), None))
    assert cp.cp_degrees() == (2, 1)  # all Ulysses by default


def test_the_old_attention_cp_options_fail_with_the_new_location(fresh_options):
    fresh_options.load({"primus_diffusion_attention": {"cp_ulysses_degree": 2}})
    with pytest.raises(ValueError, match="parallelism.sp_size"):
        fresh_options.validate()


def test_register_is_idempotent():
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.protocols import extension_points

    components.load_all()  # the snapshot below must hold the real hooks, or restoring it would drop them
    names = lambda: [h.name for h in extension_points.model_build_hooks]  # noqa: E731
    before = list(extension_points.model_build_hooks)
    try:
        import importlib

        from primus.backends.diffusion.diffusers.attention import register

        importlib.reload(register)
        importlib.reload(register)
        assert names().count("attention") == 1 and names().count("context_parallel") == 1
        orders = [h.order for h in extension_points.model_build_hooks]
        assert orders == sorted(orders)
    finally:
        extension_points.model_build_hooks[:] = before


def test_autocast_inputs_cast_fp32_qkv_to_the_autocast_dtype_on_gpu_only():
    import torch

    from primus.backends.diffusion.diffusers.attention import diffusers_backend as db

    q = torch.randn(1, 4, 2, 8)
    with torch.autocast("cpu", dtype=torch.bfloat16):  # CPU tensors are left alone
        assert db._autocast_inputs(q, q, q)[0] is q
    if torch.cuda.is_available():
        g = q.cuda()
        assert db._autocast_inputs(g, g, g)[0] is g  # no autocast active
        with torch.autocast("cuda", dtype=torch.bfloat16):
            assert all(t.dtype == torch.bfloat16 for t in db._autocast_inputs(g, g, g))
            b = g.bfloat16()
            assert db._autocast_inputs(b, b, b)[0] is b
