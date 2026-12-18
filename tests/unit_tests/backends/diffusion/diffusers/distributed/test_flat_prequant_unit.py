###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The flat pre-quantized weight gather (``flat_prequant``) on a one-rank gloo group with the fake plane ops of
``fixtures/fake_flat_planes.py``: the key off leaves the manager as it was, every refusal fires before anything is allocated,
the build leaves no bf16 copy of a weight and frees the fp32 weight it replaced, and the export hook. The two-rank behaviour
(owner pack, plane gathers, waits, copy-engine planes) is ``test_flat_prequant_cpu.py``."""

import sys
import types
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import enum  # noqa: E402

import torch.distributed as dist  # noqa: E402

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    flat_prequant,
    flat_prequant_plan,
)
from primus.backends.diffusion.diffusers.distributed.flat_buckets import (  # noqa: E402
    apply_flat,
    flat_of,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    flat_prequant_worker as worker,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    fake_flat_planes as fake,
)


class _Format(enum.Enum):
    E2M3 = "e2m3"
    E2M1_X2 = "e2m1_x2"


class _BackendType(enum.Enum):
    FLYDSL = 1
    AITER = 2
    FLYDSL_HYBRID = 3


@pytest.fixture(autouse=True)
def _declared(fresh_options):
    components.load_all()
    yield


@pytest.fixture(autouse=True)
def fake_turbo(monkeypatch):
    """The enums the eligibility rule reads from Turbo, and ``Float6Linear.forward`` as the fake pack's value of the weight."""
    from primus.backends.diffusion.diffusers.quantization.turbo import Float6Linear

    for name in ("primus_turbo", "primus_turbo.pytorch", "primus_turbo.pytorch.core"):
        pkg = types.ModuleType(name)
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, name, pkg)
    backend = types.ModuleType("primus_turbo.pytorch.core.backend")
    backend.BackendType = _BackendType
    lp = types.ModuleType("primus_turbo.pytorch.core.low_precision")
    lp.Format = _Format
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.core.backend", backend)
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.core.low_precision", lp)
    monkeypatch.setattr(Float6Linear, "forward", worker._toy_forward)
    monkeypatch.setattr(flat_prequant, "_OPS", None)
    monkeypatch.setattr(
        flat_prequant_plan, "MAX_RUNS", flat_prequant_plan.MAX_RUNS
    )  # restored after a test sets it


@pytest.fixture(scope="module")
def group():
    if dist.is_initialized():  # left by another module: tear it down, so these tests never skip
        dist.destroy_process_group()
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    yield dist.group.WORLD
    dist.destroy_process_group()


def _config(**over):
    cfg = dict(
        dgrad_format=_Format.E2M1_X2, wgrad_format=_Format.E2M1_X2, default_backend=_BackendType.FLYDSL_HYBRID
    )
    cfg.update(over)
    return SimpleNamespace(**cfg)


def _load(prequant=True, **precision):
    recipe = {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_backend": "flydsl_hybrid", **precision}
    if prequant:
        recipe["mxfp6_prequant_gather"] = True
    options.load(
        {"primus_diffusion_parallel": {"sharding": "zero1_flat"}, "primus_diffusion_precision": recipe}
    )


def _model(blocks=3):
    from primus.backends.diffusion.diffusers.quantization.turbo import Float6Linear

    return worker._model(Float6Linear, _config(), blocks=blocks)


def _apply(group, model, ops=None):
    flat_prequant._OPS = ops
    pmesh = SimpleNamespace(dp_group=group, dp_rank=0, dp_size=1)
    apply_flat(model, pmesh, bucket_mb=0.0001)
    return flat_of(model)


# ------------------------------------------------------------------------------------------------ key off
def test_with_the_key_off_the_manager_is_as_it_was(group):
    _load(prequant=False)
    model = _model()
    flat = _apply(group, model)
    assert flat._prequant is None
    assert all(
        b.pq is None and b.kind is None and not b.pq_pending and b.param_buf is not None for b in flat.buckets
    )
    assert "prequant" not in flat.layout_signature()
    assert not any(isinstance(p, fake.FakePlaneWeight) for p in model.parameters())
    assert flat.symm_buffers(0) == [flat.buckets[0].param_buf]
    assert "pre-quantized" not in flat.describe()


# ------------------------------------------------------------------------------------------------ refusals
def test_a_turbo_without_the_plane_api_is_refused_before_anything_is_allocated(group):
    _load()
    model = _model()
    before = {n: (p.dtype, p.shape, p.data_ptr()) for n, p in model.named_parameters()}
    with pytest.raises(RuntimeError, match=r"plane API.*MXFP6RangePacker"):
        _apply(group, model, ops=SimpleNamespace(PLANE_FORMATS={}, MXFP6PrequantizedWeight=SimpleNamespace()))
    assert flat_of(model) is None
    assert before == {n: (p.dtype, p.shape, p.data_ptr()) for n, p in model.named_parameters()}


def test_a_turbo_without_from_planes_is_refused(group):
    _load()
    ops = SimpleNamespace(
        PLANE_FORMATS=fake.FakeOps.PLANE_FORMATS,
        MXFP6RangePacker=object,
        MXFP6PrequantizedWeight=SimpleNamespace(),
    )
    with pytest.raises(RuntimeError, match=r"from_planes"):
        _apply(group, _model(), ops=ops)


def _first_linear(model):
    return model.blocks[0].big


@pytest.mark.parametrize(
    "mutate,match",
    [
        (
            lambda m: setattr(_first_linear(m).config, "default_backend", _BackendType.AITER),
            "backend is not FLYDSL_HYBRID",
        ),
        (lambda m: setattr(_first_linear(m).config, "dgrad_format", _Format.E2M3), "backward is not MXFP4"),
        (lambda m: setattr(_first_linear(m), "eval_bf16", True), "eval in bf16"),
        (lambda m: _first_linear(m).weight.requires_grad_(False), "frozen weight"),
    ],
)
def test_a_weight_that_cannot_take_it_refuses_the_build_naming_the_module(group, mutate, match):
    _load()
    model = _model()
    mutate(model)
    with pytest.raises(ValueError, match=match) as info:
        _apply(group, model, ops=fake.fake_ops())
    assert "blocks.0.big.weight" in str(info.value)
    assert flat_of(model) is None


def test_a_weight_that_is_not_a_multiple_of_256_rows_is_refused(group):
    _load()
    model = _model()
    from primus.backends.diffusion.diffusers.quantization.turbo import Float6Linear

    bad = Float6Linear(worker.WIDTH, 384, bias=False)  # a [384, 256] weight: N is not a multiple of 256 rows
    bad.config = _config()
    model.blocks[1].small = bad
    with pytest.raises(ValueError, match=r"multiples of 256"):
        _apply(group, model, ops=fake.fake_ops())


def test_a_tied_weight_is_refused(group):
    _load()
    model = _model()
    model.blocks[2].small.weight = model.blocks[1].small.weight
    with pytest.raises(ValueError, match="tied"):
        _apply(group, model, ops=fake.fake_ops())


def test_a_model_without_an_eligible_weight_is_refused_not_ignored(group):
    _load()
    model = worker._Toy(lambda i, o: torch.nn.Linear(i, o, bias=False))  # no Float6Linear in the wrap units
    with pytest.raises(ValueError, match="no Float6Linear"):
        _apply(group, model, ops=fake.fake_ops())


def test_a_kind_that_is_not_built_is_refused(group):
    _load()
    model = _model()
    flat = _apply(group, model, ops=fake.fake_ops())
    plan = SimpleNamespace(kind="W9", shard=256, padded=256, members=[], index=0)
    with pytest.raises(NotImplementedError, match="W9"):
        flat._prequant.new_bucket(plan, 0, torch.device("cpu"))
    assert flat_prequant.BUILT_KINDS == ("W6", "A6W4")
    assert set(flat_prequant_plan.KINDS) == {"W6", "A6W4"}
    # every built kind names a plane format that Turbo's ``PLANE_FORMATS`` has (the fake lists the real ones)
    assert set(flat_prequant.FORMAT_OF_KIND) == set(flat_prequant.BUILT_KINDS)
    assert set(flat_prequant.FORMAT_OF_KIND.values()) <= set(fake.FakeOps.PLANE_FORMATS)


# ------------------------------------------------------------------------------------------------ the A6W4 forward
def _a6w4_config(**over):
    cfg = dict(
        dgrad_format=_Format.E2M1_X2,
        wgrad_format=_Format.E2M1_X2,
        fprop_weight_format=_Format.E2M1_X2,
        default_backend=_BackendType.FLYDSL,  # the A6W4 GEMMs are FlyDSL kernels: not FLYDSL_HYBRID
    )
    cfg.update(over)
    return SimpleNamespace(**cfg)


def _load_a6w4(prequant=True, **precision):
    _load(prequant, mxfp6_backend="flydsl", mxfp6_fprop_weight="mxfp4", **precision)


def _a6w4_model(blocks=3, width=worker.WIDTH_A6W4, **over):
    from primus.backends.diffusion.diffusers.quantization.turbo import Float6Linear

    return worker._model(Float6Linear, _a6w4_config(**over), blocks=blocks, width=width)


def test_an_a6w4_linear_takes_the_a6w4_weight_kind_and_an_a6w6_linear_the_w6_kind():
    from primus.backends.diffusion.diffusers.quantization.turbo import Float6Linear

    a6w4, a6w6 = Float6Linear(8, 8), Float6Linear(8, 8)
    a6w4.config, a6w6.config = _a6w4_config(), _config()
    assert flat_prequant.kind_of(a6w4) == "A6W4" and flat_prequant.kind_of(a6w6) == "W6"
    a6w4.config = _a6w4_config(fprop_weight_format=_Format.E2M3)  # the A6W6 forward spelled out
    assert flat_prequant.kind_of(a6w4) == "W6"
    assert flat_prequant.FORMAT_OF_KIND["A6W4"] == "a6w4h16" and "A6W4" in flat_prequant.BUILT_KINDS


def test_the_a6w4_precision_with_the_prequantized_gather_is_accepted_not_refused(group):
    _load_a6w4()
    flat_prequant.validate_options()  # the recipe rules of the key: A6W4 needs no FLYDSL_HYBRID backend
    from primus.backends.diffusion.diffusers.quantization.precision import Precision

    p = Precision.from_options()
    assert p.mxfp6_prequant_gather and p.mxfp6_fprop_weight == "mxfp4" and p.mxfp6_backend == "flydsl"


def test_an_a6w4_model_builds_a6w4_weight_buckets_with_four_planes_and_no_bf16_copy(group):
    _load_a6w4()
    model = _a6w4_model()
    olds = {n: p for n, p in model.named_parameters()}
    shapes = {n: tuple(p.shape) for n, p in olds.items()}
    ops = fake.fake_ops()
    flat = _apply(group, model, ops=ops)
    pq_buckets = [b for b in flat.buckets if b.pq is not None]
    assert len(pq_buckets) == 3 and all(b.param_buf is None and b.kind == "A6W4" for b in pq_buckets)
    assert all(set(b.pq.planes) == {"r4", "rs", "cc", "cs"} for b in pq_buckets)
    assert flat.layout_signature()["prequant"] == [b.kind for b in flat.buckets]
    weights = {i.name: i.param for b in pq_buckets for i in b.infos}
    assert len(weights) == 6
    for name, p in weights.items():
        module = model.get_submodule(name.rsplit(".", 1)[0])
        assert module.weight is p and isinstance(p, fake.FakePlaneWeight) and p.requires_grad
        assert p.plane_format == "a6w4h16" and not hasattr(
            p, "main_grad"
        )  # Turbo's A6W4 weight takes no main_grad
        assert tuple(p.shape) == shapes[name] and olds[name].numel() == 0, name
    plane = sum(b.pq.nbytes() for b in pq_buckets)
    assert (
        abs(plane / sum(b.padded * 2 for b in pq_buckets) - 1.0625 / 2) < 1e-9
    )  # r4 + cc 0.5 each, rs + cs 1/32 each
    # the packer was made for the A6W4 format and the build's gather has been waited
    assert {f for _r, _k, f, _d, _dev in ops.packers} == {"a6w4h16"}
    assert all(b.ag_work is None and not b.pq_pending for b in flat.buckets) and all(
        w.calls == 1 for w in ops.weights
    )
    masters = flat.full_masters()
    for name, p in weights.items():
        want = fake.pack_planes_a6w4(masters[name].to(torch.bfloat16))
        assert set(p._planes) == set(want) and all(torch.equal(p._planes[k], want[k]) for k in want), name


def test_an_a6w4_weight_whose_k_is_not_a_multiple_of_1024_is_refused_naming_the_module(group):
    _load_a6w4()
    model = _a6w4_model(width=256)  # K = 256: a multiple of 256, not of 1024
    with pytest.raises(
        ValueError, match=r"K must be a multiple of 1024 for the A6W4 packers .*K=256"
    ) as info:
        _apply(group, model, ops=fake.fake_ops())
    assert "blocks.0.big.weight" in str(info.value) and flat_of(model) is None


def test_the_a6w6_weight_still_needs_flydsl_hybrid_and_the_a6w4_weight_does_not(group):
    _load()
    model = _model()
    _first_linear(model).config.default_backend = _BackendType.FLYDSL
    with pytest.raises(ValueError, match="backend is not FLYDSL_HYBRID"):
        _apply(group, model, ops=fake.fake_ops())
    options.reset_for_tests()
    _load_a6w4()
    _apply(group, _a6w4_model(), ops=fake.fake_ops())  # a FlyDSL (not hybrid) backend: accepted


def test_a_turbo_without_the_a6w4_planes_is_refused_before_anything_is_allocated(group):
    _load_a6w4()
    model = _a6w4_model()
    before = {n: (p.dtype, p.shape, p.data_ptr()) for n, p in model.named_parameters()}
    a6w6_only = SimpleNamespace(
        PLANE_FORMATS={"a6w6": fake.FakeOps.PLANE_FORMATS["a6w6"]},
        MXFP6RangePacker=object,
        MXFP6PrequantizedWeight=SimpleNamespace(from_planes=object, from_format_planes=object),
    )
    with pytest.raises(RuntimeError, match=r"PLANE_FORMATS\['a6w4h16'\].*A6W4"):
        _apply(group, model, ops=a6w6_only)
    no_ctor = SimpleNamespace(
        PLANE_FORMATS=fake.FakeOps.PLANE_FORMATS,
        MXFP6RangePacker=object,
        MXFP6PrequantizedWeight=SimpleNamespace(from_planes=object),
    )
    with pytest.raises(RuntimeError, match=r"from_format_planes.*A6W4"):
        _apply(group, model, ops=no_ctor)
    no_rule = SimpleNamespace(
        PLANE_FORMATS=fake.FakeOps.PLANE_FORMATS,
        MXFP6RangePacker=object,
        MXFP6PrequantizedWeight=SimpleNamespace(from_planes=object, from_format_planes=object),
    )
    with pytest.raises(RuntimeError, match=r"mxfp6_range_unsupported.*A6W4"):
        _apply(group, model, ops=no_rule)
    assert flat_of(model) is None
    assert before == {n: (p.dtype, p.shape, p.data_ptr()) for n, p in model.named_parameters()}


def test_the_a6w6_build_needs_neither_the_a6w4_planes_nor_from_format_planes(group):
    _load()
    ops = SimpleNamespace(
        PLANE_FORMATS={"a6w6": fake.FakeOps.PLANE_FORMATS["a6w6"]},
        MXFP6RangePacker=fake.FakeOps().MXFP6RangePacker,
        MXFP6PrequantizedWeight=SimpleNamespace(
            from_planes=fake.FakeOps().MXFP6PrequantizedWeight.from_planes
        ),
    )
    _apply(group, _model(), ops=ops)  # a Turbo of the A6W6 era still builds the A6W6 gather


def test_the_a6w4_weight_takes_no_main_grad_and_install_says_so(group):
    _load_a6w4()
    model = _a6w4_model()
    flat = _apply(group, model, ops=fake.fake_ops())
    b = next(b for b in flat.buckets if b.pq is not None)
    name, offset, numel, _n, _k = b.pq.items[0]
    with pytest.raises(ValueError, match="takes no main_grad"):
        flat._prequant.install(b.pq, name, offset, numel, main_grad=torch.zeros(numel, dtype=torch.bfloat16))


def test_flat_fused_wgrad_is_refused_for_an_a6w4_linear_at_setup(monkeypatch):
    """Turbo's A6W4 op returns the weight gradient (no ``main_grad`` variant): ``flat_fused_wgrad`` names the module at setup instead
    of failing in the first forward."""
    from primus.backends.diffusion.diffusers.distributed import flat_wgrad

    monkeypatch.setattr(flat_wgrad, "check_turbo", lambda: None)
    model = _a6w4_model(blocks=1)
    with pytest.raises(ValueError, match=r"blocks\.0\.big runs the A6W4 forward.*mxfp6_fprop_weight: mxfp4"):
        flat_wgrad.wire_fused_wgrad(model, SimpleNamespace(params=[]))


def test_the_options_helpers_follow_the_key():
    _load(prequant=False)
    assert flat_prequant.enabled_from_options() is False
    flat_prequant.validate_options()  # nothing to check with the key off
    options.reset_for_tests()
    _load()
    assert flat_prequant.enabled_from_options() is True
    flat_prequant.validate_options()
    options.reset_for_tests()
    _load(mxfp6_backend="flydsl")
    with pytest.raises(ValueError, match="flydsl_hybrid"):
        flat_prequant.validate_options()


# ------------------------------------------------------------------------------------------------ the build
def test_the_build_leaves_no_bf16_copy_of_a_weight_and_frees_the_fp32_weight(group):
    _load()
    model = _model()
    olds = {n: p for n, p in model.named_parameters()}
    shapes = {n: tuple(p.shape) for n, p in olds.items()}
    ops = fake.fake_ops()
    flat = _apply(group, model, ops=ops)
    pq_buckets = [b for b in flat.buckets if b.pq is not None]
    assert len(pq_buckets) == 3 and all(b.param_buf is None and b.kind == "W6" for b in pq_buckets)
    assert [b.kind for b in flat.buckets] == flat.layout_signature()["prequant"]
    # one weight bucket and one rest bucket per wrap unit; the embed and head are plain bf16 buckets
    assert sum(b.pq is None for b in flat.buckets) == 3 + 2
    weights = {i.name: i.param for b in pq_buckets for i in b.infos}
    assert len(weights) == 6
    for name, p in weights.items():
        module = model.get_submodule(name.rsplit(".", 1)[0])
        assert module.weight is p and isinstance(p, fake.FakePlaneWeight) and p.requires_grad
        assert tuple(p.shape) == shapes[name] and p.dtype == torch.bfloat16
        assert olds[name].numel() == 0, name  # the fp32 weight it replaced is freed
    # the plane bytes: 1.3125 bytes per element against 2
    plane = sum(b.pq.nbytes() for b in pq_buckets)
    assert abs(plane / sum(b.padded * 2 for b in pq_buckets) - 1.3125 / 2) < 1e-9
    assert "pre-quantized weight buckets" in flat.describe()
    # the build's own gather has been waited: the planes are the pack of the rounded weights, the refill ran once
    assert all(b.ag_work is None and not b.pq_pending for b in flat.buckets)
    assert all(w.calls == 1 for w in ops.weights)
    masters = flat.full_masters()
    for name, p in weights.items():
        want = fake.pack_planes(masters[name].to(torch.bfloat16))
        assert all(torch.equal(p._planes[k], want[k]) for k in want), name


def test_the_planes_are_sized_by_density_and_the_weights_do_not_overlap(group):
    _load()
    model = _model()
    flat = _apply(group, model, ops=fake.fake_ops())
    for b in flat.buckets:
        if b.pq is None:
            continue
        for plane, d in b.pq.densities.items():
            assert b.pq.planes[plane].numel() == b.padded // d
        covered = sorted((o, o + n) for _name, o, n, _r, _k in b.pq.items)
        assert covered[0][0] >= 0 and covered[-1][1] <= b.padded
        assert all(a[1] <= c[0] for a, c in zip(covered, covered[1:]))


def test_the_buffers_the_copy_engine_gather_rendezvouses_are_the_planes_of_a_weight_bucket(group):
    _load()
    model = _model()
    flat = _apply(group, model, ops=fake.fake_ops())
    assert any(b.pq is not None for b in flat.buckets) and any(b.pq is None for b in flat.buckets)
    for b in flat.buckets:
        got = flat.symm_buffers(b.index)
        want = list(b.pq.planes.values()) if b.pq is not None else [b.param_buf]
        assert len(got) == len(want) and all(g is w for g, w in zip(got, want)), b.index
        if b.pq is not None:
            assert len(got) == 5  # c0, c1, rs, cc, cs


def test_the_cuts_of_a_weight_are_its_shard_boundaries():
    # a weight [1024, 256] at offset 262144 in a bucket of two shards of 524288: the boundary is at element 524288 = row 1024
    assert flat_prequant_plan.weight_cuts(262144, 1024, 256, 524288, 2) == [0, 1024]
    assert flat_prequant_plan.weight_cuts(262144, 2048, 256, 524288, 2) == [0, 1024, 2048]
    assert flat_prequant_plan.weight_cuts(0, 512, 256, 524288, 2) == [0, 512]


# ------------------------------------------------------------------------------------------------ export
def test_the_state_dict_returns_the_bf16_rounding_of_the_masters_after_prepare_export(group):
    _load()
    model = _model()
    ops = fake.fake_ops()
    flat = _apply(group, model, ops=ops)
    names = [i.name for b in flat.buckets if b.pq is not None for i in b.infos]
    assert all(isinstance(model.state_dict()[n], fake.FakePlaneWeight) for n in names)
    flat.prepare_export()
    masters = flat.full_masters()
    state = model.state_dict()
    for n in names:
        assert type(state[n]) is torch.Tensor and state[n].dtype == torch.bfloat16
        assert torch.equal(state[n], masters[n].to(torch.bfloat16))
    assert flat._prequant.stats["exports"] == 1
    # the next pack-and-gather drops the copy: it would be stale
    b = next(b for b in flat.buckets if b.pq is not None)
    flat._prequant.pack_and_gather(flat, b).wait()
    assert flat._prequant._export is None
    assert all(isinstance(model.state_dict()[n], fake.FakePlaneWeight) for n in names)


def test_the_exporter_and_the_engine_call_prepare_export():
    import inspect

    from primus.backends.diffusion.diffusers.engine import engine
    from primus.backends.diffusion.diffusers.export import exporter

    assert "flat.prepare_export()" in inspect.getsource(exporter.export_tensors)
    assert "flat.prepare_export()" in inspect.getsource(engine.DiffusersEngine._wait_flat_params)


# ------------------------------------------------------------------------------------------------ the gradient hooks after module.to
def _backward(model, flat, step=0):
    flat.zero_grad()
    model(worker._data(0, step)).float().pow(2).mean().backward()


def _weight_infos(flat):
    return [i for b in flat.buckets if b.pq is not None for i in b.infos]


def test_module_to_drops_the_hook_of_a_pre_quantized_weight_and_rearm_restores_it(group):
    """The engine ends the build with ``model.to(device)``: for a tensor-subclass parameter ``nn.Module._apply`` swaps the content
    (``torch.utils.swap_tensors``, even on the same device) and the post-accumulate-grad hook registered on it is gone, and one
    registered again on the same object does not fire. Without ``rearm_grad_hooks`` the weights' gradients stay in ``param.grad``, their
    buckets never become ready in backward, and ``finish_grad_sync`` would write zeros (weights that never train, a bf16 copy
    of every weight resident after each step)."""
    _load()
    model = _model()
    flat = _apply(group, model, ops=fake.fake_ops())
    infos = _weight_infos(flat)
    assert infos and all(i.has_grad is False for i in infos)
    model.to("cpu")  # what the engine does after the build hooks
    _backward(model, flat)
    assert not any(
        i.has_grad for i in infos
    ), "the hook of a swapped tensor-subclass parameter should be gone (torch behaviour)"
    assert all(i.param.grad is not None for i in infos)
    with pytest.raises(RuntimeError, match="hook never took"):
        flat.finish_grad_sync()
    # the other parameters are plain bf16 views: their hooks survived the same .to
    plain = [i for b in flat.buckets if b.pq is None for i in b.infos]
    assert plain and all(i.has_grad for i in plain)
    flat.zero_grad()
    assert all(i.param.grad is None for i in infos)
    flat.rearm_grad_hooks()
    _backward(model, flat)
    assert all(i.has_grad for i in infos) and all(i.param.grad is None for i in infos)
    flat.finish_grad_sync()  # no refusal, the weights' gradients are in their buckets
    got = flat.full_grads()
    assert all(float(got[i.name].abs().sum()) > 0 for i in infos)
    # the weights' gradients are the key-off path's (the bf16 gather of the same model, whose hooks never needed re-arming)
    _load(prequant=False)
    ref_model = _model()
    ref_flat = _apply(group, ref_model)
    ref_model.to("cpu")
    ref_flat.rearm_grad_hooks()  # a no-op without the key
    _backward(ref_model, ref_flat)
    ref = ref_flat.full_grads()
    assert set(got) == set(ref)
    for name, grad in got.items():
        assert torch.equal(grad, ref[name]), name


def test_rearm_swaps_in_fresh_parameters_the_modules_and_the_weight_buckets_hold(group):
    _load()
    model = _model()
    flat = _apply(group, model, ops=fake.fake_ops())
    infos = _weight_infos(flat)
    before = {i.name: i.param for i in infos}
    plain_handles = [h for h, i in zip(flat._grad_handles, flat.params) if flat.buckets[i.bucket].pq is None]
    model.to("cpu")
    flat.rearm_grad_hooks()
    for i in infos:
        module = model.get_submodule(i.name.rsplit(".", 1)[0])
        assert (
            i.param is not before[i.name]
            and module.weight is i.param
            and isinstance(i.param, fake.FakePlaneWeight)
        )
        assert i.param.requires_grad and i.param.is_leaf
        # over the same planes: the weight still reads what the gathers write
        assert all(
            i.param._planes[p].data_ptr() == before[i.name]._planes[p].data_ptr() for p in i.param._planes
        )
        b = flat.buckets[i.bucket]
        assert sum(w is i.param for w in b.pq.weights) == 1 and not any(
            w is before[i.name] for w in b.pq.weights
        )
    # the plain parameters keep their handles (their hooks were never lost)
    assert plain_handles == [
        h for h, i in zip(flat._grad_handles, flat.params) if flat.buckets[i.bucket].pq is None
    ]
    # idempotent
    now = {i.name: i.param for i in infos}
    flat.rearm_grad_hooks()
    assert all(i.param is not now[i.name] for i in infos)
    _backward(model, flat)
    assert all(i.has_grad for i in flat.params)
    # the planes are still the gathered ones: a refill after a rearm reaches the weights the buckets hold
    calls = {id(w): w.calls for w in flat.buckets[infos[0].bucket].pq.weights}
    flat.post_step()
    flat.wait_param_sync()
    assert all(w.calls == calls[id(w)] + 1 for w in flat.buckets[infos[0].bucket].pq.weights)


def test_a_gradient_the_hook_never_took_is_an_error_not_a_zero_gradient(group):
    _load(prequant=False)
    model = _model()
    flat = _apply(group, model)
    flat.close()  # no hooks at all: every gradient stays in param.grad
    _backward(model, flat)
    with pytest.raises(RuntimeError, match="hook never took"):
        flat.finish_grad_sync()


def test_a_parameter_without_a_gradient_still_gets_a_zero_view(group):
    _load(prequant=False)
    model = _model()
    flat = _apply(group, model)
    flat.zero_grad()
    # a forward that skips the head: its parameters get no gradient, their views are zeroed
    x = model.embed(worker._data(0, 0))
    x.float().pow(2).mean().backward()
    flat.finish_grad_sync()
    head = [i for i in flat.params if i.name.startswith("head.")]
    assert head and all(not i.has_grad and not bool(i.view.abs().sum()) for i in head)


def test_the_engine_registers_the_hooks_again_after_its_model_to():
    import inspect

    from primus.backends.diffusion.diffusers.engine import engine

    src = inspect.getsource(engine.DiffusersEngine.initialize)
    to_at = src.index("self.module = model.to(cfg.device)")
    rearm_at = src.index("flat.rearm_grad_hooks()")
    assert to_at < rearm_at < src.index("flat.master_params()")
