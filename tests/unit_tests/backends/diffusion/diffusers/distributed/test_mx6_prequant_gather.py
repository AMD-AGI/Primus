###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_precision.mxfp6_prequant_gather``: the option and its refusals, the build hook's conversion of the
weights of the wrap units, and the shard tensor's own behaviour (CPU; Primus-Turbo faked). The FSDP2 mechanics on real
process groups are in ``test_mx6_prequant_fsdp_cpu.py``. The one-pass copy-out of the A6W4 gather (its key, the payload format the build hook
chooses, the install hook, the fallbacks) is the last section."""

import enum
import logging
import os
import pickle
import re
import sys
import types
import weakref
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    mx6_prequant_gather as gather,
)
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    mx6_prequant_shard as shard_mod,
)
from primus.backends.diffusion.diffusers.distributed.mx6_prequant_shard import (  # noqa: E402
    MXFP6A6W4ShardWeight,
    MXFP6ShardWeight,
)
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from primus.backends.diffusion.diffusers.quantization import (  # noqa: E402
    precision as prec,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    fake_mxfp6_a6w4_prequant as fake4,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    fake_mxfp6_prequant as fake,
)

SECTION = "primus_diffusion_precision"
GOOD = dict(linear="mxfp6", mxfp6_backward="mxfp4", mxfp6_backend="flydsl_hybrid", mxfp6_prequant_gather=True)


@pytest.fixture(autouse=True)
def _declared(fresh_options, monkeypatch):
    components.load_all()
    monkeypatch.setattr(
        shard_mod, "_ONE_PASS_MODULES", weakref.WeakSet()
    )  # the build hooks mark the modules whose payloads are uint8; a test starts with none
    yield


def _load(precision=None, parallel=None):
    params = {}
    if precision is not None:
        params[SECTION] = precision
    if parallel is not None:
        params["primus_diffusion_parallel"] = parallel
    options.load(params)
    options.validate()


# ------------------------------------------------------------------------------------------------ the option


def test_default_is_off():
    _load()
    assert prec.Precision.from_options().mxfp6_prequant_gather is False
    assert gather.enabled_from_options() is False
    assert gather.MXFP6PrequantGatherBuildHook().applies(None, None) is False


def test_the_recipe_it_needs_is_accepted():
    _load(GOOD)
    assert prec.Precision.from_options().mxfp6_prequant_gather is True
    assert gather.MXFP6PrequantGatherBuildHook().applies(None, None) is True


@pytest.mark.parametrize(
    "change,match",
    [
        ({"linear": "bf16"}, "no linear runs mxfp6"),
        ({"linear": "mxfp4"}, "no linear runs mxfp6"),
        ({"mxfp6_backward": "mxfp6"}, "mxfp6_backward: mxfp4"),
        ({"mxfp6_backend": "default"}, "mxfp6_backend: flydsl_hybrid"),
        ({"mxfp6_backend": "flydsl"}, "mxfp6_backend: flydsl_hybrid"),
        ({"mxfp6_backend": "aiter"}, "mxfp6_backend: flydsl_hybrid"),
        ({"eval_precision": "bf16"}, "eval_precision: bf16"),
    ],
)
def test_other_recipes_are_refused(change, match):
    _load({**GOOD, **change})
    with pytest.raises(ValueError, match=match):
        prec.Precision.from_options()


def test_a_key_set_to_false_is_not_validated():
    _load({"linear": "mxfp4", "mxfp6_prequant_gather": False})
    assert prec.Precision.from_options().mxfp6_prequant_gather is False


def test_the_hook_runs_between_checkpointing_and_fsdp():
    from primus.backends.diffusion.diffusers.distributed import fsdp

    hook = gather.MXFP6PrequantGatherBuildHook()
    assert fsdp.AC_HOOK_ORDER < hook.order < fsdp.FSDP_HOOK_ORDER
    assert any(h.name == hook.name for h in extension_points.model_build_hooks)
    orders = [h.order for h in extension_points.model_build_hooks]
    assert orders == sorted(orders)


# ------------------------------------------------------------------------------------------------ parallel options

MESH = SimpleNamespace(mesh="m", fsdp_mesh="m")


def test_needs_fsdp_over_a_mesh():
    _load(GOOD, {"bf16_all_gather": True})
    with pytest.raises(ValueError, match="needs FSDP2 sharding"):
        gather.validate_parallel_options(None)
    with pytest.raises(ValueError, match="needs FSDP2 sharding"):
        gather.validate_parallel_options(SimpleNamespace(mesh=None))


@pytest.mark.parametrize("sharding", ["ddp", "zero1", "zero1_flat"])
def test_replicated_sharding_is_refused(sharding):
    _load(GOOD, {"bf16_all_gather": True, "sharding": sharding})
    with pytest.raises(ValueError, match="needs FSDP2 sharding"):
        gather.validate_parallel_options(MESH)


A6W4_GOOD = {**GOOD, "mxfp6_backend": "flydsl", "mxfp6_fprop_weight": "mxfp4"}


@pytest.mark.parametrize("sharding", ["zero3", "zero2"])
def test_the_a6w4_forward_is_accepted_under_fsdp2(sharding):
    """The A6W4 forward gathers A6W4 shard packs under FSDP2: the key and the parallel options are accepted."""
    _load(A6W4_GOOD, {"bf16_all_gather": True, "sharding": sharding})
    assert prec.Precision.from_options().mxfp6_prequant_gather is True
    gather.validate_parallel_options(MESH)


def test_the_a6w4_forward_still_needs_fsdp_and_the_bf16_gather():
    _load(A6W4_GOOD, {"bf16_all_gather": True, "sharding": "zero1"})
    with pytest.raises(ValueError, match="needs FSDP2 sharding"):
        gather.validate_parallel_options(MESH)
    _load(A6W4_GOOD, {"sharding": "zero3"})
    with pytest.raises(ValueError, match="bf16_all_gather"):
        gather.validate_parallel_options(MESH)


@pytest.mark.parametrize("value", [None, False, "off"])
def test_an_fp32_gather_is_refused(value):
    _load(GOOD, {} if value is None else {"bf16_all_gather": value})
    with pytest.raises(ValueError, match="bf16_all_gather"):
        gather.validate_parallel_options(MESH)


@pytest.mark.parametrize("value", [True, "blocks"])
@pytest.mark.parametrize("sharding", ["zero3", "zero2"])
def test_a_bf16_gather_over_fsdp_is_accepted(value, sharding):
    _load(GOOD, {"bf16_all_gather": value, "sharding": sharding})
    gather.validate_parallel_options(MESH)


@pytest.mark.parametrize("backend", ["nccl", "rccl_sdma"])
def test_both_all_gather_backends_are_accepted(backend):
    parallel = {"bf16_all_gather": True, "all_gather_backend": backend}
    if backend == "rccl_sdma":
        parallel["sdma_modules"] = ["transformer_blocks", "single_transformer_blocks"]
    _load(GOOD, parallel)
    gather.validate_parallel_options(MESH)


class _Mesh:
    def __init__(self, shape):
        self.shape = shape
        self.ndim = len(shape)

    def size(self, dim=None):
        return self.shape[dim] if dim is not None else int(torch.tensor(self.shape).prod())


@pytest.mark.parametrize("shape,world", [((8,), 8), ((2, 8), 8), ((4, 2), 2)])
def test_the_shard_group_is_the_last_mesh_dimension(shape, world):
    assert gather.shard_group_size(_Mesh(shape)) == world


# ------------------------------------------------------------------------------------------------ conversion


class _Format(enum.Enum):
    E2M3 = "e2m3"
    E2M1_X2 = "e2m1_x2"


class _BackendType(enum.Enum):
    FLYDSL = 1
    AITER = 2
    FLYDSL_HYBRID = 3


@pytest.fixture
def fake_turbo(monkeypatch):
    """The enums the eligibility rule reads from Turbo, and the fake pre-quantized ops behind the shard class."""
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
    monkeypatch.setattr(shard_mod, "_TURBO", fake.fake_ops())
    fake.FakeUnitShardPacker.instances.clear()


def _config(backward=_Format.E2M1_X2, backend=_BackendType.FLYDSL_HYBRID, a6w4=False):
    cfg = SimpleNamespace(dgrad_format=backward, wgrad_format=backward, default_backend=backend)
    if a6w4:
        cfg.fprop_weight_format = _Format.E2M1_X2
    return cfg


def _float6(n_in, n_out, **config):
    from primus.backends.diffusion.diffusers.quantization.turbo import Float6Linear

    lin = Float6Linear(n_in, n_out, bias=False)
    lin.config = _config(**config)
    return lin


class _Model(nn.Module):
    def __init__(self, **first_config):
        super().__init__()
        self.embed = _float6(64, 64)  # outside the wrap units
        self.blocks = nn.ModuleList()
        for _ in range(2):
            block = nn.Module()
            block.up = _float6(64, 256, **first_config)
            block.down = _float6(256, 64)
            block.plain = nn.Linear(64, 64)  # not a Float6Linear
            self.blocks.append(block)

    def fsdp_wrap_units(self):
        return list(self.blocks)


def test_the_weights_of_the_wrap_units_are_wrapped(fake_turbo):
    model = _Model()
    converted, skipped = gather.convert_weights(model, world=2)
    assert (converted, dict(skipped)) == (4, {})
    for block in model.blocks:
        for lin in (block.up, block.down):
            assert isinstance(lin.weight, nn.Parameter) and type(lin.weight.data) is MXFP6ShardWeight
            assert lin.weight.requires_grad
        assert type(block.plain.weight.data) is torch.Tensor
    assert type(model.embed.weight.data) is torch.Tensor  # not in a wrap unit: the root's bf16 gather


def test_the_converted_weights_of_a_unit_are_registered_as_one_group(fake_turbo):
    model = _Model()
    gather.convert_weights(model, world=2)
    registry = shard_mod._UNIT_GROUPS
    groups = []
    for block in model.blocks:
        (group_up, slot_up), (group_down, slot_down) = registry[block.up], registry[block.down]
        assert group_up is group_down and (slot_up, slot_down) == (0, 1)
        groups.append(group_up)
        assert block.plain not in registry
    assert groups[0] is not groups[1]
    assert model.embed not in registry


def test_a_weight_that_keeps_the_bf16_gather_is_not_in_the_group(fake_turbo):
    model = _Model(backend=_BackendType.AITER)  # the first linear of each block cannot take it
    gather.convert_weights(model, world=2)
    for block in model.blocks:
        assert block.up not in shard_mod._UNIT_GROUPS
        group, slot = shard_mod._UNIT_GROUPS[block.down]
        assert slot == 0 and len(group.modules) == 1


def test_the_wrapped_weight_is_the_same_values(fake_turbo):
    model = _Model()
    before = model.blocks[0].up.weight.detach().clone()
    gather.convert_weights(model, world=2)
    assert torch.equal(model.blocks[0].up.weight.detach()._tensor, before)


@pytest.mark.parametrize(
    "setup,reason",
    [
        (lambda m: m.blocks[0].up.weight.requires_grad_(False), "frozen weight"),
        (
            lambda m: setattr(m.blocks[0].up, "config", _config(backward=_Format.E2M3)),
            "backward is not MXFP4",
        ),
        (
            lambda m: setattr(m.blocks[0].up, "config", _config(backend=_BackendType.AITER)),
            "backend is not FLYDSL_HYBRID",
        ),
        (lambda m: setattr(m.blocks[0].up, "eval_bf16", True), "eval in bf16"),
        (lambda m: setattr(m.blocks[0].up, "config", None), "backward is not MXFP4"),
    ],
)
def test_a_weight_that_cannot_take_it_keeps_the_bf16_gather(fake_turbo, setup, reason):
    model = _Model()
    setup(model)
    converted, skipped = gather.convert_weights(model, world=2)
    assert converted == 3 and dict(skipped) == {reason: 1}
    assert type(model.blocks[0].up.weight.data) is torch.Tensor


def test_an_a6w4_weight_is_eligible_without_the_hybrid_backend(fake_turbo):
    model = _Model()
    model.blocks[0].up.config = _config(backend=_BackendType.FLYDSL, a6w4=True)
    assert gather.ineligible(model.blocks[0].up, 2, lambda n, k, w: None) is None
    model.blocks[0].up.config = _config(
        backend=_BackendType.AITER
    )  # an A6W6 weight on another backend is refused
    assert gather.ineligible(model.blocks[0].up, 2, lambda n, k, w: None) == "backend is not FLYDSL_HYBRID"
    # the A6W4 forward still needs the MXFP4 backward, and has the other rules of the gather
    model.blocks[0].up.config = _config(backend=_BackendType.FLYDSL, a6w4=True, backward=_Format.E2M3)
    assert gather.ineligible(model.blocks[0].up, 2, lambda n, k, w: None) == "backward is not MXFP4"
    model.blocks[0].up.config = _config(backend=_BackendType.FLYDSL, a6w4=True)
    model.blocks[0].up.eval_bf16 = True
    assert gather.ineligible(model.blocks[0].up, 2, lambda n, k, w: None) == "eval in bf16"


@pytest.fixture
def fake_a6w4_turbo(fake_turbo, monkeypatch):
    """``fake_turbo`` with the A6W4 surface of Turbo added to the fake ops."""
    monkeypatch.setattr(shard_mod, "_TURBO", fake4.fake_ops())
    fake4.FakeA6W4ShardPacker.instances.clear()


def test_an_a6w4_weight_takes_the_a6w4_shard_weight_and_no_unit_group(fake_a6w4_turbo):
    model = _Model()
    model.blocks[0].up.config = _config(backend=_BackendType.FLYDSL, a6w4=True)
    converted, skipped = gather.convert_weights(model, world=2)
    assert (converted, dict(skipped)) == (4, {})
    up, down = model.blocks[0].up, model.blocks[0].down
    assert type(up.weight.data) is MXFP6A6W4ShardWeight and type(down.weight.data) is MXFP6ShardWeight
    assert up.weight.requires_grad
    registry = shard_mod._UNIT_GROUPS
    assert up not in registry  # no unit packer for the A6W4 packs: it packs on its own
    group, slot = registry[down]  # the A6W6 weight of the same unit is the group's only member
    assert slot == 0 and len(group.modules) == 1
    assert type(model.blocks[1].up.weight.data) is MXFP6ShardWeight  # the other unit has no A6W4 weight


def test_the_a6w4_shard_rule_is_turbos_and_keeps_the_bf16_gather(fake_a6w4_turbo, records):
    model = _Model()
    for block in model.blocks:
        block.up.config = _config(backend=_BackendType.FLYDSL, a6w4=True)
    unsupported = shard_mod.turbo_ops().mxfp6_a6w4_shard_unsupported
    assert gather.ineligible(model.blocks[0].up, 2, unsupported) is None  # 256 rows / 2 ranks
    reason = gather.ineligible(model.blocks[0].up, 8, unsupported)  # 32-row shards
    assert reason is not None and "fake a6w4" in reason
    # world 4: the A6W4 up-projections split (64-row shards), the A6W6 down-projections (64 rows) do not
    converted, skipped = gather.convert_weights(model, world=4)
    assert converted == 2 and dict(skipped) == {"fake: 64 x 256 over 4 ranks": 2}
    assert all(type(b.up.weight.data) is MXFP6A6W4ShardWeight for b in model.blocks)
    assert all(type(b.down.weight.data) is torch.Tensor for b in model.blocks)
    # nothing splits at world 8: refused with the reason, not ignored
    with pytest.raises(ValueError, match="no linear takes it.*fake a6w4"):
        gather.convert_weights(_a6w4_model(), world=8)


def _a6w4_model():
    model = _Model()
    for block in model.blocks:
        block.up.config = _config(backend=_BackendType.FLYDSL, a6w4=True)
        block.down.config = _config(backend=_BackendType.FLYDSL, a6w4=True)
    return model


def test_a_turbo_without_the_a6w4_gather_is_refused_naming_what_it_lacks(fake_turbo, monkeypatch):
    model = _Model()
    model.blocks[0].up.config = _config(backend=_BackendType.FLYDSL, a6w4=True)
    monkeypatch.setattr(
        shard_mod, "_TURBO", fake4.fake_ops(without=("A6W4ShardPacker", "mxfp6_a6w4_shard_unsupported"))
    )
    with pytest.raises(ValueError, match=r"lacks A6W4ShardPacker, mxfp6_a6w4_shard_unsupported"):
        gather.convert_weights(model, world=2)
    assert type(model.blocks[0].up.weight.data) is torch.Tensor  # refused before any weight was wrapped there
    # a model without an A6W4 linear does not need them
    plain = _Model()
    assert gather.convert_weights(plain, world=2)[0] == 4


def test_a_shape_that_does_not_split_keeps_the_bf16_gather(fake_turbo):
    model = _Model()
    converted, skipped = gather.convert_weights(model, world=8)  # 64 rows / 8 ranks: not whole 32-row groups
    assert converted == 2 and sum(skipped.values()) == 2  # the 256-row weights split, the 64-row ones do not
    assert all("fake" in reason for reason in skipped)


def test_nothing_eligible_is_refused_not_ignored(fake_turbo):
    model = _Model(backward=_Format.E2M3)
    for block in model.blocks:
        block.down.config = _config(backend=_BackendType.AITER)
    with pytest.raises(ValueError, match="no linear takes it"):
        gather.convert_weights(model, world=2)


def test_a_model_without_float6_linears_is_refused(fake_turbo):
    class Plain(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([nn.Linear(64, 64)])

        def fsdp_wrap_units(self):
            return list(self.blocks)

    with pytest.raises(ValueError, match="no Float6Linear in its FSDP wrap units"):
        gather.convert_weights(Plain(), world=2)


def test_the_hook_converts_and_logs(fake_turbo, monkeypatch, caplog):
    _load(GOOD, {"bf16_all_gather": True})
    monkeypatch.setattr(gather, "get_parallel_mesh", lambda: SimpleNamespace(mesh="m", fsdp_mesh=_Mesh((2,))))
    model = _Model()
    with caplog.at_level("INFO"):
        assert gather.MXFP6PrequantGatherBuildHook().apply(model, None) is model
    assert type(model.blocks[1].down.weight.data) is MXFP6ShardWeight
    assert "4 weights pre-quantize their FSDP2 all-gather over 2 ranks" in caplog.text


def test_the_hook_refuses_before_touching_the_model(fake_turbo, monkeypatch):
    _load(GOOD, {})  # bf16_all_gather unset
    monkeypatch.setattr(gather, "get_parallel_mesh", lambda: SimpleNamespace(mesh="m", fsdp_mesh=_Mesh((2,))))
    model = _Model()
    with pytest.raises(ValueError, match="bf16_all_gather"):
        gather.MXFP6PrequantGatherBuildHook().apply(model, None)
    assert type(model.blocks[0].up.weight.data) is torch.Tensor


# ------------------------------------------------------------------------------------------------ the shard tensor


def _shard(rows=32, cols=64, dtype=torch.float32):
    return MXFP6ShardWeight(torch.randn(rows, cols, dtype=dtype))


def test_ops_unwrap_to_the_shard_and_preserved_ops_keep_the_wrapper(fake_turbo):
    s = _shard()
    assert type(s.detach()) is MXFP6ShardWeight
    assert type(s[:8]) is MXFP6ShardWeight and type(s.view(-1)) is MXFP6ShardWeight
    assert type(s.new_zeros(4)) is MXFP6ShardWeight and type(torch.empty_like(s)) is MXFP6ShardWeight
    assert type(s.clone()) is MXFP6ShardWeight
    assert type(s * 2) is torch.Tensor and type(s.sum()) is torch.Tensor
    assert type(s.chunk(2)[0]) is MXFP6ShardWeight
    s.add_(1.0)  # in place: the shard changes
    assert torch.equal(s._tensor, s._tensor.clone())


def test_in_place_ops_write_the_shard(fake_turbo):
    base = torch.zeros(8, 64)
    s = MXFP6ShardWeight(base)
    s.add_(1.0)
    s[:2].copy_(torch.full((2, 64), 5.0))
    assert torch.equal(base[:2], torch.full((2, 64), 5.0)) and torch.equal(base[2:], torch.ones(6, 64))


def test_foreach_ops_unwrap_lists_of_shards(fake_turbo):
    bases = [torch.full((8, 64), float(i)) for i in range(3)]
    shards = [MXFP6ShardWeight(b) for b in bases]
    torch._foreach_mul_(shards, 2.0)  # a list of wrapped shards, as the optimizer passes them
    torch._foreach_add_(shards, [torch.ones(8, 64)] * 3, alpha=0.5)
    for i, b in enumerate(bases):
        assert torch.equal(b, torch.full((8, 64), 2.0 * i + 0.5))
    mixed = torch._foreach_add(shards, bases)  # wrapped and plain tensors in one call, the results are plain
    assert all(type(t) is torch.Tensor for t in mixed)
    assert type(torch.cat(shards)) is torch.Tensor and torch.cat(shards).shape == (24, 64)
    pair = torch.split(
        shards[0], 4
    )  # a preserved op returning several tensors: every piece keeps the wrapper
    assert all(type(t) is MXFP6ShardWeight for t in pair)


def test_the_hook_keeps_the_five_argument_signature_fsdp_checks(fake_turbo):
    import inspect

    s = _shard()
    assert list(inspect.signature(s.fsdp_pre_all_gather).parameters) == [
        "mesh",
        "outer_size",
        "outer_stride",
        "module",
        "mp_policy",
    ]


def test_the_packer_is_built_once_per_mesh_and_policy(fake_turbo):
    s = _shard(rows=32, cols=64)
    mesh, policy = _Mesh((2,)), _Mp(torch.bfloat16)
    args = (torch.Size([64, 64]), (64, 1), None)
    s.fsdp_pre_all_gather(mesh, *args, policy)
    packer = s._plan.packer
    s.fsdp_pre_all_gather(mesh, *args, policy)
    assert s._plan.packer is packer and packer.calls == 2
    s.fsdp_pre_all_gather(_Mesh((2,)), *args, policy)  # another mesh: a new plan
    assert s._plan.packer is not packer


def test_pickle_gives_the_plain_shard(fake_turbo):
    s = _shard()
    restored = pickle.loads(pickle.dumps(s))
    assert type(restored) is torch.Tensor and torch.equal(restored, s._tensor)


def test_tensor_flatten_round_trip(fake_turbo):
    s = _shard()
    names, ctx = s.__tensor_flatten__()
    back = MXFP6ShardWeight.__tensor_unflatten__({"_tensor": s._tensor}, ctx, s.shape, s.stride())
    assert names == ["_tensor"] and back._tensor is s._tensor and back.shape == s.shape


class _Mp:
    def __init__(self, param_dtype):
        self.param_dtype = param_dtype


def test_pre_all_gather_hands_fsdp_bf16_payloads(fake_turbo):
    s = _shard(rows=32, cols=64)
    inputs, metadata = s.fsdp_pre_all_gather(
        _Mesh((2,)), torch.Size([64, 64]), (64, 1), None, _Mp(torch.bfloat16)
    )
    assert metadata == (64, 64, 2) and len(inputs) == 5
    assert all(t.dtype == torch.bfloat16 and t.ndim == 1 for t in inputs)
    # the payloads carry the shard's bf16 bytes (the fake's packs)
    got = torch.cat([t.view(torch.uint8) for t in inputs]).view(torch.bfloat16).reshape(32, 64)
    assert torch.equal(got, s._tensor.to(torch.bfloat16))


@pytest.mark.parametrize("policy", [None, _Mp(None), _Mp(torch.float32), _Mp(torch.float16)])
def test_pre_all_gather_refuses_a_non_bf16_parameter_dtype(fake_turbo, policy):
    s = _shard(dtype=torch.float32)
    with pytest.raises(ValueError, match="bf16_all_gather"):
        s.fsdp_pre_all_gather(_Mesh((2,)), torch.Size([64, 64]), (64, 1), None, policy)


def test_pre_all_gather_takes_a_bf16_parameter_without_a_policy(fake_turbo):
    s = _shard(dtype=torch.bfloat16)
    inputs, _ = s.fsdp_pre_all_gather(_Mesh((2,)), torch.Size([64, 64]), (64, 1), None, None)
    assert len(inputs) == 5


def test_post_all_gather_builds_the_weight_then_refills_it(fake_turbo):
    world = 2
    shards = [torch.randn(32, 64) for _ in range(world)]
    packs = [fake.mxfp6_prequant_payloads(s, 64, world) for s in shards]
    outputs = [torch.cat([p[i] for p in packs]).view(torch.bfloat16) for i in range(5)]
    s = _shard()
    weight, to_free = s.fsdp_post_all_gather(outputs, (64, 64, world), torch.bfloat16)
    want = torch.cat([x.to(torch.bfloat16) for x in shards])
    assert weight.shape == (64, 64) and weight.dtype == torch.bfloat16
    assert torch.equal(weight._full, want) and to_free == weight.owned_buffers
    # FSDP2 frees the fix-up buffers on reshard and allocates them again before asking for the parameter again
    weight._full.untyped_storage().resize_(0)
    weight._full.untyped_storage().resize_(want.numel() * 2)
    assert s.fsdp_post_all_gather(outputs, (64, 64, world), torch.bfloat16, out=weight) is None
    assert torch.equal(weight._full, want)


# ------------------------------------------------------------------------------------------------ the A6W4 shard tensor


class _Record:
    """A stand-in for ``torch.distributed.fsdp.experimental.AllGatherInput`` (a torch without it has none)."""

    def __init__(self, tensor, *, dim):
        self.tensor, self.dim = tensor, dim


@pytest.fixture
def records(monkeypatch):
    """A torch with FSDP2's ``AllGatherInput`` records (2.16): the dim-1 records of 2-D bf16 payloads and their 64-row rule are what a gather without the
    one-pass copy-out uses there. A torch without them (2.14, 2.15) gathers flat payloads of shards of 32 rows.
    """
    monkeypatch.setattr(shard_mod, "AllGatherInput", _Record)


def _a6w4_shard(rows=64, cols=64, dtype=torch.float32):
    return MXFP6A6W4ShardWeight(torch.randn(rows, cols, dtype=dtype))


def _a6w4_pre(shard, world=2, policy=None, module=None):
    return shard.fsdp_pre_all_gather(
        _Mesh((world,)),
        torch.Size([shard.shape[0] * world, shard.shape[1]]),
        (shard.shape[1], 1),
        module,
        policy or _Mp(torch.bfloat16),
    )


def test_the_a6w4_shard_keeps_the_wrapper_through_the_ops_fsdp2_uses(fake_a6w4_turbo):
    s = _a6w4_shard()
    for derived in (
        s.detach(),
        s[:8],
        s.view(-1),
        s.new_zeros(4),
        torch.empty_like(s),
        s.clone(),
        s.chunk(2)[0],
    ):
        assert type(derived) is MXFP6A6W4ShardWeight
    assert type(s * 2) is torch.Tensor
    names, ctx = s.__tensor_flatten__()
    back = MXFP6A6W4ShardWeight.__tensor_unflatten__({"_tensor": s._tensor}, ctx, s.shape, s.stride())
    assert type(back) is MXFP6A6W4ShardWeight and back._tensor is s._tensor
    restored = pickle.loads(pickle.dumps(s))
    assert type(restored) is torch.Tensor and torch.equal(restored, s._tensor)


def test_the_a6w4_hook_keeps_the_five_argument_signature_fsdp_checks(fake_a6w4_turbo):
    import inspect

    assert list(inspect.signature(_a6w4_shard().fsdp_pre_all_gather).parameters) == [
        "mesh",
        "outer_size",
        "outer_stride",
        "module",
        "mp_policy",
    ]


def test_a6w4_pre_all_gather_hands_the_dgrad_slabs_over_as_dim1_records(fake_a6w4_turbo, monkeypatch):
    monkeypatch.setattr(shard_mod, "AllGatherInput", _Record)
    s = _a6w4_shard(rows=64, cols=64)  # a shard of a [128, 64] weight over 2 ranks
    inputs, metadata = _a6w4_pre(s)
    assert metadata == (128, 64, 2, "k_major") and len(inputs) == 4
    row_q, row_s, col_q, col_s = inputs
    assert all(
        t.dtype == torch.bfloat16 and t.ndim == 1 for t in (row_q, row_s)
    )  # the forward planes: FSDP2 concatenates them
    for rec in (col_q, col_s):  # the dgrad slabs [K, x]: concatenated along dim 1
        assert (
            isinstance(rec, _Record) and rec.dim == 1 and rec.tensor.ndim == 2 and rec.tensor.shape[0] == 64
        )
        assert rec.tensor.dtype == torch.bfloat16


def test_a6w4_pre_all_gather_without_records_hands_over_flat_slabs(fake_a6w4_turbo, monkeypatch):
    monkeypatch.setattr(shard_mod, "AllGatherInput", None)
    inputs, metadata = _a6w4_pre(_a6w4_shard())
    assert metadata == (128, 64, 2, "rank_major") and len(inputs) == 4
    assert all(t.dtype == torch.bfloat16 and t.ndim == 1 for t in inputs)


def test_the_a6w4_packer_is_built_once_per_mesh_and_policy(fake_a6w4_turbo):
    s = _a6w4_shard()
    mesh, policy = _Mesh((2,)), _Mp(torch.bfloat16)
    args = (torch.Size([128, 64]), (64, 1), None)
    s.fsdp_pre_all_gather(mesh, *args, policy)
    packer = s._plan.packer
    s.fsdp_pre_all_gather(mesh, *args, policy)
    assert s._plan.packer is packer and packer.calls == 2 and len(fake4.FakeA6W4ShardPacker.instances) == 1
    s.fsdp_pre_all_gather(_Mesh((2,)), *args, policy)  # another mesh: a new plan
    assert s._plan.packer is not packer


@pytest.mark.parametrize("policy", [None, _Mp(None), _Mp(torch.float32), _Mp(torch.float16)])
def test_a6w4_pre_all_gather_refuses_a_non_bf16_parameter_dtype(fake_a6w4_turbo, policy):
    with pytest.raises(ValueError, match="bf16_all_gather"):
        _a6w4_pre(_a6w4_shard(dtype=torch.float32), policy=policy or _Mp(None))


@pytest.mark.parametrize("layout", ["k_major", "rank_major"])
def test_a6w4_post_all_gather_builds_the_weight_then_refills_it(fake_a6w4_turbo, layout):
    world, n, k = 2, 128, 64
    shards = [torch.randn(n // world, k) for _ in range(world)]
    packer = fake4.FakeA6W4ShardPacker(n, k, world, torch.float32, "cpu")
    packs = [packer(x) for x in shards]
    gathered_forward = [torch.cat([p[i] for p in packs]) for i in (0, 1)]
    if layout == "k_major":
        gathered_cols = [torch.cat([p[i] for p in packs], dim=1) for i in (2, 3)]
    else:
        gathered_cols = [torch.cat([p[i].reshape(-1) for p in packs]) for i in (2, 3)]
    outputs = gathered_forward + gathered_cols
    s = _a6w4_shard()
    weight, to_free = s.fsdp_post_all_gather(outputs, (n, k, world, layout), torch.bfloat16)
    want = torch.cat([x.to(torch.bfloat16) for x in shards])
    assert weight.shape == (n, k) and weight.dtype == torch.bfloat16
    assert torch.equal(weight.full(), want)  # also checks the dgrad planes against the forward ones
    assert to_free == weight.owned_buffers and (len(to_free) == 2) == (layout == "rank_major")
    # FSDP2 frees the buffers the parameter owns on reshard and allocates them again before asking for the parameter again
    for t in to_free:
        t.untyped_storage().resize_(0)
        t.untyped_storage().resize_(t.numel() * t.element_size())
        t.zero_()
    assert s.fsdp_post_all_gather(outputs, (n, k, world, layout), torch.bfloat16, out=weight) is None
    assert torch.equal(weight.full(), want)


# ------------------------------------------------------------------------------------------------ unit groups


class _Member:
    """A module's stand-in for the group: a sharded ``weight`` with its local shard, and the linear's sizes."""

    def __init__(self, shard):
        self.weight = SimpleNamespace(_local_tensor=shard)
        self.out_features, self.in_features = 64, 64


def _unit(n=3, device=None):
    shards = [_shard(rows=32, cols=64) for _ in range(n)]
    members = [_Member(s) for s in shards]
    group = shard_mod.register_unit(members, "test unit")
    return members, shards, group


def _all_gather(shards, members, mesh, policy):
    """What FSDP2 does for a unit: the hook of every weight in turn."""
    return [
        s.fsdp_pre_all_gather(mesh, torch.Size([64, 64]), (64, 1), m, policy) for s, m in zip(shards, members)
    ]


def _packs(shard):
    return [t.view(torch.bfloat16) for t in fake.mxfp6_prequant_payloads(shard._tensor, 64, 2)]


def test_a_unit_packs_once_per_all_gather(fake_turbo):
    members, shards, _ = _unit(3)
    mesh, policy = _Mesh((2,)), _Mp(torch.bfloat16)
    for round_ in range(1, 4):
        if round_ == 3:  # the optimizer wrote the shards between the all-gathers
            for s in shards:
                s._tensor.add_(1.0)
        results = _all_gather(shards, members, mesh, policy)
        (packer,) = fake.FakeUnitShardPacker.instances  # one packer for the unit
        assert packer.calls == round_
        for (inputs, metadata), s in zip(results, shards):
            assert metadata == (64, 64, 2)
            assert all(torch.equal(a, b) for a, b in zip(inputs, _packs(s)))
    assert all(s._plan is None for s in shards)  # nothing was packed one by one


def test_the_unit_packer_gets_every_member_in_order(fake_turbo):
    members, shards, _ = _unit(3)
    _all_gather(shards, members, _Mesh((2,)), _Mp(torch.bfloat16))
    (packer,) = fake.FakeUnitShardPacker.instances
    assert [(sp[0], sp[1], sp[2]) for sp in packer.specs] == [(64, 64, 2)] * 3
    assert all(sp[3] == torch.float32 for sp in packer.specs)


def test_the_unit_packer_is_built_again_for_another_mesh(fake_turbo):
    members, shards, group = _unit(2)
    policy = _Mp(torch.bfloat16)
    _all_gather(shards, members, _Mesh((2,)), policy)
    first = group.packer
    _all_gather(shards, members, _Mesh((2,)), policy)  # a new mesh object
    assert group.packer is not first


def test_an_unregistered_weight_packs_on_its_own(fake_turbo):
    s = _shard()
    inputs, metadata = s.fsdp_pre_all_gather(
        _Mesh((2,)), torch.Size([64, 64]), (64, 1), _Member(s), _Mp(torch.bfloat16)
    )
    assert len(inputs) == 5 and s._plan is not None
    assert fake.FakeUnitShardPacker.instances == []


def test_a_unit_whose_weights_are_not_gathered_together_packs_one_by_one(fake_turbo, caplog):
    members, shards, group = _unit(3)
    mesh, policy = _Mesh((2,)), _Mp(torch.bfloat16)
    args = (torch.Size([64, 64]), (64, 1))
    shards[0].fsdp_pre_all_gather(mesh, *args, members[0], policy)  # a round that stops after one member
    with caplog.at_level("WARNING"):
        inputs, _ = shards[0].fsdp_pre_all_gather(mesh, *args, members[0], policy)
    assert "not all-gathered together" in caplog.text and group.disabled
    assert all(torch.equal(a, b) for a, b in zip(inputs, _packs(shards[0])))  # packed on its own, still right
    assert shards[0]._plan is not None
    inputs, _ = shards[1].fsdp_pre_all_gather(mesh, *args, members[1], policy)
    assert all(torch.equal(a, b) for a, b in zip(inputs, _packs(shards[1])))


def test_a_member_that_is_not_a_prequantized_shard_switches_the_group_off(fake_turbo, caplog):
    members, shards, group = _unit(2)
    members[1].weight = SimpleNamespace(
        _local_tensor=torch.randn(32, 64)
    )  # e.g. a weight FSDP2 did not shard that way
    with caplog.at_level("WARNING"):
        results = _all_gather(shards, members, _Mesh((2,)), _Mp(torch.bfloat16))
    assert group.disabled and "pre-quantized shard" in caplog.text
    for (inputs, _), s in zip(results, shards):
        assert all(torch.equal(a, b) for a, b in zip(inputs, _packs(s)))


def test_a_member_on_another_device_switches_the_group_off(fake_turbo, caplog):
    members, shards, group = _unit(2)
    members[1].weight = SimpleNamespace(_local_tensor=MXFP6ShardWeight(torch.empty(32, 64, device="meta")))
    with caplog.at_level("WARNING"):
        _all_gather(shards[:1], members[:1], _Mesh((2,)), _Mp(torch.bfloat16))
    assert group.disabled


def test_a_unit_refuses_a_non_bf16_parameter_dtype(fake_turbo):
    members, shards, _ = _unit(2)
    with pytest.raises(ValueError, match="bf16_all_gather"):
        _all_gather(shards, members, _Mesh((2,)), _Mp(torch.float32))


def test_the_registry_does_not_keep_modules_alive(fake_turbo):
    import gc
    import weakref

    members, shards, group = _unit(2)
    refs = [weakref.ref(m) for m in members]
    assert all(m in shard_mod._UNIT_GROUPS for m in members)
    del members
    gc.collect()
    assert all(r() is None for r in refs)
    assert all(r() is None for r in group.modules)


def test_a_copy_of_the_model_has_no_group(fake_turbo):
    import copy

    model = _Model()
    gather.convert_weights(model, world=2)
    clone = copy.deepcopy(model)
    assert model.blocks[0].up in shard_mod._UNIT_GROUPS
    assert clone.blocks[0].up not in shard_mod._UNIT_GROUPS  # its weights pack on their own


# ------------------------------------------------------------------------------------------------ the one-pass copy-out of the A6W4 gather

ONE_PASS = f"{SECTION}.mxfp6_prequant_gather_one_pass_copy_out"
KEY = "mxfp6_prequant_gather_one_pass_copy_out"
NO_ROUTE = "none"


def test_the_one_pass_key_is_declared_and_defaults_on():
    _load(A6W4_GOOD)
    assert prec.Precision.from_options().mxfp6_prequant_gather_one_pass_copy_out is True
    assert gather.one_pass_from_options() is True
    _load({**A6W4_GOOD, KEY: False})
    assert prec.Precision.from_options().mxfp6_prequant_gather_one_pass_copy_out is False
    assert gather.one_pass_from_options() is False
    assert gather.ONE_PASS_KEY == ONE_PASS
    assert (
        prec.ONE_PASS_KEY == ONE_PASS and gather.ONE_PASS_KEY is prec.ONE_PASS_KEY
    )  # one definition, imported
    # and the whole family stays declared: a misspelling is refused
    options.load({SECTION: {**A6W4_GOOD, "mxfp6_prequant_gather_one_pass": True}})
    with pytest.raises(ValueError, match="unknown primus_diffusion option"):
        options.validate()


def test_the_one_pass_key_needs_a_boolean():
    _load({**A6W4_GOOD, KEY: "maybe"})
    with pytest.raises(ValueError, match="must be true or false"):
        prec.Precision.from_options()


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize(
    "change",
    [{"mxfp6_prequant_gather": False}, {"mxfp6_fprop_weight": "mxfp6", "mxfp6_backend": "flydsl_hybrid"}],
    ids=["no_prequant_gather", "a6w6_forward"],
)
def test_an_explicit_one_pass_key_without_the_a6w4_gather_is_refused(value, change):
    """The key only chooses the payload format of the A6W4 FSDP2 gather: set beside anything else it would be ignored."""
    _load({**A6W4_GOOD, **change, KEY: value})
    with pytest.raises(
        ValueError, match="would be ignored.*mxfp6_prequant_gather: true.*mxfp6_fprop_weight: mxfp4"
    ):
        prec.Precision.from_options()
    # unset, it is the default on every recipe
    _load({**A6W4_GOOD, **change})
    assert prec.Precision.from_options().mxfp6_prequant_gather_one_pass_copy_out is True


def _turbo(monkeypatch, route="all_gather_output_fn", **kwargs):
    ops = fake4.fake_ops(route=route, **kwargs)
    monkeypatch.setattr(shard_mod, "_TURBO", ops)
    fake4.FakeA6W4ShardPacker.instances.clear()
    return ops


def _build(monkeypatch, caplog, shape, model=None, **precision):
    """The build hook (order 350) on an A6W4 model over a device mesh of ``shape``."""
    _load({**A6W4_GOOD, **precision}, {"bf16_all_gather": True})
    monkeypatch.setattr(
        gather, "get_parallel_mesh", lambda: SimpleNamespace(mesh="m", fsdp_mesh=_Mesh(shape))
    )
    model = model if model is not None else _a6w4_model()
    with caplog.at_level("INFO"):
        gather.MXFP6PrequantGatherBuildHook().apply(model, None)
    return model


def _converted(model):
    return [type(b.up.weight.data) is MXFP6A6W4ShardWeight for b in model.blocks]


def _marked(model):
    """The names of the modules whose A6W4 weight is marked for the uint8 payloads of the one-pass copy-out."""
    return [name for name, _ in gather.one_pass_modules(model)]


def _warnings(caplog, text):
    return [r for r in caplog.records if r.levelno == logging.WARNING and text in r.getMessage()]


def test_with_a_route_the_a6w4_weights_take_shards_of_32_rows_and_uint8_payloads(
    fake_turbo, monkeypatch, caplog
):
    """_a6w4_model: up-projections of 256 rows. At world 8 their shards are 32 rows, which only the one-pass copy-out's uint8 payloads take."""
    _turbo(monkeypatch)
    monkeypatch.setattr(shard_mod, "AllGatherInput", _Record)
    model = _build(monkeypatch, caplog, (8,))
    assert _converted(model) == [True, True]  # the 64-row down-projections do not split over 8 ranks
    assert _marked(model) == [
        "blocks.0.up",
        "blocks.1.up",
    ]  # the converted A6W4 weights carry the mark, the skipped ones do not
    assert "A6W4 payloads are uint8 for the one-pass copy-out (2 weights)" in caplog.text
    # the packer is built at the first all-gather and gets the keyword; the payloads are bytes
    shard = _a6w4_shard(rows=32, cols=64)
    inputs, metadata = _a6w4_pre(shard, world=8, module=model.blocks[0].up)
    packer = shard._plan.packer
    assert packer.one_pass_copy_out is True and shard._plan.one_pass_copy_out is True
    assert metadata == (256, 64, 8, "k_major") and all(t.dtype == torch.uint8 for t in inputs[:2])
    assert all(rec.dim == 1 and rec.tensor.dtype == torch.uint8 for rec in inputs[2:])


def test_without_a_route_the_a6w4_weights_keep_the_bf16_payloads_and_it_is_logged_once(
    fake_turbo, records, monkeypatch, caplog
):
    _turbo(monkeypatch, route=NO_ROUTE)
    model = _build(monkeypatch, caplog, (4,))  # 64-row shards: the bf16 payloads take them
    assert _converted(model) == [True, True] and _marked(model) == []
    assert caplog.text.count("takes no all-gather output function") == 1
    assert (
        len(_warnings(caplog, "takes no all-gather output function")) == 1
    )  # a warning: the same YAML takes more weights where it installs
    assert "keeps the bf16 payloads and torch's copy-out" in caplog.text and "uint8" not in caplog.text
    shard = _a6w4_shard(rows=64, cols=64)
    inputs, _ = _a6w4_pre(shard, world=4, module=model.blocks[0].up)
    packer = shard._plan.packer
    assert (
        packer.one_pass_copy_out is False and packer.keyword_passed is False
    )  # not even the keyword: a Turbo that predates it works
    assert all(t.dtype == torch.bfloat16 for t in inputs[:2])


def test_without_a_route_the_64_row_rule_applies(fake_turbo, records, monkeypatch, caplog):
    _turbo(monkeypatch, route=NO_ROUTE)
    with pytest.raises(ValueError, match="no linear takes it.*fake a6w4"):
        _build(monkeypatch, caplog, (8,))  # 32-row shards need the one-pass copy-out


@pytest.fixture
def no_records(monkeypatch):
    """A torch 2.14 / 2.15: no ``AllGatherInput`` records (the dgrad slabs are gathered rank-major) and no route for the one-pass copy-out."""
    monkeypatch.setattr(shard_mod, "AllGatherInput", None)


def test_without_the_records_the_a6w4_gather_takes_flat_payloads_and_32_row_shards(
    fake_turbo, no_records, monkeypatch, caplog
):
    """Turbo's flat bf16 payloads serve a rank-major gather with shards of whole 32-row blocks on torch's own copy-out, so every Flux weight splits over
    32 ranks without the one-pass copy-out; nothing is lost, so the default key's fallback is logged but is not a warning.
    """
    _turbo(monkeypatch, route=NO_ROUTE)
    model = _build(monkeypatch, caplog, (8,))  # 32-row shards at world 8
    assert _converted(model) == [True, True] and _marked(model) == []
    assert "flat payloads of a rank-major gather: shards of 32 rows" in caplog.text
    assert not _warnings(caplog, "takes no all-gather output function")
    shard = _a6w4_shard(rows=32, cols=64)
    inputs, metadata = _a6w4_pre(shard, world=8, module=model.blocks[0].up)
    packer = shard._plan.packer
    assert packer.flat_payloads is True and packer.one_pass_copy_out is False
    assert metadata == (256, 64, 8, "rank_major")
    assert len(inputs) == 4 and all(t.dtype == torch.bfloat16 and t.ndim == 1 for t in inputs)


def test_without_the_records_a_turbo_that_predates_flat_payloads_keeps_the_64_row_rule(
    fake_turbo, no_records, monkeypatch, caplog
):
    _turbo(monkeypatch, route=NO_ROUTE, flat=False)
    with pytest.raises(ValueError, match="no linear takes it.*fake a6w4"):
        _build(monkeypatch, caplog, (8,))
    model = _build(monkeypatch, caplog, (4,))  # 64-row shards: the 2-D bf16 payloads take them
    assert _converted(model) == [True, True]
    assert _warnings(caplog, "takes no all-gather output function")  # the old message: a warning, 64 rows
    shard = _a6w4_shard(rows=64, cols=64)
    _a6w4_pre(shard, world=4, module=model.blocks[0].up)
    packer = shard._plan.packer
    assert (
        packer.flat_payloads is False and packer.keyword_passed is False
    )  # no keyword for a Turbo that predates it


def test_without_the_records_an_explicit_true_is_still_refused_and_names_the_rows(
    fake_turbo, no_records, monkeypatch, caplog
):
    _turbo(monkeypatch, route=NO_ROUTE)
    with pytest.raises(
        ValueError, match=rf"{re.escape(ONE_PASS)}: true cannot be honoured.*shards of 32 rows"
    ):
        _build(monkeypatch, caplog, (8,), **{KEY: True})


def test_without_the_records_a_turbo_without_the_a6w4_gather_gets_the_named_refusal(
    fake_turbo, no_records, monkeypatch, caplog
):
    """The build asks the shard rule whether it takes flat payloads before ``convert_weights`` checks the A6W4 surface. A Turbo with neither the
    surface nor the copy-out names has no rule to ask: the refusal names what it lacks, not an AttributeError on the rule.
    """
    _turbo(monkeypatch, without=(*fake4.SURFACE, "a6w4_copy_out_route", "install_a6w4_copy_out"))
    with pytest.raises(
        ValueError, match=r"lacks A6W4ShardPacker, MXFP6A6W4PrequantizedWeight, mxfp6_a6w4_shard_unsupported"
    ):
        _build(monkeypatch, caplog, (8,))
    assert shard_mod.a6w4_flat_payloads(shard_mod.turbo_ops()) is False


def test_the_flat_rule_is_what_the_gather_converts_by_and_a_function_that_fails_is_not_needed(
    fake_turbo, no_records, monkeypatch
):
    """With flat payloads an install that hooks no group (the route is gone) falls back to flat payloads of 32 rows, not to a refusal."""
    _turbo(monkeypatch, route="all_gather_output_fn")
    _install_hook(monkeypatch, fake4.FakeInstall("none", None, 0, 0))
    _load(A6W4_GOOD, {"bf16_all_gather": True})
    model = _Fsdp2Weights([(256, 64)])  # 32-row shards at world 8
    assert gather.MXFP6A6W4CopyOutBuildHook().apply(model, None) is model
    assert not gather.one_pass_modules(model)


def test_a_turbo_without_the_install_helper_is_the_no_route_case(fake_turbo, records, monkeypatch, caplog):
    _turbo(monkeypatch, without=("a6w4_copy_out_route", "install_a6w4_copy_out"))
    model = _build(monkeypatch, caplog, (4,))
    assert _converted(model) == [True, True] and _marked(model) == []
    assert len(_warnings(caplog, "lacks a6w4_copy_out_route, install_a6w4_copy_out")) == 1


def test_a_turbo_with_only_the_route_function_cannot_install(fake_turbo, monkeypatch, caplog):
    _turbo(monkeypatch, without=("install_a6w4_copy_out",))
    model = _build(monkeypatch, caplog, (4,))
    assert _marked(model) == [] and "lacks install_a6w4_copy_out" in caplog.text


def test_the_key_off_keeps_the_bf16_payloads_without_asking_turbo(fake_turbo, records, monkeypatch, caplog):
    ops = _turbo(monkeypatch)
    calls = []
    ops.a6w4_copy_out_route = lambda: calls.append(1) or "all_gather_output_fn"
    with pytest.raises(ValueError, match="no linear takes it"):  # world 8: 32-row shards
        _build(monkeypatch, caplog, (8,), **{KEY: False})
    model = _build(monkeypatch, caplog, (4,), **{KEY: False})
    assert _converted(model) == [True, True] and _marked(model) == []
    assert calls == [] and "no all-gather output function" not in caplog.text


def test_a_model_without_an_a6w4_linear_does_not_ask(fake_turbo, monkeypatch, caplog):
    """The A6W6 weights have their own payloads: the default-on key is nothing to them (and logs nothing)."""
    _turbo(monkeypatch, route=NO_ROUTE)
    model = _build(monkeypatch, caplog, (2,), model=_Model())
    assert _marked(model) == [] and "all-gather output function" not in caplog.text
    assert type(model.blocks[0].down.weight.data) is MXFP6ShardWeight


@pytest.mark.parametrize(
    "shape,world,converted",
    [((8,), 8, 2), ((2, 8), 8, 2), ((4, 2), 2, 2), ((2, 16), 16, None)],
    ids=["fsdp2_8", "hsdp_2x8", "hsdp_4x2", "hsdp_2x16"],
)
def test_the_shard_rule_takes_the_shard_group_under_hsdp(
    fake_turbo, monkeypatch, caplog, shape, world, converted
):
    """HSDP: the weights split over the mesh's last dimension, not the 16 ranks (the 256-row up-projections have 32-row shards at 8, 16 at 16)."""
    _turbo(monkeypatch)
    if converted is None:
        with pytest.raises(ValueError, match="no linear takes it.*over 16 ranks"):
            _build(monkeypatch, caplog, shape)
        return
    model = _build(monkeypatch, caplog, shape)
    assert _converted(model) == [True, True] and f"over {world} ranks" in caplog.text


def _install_hook(monkeypatch, report, shape=(8,)):
    """The install hook (order 450) with a Turbo whose install returns ``report`` and records what it was given."""
    seen = []

    def install(model, is_a6w4_shard, **kwargs):
        seen.append((model, is_a6w4_shard, kwargs))
        return report

    _turbo(monkeypatch, install=install)
    monkeypatch.setattr(
        gather, "get_parallel_mesh", lambda: SimpleNamespace(mesh="m", fsdp_mesh=_Mesh(shape))
    )
    return seen


def test_the_install_hook_runs_after_fsdp_and_before_compile():
    from primus.backends.diffusion.diffusers.distributed import fsdp

    hook = gather.MXFP6A6W4CopyOutBuildHook()
    assert fsdp.FSDP_HOOK_ORDER < hook.order < 500 and hook.order == gather.COPY_OUT_HOOK_ORDER
    assert any(h.name == hook.name for h in extension_points.model_build_hooks)


@pytest.mark.parametrize(
    "precision,parallel,applies",
    [
        (A6W4_GOOD, {}, True),
        ({**A6W4_GOOD, KEY: False}, {}, False),
        (
            {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_fprop_weight": "mxfp4"},
            {},
            False,
        ),  # the gather is off
        (
            {"linear": "mxfp6", "mxfp6_backward": "mxfp4", "mxfp6_prequant_gather": True},
            {},
            False,
        ),  # the A6W6 gather: nothing to hook
        (A6W4_GOOD, {"sharding": "zero2"}, True),
    ],
    ids=["on", "key_off", "gather_off", "a6w6", "zero2"],
)
def test_the_install_hook_applies_with_the_gather_and_the_key(precision, parallel, applies):
    _load(precision, parallel)
    assert gather.MXFP6A6W4CopyOutBuildHook().applies(None, None) is applies


class _Fsdp2Weights(nn.Module):
    """What the install hook sees after FSDP wrapping: modules whose weight is a DTensor-like parameter with ``to_local`` and the
    linear's sizes. ``marked``: the build hook's mark for the uint8 payloads is on every A6W4 module (what conversion does).
    """

    class _Param:
        def __init__(self, local):
            self.local = local

        def to_local(self):
            return self.local

    def __init__(self, shapes, marked=True):
        super().__init__()
        self.layers = nn.ModuleList()
        for n, k in shapes:
            layer = nn.Module()
            layer.out_features, layer.in_features = n, k
            layer.weight = self._Param(MXFP6A6W4ShardWeight(torch.zeros(2, 2)))
            shard_mod.set_one_pass_copy_out(layer, marked)
            self.layers.append(layer)
        self.skipped = nn.Module()
        self.skipped.weight = self._Param(torch.zeros(2, 2))  # a plain tensor: not an A6W4 weight


def test_the_install_hook_installs_on_the_a6w4_shards_only(fake_turbo, monkeypatch, caplog):
    seen = _install_hook(monkeypatch, fake4.FakeInstall("all_gather_output_fn", object(), 2, 2))
    _load(A6W4_GOOD, {"bf16_all_gather": True})
    model = _Fsdp2Weights([(256, 64), (512, 64)])
    with caplog.at_level("INFO"):
        assert gather.MXFP6A6W4CopyOutBuildHook().apply(model, None) is model
    ((got_model, predicate, kwargs),) = seen
    assert got_model is model and kwargs == {}  # Turbo builds the function
    assert predicate(_a6w4_shard()) is True  # the in-tree A6W4 shard class,
    assert predicate(shard_mod.MXFP6ShardWeight(torch.randn(8, 8))) is False  # not the A6W6 one,
    assert predicate(torch.randn(8, 8)) is False  # and no plain tensor
    assert "route all_gather_output_fn, 2 of 2 A6W4 param groups" in caplog.text
    assert _marked(model) == ["layers.0", "layers.1"]  # every group took it: the payload format stays


def test_the_install_hook_does_nothing_when_the_build_chose_bf16_payloads(fake_turbo, monkeypatch):
    seen = _install_hook(monkeypatch, fake4.FakeInstall("none", None, 0, 0))
    _load(A6W4_GOOD, {"bf16_all_gather": True})
    model = _Fsdp2Weights([(256, 64)], marked=False)
    assert gather.MXFP6A6W4CopyOutBuildHook().apply(model, None) is model and seen == []


def test_an_all_frozen_a6w4_model_marks_nothing_and_the_install_hook_stays_silent(
    fake_turbo, monkeypatch, caplog
):
    """The A6W4 linears are frozen (kept on the bf16 gather): the one-pass choice follows the weights that were converted, so there is nothing
    to install and no '0 of 0 A6W4 param groups' line, while the A6W6 weights of the model still pre-quantize.
    """
    _turbo(monkeypatch)
    model = _Model()
    for block in model.blocks:
        block.up.config = _config(backend=_BackendType.FLYDSL, a6w4=True)
        block.up.weight.requires_grad_(False)
    model = _build(monkeypatch, caplog, (2,), model=model)
    assert type(model.blocks[0].up.weight.data) is torch.Tensor and "frozen weight" in caplog.text
    assert type(model.blocks[0].down.weight.data) is MXFP6ShardWeight  # the A6W6 weights converted
    assert _marked(model) == [] and "uint8" not in caplog.text
    seen = _install_hook(monkeypatch, fake4.FakeInstall("all_gather_output_fn", None, 0, 0), shape=(2,))
    with caplog.at_level("INFO"):
        assert gather.MXFP6A6W4CopyOutBuildHook().apply(model, None) is model
    assert seen == [] and "A6W4 param groups" not in caplog.text


PARTIAL = fake4.FakeInstall("all_gather_output_fn", object(), 2, 1)
NOTHING = fake4.FakeInstall("none", None, 0, 0)


@pytest.mark.parametrize("report", [NOTHING, PARTIAL], ids=["none_hooked", "partial"])
def test_a_function_that_cannot_be_installed_goes_back_to_the_bf16_payloads_when_every_weight_takes_them(
    fake_turbo, monkeypatch, caplog, report
):
    _install_hook(monkeypatch, report, shape=(2,))
    _load(A6W4_GOOD, {"bf16_all_gather": True})
    model = _Fsdp2Weights(
        [(256, 64), (512, 64)]
    )  # over 2 ranks: shards of 128 and 256 rows, which the bf16 payloads take
    with caplog.at_level("INFO"):
        gather.MXFP6A6W4CopyOutBuildHook().apply(model, None)
    assert _marked(model) == []  # the packers built from now on are the bf16 ones
    assert report.summary() in caplog.text and "keeps the bf16 payloads" in caplog.text
    (record,) = _warnings(
        caplog, "not every A6W4 group has the one-pass copy-out"
    )  # a warning, not an info line
    # the log names the copy-out of each kind of group: Turbo's on the hooked ones, torch's on the others
    if report.hooked:
        assert "the 1 hooked group(s) copy them out with Turbo's function" in record.getMessage()
        assert "the other 1 with torch's" in record.getMessage()
    else:
        assert "torch's copy-out stays on every group" in record.getMessage()


@pytest.mark.parametrize("report", [NOTHING, PARTIAL], ids=["none_hooked", "partial"])
def test_an_explicit_true_that_the_install_cannot_honour_is_refused(fake_turbo, monkeypatch, report):
    _install_hook(monkeypatch, report, shape=(2,))
    _load({**A6W4_GOOD, KEY: True}, {"bf16_all_gather": True})
    model = _Fsdp2Weights(
        [(256, 64), (512, 64)]
    )  # the bf16 payloads would take these: the default would fall back
    with pytest.raises(
        ValueError, match=rf"{re.escape(ONE_PASS)}: true cannot be honoured.*{re.escape(report.summary())}"
    ):
        gather.MXFP6A6W4CopyOutBuildHook().apply(model, None)


def test_a_function_that_cannot_be_installed_is_refused_when_a_weight_needs_32_row_shards(
    fake_turbo, records, monkeypatch
):
    _install_hook(monkeypatch, fake4.FakeInstall("none", None, 0, 0))
    _load(A6W4_GOOD, {"bf16_all_gather": True})
    model = _Fsdp2Weights([(256, 64)])  # 32-row shards at world 8: only the uint8 payloads take them
    with pytest.raises(
        ValueError, match=rf"{re.escape(ONE_PASS)}.*1 A6W4 weights need it.*set {re.escape(ONE_PASS)}: false"
    ):
        gather.MXFP6A6W4CopyOutBuildHook().apply(model, None)


@pytest.mark.parametrize("route", [NO_ROUTE, "missing_names"])
def test_an_explicit_true_without_a_route_is_refused_naming_the_key(fake_turbo, monkeypatch, caplog, route):
    if route == NO_ROUTE:
        _turbo(monkeypatch, route=NO_ROUTE)
        why = "takes no all-gather output function"
    else:
        _turbo(monkeypatch, without=("a6w4_copy_out_route", "install_a6w4_copy_out"))
        why = "lacks a6w4_copy_out_route, install_a6w4_copy_out"
    model = _a6w4_model()
    with pytest.raises(ValueError, match=rf"{re.escape(ONE_PASS)}: true cannot be honoured.*{why}"):
        _build(monkeypatch, caplog, (4,), model=model, **{KEY: True})
    assert type(model.blocks[0].up.weight.data) is torch.Tensor  # refused before any weight was converted
    # the same Turbo with the key off or left at its default is not refused
    _build(monkeypatch, caplog, (4,), model=_a6w4_model(), **{KEY: False})
    _build(monkeypatch, caplog, (4,), model=_a6w4_model())


def test_an_explicit_true_with_a_route_takes_the_uint8_payloads(fake_turbo, monkeypatch, caplog):
    _turbo(monkeypatch)
    model = _build(monkeypatch, caplog, (8,), **{KEY: True})
    assert _converted(model) == [True, True] and _marked(model) == ["blocks.0.up", "blocks.1.up"]


# ---- the payload format is the weight's: a mark on its module, not a process-wide switch


def test_the_payload_format_is_per_module(fake_a6w4_turbo, monkeypatch):
    monkeypatch.setattr(shard_mod, "AllGatherInput", _Record)
    a, b = nn.Module(), nn.Module()
    shard_mod.set_one_pass_copy_out(a, True)
    inputs_a, _ = _a6w4_pre(_a6w4_shard(rows=32), world=8, module=a)
    inputs_b, _ = _a6w4_pre(_a6w4_shard(rows=64), world=2, module=b)
    inputs_none, _ = _a6w4_pre(
        _a6w4_shard(rows=64), world=2, module=None
    )  # FSDP2 always gives a module; none is the bf16 default
    assert all(t.dtype == torch.uint8 for t in inputs_a[:2]) and all(
        r.tensor.dtype == torch.uint8 for r in inputs_a[2:]
    )
    assert all(t.dtype == torch.bfloat16 for t in inputs_b[:2] + inputs_none[:2])
    kinds = [(p.one_pass_copy_out, p.keyword_passed) for p in fake4.FakeA6W4ShardPacker.instances]
    assert kinds == [(True, True), (False, False), (False, False)]
    # clearing the mark changes the packers built from then on, for that module only
    shard_mod.set_one_pass_copy_out(a, False)
    inputs_a2, _ = _a6w4_pre(_a6w4_shard(rows=64), world=2, module=a)
    assert all(t.dtype == torch.bfloat16 for t in inputs_a2[:2])
    assert shard_mod.one_pass_copy_out_of(a) is False and shard_mod.one_pass_copy_out_of(b) is False


def test_two_models_choose_their_payload_formats_independently(fake_turbo, monkeypatch, caplog):
    """Two models in one process (the build hooks run per model): one falls back to the bf16 payloads, the other keeps the uint8 ones."""
    _install_hook(monkeypatch, PARTIAL, shape=(2,))
    _load(A6W4_GOOD, {"bf16_all_gather": True})
    first, second = _Fsdp2Weights([(256, 64), (512, 64)]), _Fsdp2Weights([(256, 64)])
    assert _marked(first) == ["layers.0", "layers.1"] and _marked(second) == ["layers.0"]
    gather.MXFP6A6W4CopyOutBuildHook().apply(
        first, None
    )  # a partial install: this model goes back to the bf16 payloads
    assert _marked(first) == [] and _marked(second) == ["layers.0"]  # the other model is untouched


def test_the_marks_do_not_keep_modules_alive():
    import gc

    module = nn.Module()
    shard_mod.set_one_pass_copy_out(module, True)
    ref = weakref.ref(module)
    del module
    gc.collect()
    assert ref() is None and len(shard_mod._ONE_PASS_MODULES) == 0


TURBO_TREE = "/turbo/primus_turbo/pytorch/kernels/quantization"


@pytest.mark.skipif(
    not os.path.isdir(TURBO_TREE), reason="needs real Primus-Turbo: a source tree mounted at /turbo"
)
@pytest.mark.parametrize(
    "name,source",
    [
        ("install_a6w4_copy_out", "quantization_fp6_a6w4_copy_out.py"),
        ("a6w4_copy_out_route", "quantization_fp6_a6w4_copy_out.py"),
        ("mxfp6_a6w4_shard_unsupported", "quantization_fp6_a6w4_prequant.py"),
    ],
)
def test_the_fake_functions_have_the_signature_of_the_turbo_tree(name, source):
    import ast
    import inspect

    tree = ast.parse(open(os.path.join(TURBO_TREE, source)).read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    args = fn.args.args
    defaults = [None] * (len(args) - len(fn.args.defaults)) + [ast.unparse(d) for d in fn.args.defaults]
    real = [(a.arg, d) for a, d in zip(args, defaults)]
    if fn.args.kwonlyargs:
        real.append(("*", None))
        real += [
            (a.arg, None if d is None else ast.unparse(d))
            for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults)
        ]
    ops = fake4.fake_ops()
    got = []
    for p in inspect.signature(getattr(ops, name)).parameters.values():
        if p.kind is inspect.Parameter.KEYWORD_ONLY and ("*", None) not in got:
            got.append(("*", None))
        got.append((p.name, None if p.default is inspect.Parameter.empty else repr(p.default)))
    assert got == real


@pytest.mark.skipif(
    not os.path.isdir(TURBO_TREE), reason="needs real Primus-Turbo: a source tree mounted at /turbo"
)
def test_the_fake_packer_takes_the_keyword_the_turbo_packer_takes():
    import ast

    tree = ast.parse(open(os.path.join(TURBO_TREE, "quantization_fp6_a6w4_prequant.py")).read())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "A6W4ShardPacker")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    assert [a.arg for a in init.args.args] == ["self", "n", "k", "world", "dtype", "device"]
    assert [a.arg for a in init.args.kwonlyargs] == ["one_pass_copy_out", "flat_payloads"]
    fake_init = fake4.FakeA6W4ShardPacker.__init__
    import inspect

    assert list(inspect.signature(fake_init).parameters) == [
        "self",
        "n",
        "k",
        "world",
        "dtype",
        "device",
        "one_pass_copy_out",
        "flat_payloads",
    ]
