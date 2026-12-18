###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``primus_diffusion_precision.mxfp6_prequant_gather``: the option and its refusals, the build hook's conversion of the
weights of the wrap units, and the shard tensor's own behaviour (CPU; Primus-Turbo faked). The FSDP2 mechanics on real
process groups are in ``test_mx6_prequant_fsdp_cpu.py``."""

import enum
import pickle
import sys
import types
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
    MXFP6ShardWeight,
)
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from primus.backends.diffusion.diffusers.quantization import (  # noqa: E402
    precision as prec,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    fake_mxfp6_prequant as fake,
)

SECTION = "primus_diffusion_precision"
GOOD = dict(linear="mxfp6", mxfp6_backward="mxfp4", mxfp6_backend="flydsl_hybrid", mxfp6_prequant_gather=True)


@pytest.fixture(autouse=True)
def _declared(fresh_options):
    components.load_all()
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
def test_the_a6w4_forward_is_refused_under_fsdp2_where_only_a6w6_planes_are_gathered(sharding):
    """The key is accepted with the A6W4 forward (the flat gather has A6W4 planes), but FSDP2 gathers A6W6 planes: the parallel rules
    refuse the pair, naming both keys and the sharding that has the planes."""
    _load(A6W4_GOOD, {"bf16_all_gather": True, "sharding": sharding})
    assert prec.Precision.from_options().mxfp6_prequant_gather is True
    with pytest.raises(ValueError, match=r"mxfp6_fprop_weight: mxfp4.*zero1_flat only") as info:
        gather.validate_parallel_options(MESH)
    assert "mxfp6_prequant_gather" in str(info.value)


def test_the_a6w4_refusal_does_not_hide_the_not_wrapped_in_fsdp_one():
    _load(A6W4_GOOD, {"bf16_all_gather": True, "sharding": "zero1_flat"})
    with pytest.raises(ValueError, match="needs FSDP2 sharding"):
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


def test_an_a6w4_weight_keeps_the_bf16_gather_under_fsdp2_and_takes_the_flat_one(fake_turbo):
    model = _Model()
    model.blocks[0].up.config = _config(backend=_BackendType.FLYDSL, a6w4=True)
    reason = gather.ineligible(model.blocks[0].up, 2, lambda n, k, w: None)
    assert reason is not None and "A6W4 forward" in reason and "zero1_flat only" in reason
    converted, skipped = gather.convert_weights(model, world=2)
    assert converted == 3 and sum(skipped.values()) == 1 and "A6W4" in next(iter(skipped))
    assert type(model.blocks[0].up.weight.data) is torch.Tensor
    # the flat gather's check: the A6W4 weight is eligible without FLYDSL_HYBRID
    assert gather.ineligible(model.blocks[0].up, 2, lambda n, k, w: None, flat=True) is None
    model.blocks[0].up.config = _config(
        backend=_BackendType.AITER
    )  # an A6W6 weight on another backend is refused either way
    assert (
        gather.ineligible(model.blocks[0].up, 2, lambda n, k, w: None, flat=True)
        == "backend is not FLYDSL_HYBRID"
    )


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
