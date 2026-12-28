###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The FP8 half of the A6W4 pre-quantized gather (the A6W4 -> FP8 forward switch with ``mxfp6_prequant_gather: true``), without process groups
(CPU; Primus-Turbo faked): which weights are converted when the switch is on, what the build hooks refuse, the shard weight's FP8 payloads and
gathered weight, and ``FP8GatherSwitch`` (the amax, the format and the reset). The schedule that drives it and the Turbo feature check are in
``quantization/test_a6w4_fp8_switch_gather.py``; real FSDP2 is in ``test_mx6_prequant_switch_cpu.py``."""

import re
import types
import weakref
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    mx6_prequant_gather as gather,
)
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    mx6_prequant_shard as shard_mod,
)
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    mx6_prequant_switch as switch_mod,
)
from primus.backends.diffusion.diffusers.distributed.mx6_prequant_shard import (  # noqa: E402
    MXFP6A6W4ShardWeight,
    MXFP6ShardWeight,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    test_mx6_prequant_gather as g,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    fake_fp8_h16_prequant as fake8,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    fake_mxfp6_a6w4_prequant as fake4,
)

# the fixtures of the gather tests: the fake Turbo enums and A6W6 ops, and the fresh option state of every test
fake_turbo = g.fake_turbo
_declared = g._declared

SWITCH_GOOD = {**g.A6W4_GOOD, "fprop_switch_step": 3}
FLYDSL = g._BackendType.FLYDSL
NO_ROUTE = g.NO_ROUTE


class _ResetStub:
    """The gather reset of Turbo for modules that are not FSDP2's: records its calls and reports ``count`` parameters reset."""

    def __init__(self):
        self.calls, self.count = [], None

    def reset_fsdp2_gather_layout(self, root, select, *, reshard=True):
        self.calls.append((root, select))
        return self.count


@pytest.fixture
def switch_turbo(fake_turbo, monkeypatch):
    """``fake_turbo`` with the A6W4 surface, the FP8 one and the gather reset of Turbo faked, and the registry of FP8 gathers empty."""
    monkeypatch.setattr(shard_mod, "_TURBO", fake4.fake_ops())
    monkeypatch.setattr(shard_mod, "_TURBO_FP8", fake8.fake_ops())
    monkeypatch.setattr(shard_mod, "_TURBO_DIST", _ResetStub())
    monkeypatch.setattr(shard_mod, "_FP8_GATHER", weakref.WeakKeyDictionary())
    # the build hooks only test ``AllGatherInput is not None``: a stand-in runs these CPU tests on a torch without the records too
    monkeypatch.setattr(shard_mod, "AllGatherInput", g._Record)
    for cls in (fake4.FakeA6W4ShardPacker, fake8.FakeFP8H16ShardPacker):
        cls.instances.clear()
    fake8.FakeFP8GatheredWeight.built = fake8.FakeFP8GatheredWeight.refilled = 0
    fake8.FakeFP8GatheredWeight.skip_refill = False
    fake8.fake_fp8_weight_amax.calls.clear()


class _SwitchModel(nn.Module):
    """Two units of A6W4 linears: ``up`` (512 x 256) and ``down`` (256 x 512) take both gathers; ``small`` (512 x 128) is A6W4-eligible only."""

    def __init__(self, small=False):
        super().__init__()
        self.blocks = nn.ModuleList()
        for _ in range(2):
            block = nn.Module()
            block.up = g._float6(256, 512, backend=FLYDSL, a6w4=True)
            block.down = g._float6(512, 256, backend=FLYDSL, a6w4=True)
            if small:
                block.small = g._float6(128, 512, backend=FLYDSL, a6w4=True)
            self.blocks.append(block)

    def fsdp_wrap_units(self):
        return list(self.blocks)


# ------------------------------------------------------------------------------------------------ which weights are converted
def test_with_the_switch_a_weight_is_converted_only_when_both_gathers_take_it(switch_turbo):
    """An A6W4 weight changes its payloads at the switch step, so it needs the shape rule of the A6W4 gather and of the FP8 one (N and K multiples of 256).
    A weight that only the A6W4 gather would take keeps the bf16 gather throughout; the native recipe gathers A6W4 payloads for it before the switch.
    """
    model = _SwitchModel(small=True)
    converted, skipped = gather.convert_weights(model, world=2, one_pass_copy_out=True, fp8_switch=True)
    assert converted == 4 and sum(skipped.values()) == 2 and all("fake fp8: 512 x 128" in r for r in skipped)
    for block in model.blocks:
        assert (
            type(block.up.weight.data) is MXFP6A6W4ShardWeight
            and type(block.down.weight.data) is MXFP6A6W4ShardWeight
        )
        assert (
            type(block.small.weight.data) is torch.Tensor
        )  # the bf16 gather, before the switch and after it
    # without the switch the same weights take the A6W4 gather
    plain = _SwitchModel(small=True)
    converted, skipped = gather.convert_weights(plain, world=2, one_pass_copy_out=True)
    assert converted == 6 and not skipped
    assert all(type(b.small.weight.data) is MXFP6A6W4ShardWeight for b in plain.blocks)


def test_the_switch_leaves_the_a6w6_weights_alone(fake_turbo):
    """The A6W6 weights keep their payloads whatever the forward does (no FP8 rule, no FP8 ops needed)."""
    model = g._Model()
    converted, skipped = gather.convert_weights(model, world=2, fp8_switch=True)
    assert converted == 4 and not skipped
    assert type(model.blocks[0].down.weight.data) is MXFP6ShardWeight


def test_with_the_switch_nothing_eligible_is_refused_naming_the_fp8_shape_rule(switch_turbo):
    model = _SwitchModel()
    for block in model.blocks:
        block.up = g._float6(128, 512, backend=FLYDSL, a6w4=True)
        block.down = g._float6(512, 128, backend=FLYDSL, a6w4=True)
    with pytest.raises(ValueError, match=r"no linear takes it.*fake fp8.*N and K multiples of 256"):
        gather.convert_weights(model, world=2, one_pass_copy_out=True, fp8_switch=True)


def test_the_fp8_shape_rule_is_turbos(switch_turbo):
    rule = shard_mod.turbo_fp8_ops().fp8_h16_shard_unsupported
    assert rule(3072, 3072, 32) is None and rule(12288, 15360, 8) is None  # the Flux shapes at 8 and 32 ranks
    for n, k, world in ((3000, 256, 2), (256, 3000, 2), (768, 256, 16), (256, 256, 3)):
        assert rule(n, k, world) is not None, (n, k, world)


# ------------------------------------------------------------------------------------------------ the build hooks
def _build(monkeypatch, caplog, model=None, shape=(2,), **precision):
    """The build hook (order 350) over a mesh of ``shape`` with the switch keys and the one-pass copy-out at its default."""
    g._load({**SWITCH_GOOD, **precision}, {"bf16_all_gather": True})
    monkeypatch.setattr(
        gather, "get_parallel_mesh", lambda: SimpleNamespace(mesh="m", fsdp_mesh=g._Mesh(shape))
    )
    model = model if model is not None else _SwitchModel(small=True)
    with caplog.at_level("INFO"):
        gather.MXFP6PrequantGatherBuildHook().apply(model, None)
    return model


def test_the_hook_with_the_switch_converts_what_both_gathers_take_and_says_so(
    switch_turbo, monkeypatch, caplog
):
    model = _build(monkeypatch, caplog)
    assert [type(b.up.weight.data) is MXFP6A6W4ShardWeight for b in model.blocks] == [True, True]
    assert [type(b.small.weight.data) is torch.Tensor for b in model.blocks] == [True, True]
    assert len(gather.one_pass_modules(model)) == 4  # the converted A6W4 weights carry the uint8 mark
    assert "A6W4 payloads are uint8 for the one-pass copy-out (4 weights)" in caplog.text
    assert "the gather carries FP8 payloads (k_major) from the A6W4 -> FP8 switch step on" in caplog.text
    assert "2 keep the bf16 gather" in caplog.text and "fake fp8: 512 x 128" in caplog.text


def test_without_the_switch_the_hook_asks_nothing_of_the_fp8_surface(switch_turbo, monkeypatch, caplog):
    monkeypatch.setattr(shard_mod, "_TURBO_FP8", types.SimpleNamespace())  # a Turbo with no FP8 gather
    monkeypatch.setattr(shard_mod, "_TURBO_DIST", types.SimpleNamespace())
    g._load(g.A6W4_GOOD, {"bf16_all_gather": True})
    monkeypatch.setattr(
        gather, "get_parallel_mesh", lambda: SimpleNamespace(mesh="m", fsdp_mesh=g._Mesh((2,)))
    )
    model = _SwitchModel(small=True)
    gather.MXFP6PrequantGatherBuildHook().apply(model, None)
    assert [type(b.small.weight.data) is MXFP6A6W4ShardWeight for b in model.blocks] == [True, True]


@pytest.mark.parametrize(
    "without, lacks",
    [
        (("FP8H16ShardPacker",), "ops.fp8_prequant.FP8H16ShardPacker"),
        (
            ("fp8_weight_amax", "fp8_h16_shard_unsupported"),
            r"fp8_prequant.fp8_h16_shard_unsupported, ops.fp8_prequant.fp8_weight_amax",
        ),
        (("FP8H16PrequantizedWeight",), "ops.fp8_prequant.FP8H16PrequantizedWeight"),
    ],
)
def test_a_turbo_without_the_fp8_gather_is_refused_naming_what_it_lacks(
    switch_turbo, monkeypatch, caplog, without, lacks
):
    monkeypatch.setattr(shard_mod, "_TURBO_FP8", fake8.fake_ops(without=without))
    model = _SwitchModel()
    with pytest.raises(ValueError, match=lacks):
        _build(monkeypatch, caplog, model=model)
    assert all(
        type(b.up.weight.data) is torch.Tensor for b in model.blocks
    )  # refused before any weight was wrapped


def test_a_turbo_without_the_gather_reset_is_refused(switch_turbo, monkeypatch, caplog):
    monkeypatch.setattr(shard_mod, "_TURBO_DIST", types.SimpleNamespace())
    with pytest.raises(ValueError, match=r"lacks dist.reset_fsdp2_gather_layout"):
        _build(monkeypatch, caplog)


@pytest.fixture
def no_records(switch_turbo, monkeypatch):
    """A torch 2.14 / 2.15: no ``AllGatherInput`` records, and no route for the one-pass copy-out (the A6W4 gather keeps the bf16 payloads)."""
    monkeypatch.setattr(shard_mod, "AllGatherInput", None)
    monkeypatch.setattr(shard_mod, "_TURBO", fake4.fake_ops(route=NO_ROUTE))


def test_a_torch_without_the_all_gather_records_builds_with_the_switch_and_gathers_the_fp8_weight_rank_major(
    no_records, monkeypatch, caplog
):
    """The FP8 payloads are flat bf16 views there, which torch's own copy-out takes: no records and no one-pass copy-out are needed (the A6W4 payloads
    are bf16 ones: flat, shards of 32 rows, when Turbo's ``A6W4ShardPacker`` takes ``flat_payloads``, as the fake one does; else 2-D ones, shards of 64
    rows). The same weights are converted as with the records, and the log names the layout.
    """
    assert shard_mod.fp8_gather_layout() == "rank_major"
    model = _build(monkeypatch, caplog)
    assert [type(b.up.weight.data) is MXFP6A6W4ShardWeight for b in model.blocks] == [True, True]
    assert [type(b.small.weight.data) is torch.Tensor for b in model.blocks] == [True, True]
    assert not gather.one_pass_modules(
        model
    )  # the bf16 A6W4 payloads: nothing for the copy-out hook to install
    assert "the gather carries FP8 payloads (rank_major) from the A6W4 -> FP8 switch step on" in caplog.text
    assert "2 keep the bf16 gather" in caplog.text and "fake fp8: 512 x 128" in caplog.text


@pytest.mark.parametrize("explicit", [False, True], ids=["default_key", "explicit_true"])
def test_a_torch_without_the_records_still_refuses_an_explicit_one_pass_key_it_cannot_honour(
    no_records, monkeypatch, caplog, explicit
):
    """Only the FP8 gather stopped needing the function: an explicit ``true`` for the A6W4 gather's uint8 payloads is still refused, a default is not."""
    if not explicit:
        _build(monkeypatch, caplog)
        assert (
            "the gather carries FP8 payloads (rank_major) from the A6W4 -> FP8 switch step on" in caplog.text
        )
        assert "so the A6W4 gather keeps the bf16 payloads and torch's copy-out" in caplog.text
        return
    with pytest.raises(ValueError, match=r"mxfp6_prequant_gather_one_pass_copy_out: true cannot be honoured"):
        _build(monkeypatch, caplog, **{g.KEY: True})


def test_a_torch_without_the_records_and_a_turbo_without_the_regroup_is_refused_at_the_model_build(
    no_records, monkeypatch, caplog
):
    """The rank-major FP8 weight needs Turbo's regroup of the stacked slabs: refused at the build, naming it, with nothing wrapped."""
    monkeypatch.setattr(shard_mod, "_TURBO_FP8", fake8.fake_ops(without=fake8.RANK_MAJOR_SURFACE))
    model = _SwitchModel()
    with pytest.raises(
        ValueError,
        match=r"A6W4 -> FP8 forward switch.*rank-major on this torch.*lacks ops.fp8_prequant.fp8_h16_col_regroup",
    ):
        _build(monkeypatch, caplog, model=model)
    assert all(type(b.up.weight.data) is torch.Tensor for b in model.blocks)


def test_a_torch_with_the_records_does_not_ask_the_turbo_for_the_regroup(switch_turbo, monkeypatch, caplog):
    """The K-major gather is the one the older Turbo has: no new symbol is asked of it where the records exist."""
    monkeypatch.setattr(shard_mod, "_TURBO_FP8", fake8.fake_ops(without=fake8.RANK_MAJOR_SURFACE))
    model = _build(monkeypatch, caplog)
    assert "the gather carries FP8 payloads (k_major) from the A6W4 -> FP8 switch step on" in caplog.text
    assert type(model.blocks[0].up.weight.data) is MXFP6A6W4ShardWeight


def test_the_copy_engine_all_gather_is_accepted_with_the_switch_at_the_model_build(switch_turbo, monkeypatch):
    """``all_gather_backend: rccl_sdma`` builds with the switch's FP8 payloads like the kernel all-gather does (the hooks fill the all-gather's inputs and read
    its outputs; the collective is not theirs): the build wraps the same weights whichever backend gathers them.
    """
    parallel = {"bf16_all_gather": True, "all_gather_backend": "rccl_sdma", "sdma_modules": ["blocks"]}
    monkeypatch.setattr(
        gather, "get_parallel_mesh", lambda: SimpleNamespace(mesh="m", fsdp_mesh=g._Mesh((2,)))
    )

    def converted(model):
        return [type(b.up.weight.data) is MXFP6A6W4ShardWeight for b in model.blocks]

    g._load(SWITCH_GOOD, parallel)
    model = _SwitchModel()
    gather.MXFP6PrequantGatherBuildHook().apply(model, None)
    assert converted(model) == [True, True]
    # the same weights as with the kernel all-gather, named or by default, and as the A6W4 gather without the switch
    for backend in ({"all_gather_backend": "nccl"}, {}):
        g._load(SWITCH_GOOD, {"bf16_all_gather": True, **backend})
        other = _SwitchModel()
        gather.MXFP6PrequantGatherBuildHook().apply(other, None)
        assert converted(other) == [True, True]
    g._load(g.A6W4_GOOD, parallel)
    other = _SwitchModel()
    gather.MXFP6PrequantGatherBuildHook().apply(other, None)
    assert converted(other) == [True, True]


@pytest.mark.parametrize("explicit", [False, True], ids=["default_key", "explicit_true"])
@pytest.mark.parametrize("what", ["no_route", "no_install_helper"])
def test_no_route_for_the_one_pass_copy_out_is_refused_with_the_switch_never_a_bf16_fallback(
    switch_turbo, monkeypatch, caplog, what, explicit
):
    """Without the switch a Turbo with no route keeps the bf16 payloads (a warning). The FP8 payloads exist only as uint8 ones, so with it the build is refused."""
    if what == "no_route":
        monkeypatch.setattr(shard_mod, "_TURBO", fake4.fake_ops(route=NO_ROUTE))
    else:
        monkeypatch.setattr(
            shard_mod, "_TURBO", fake4.fake_ops(without=("a6w4_copy_out_route", "install_a6w4_copy_out"))
        )
    extra = {g.KEY: True} if explicit else {}
    model = _SwitchModel()
    with pytest.raises(
        ValueError, match=r"A6W4 -> FP8 forward switch.*uint8.*no bf16-payload format to fall back to"
    ):
        _build(monkeypatch, caplog, model=model, **extra)
    assert all(type(b.up.weight.data) is torch.Tensor for b in model.blocks)


@pytest.mark.parametrize("report", [g.NOTHING, g.PARTIAL], ids=["none_hooked", "partial"])
def test_a_copy_out_that_is_not_on_every_a6w4_group_is_refused_with_the_switch(
    switch_turbo, monkeypatch, caplog, report
):
    """The default (no switch) goes back to the bf16 payloads when every weight takes them; the FP8 gather has none to go back to."""
    g._install_hook(monkeypatch, report, shape=(2,))
    g._load(SWITCH_GOOD, {"bf16_all_gather": True})
    model = g._Fsdp2Weights([(512, 256), (256, 512)])
    with pytest.raises(
        ValueError, match=rf"{re.escape(report.summary())}.*not on every A6W4 group.*no bf16-payload format"
    ):
        gather.MXFP6A6W4CopyOutBuildHook().apply(model, None)
    assert [
        name for name, _ in gather.one_pass_modules(model)
    ]  # the uint8 mark is still on: nothing went back to bf16 payloads


@pytest.mark.parametrize("report", [g.NOTHING, g.PARTIAL], ids=["none_hooked", "partial"])
def test_without_the_records_a_copy_out_that_is_not_on_every_group_is_the_a6w4_gathers_business_alone(
    no_records, monkeypatch, caplog, report
):
    """The rank-major FP8 payloads are bf16 and need no function, so with the switch the A6W4 gather goes back to its bf16 payloads as without it."""
    g._install_hook(monkeypatch, report, shape=(2,))
    g._load(SWITCH_GOOD, {"bf16_all_gather": True})
    model = g._Fsdp2Weights([(512, 256), (256, 512)])
    with caplog.at_level("WARNING"):
        assert gather.MXFP6A6W4CopyOutBuildHook().apply(model, None) is model
    assert not gather.one_pass_modules(model) and "keeps the bf16 payloads" in caplog.text


def test_the_copy_out_on_every_group_is_logged_as_before_with_the_switch(switch_turbo, monkeypatch, caplog):
    report = fake4.FakeInstall("all_gather_output_fn", object(), 2, 2)
    g._install_hook(monkeypatch, report, shape=(2,))
    g._load(SWITCH_GOOD, {"bf16_all_gather": True})
    model = g._Fsdp2Weights([(512, 256), (256, 512)])
    with caplog.at_level("INFO"):
        assert gather.MXFP6A6W4CopyOutBuildHook().apply(model, None) is model
    assert report.summary() in caplog.text


# ------------------------------------------------------------------------------------------------ the shard weight's FP8 payloads
class _Mp:
    def __init__(self, param_dtype):
        self.param_dtype = param_dtype


POLICY = _Mp(torch.bfloat16)  # FSDP2 hands the hook the same policy and mesh objects on every call
MESH2 = g._Mesh((2,))


def _pre(shard, module, world=2, mesh=None):
    return shard.fsdp_pre_all_gather(
        mesh if mesh is not None else MESH2,
        torch.Size([shard.shape[0] * world, shard.shape[1]]),
        (shard.shape[1], 1),
        module,
        POLICY,
    )


def _lin(shard_rows=128, cols=256):
    lin = nn.Linear(cols, shard_rows, bias=False)
    return lin


@pytest.fixture
def records(monkeypatch):
    monkeypatch.setattr(shard_mod, "AllGatherInput", g._Record)


def _amax_of(x):
    return x.abs().max().to(torch.bfloat16).float().reshape(1)


def test_a_module_marked_for_fp8_hands_fsdp_the_fp8_payloads(switch_turbo, records):
    torch.manual_seed(0)
    lin = _lin()
    # on the quantization grid of its own amax (127 * 2**-7): the packer's scale_inv is exactly 2**-7, whatever the draw
    shard = MXFP6A6W4ShardWeight(_grid(128, 256, -7))
    x = shard._tensor
    # not marked: the four A6W4 payloads
    inputs, metadata = _pre(shard, lin)
    assert len(inputs) == 4 and metadata[:3] == (256, 256, 2) and isinstance(metadata[0], int)
    shard_mod.set_fp8_gather(lin, _amax_of(x))
    inputs, metadata = _pre(shard, lin)
    fp8, col_q, col_s = inputs
    assert fp8.dtype == torch.uint8 and fp8.shape == (128 * 256,)
    assert (
        (col_q.dim, col_s.dim) == (1, 1)
        and col_q.tensor.shape == (256, 64)
        and col_s.tensor.shape == (256, 4)
    )
    tag, n, k, world, scale_inv = metadata
    assert (tag, n, k, world) == (shard_mod.FP8_METADATA, 256, 256, 2) and scale_inv.shape == ()
    assert torch.equal(scale_inv, torch.tensor(2.0**-7))
    # marked off again: the A6W4 payloads, the A6W4 packer is the one that was built before
    shard_mod.set_fp8_gather(lin, None)
    assert len(_pre(shard, lin)[0]) == 4
    assert [p.calls for p in fake4.FakeA6W4ShardPacker.instances] == [2]  # built once, used before and after
    assert [p.calls for p in fake8.FakeFP8H16ShardPacker.instances] == [1]


def test_the_fp8_packer_is_built_once_per_mesh_and_policy(switch_turbo, records):
    lin, shard = _lin(), MXFP6A6W4ShardWeight(torch.randn(128, 256))
    shard_mod.set_fp8_gather(lin, _amax_of(shard._tensor))
    mesh = g._Mesh((2,))
    _pre(shard, lin, mesh=mesh)
    _pre(shard, lin, mesh=mesh)
    assert len(fake8.FakeFP8H16ShardPacker.instances) == 1
    _pre(shard, lin, mesh=g._Mesh((2,)))  # another mesh: a new packer
    assert len(fake8.FakeFP8H16ShardPacker.instances) == 2


def test_without_the_records_the_fp8_gather_hands_fsdp_three_flat_bf16_payloads_and_names_its_layout(
    switch_turbo, monkeypatch
):
    monkeypatch.setattr(shard_mod, "AllGatherInput", None)
    lin = _lin()
    shard = MXFP6A6W4ShardWeight(_grid(128, 256, -7))
    shard_mod.set_fp8_gather(lin, _amax_of(shard._tensor))
    inputs, metadata = _pre(shard, lin)
    assert len(inputs) == 3 and all(t.dtype == torch.bfloat16 and t.dim() == 1 for t in inputs)
    # the bytes of the three payloads of the K-major gather: rows, then the shard's two column planes
    assert [t.numel() * 2 for t in inputs] == [128 * 256, 256 * 64, 256 * 4]
    tag, n, k, world, scale_inv, layout = metadata
    assert (tag, n, k, world, layout) == (shard_mod.FP8_METADATA, 256, 256, 2, "rank_major")
    assert torch.equal(scale_inv, torch.tensor(2.0**-7))
    assert [p.col_layout for p in fake8.FakeFP8H16ShardPacker.instances] == ["rank_major"]


def test_with_the_records_the_fp8_packer_is_built_without_a_layout_keyword(switch_turbo, records):
    """A Turbo that predates ``col_layout`` is never handed it: the K-major gather builds the packer as before."""
    lin, shard = _lin(), MXFP6A6W4ShardWeight(torch.randn(128, 256))
    shard_mod.set_fp8_gather(lin, _amax_of(shard._tensor))

    class Strict(fake8.FakeFP8H16ShardPacker):
        def __init__(self, n, k, world, dtype, device):  # the old signature: no col_layout
            super().__init__(n, k, world, dtype, device)

    shard_mod._TURBO_FP8.FP8H16ShardPacker = Strict
    inputs, metadata = _pre(shard, lin)
    assert len(inputs) == 3 and len(metadata) == 5 and inputs[1].dim == 1


@pytest.mark.parametrize("policy", [None, _Mp(None), _Mp(torch.float32)])
def test_the_fp8_gather_refuses_a_non_bf16_parameter_dtype(switch_turbo, records, policy):
    lin, shard = _lin(), MXFP6A6W4ShardWeight(torch.randn(128, 256))
    shard_mod.set_fp8_gather(lin, _amax_of(shard._tensor))
    with pytest.raises(ValueError, match="bf16_all_gather"):
        shard.fsdp_pre_all_gather(g._Mesh((2,)), torch.Size([256, 256]), (256, 1), lin, policy)


def test_the_registry_does_not_keep_modules_alive(switch_turbo):
    lin = _lin()
    shard_mod.set_fp8_gather(lin, torch.ones(1))
    ref = weakref.ref(lin)
    assert shard_mod.fp8_gather_amax_of(lin) is not None and shard_mod.fp8_gather_amax_of(None) is None
    del lin
    assert ref() is None


def _gathered_outputs(shards, amax, layout="k_major"):
    """What FSDP2's all-gather and copy-out give the post-all-gather hook: the rows rank-major, the column planes along dim 1 (``k_major``) or,
    on a torch without the records, all three payloads flat and rank-major, as torch's default copy-out leaves them.
    """
    packer = fake8.FakeFP8H16ShardPacker(
        len(shards) * shards[0].shape[0],
        shards[0].shape[1],
        len(shards),
        torch.float32,
        "cpu",
        col_layout=layout,
    )
    packs = [packer(x, amax) for x in shards]
    if layout == "rank_major":
        return [torch.cat([p[i] for p in packs]) for i in range(3)], packs[0][3]
    return [
        torch.cat([p[0] for p in packs]),
        torch.cat([p[1] for p in packs], dim=1),
        torch.cat([p[2] for p in packs], dim=1),
    ], packs[0][3]


def _fp8_meta(layout, n, k, world, scale_inv):
    base = (shard_mod.FP8_METADATA, n, k, world, scale_inv)
    return (
        base + (layout,) if layout == "rank_major" else base
    )  # a K-major gather's metadata has no layout entry


LAYOUTS = ["k_major", "rank_major"]


def _grid(n, k, exp):
    """A weight on the quantization grid of its own amax (``i * 2**exp``, ``|i| <= 127``, the maximum reached): the codes round-trip exactly."""
    w = torch.randint(-127, 128, (n, k)).float() * 2.0**exp
    w[0, 0] = 127 * 2.0**exp
    return w


@pytest.mark.parametrize("layout", LAYOUTS)
def test_post_all_gather_builds_the_fp8_weight_checks_its_planes_and_refills_the_scale(switch_turbo, layout):
    world, n, k = 2, 256, 256
    full = _grid(n, k, -8)
    shards = list(full.chunk(world))
    outputs, scale_inv = _gathered_outputs(shards, _amax_of(full), layout)
    s = MXFP6A6W4ShardWeight(shards[0])
    weight, to_free = s.fsdp_post_all_gather(
        outputs, _fp8_meta(layout, n, k, world, scale_inv), torch.bfloat16
    )
    assert weight.shape == (n, k) and weight.dtype == torch.bfloat16 and to_free == ()
    assert torch.equal(
        weight.full(), full.to(torch.bfloat16)
    )  # also checks the column planes against the rows
    # the next step: the weights moved and their amax with them. FSDP2 re-uses the unsharded parameter, writes the new gathered bytes
    # into the buffers it holds and calls the hook with out=
    moved = _grid(n, k, -6)
    outputs2, scale_inv2 = _gathered_outputs(list(moved.chunk(world)), _amax_of(moved), layout)
    assert not torch.equal(scale_inv, scale_inv2)
    for held, new in zip(outputs, outputs2):
        held.copy_(new)
    meta = _fp8_meta(layout, n, k, world, scale_inv2)
    assert s.fsdp_post_all_gather(outputs, meta, torch.bfloat16, out=weight) is None
    assert torch.equal(weight.full(), moved.to(torch.bfloat16)) and fake8.FakeFP8GatheredWeight.refilled == 1


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_gathered_weight_with_a_wrong_plane_layout_fails_at_the_first_use(switch_turbo, layout):
    world, n, k = 2, 256, 256
    full = torch.randn(n, k)
    outputs, scale_inv = _gathered_outputs(list(full.chunk(world)), _amax_of(full), layout)
    outputs[1] = outputs[1].flip(-1).contiguous()  # the dgrad planes gathered in another order
    weight, _ = MXFP6A6W4ShardWeight(full.chunk(world)[0]).fsdp_post_all_gather(
        outputs, _fp8_meta(layout, n, k, world, scale_inv), torch.bfloat16
    )
    with pytest.raises(AssertionError, match="column planes of the gathered FP8 weight"):
        weight.full()


def test_a6w4_metadata_is_unchanged_and_not_mistaken_for_fp8(switch_turbo):
    """The A6W4 metadata starts with the integer n: the branch on the tag never takes it for the FP8 one."""
    world, n, k = 2, 128, 64
    shards = [torch.randn(n // world, k) for _ in range(world)]
    packer = fake4.FakeA6W4ShardPacker(n, k, world, torch.float32, "cpu")
    packs = [packer(x) for x in shards]
    outputs = [torch.cat([p[i] for p in packs]) for i in (0, 1)] + [
        torch.cat([p[i] for p in packs], dim=1) for i in (2, 3)
    ]
    weight, _ = MXFP6A6W4ShardWeight(shards[0]).fsdp_post_all_gather(
        outputs, (n, k, world, "k_major"), torch.bfloat16
    )
    assert type(weight) is fake4.FakeA6W4GatheredWeight


# ------------------------------------------------------------------------------------------------ FP8GatherSwitch
class _Group:
    pass


class _Weighted:
    """A module with a weight (``SimpleNamespace`` cannot be weakly referenced, as the registry of FP8 gathers needs)."""

    def __init__(self, weight):
        self.weight = weight


class _Mesh2:
    """A device mesh with a process group per dimension."""

    def __init__(self, dims):
        self.groups = [_Group() for _ in dims]

    def get_group(self, i):
        return self.groups[i]


class _Placement:
    def __init__(self, shard):
        self.shard = shard

    def is_shard(self):
        return self.shard


def _sharded(rows=128, cols=256, placements=(True,), mesh=None):
    """A stand-in for the sharded DTensor parameter of an FSDP2 weight: its device mesh, placements and the local A6W4 shard."""
    local = MXFP6A6W4ShardWeight(torch.randn(rows, cols))
    return SimpleNamespace(
        _local_tensor=local,
        device_mesh=mesh if mesh is not None else _Mesh2(placements),
        placements=tuple(_Placement(p) for p in placements),
    )


def _module(**kw):
    return _Weighted(_sharded(**kw))


def _switch(n=2, **kw):
    mesh = kw.pop("mesh", None) or _Mesh2(kw.get("placements", (True,)))
    modules = [_module(mesh=mesh, **kw) for _ in range(n)]
    shard_mod.turbo_dist().count = n  # the reset reaches every converted weight
    return switch_mod.FP8GatherSwitch(SimpleNamespace(), modules), modules


def test_the_shard_group_is_the_mesh_dimension_with_the_shard_placement():
    fsdp = _sharded(placements=(True,))
    assert switch_mod.shard_group_of(fsdp) is fsdp.device_mesh.groups[0]
    hsdp = _sharded(placements=(False, True))  # (replicate, shard)
    assert switch_mod.shard_group_of(hsdp) is hsdp.device_mesh.groups[1]
    with pytest.raises(RuntimeError, match="one mesh dimension"):
        switch_mod.shard_group_of(_sharded(placements=(False, False)))
    with pytest.raises(RuntimeError, match="one mesh dimension"):
        switch_mod.shard_group_of(_sharded(placements=(True, True)))


def test_the_switch_takes_only_the_converted_a6w4_shards_and_one_group(switch_turbo):
    good = _module()
    plain = _Weighted(SimpleNamespace(_local_tensor=torch.zeros(2, 2)))
    assert switch_mod.FP8GatherSwitch.for_model(SimpleNamespace(), [plain, SimpleNamespace()]) is None
    sw = switch_mod.FP8GatherSwitch.for_model(SimpleNamespace(), [plain, good, SimpleNamespace()])
    assert (
        sw.modules == [good] and sw.weights == [good.weight] and sw.group is good.weight.device_mesh.groups[0]
    )
    with pytest.raises(RuntimeError, match="sharded weight of an A6W4 linear"):
        switch_mod.FP8GatherSwitch(SimpleNamespace(), [plain])
    with pytest.raises(RuntimeError, match="one process group"):
        switch_mod.FP8GatherSwitch(SimpleNamespace(), [_module(), _module()])  # two meshes, two groups


def test_set_fp8_measures_hands_each_module_its_element_and_resets_the_selected_weights(switch_turbo):
    sw, modules = _switch(3)
    sw.set_fp8(True)
    amax = sw.amax
    assert sw.fp8 and amax.shape == (3,) and fake8.fake_fp8_weight_amax.calls == [sw.group]
    for i, m in enumerate(modules):
        held = shard_mod.fp8_gather_amax_of(m)
        assert held.shape == (1,) and held.data_ptr() == amax[i : i + 1].data_ptr()  # a view of the vector
        assert torch.equal(held, _amax_of(m.weight._local_tensor._tensor))
    assert [root for root, _ in shard_mod.turbo_dist().calls] == [
        sw.root
    ]  # one reset, after the amax was handed out


def test_the_reset_is_called_with_the_root_and_a_selector_of_the_converted_weights(switch_turbo, monkeypatch):
    sw, modules = _switch(2)
    other = nn.Linear(2, 2)
    seen = []

    def reset(root, select, *, reshard=True):
        seen.append(
            (
                root,
                [select(m, "weight") for m in modules],
                select(modules[0], "bias"),
                select(other, "weight"),
            )
        )
        return len(modules)

    monkeypatch.setattr(shard_mod._TURBO_DIST, "reset_fsdp2_gather_layout", reset)
    sw.set_fp8(True)
    sw.set_fp8(False)
    sw.check_reset()
    assert seen == [(sw.root, [True, True], False, False)] * 3


def test_a_reset_that_misses_a_weight_raises_and_the_format_stays(switch_turbo, monkeypatch):
    sw, modules = _switch(2)
    monkeypatch.setattr(shard_mod._TURBO_DIST, "reset_fsdp2_gather_layout", lambda root, select, **kw: 1)
    with pytest.raises(RuntimeError, match=r"reset 1 FSDP2 parameters for 2 converted weights"):
        sw.set_fp8(True)
    assert not sw.fp8 and sw.amax is None and all(shard_mod.fp8_gather_amax_of(m) is None for m in modules)


def test_a_failed_flip_back_keeps_the_fp8_format_and_its_amax(switch_turbo, monkeypatch):
    sw, modules = _switch(2)
    sw.set_fp8(True)
    amax = sw.amax

    def refuse(root, select, **kw):
        raise RuntimeError("this torch's FSDP2 cannot rebuild its layout")

    monkeypatch.setattr(shard_mod._TURBO_DIST, "reset_fsdp2_gather_layout", refuse)
    with pytest.raises(RuntimeError, match="cannot rebuild"):
        sw.set_fp8(False)
    assert sw.fp8 and sw.amax is amax
    assert all(torch.equal(shard_mod.fp8_gather_amax_of(m), amax[i : i + 1]) for i, m in enumerate(modules))


def test_refresh_measures_again_only_in_fp8_and_hands_the_new_values_out(switch_turbo):
    sw, modules = _switch(2)
    sw.refresh_amax()  # A6W4: nothing to measure
    assert fake8.fake_fp8_weight_amax.calls == [] and sw.amax is None
    sw.set_fp8(True)
    before = sw.amax.clone()
    for m in modules:  # the optimizer step: the weights moved
        m.weight._local_tensor._tensor.mul_(2)
    sw.refresh_amax()
    assert torch.equal(sw.amax, before * 2) and len(fake8.fake_fp8_weight_amax.calls) == 2
    assert all(
        torch.equal(shard_mod.fp8_gather_amax_of(m), sw.amax[i : i + 1]) for i, m in enumerate(modules)
    )


def test_restore_goes_back_to_a6w4_and_a_failure_is_a_warning(switch_turbo, monkeypatch, caplog):
    sw, modules = _switch(2)
    sw.restore()  # not in FP8: nothing to do
    assert shard_mod.turbo_dist().calls == []
    sw.set_fp8(True)
    sw.restore()
    assert not sw.fp8 and all(shard_mod.fp8_gather_amax_of(m) is None for m in modules)
    sw.set_fp8(True)
    monkeypatch.setattr(shard_mod._TURBO_DIST, "reset_fsdp2_gather_layout", lambda *a, **kw: 1 / 0)
    with caplog.at_level("WARNING"):
        sw.restore()  # must not raise: an aborted run
    assert "could not be restored" in caplog.text and sw.fp8
