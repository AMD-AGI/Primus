###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Meta-device model build, single process (fp32, CPU): a rank builds the structure on ``meta``, trims to its stage and
allocates and fills only its own blocks. The weights are the same for every layout (pipeline degree, split, virtual stages,
expert slice), the pretrained load reads only the owned tensors, buffers are right after ``to_empty``, host memory follows the
rank's own blocks, and the default path (no meta build) is unchanged. The multi-process cases (DTensor experts, FSDP shards)
are ``test_meta_build_cpu.py``."""

import json
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from torch import nn  # noqa: E402

from primus.backends.diffusion.diffusers.distributed.pp import (  # noqa: E402
    PpConfig,
    build_virtual_stage,
    trim_to_stage,
    virtual_stage_ids,
)
from primus.backends.diffusion.diffusers.models import meta_build as mb  # noqa: E402
from primus.backends.diffusion.diffusers.models.nucleus_image.model import (  # noqa: E402
    PrimusNucleusMoEImageTransformer,
)
from primus.backends.diffusion.diffusers.models.wan.model import (  # noqa: E402
    PrimusWanTransformer,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_worker,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

SEED = 7
WAN_ARCH = dict(tm.WAN_CONFIG, num_layers=8)
NUCLEUS_ARCH = dict(ep_worker.ARCH)
WAN = {"arch": WAN_ARCH, "seed": SEED}
NUCLEUS = {"arch": NUCLEUS_ARCH, "seed": SEED}

MODELS = {
    "wan": (PrimusWanTransformer, WAN, "blocks"),
    "nucleus": (PrimusNucleusMoEImageTransformer, NUCLEUS, "transformer_blocks"),
}

#: ``(pp, PpConfig kwargs)``: the layouts a stage can come from
LAYOUTS = {
    "pp1": (1, {}),
    "pp2": (2, {}),
    "pp4": (4, {}),
    "pp2_split_1_rest": (2, {"split": "1,rest"}),
    "pp4_split_1_1_rest_1": (4, {"split": "1,1,rest,1"}),
    "pp2_first1": (2, {"first_stage_blocks": 1}),
    "pp4_last1": (4, {"last_stage_blocks": 1}),
}


def _blocks(name):
    return {"wan": 8, "nucleus": ep_worker.LAYERS}[name]


def _layout_pp(name, pp):
    """The tiny Nucleus has 4 blocks: a layout that needs more stages than blocks is skipped for it."""
    return _blocks(name) >= pp


def _reference(name):
    cls, config, _ = MODELS[name]
    return mb.materialize(cls.load(dict(config), torch.float32, meta=True), "cpu")  # the one-stage layout


def _cfg(name, cfg_kwargs):
    """``PpConfig`` from the layout kwargs; a split written as ``"1,rest"`` gets the block count of the model."""
    kwargs = dict(cfg_kwargs or {})
    if isinstance(kwargs.get("split"), str):
        parts = kwargs["split"].split(",")
        fixed = sum(int(p) for p in parts if p != "rest")
        kwargs["split"] = tuple(_blocks(name) - fixed if p == "rest" else int(p) for p in parts)
    return PpConfig(**kwargs)


def _stage(name, rank, pp, cfg_kwargs=None, ep_slice=None):
    cls, config, _ = MODELS[name]
    kwargs = {"meta": True}
    if ep_slice is not None:
        kwargs["ep_slice"] = ep_slice
    model = cls.load(dict(config), torch.float32, **kwargs)
    assert all(p.device.type == "meta" for p in model.parameters())
    trim_to_stage(model, rank, pp, cfg=_cfg(name, cfg_kwargs))
    return mb.materialize(model, "cpu")


def _own_numel(model):
    return sum(p.numel() for p in model.parameters())


def _same(a, b):
    return a.shape == b.shape and torch.equal(a, b)


# ---------------------------------------------------------------- init is bitwise identical for any layout


@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("name", ["wan", "nucleus"])
def test_every_stage_holds_the_full_models_weights_bitwise(name, layout):
    pp, cfg_kwargs = LAYOUTS[layout]
    if not _layout_pp(name, pp):
        pytest.skip("more stages than blocks")
    ref = _reference(name).state_dict()
    seen = set()
    for rank in range(pp):
        stage = _stage(name, rank, pp, cfg_kwargs)
        for key, value in stage.state_dict().items():
            assert key in ref, key
            assert _same(value, ref[key]), (layout, rank, key)
            seen.add(key)
        assert not any(p.device.type == "meta" for p in stage.parameters())
    assert seen == set(ref), sorted(set(ref) - seen)[:5]  # the stages together hold every tensor


@pytest.mark.parametrize("name", ["wan", "nucleus"])
def test_a_stage_holds_less_than_the_full_model(name):
    ref = _reference(name)
    stage = _stage(name, 1, 4)
    assert 0 < _own_numel(stage) < _own_numel(ref) / 2


@pytest.mark.parametrize("seed", [1, 2])
def test_the_seed_changes_the_weights_and_a_name_changes_its_stream(seed):
    a = PrimusWanTransformer.load({"arch": WAN_ARCH, "seed": seed}, torch.float32)
    b = PrimusWanTransformer.load({"arch": WAN_ARCH, "seed": seed + 10}, torch.float32)
    assert not torch.equal(a.patch_embedding.weight, b.patch_embedding.weight)
    # two blocks of one model draw different values (the stream is per module name)
    assert not torch.equal(a.blocks[0].attn1.to_q.weight, a.blocks[1].attn1.to_q.weight)


@pytest.mark.parametrize(
    "pp,virtual,schedule", [(2, 2, "looped"), (2, 2, "v"), (4, 2, "looped"), (2, 4, "looped")]
)
@pytest.mark.parametrize("name", ["wan"])
def test_a_virtual_rank_builds_only_its_chunks_with_the_full_models_weights(name, pp, virtual, schedule):
    cls, config, blocks_name = MODELS[name]
    ref = _reference(name).state_dict()
    n_stages = pp * virtual
    seen = set()
    for rank in range(pp):
        ids = virtual_stage_ids(pp, virtual, rank, schedule)
        model = cls.load(dict(config), torch.float32, meta=True)
        build_virtual_stage(model, pp, virtual, rank, schedule=schedule)
        layout = model.pp_layout
        assert len(layout) == n_stages
        kept = sorted(int(k) for k in getattr(model, blocks_name))
        assert kept == sorted(g for k in ids for g in layout[k]), (rank, ids)
        # the prologue only if the rank owns the first chunk, the epilogue only if it owns the last
        assert hasattr(model, "patch_embedding") == (0 in ids)
        assert hasattr(model, "proj_out") == (n_stages - 1 in ids)
        mb.materialize(model, "cpu")
        for key, value in model.state_dict().items():
            assert _same(value, ref[key]), (rank, key)
            seen.add(key)
    assert seen == set(ref)


def test_the_virtual_stage_placements():
    assert virtual_stage_ids(4, 2, 1, "looped") == [1, 5]
    assert virtual_stage_ids(4, 2, 1, "v") == [1, 6]
    assert virtual_stage_ids(2, 3, 0, "looped") == [0, 2, 4]


@pytest.mark.parametrize(
    "args,match",
    [
        ((2, 3, 0, "v"), "exactly 2 chunks"),
        ((2, 2, 2, "looped"), "does not exist"),
        ((2, 2, 0, "zigzag"), "looped"),
    ],
)
def test_bad_virtual_placements_are_refused(args, match):
    with pytest.raises(ValueError, match=match):
        virtual_stage_ids(*args)


def test_a_virtual_build_with_more_stages_than_blocks_is_refused():
    model = PrimusWanTransformer.load(dict(WAN), torch.float32, meta=True)
    with pytest.raises(ValueError, match="fewer than pp_size"):
        build_virtual_stage(model, 4, 3, 0)  # 12 stages for 8 blocks


def test_a_trimmed_model_cannot_be_trimmed_again():
    model = PrimusWanTransformer.load(dict(WAN), torch.float32, meta=True)
    trim_to_stage(model, 0, 2)
    with pytest.raises(ValueError, match="already a pipeline stage"):
        trim_to_stage(model, 0, 2)


# ---------------------------------------------------------------- experts: local slice, global layer index


@pytest.mark.parametrize("ep", [1, 2, 4])
@pytest.mark.parametrize("pp", [1, 2, 4])
def test_the_experts_of_a_stage_and_an_expert_slice_equal_the_full_models_rows(pp, ep):
    ref = _reference("nucleus").state_dict()
    experts = ep_worker.EXPERTS
    for rank in range(pp):
        for ep_rank in range(ep):
            stage = _stage("nucleus", rank, pp, ep_slice=(ep_rank, ep) if ep > 1 else None)
            for key, value in stage.state_dict().items():
                want = ref[key]
                if "experts." in key and ep > 1:
                    lo = ep_rank * experts // ep
                    want = want[lo : lo + experts // ep]
                assert _same(value, want), (pp, ep, rank, ep_rank, key)


def test_the_meta_build_stamps_the_global_moe_layer_index_before_the_trim():
    model = PrimusNucleusMoEImageTransformer.load(dict(NUCLEUS), torch.float32, meta=True)
    layers = [m.experts._global_layer for m in model.ep_plan()]
    assert layers == list(range(len(layers))) and len(layers) == ep_worker.LAYERS - 1  # block 0 is dense
    trim_to_stage(model, 3, 4)  # the last stage keeps only the last MoE layer: its index stays the global one
    assert [m.experts._global_layer for m in model.ep_plan()] == [len(layers) - 1]


# ---------------------------------------------------------------- buffers after to_empty


def _tensors(module):
    out = {n: b for n, b in module.named_buffers()}
    for name, mod in module.named_modules():
        for key, value in vars(mod).items():
            if isinstance(value, torch.Tensor) and key not in ("_parameters", "_buffers"):
                out[f"{name}.{key}"] = value
    return out


@pytest.mark.parametrize("name,holder", [("wan", "rope"), ("nucleus", "pos_embed")])
def test_rotary_tables_are_rebuilt_on_the_device_and_equal_the_full_build(name, holder):
    ref = _reference(name)
    stage = _stage(name, 1, 2)
    got, want = _tensors(getattr(stage, holder)), _tensors(getattr(ref, holder))
    assert got and set(got) == set(want)
    for key in want:
        assert got[key].device.type == "cpu" and _same(got[key], want[key]), key
    for tensors in (_tensors(stage), _tensors(ref)):
        assert all(t.device.type != "meta" for t in tensors.values())


def test_the_wan_rope_gives_the_same_rotary_embedding():
    ref, stage = _reference("wan"), _stage("wan", 0, 2)
    shape = (1, 4, 2, 4, 4)
    a = ref.rope(torch.empty(shape, device="meta"))
    b = stage.rope(torch.empty(shape, device="meta"))
    assert all(_same(x, y) for x, y in zip(a, b)) if isinstance(a, tuple) else _same(a, b)


def _gate_holder(with_reset):
    from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
        TokenChoiceConfig,
        TokenChoiceGate,
    )

    class Gate(TokenChoiceGate):
        def reset_parameters(self):  # stands in for the gate's own init (whatever the non-meta path uses)
            nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            cls = Gate if with_reset else TokenChoiceGate
            self.gate = cls(8, TokenChoiceConfig(num_experts=4, top_k=2, bias_update_factor=0.1))

    return Holder


def test_the_router_bias_buffer_is_zeros_and_the_weight_uses_the_gates_own_init():
    Holder = _gate_holder(True)
    model, again = mb.build_seeded(Holder, 3, "cpu"), mb.build_seeded(Holder, 3, "cpu")
    assert torch.count_nonzero(model.gate.e_score_correction_bias) == 0
    assert _same(model.gate.weight, again.gate.weight)
    assert (
        model.gate.weight.abs().max() <= 1 / 8**0.5 + 1e-6
    )  # the gate's reset_parameters ran, not a rule of ours


def test_a_gate_without_reset_parameters_is_refused_instead_of_given_a_guessed_init():
    with pytest.raises(ValueError, match="will not guess"):
        mb.build_seeded(_gate_holder(False), 3, "cpu")


def test_an_uncovered_buffer_or_parameter_is_an_error_not_garbage():
    class Odd(nn.Module):
        def __init__(self):
            super().__init__()
            self.mystery = nn.Parameter(torch.empty(3))

    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.odd = Odd()

    with pytest.raises(ValueError, match="no init rule"):
        mb.build_seeded(Holder, 1, "cpu")


# ---------------------------------------------------------------- pretrained: only the owned tensors are read


class _Spy:
    """Stands in for ``safetensors.safe_open``: logs the tensors (and slices) actually read; header lookups are not reads."""

    def __init__(self, real):
        self.real, self.reads = real, []

    def __call__(self, path, *args, **kwargs):
        return _SpyFile(self.real(path, *args, **kwargs), self)


class _SpyFile:
    def __init__(self, handle, spy):
        self.handle, self.spy = handle, spy

    def __enter__(self):
        self.handle.__enter__()
        return self

    def __exit__(self, *exc):
        return self.handle.__exit__(*exc)

    def keys(self):
        return self.handle.keys()

    def get_tensor(self, key):
        self.spy.reads.append((key, None))
        return self.handle.get_tensor(key)

    def get_slice(self, key):
        return _SpySlice(self.handle.get_slice(key), key, self.spy)


class _SpySlice:
    def __init__(self, piece, key, spy):
        self.piece, self.key, self.spy = piece, key, spy

    def get_shape(self):
        return self.piece.get_shape()

    def __getitem__(self, index):
        self.spy.reads.append((self.key, index))
        return self.piece[index]


@pytest.fixture
def spy(monkeypatch):
    import safetensors

    spy = _Spy(safetensors.safe_open)
    monkeypatch.setattr(safetensors, "safe_open", spy)
    return spy


def _saved(name, tmp_path):
    ref = _reference(name)
    ref.save_pretrained(str(tmp_path))
    return ref, {"load_from_pretrained_path": str(tmp_path), "subfolder": ""}


@pytest.mark.parametrize("pp", [2, 4])
def test_the_wan_pretrained_load_reads_only_the_owned_tensors(tmp_path, spy, pp):
    ref, config = _saved("wan", tmp_path)
    full = ref.state_dict()
    spy.reads.clear()
    read_by_rank = []
    for rank in range(pp):
        spy.reads.clear()
        model = PrimusWanTransformer.load(dict(config), torch.float32, meta=True)
        assert all(p.device.type == "meta" for p in model.parameters())
        assert not spy.reads  # the build itself reads no weight
        trim_to_stage(model, rank, pp)
        mb.materialize(model, "cpu")
        owned = set(model.state_dict())
        assert {k for k, _ in spy.reads} == owned and len(spy.reads) == len(owned)
        for key, value in model.state_dict().items():
            assert _same(value, full[key])
        read_by_rank.append(owned)
    assert set().union(*read_by_rank) == set(full)
    assert sum(len(r) for r in read_by_rank) == len(full)  # no tensor is read by two ranks


def test_the_nucleus_pretrained_load_reads_only_the_owned_blocks_and_expert_rows(tmp_path, spy):
    ref, config = _saved("nucleus", tmp_path)
    full = ref.state_dict()
    experts = ep_worker.EXPERTS
    for rank in range(2):
        for ep_rank in range(2):
            spy.reads.clear()
            model = PrimusNucleusMoEImageTransformer.load(
                dict(config), torch.float32, ep_slice=(ep_rank, 2), meta=True
            )
            assert not spy.reads
            trim_to_stage(model, rank, 2)
            mb.materialize(model, "cpu")
            owned = set(model.state_dict())
            assert {k for k, _ in spy.reads} == owned
            lo, hi = ep_rank * experts // 2, (ep_rank + 1) * experts // 2
            for key, index in spy.reads:
                if "experts." in key:  # only this rank's rows of the packed expert tensor
                    assert index is not None and index[0] == slice(lo, hi), (key, index)
            for key, value in model.state_dict().items():
                want = full[key][lo:hi] if "experts." in key else full[key]
                assert _same(value, want), key


def test_a_checkpoint_that_does_not_match_the_model_is_refused_before_any_weight_is_read(tmp_path, spy):
    ref, config = _saved("wan", tmp_path)
    path = [p for p in os.listdir(tmp_path) if p.endswith(".safetensors")][0]
    from safetensors.torch import load_file, save_file

    state = load_file(os.path.join(tmp_path, path))
    state.pop(next(iter(state)))
    save_file(state, os.path.join(tmp_path, path), metadata={"format": "pt"})
    spy.reads.clear()
    with pytest.raises(ValueError, match="does not match the model"):
        PrimusWanTransformer.load(dict(config), torch.float32, meta=True)
    assert not spy.reads


def _add_tensor(directory, key):
    from safetensors.torch import load_file, save_file

    path = os.path.join(directory, [p for p in os.listdir(directory) if p.endswith(".safetensors")][0])
    state = load_file(path)
    state[key] = torch.ones(3)
    save_file(state, path, metadata={"format": "pt"})


def test_a_key_the_class_ignores_on_load_is_not_unexpected_on_the_meta_path_either(tmp_path, spy):
    """diffusers drops the keys that match ``_keys_to_ignore_on_load_unexpected`` before its own check (Wan lists
    ``norm_added_q``), so the full build loads a checkpoint that carries one. The meta path took every key the model
    lacks for unexpected and refused the same checkpoint."""
    ref, config = _saved("wan", tmp_path)
    assert PrimusWanTransformer._keys_to_ignore_on_load_unexpected == ["norm_added_q"]
    _add_tensor(tmp_path, "blocks.0.attn2.norm_added_q.weight")
    full = PrimusWanTransformer.load(dict(config), torch.float32)  # the full build accepts it
    spy.reads.clear()
    model = PrimusWanTransformer.load(dict(config), torch.float32, meta=True)
    assert not spy.reads
    mb.materialize(model, "cpu")
    assert all(_same(v, full.state_dict()[k]) for k, v in model.state_dict().items())
    assert "blocks.0.attn2.norm_added_q.weight" not in {
        k for k, _ in spy.reads
    }  # an ignored key is never read


def test_an_unexpected_key_the_class_does_not_ignore_is_still_refused_on_the_meta_path(tmp_path, spy):
    ref, config = _saved("wan", tmp_path)
    _add_tensor(tmp_path, "blocks.0.attn2.some_other_key.weight")
    with pytest.raises(
        ValueError, match=r"does not match the model.*unexpected \['blocks.0.attn2.some_other_key"
    ):
        PrimusWanTransformer.load(dict(config), torch.float32, meta=True)
    with pytest.raises(ValueError, match="does not match"):  # and the full build refuses it too
        PrimusWanTransformer.load(dict(config), torch.float32)


def test_meta_strict_refuses_a_checkpoint_that_is_not_a_local_safetensors_directory(tmp_path):
    config = {"load_from_pretrained_path": str(tmp_path / "no_such_dir"), "subfolder": ""}
    with pytest.raises(ValueError, match="local safetensors"):
        PrimusWanTransformer.load(dict(config), torch.float32, meta="meta")
    (tmp_path / "bin_ckpt").mkdir()
    (tmp_path / "bin_ckpt" / "diffusion_pytorch_model.bin").write_bytes(b"")
    with pytest.raises(ValueError, match="local safetensors"):
        PrimusWanTransformer.load(
            {"load_from_pretrained_path": str(tmp_path / "bin_ckpt"), "subfolder": ""},
            torch.float32,
            meta="meta",
        )


def test_meta_auto_falls_back_to_the_full_build_for_a_non_safetensors_checkpoint(tmp_path, monkeypatch):
    seen, full = {}, torch.nn.Linear(1, 1)

    def fake_from_pretrained(cls, path, **kwargs):
        seen["path"] = path
        # the strict loader asks for the loading info and refuses a checkpoint whose keys differ
        return full, {"missing_keys": [], "unexpected_keys": []}

    monkeypatch.setattr(PrimusWanTransformer, "from_pretrained", classmethod(fake_from_pretrained))
    config = {"load_from_pretrained_path": str(tmp_path / "hub_like"), "subfolder": ""}
    assert PrimusWanTransformer.load(dict(config), torch.float32, meta=True) is full
    assert seen["path"] == str(tmp_path / "hub_like")


# ---------------------------------------------------------------- the default path is unchanged


def test_the_nucleus_default_load_is_the_legacy_global_rng_build():
    model = PrimusNucleusMoEImageTransformer.load(dict(NUCLEUS), torch.float32)
    assert not hasattr(model, mb.META_ATTR) and all(p.device.type == "cpu" for p in model.parameters())
    torch.manual_seed(SEED)
    legacy = PrimusNucleusMoEImageTransformer(**NUCLEUS_ARCH)
    legacy.init_experts(SEED)
    for (k, a), (_, b) in zip(model.state_dict().items(), legacy.state_dict().items()):
        assert _same(a, b), k


def test_the_wan_pretrained_default_load_reproduces_the_saved_weights(tmp_path):
    ref, config = _saved("wan", tmp_path)
    model = PrimusWanTransformer.load(dict(config), torch.float32)
    assert not hasattr(model, mb.META_ATTR)
    for k, v in model.state_dict().items():
        assert _same(v, ref.state_dict()[k])


def test_the_wan_random_init_needs_arch_and_seed_and_not_a_path():
    with pytest.raises(ValueError, match="load_from_pretrained_path is required"):
        PrimusWanTransformer.load({}, torch.float32)
    with pytest.raises(ValueError, match="arch and seed"):
        PrimusWanTransformer.load({"arch": WAN_ARCH}, torch.float32)
    with pytest.raises(ValueError, match="apply to random init"):
        PrimusWanTransformer.load({"load_from_pretrained_path": "/x", "arch": WAN_ARCH}, torch.float32)


def _trainer(pp, cls):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    trainer.pmesh = SimpleNamespace(dims=SimpleNamespace(pp=pp))
    trainer.registration = SimpleNamespace(primus_cls=cls)
    return trainer


def test_the_trainer_builds_on_meta_only_under_pp(fresh_options):
    from primus.backends.diffusion.diffusers import components, options

    components.load_all()
    options.load({})
    assert (
        _trainer(1, PrimusWanTransformer)._meta_build_mode() is False
    )  # the default pp=1 build is unchanged
    assert _trainer(2, PrimusWanTransformer)._meta_build_mode() == "auto"
    assert _trainer(2, PrimusNucleusMoEImageTransformer)._meta_build_mode() == "auto"
    options.load({"primus_diffusion_pp": {"build": "full"}})
    assert _trainer(2, PrimusWanTransformer)._meta_build_mode() is False
    options.load({"primus_diffusion_pp": {"build": "meta"}})
    assert _trainer(2, PrimusWanTransformer)._meta_build_mode() == "meta"
    # at pp=1 only an explicit meta opts in (parity runs from identical weights); auto and full leave the default build alone
    assert _trainer(1, PrimusNucleusMoEImageTransformer)._meta_build_mode() == "meta"
    for value in ("auto", "full"):
        options.load({"primus_diffusion_pp": {"build": value}})
        assert _trainer(1, PrimusNucleusMoEImageTransformer)._meta_build_mode() is False


def test_a_model_without_meta_load_falls_back_on_auto_and_is_refused_on_meta(fresh_options):
    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.models.wan.a14b import (
        PrimusWan22A14BTransformer,
    )

    components.load_all()
    options.load({})
    assert _trainer(2, PrimusWan22A14BTransformer)._meta_build_mode() is False
    options.load({"primus_diffusion_pp": {"build": "meta"}})
    with pytest.raises(ValueError, match="not supported by PrimusWan22A14BTransformer"):
        _trainer(2, PrimusWan22A14BTransformer)._meta_build_mode()


def test_the_build_option_is_validated_and_allowed_without_pp(fresh_options):
    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.distributed.pp import (
        build_mode,
        validate_pp,
    )

    components.load_all()
    options.load({"primus_diffusion_pp": {"build": "lazy"}})
    with pytest.raises(ValueError, match="build must be one of"):
        build_mode()
    options.load({"primus_diffusion_pp": {"build": "meta"}})
    validate_pp(1, "zero3", 1, 1, False, False, 1)  # an opt-in at pp=1, not a layout key
    validate_pp(2, "zero3", 1, 1, False, False, 2)


def test_pp1_meta_opt_in_gives_the_same_weights_as_every_pipeline_layout():
    """The pp=1 opt-in (a one-stage layout) starts from the weights any pp=N stage holds; the legacy Nucleus init differs."""
    seeded = _reference("nucleus").state_dict()
    legacy = PrimusNucleusMoEImageTransformer.load(dict(NUCLEUS), torch.float32).state_dict()
    stage = _stage("nucleus", 1, 2).state_dict()
    assert all(_same(v, seeded[k]) for k, v in stage.items())
    assert not all(_same(legacy[k], seeded[k]) for k in seeded)


def test_the_default_nucleus_build_and_the_meta_build_share_the_experts_and_nothing_else_that_is_drawn():
    """Why a no-pipeline reference of a pipeline run needs ``primus_diffusion_pp.build: meta`` (the Nucleus example pair):
    without it the packed experts are the same as in the meta build, but every drawn weight outside them (the embedders,
    modulations, attention projections, gates and the shared experts) differs."""
    seeded = _reference("nucleus").state_dict()
    default = PrimusNucleusMoEImageTransformer.load(dict(NUCLEUS), torch.float32).state_dict()
    assert seeded.keys() == default.keys()
    packed = [k for k in seeded if k.endswith((".gate_up_proj", ".down_proj"))]
    assert packed and all(_same(default[k], seeded[k]) for k in packed)
    drawn = [
        k
        for k in seeded
        if k.endswith((".bias", "proj.weight", ".1.weight", "net.2.weight", "img_in.weight"))
    ]
    assert drawn and not any(_same(default[k], seeded[k]) for k in drawn)


# ---------------------------------------------------------------- Nucleus costs and the expert shard in the report


def test_nucleus_block_costs_count_active_experts_and_the_all_to_all():
    from primus.backends.diffusion.diffusers.metrics.flops import layer_flops

    model = PrimusNucleusMoEImageTransformer.load(dict(NUCLEUS), torch.float32, meta=True)
    costs = model.pp_block_costs()
    n = ep_worker.LAYERS
    assert len(costs.blocks) == n and len(costs.a2a_bytes) == n
    assert costs.a2a_bytes[0] == 0 and all(b > 0 for b in costs.a2a_bytes[1:])  # block 0 is dense
    assert costs.blocks[1] == costs.blocks[2] == costs.blocks[3]
    block = model.transformer_blocks[1]
    experts = block.img_mlp.experts
    per_expert = 2 * (experts.gate_up_proj[0].numel() + experts.down_proj[0].numel())
    linear = sum(layer_flops(m, 1) for m in block.modules())
    assert (
        costs.blocks[1] == linear + NUCLEUS_ARCH["capacity_factors"] * per_expert
    )  # active experts, not all E
    assert costs.blocks[1] < linear + experts.num_experts * per_expert


def test_a_token_choice_model_is_costed_with_its_top_k_not_the_capacity_factor():
    """``to_token_choice`` swaps the class of every MoE layer in place and the layer keeps the stock ``capacity_factor``
    attribute (``capacity_factors`` of the arch): the expert FLOPs and all-to-all bytes follow ``top_k``."""
    model = PrimusNucleusMoEImageTransformer.load(dict(NUCLEUS), torch.float32, meta=True)
    capacity = NUCLEUS_ARCH["capacity_factors"]
    low, high = 3, 5
    assert capacity not in (low, high)
    expert_choice = model.pp_block_costs()
    model.to_token_choice(top_k=low)
    k_low = model.pp_block_costs()
    model.to_token_choice(top_k=high)  # an already swapped model takes the new top_k
    k_high = model.pp_block_costs()
    layer = model.transformer_blocks[1].img_mlp
    assert layer.capacity_factor == capacity  # the attribute the swap leaves behind
    experts = layer.experts
    per_expert = 2 * (experts.gate_up_proj[0].numel() + experts.down_proj[0].numel())
    hidden = experts.gate_up_proj.shape[1]
    assert (
        k_high.blocks[1] - k_low.blocks[1] == (high - low) * per_expert
    )  # equal (0) when costed by capacity_factors
    assert k_high.a2a_bytes[1] - k_low.a2a_bytes[1] == 2.0 * (high - low) * 2 * hidden
    assert (
        k_low.blocks[0] == k_high.blocks[0] == expert_choice.blocks[0]
    )  # the dense block holds no MoE layer
    assert k_low.a2a_bytes[0] == k_high.a2a_bytes[0] == 0


def test_balance_cost_works_for_the_moe_model_through_its_own_costs():
    model = PrimusNucleusMoEImageTransformer.load(dict(NUCLEUS), torch.float32, meta=True)
    trim_to_stage(
        model, 0, 2, cfg=PpConfig(balance="cost")
    )  # was refused: the default count cannot see the experts
    assert (
        model.pp_layout == [[0, 1], [2, 3]]
        or model.pp_layout == [[0, 1, 2], [3]]
        or len(model.pp_layout) == 2
    )
    assert any("all-to-all" in line for line in model.pp_layout_report)


@pytest.mark.parametrize("keeps_the_stock_capacity_attribute", [False, True])
def test_a_token_choice_layer_in_a_block_is_costed_with_its_top_k(keeps_the_stock_capacity_attribute):
    """Megatron-LM (``moe_router_topk``) and torchtitan (the router's ``top_k``) count the active experts of every MoE layer by
    ``top_k``, whatever its router. The cost loop finds the layers of the token-choice kind as well as the stock expert-choice one,
    and reads ``top_k`` before the capacity factor (a layer swapped to token choice keeps the stock ``capacity_factor`` attribute,
    ``capacity_factors`` of the arch)."""
    from primus.backends.diffusion.diffusers.distributed.ep_token_choice import (
        TokenChoiceConfig,
        TokenChoiceMoE,
    )
    from primus.backends.diffusion.diffusers.metrics.flops import layer_flops

    model = PrimusNucleusMoEImageTransformer.load(dict(NUCLEUS), torch.float32, meta=True)
    capacity = NUCLEUS_ARCH["capacity_factors"]
    stock = model.transformer_blocks[1].img_mlp
    low, high = 3, 5
    assert capacity not in (low, high)

    def costs_with(top_k):
        with torch.device("meta"):
            layer = TokenChoiceMoE(
                stock.hidden_size,
                stock.moe_intermediate_dim,
                TokenChoiceConfig(num_experts=stock.num_experts, top_k=top_k),
            )
        if keeps_the_stock_capacity_attribute:
            layer.capacity_factor = capacity
        model.transformer_blocks[1].img_mlp = layer
        return model.pp_block_costs(), layer

    k_low, _ = costs_with(low)
    k_high, layer = costs_with(high)
    experts = layer.experts
    per_expert = 2 * (experts.gate_up_proj[0].numel() + experts.down_proj[0].numel())
    linear = sum(layer_flops(m, 1) for m in model.transformer_blocks[1].modules())
    assert k_high.blocks[1] == linear + high * per_expert
    assert k_high.blocks[1] - k_low.blocks[1] == (high - low) * per_expert
    hidden = experts.gate_up_proj.shape[1]
    assert k_low.a2a_bytes[1] == 2.0 * low * 2 * hidden and k_high.a2a_bytes[1] == 2.0 * high * 2 * hidden
    assert (
        k_low.blocks[2] > 0 and k_low.a2a_bytes[2] > 0
    )  # the untouched expert-choice blocks keep their own term
    assert k_low.blocks[0] == k_high.blocks[0] and k_low.a2a_bytes[0] == k_high.a2a_bytes[0] == 0


def test_the_expert_shard_divides_the_expert_memory_in_the_report():
    from primus.backends.diffusion.diffusers.distributed.pp_layout import (
        PpCosts,
        PpStats,
        layout_report,
    )

    stats = PpStats(PpCosts((1.0, 1.0)), (10**9, 10**9), 0, 0, (0, 8 * 10**8))
    layout = [[0], [1]]
    shard4, expert8 = layout_report(layout, stats, None, 4, "1f1b", True, None), layout_report(
        layout, stats, None, 4, "1f1b", True, 8
    )
    mem = lambda lines, k: float(lines[1 + k].split("projected memory ")[1].split(" GB")[0])  # noqa: E731
    assert mem(shard4, 0) == mem(expert8, 0)  # a dense stage does not move
    assert mem(expert8, 1) < mem(shard4, 1)  # the expert weights divide by 8, not by 4


def test_the_pipeline_hook_passes_the_expert_fold_as_the_expert_shard(monkeypatch):
    from primus.backends.diffusion.diffusers.distributed import pp

    seen = {}
    monkeypatch.setattr(
        pp, "trim_to_stage", lambda model, *a, **k: seen.update(k) or SimpleNamespace(pp_layout_report=[])
    )
    for ep, want in ((1, None), (2, 4)):
        dims = SimpleNamespace(pp=2, ep=ep, ep_fold_size=4, dp_shard=4)
        monkeypatch.setattr(
            pp, "get_parallel_mesh", lambda dims=dims: SimpleNamespace(dims=dims, pp_rank=0, rank=1)
        )
        pp.PpBuildHook().apply(object(), None)
        assert seen["expert_shard"] == want


# ---------------------------------------------------------------- host memory follows the rank's own blocks

_PROBE = textwrap.dedent(
    """
    import json, resource, sys
    import torch
    from primus.backends.diffusion.diffusers.distributed.pp import trim_to_stage
    from primus.backends.diffusion.diffusers.models import meta_build as mb
    from primus.backends.diffusion.diffusers.models.wan.model import PrimusWanTransformer
    mode, pp, rank = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    arch = dict(patch_size=(1, 2, 2), num_attention_heads=8, attention_head_dim=128, in_channels=4, out_channels=4,
                text_dim=64, freq_dim=64, ffn_dim=4096, num_layers=8)

    def real_bytes(m):  # bytes actually allocated for parameters and buffers (meta tensors hold none)
        return sum(t.numel() * t.element_size() for t in list(m.parameters()) + list(m.buffers()) if t.device.type != "meta")

    if mode == "full_then_trim":  # the old way: the whole model on every rank, then the trim
        model = PrimusWanTransformer(**arch)
        built = real_bytes(model)
        trim_to_stage(model, rank, pp)
        trimmed = real_bytes(model)  # the dropped blocks may still be alive; counted by the build, not here
        peak = built
    else:
        model = PrimusWanTransformer.load({"arch": arch, "seed": 1}, torch.float32, meta=True)
        built = real_bytes(model)
        trim_to_stage(model, rank, pp)
        before = real_bytes(model)
        mb.materialize(model, "cpu")
        trimmed = real_bytes(model)
        peak = max(built, before, trimmed)  # nothing is allocated before the materialisation: the peak is the stage itself
    named = lambda ts: {n: t.numel() * t.element_size() for n, t in ts if t.device.type != "meta"}  # noqa: E731
    print(json.dumps({"peak_bytes": peak, "own_bytes": trimmed, "built_bytes": built,
                      "params": named(model.named_parameters()), "buffers": named(model.named_buffers()),
                      "rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
    """
)


def _probe(mode, pp, rank):
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, mode, str(pp), str(rank)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
        cwd=os.getcwd(),
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_the_bytes_a_rank_allocates_follow_its_own_blocks_not_the_whole_model():
    """Deterministic: bytes of the parameters and buffers a rank holds (the process RSS is not a stable measure: allocator reuse)."""
    full = _probe("meta", 1, 0)["own_bytes"]  # the one-stage layout holds the whole model
    ranks = [_probe("meta", 4, r) for r in range(4)]
    old = _probe("full_then_trim", 4, 1)
    # the meta build allocates nothing before the materialisation, and the stage's own bytes at most
    for info in ranks:
        assert info["built_bytes"] == 0
        assert info["peak_bytes"] == info["own_bytes"] < 0.4 * full
    # parameters are owned by exactly one stage and together are the whole model's; the only tensors a stage holds that another also
    # holds are the buffers of the parameter-free rotary module, which every stage rebuilds locally (its forward needs the table)
    names = [set(info["params"]) for info in ranks]
    assert sum(len(n) for n in names) == len(set().union(*names)), "a parameter is held by two stages"
    assert sum(sum(info["params"].values()) for info in ranks) == sum(_probe("meta", 1, 0)["params"].values())
    replicated = [dict(info["buffers"]) for info in ranks]
    assert all(r and all(k.startswith("rope.") for k in r) for r in replicated), replicated
    assert all(r == replicated[0] for r in replicated)  # the same table on every stage
    table = sum(replicated[0].values())
    assert (
        sum(info["own_bytes"] for info in ranks) == full + 3 * table
    )  # three extra copies of the rotary table
    # the full build then trim allocates the whole model on the rank before it drops anything
    assert old["peak_bytes"] == full
    assert max(info["peak_bytes"] for info in ranks) < 0.4 * old["peak_bytes"]
    print(
        "ALLOCATED_BYTES_MB",
        json.dumps(
            {
                "full_model": round(full / 2**20),
                "meta_pp4_per_rank": [round(i["own_bytes"] / 2**20) for i in ranks],
                "full_then_trim_pp4_peak": round(old["peak_bytes"] / 2**20),
                "rss_MB_info_only": {
                    "meta_pp4_rank1": round(ranks[1]["rss_kb"] / 1024),
                    "full_then_trim": round(old["rss_kb"] / 1024),
                },
            }
        ),
    )


# ---------------------------------------------------------------- review fixes: devices, RNG, poison, holders, hub cache


def test_rebuilt_holders_are_computed_on_the_cpu_and_moved_to_the_device():
    holder = _reference("wan").rope
    expected = {k: v.clone() for k, v in holder._buffers.items()}
    mb._rebuild_holder(
        holder, torch.device("meta")
    )  # the destination device is only a move: the values come from the CPU build
    assert all(b.device.type == "meta" for b in holder._buffers.values())
    fresh = _reference("wan").rope
    for key, value in expected.items():
        assert _same(value, fresh._buffers[key])


def test_a_rebuilt_holder_names_a_defaulted_argument_it_does_not_keep_once(monkeypatch):
    class Table(nn.Module):
        def __init__(self, dim, theta=10000.0):
            super().__init__()
            self.dim = dim  # ``theta`` is not kept
            self.register_buffer("freqs", torch.arange(dim) * theta, persistent=False)

    seen = []
    monkeypatch.setattr(mb._LOG, "warning", lambda msg, *a: seen.append(msg % a))
    holder = Table(4)
    mb._rebuild_holder(holder, torch.device("cpu"))
    mb._rebuild_holder(holder, torch.device("cpu"))
    assert len(seen) == 1 and "Table" in seen[0] and "theta" in seen[0] and "reset_buffers" in seen[0]


def test_a_holder_with_reset_buffers_is_not_rebuilt_from_constructor_defaults(monkeypatch):
    class Table(nn.Module):
        def __init__(self, dim, theta=10000.0):
            super().__init__()
            self.dim = dim
            self.register_buffer("freqs", torch.zeros(dim), persistent=False)

        def reset_buffers(self):
            self.freqs = torch.full((self.dim,), 7.0)

    seen = []
    monkeypatch.setattr(mb._LOG, "warning", lambda msg, *a: seen.append(msg % a))
    holder = Table(4)
    mb._rebuild_holder(holder, torch.device("cpu"))
    assert holder.freqs.tolist() == [7.0] * 4 and seen == []


def test_the_wan_rope_is_rebuilt_from_its_stock_default_theta_without_a_warning(monkeypatch):
    import inspect

    from diffusers import WanTransformer3DModel
    from diffusers.models.transformers.transformer_wan import WanRotaryPosEmbed

    # the exemption in _STOCK_DEFAULTS is only right while the default stays what the stock transformer passes implicitly
    assert inspect.signature(WanRotaryPosEmbed.__init__).parameters["theta"].default == 10000.0
    # a diffusers release that gives the transformer a theta-like argument would pass a non-default theta to the rope,
    # which a table rebuilt from the default cannot see: this check fails then
    assert not any("theta" in name for name in inspect.signature(WanTransformer3DModel.__init__).parameters)
    assert mb._STOCK_DEFAULTS["WanRotaryPosEmbed"] == ("theta",) and not hasattr(
        _reference("wan").rope, "theta"
    )
    seen = []
    monkeypatch.setattr(mb._LOG, "warning", lambda msg, *a: seen.append(msg % a))
    mb._rebuild_holder(_reference("wan").rope, torch.device("cpu"))
    assert seen == []


def test_materialize_leaves_the_global_cpu_and_cuda_rng_states_alone(monkeypatch):
    calls = []
    for name in ("manual_seed", "manual_seed_all"):
        monkeypatch.setattr(torch.cuda, name, lambda *a, _n=name, **k: calls.append(_n))
    torch.manual_seed(1234)
    before = torch.get_rng_state().clone()
    model = PrimusWanTransformer.load(dict(WAN), torch.float32, meta=True)
    trim_to_stage(model, 1, 2)
    calls.clear()
    mb.materialize(model, "cpu")
    assert torch.equal(torch.get_rng_state(), before)  # the training seed survives the init
    assert calls == []  # no CUDA generator was reseeded
    after = torch.rand(1)
    torch.manual_seed(1234)
    assert torch.equal(after, torch.rand(1))


def test_a_buffer_no_init_rule_wrote_is_caught_instead_of_left_as_garbage():
    class Half(nn.Linear):
        def __init__(self):
            super().__init__(4, 4)
            self.register_buffer("scale", torch.ones(4))  # reset_parameters does not know it

    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.half = Half()

    with pytest.raises(ValueError, match="still unset after its init rule"):
        mb.build_seeded(Holder, 1, "cpu")


def test_a_parameter_free_module_over_parameter_bearing_children_must_define_reset_buffers():
    class Table(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("freqs", torch.arange(4.0))
            self.proj = nn.Linear(2, 2)

    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = Table()

    with pytest.raises(ValueError, match="reset_buffers"):
        mb.build_seeded(Holder, 1, "cpu")


def test_a_hub_id_in_the_local_cache_resolves_like_a_directory_and_a_missing_one_does_not(
    tmp_path, monkeypatch
):
    import huggingface_hub

    ref = _reference("wan")
    ref.save_pretrained(str(tmp_path / "snap"))
    monkeypatch.setattr(
        huggingface_hub,
        "snapshot_download",
        lambda repo, local_files_only=False, **k: (
            str(tmp_path / "snap")
            if repo == "org/cached" and local_files_only
            else (_ for _ in ()).throw(OSError(repo))
        ),
    )
    found = mb.resolve_checkpoint("org/cached", "")
    assert found is not None and found[0].startswith(str(tmp_path / "snap"))
    assert mb.resolve_checkpoint("org/not-cached", "") is None


def test_the_nucleus_block_cost_is_the_same_for_a_local_expert_slice_as_for_the_full_experts():
    full = PrimusNucleusMoEImageTransformer.load(dict(NUCLEUS), torch.float32, meta=True).pp_block_costs()
    sliced = PrimusNucleusMoEImageTransformer.load(
        dict(NUCLEUS), torch.float32, ep_slice=(0, 2), meta=True
    ).pp_block_costs()
    assert full.blocks == sliced.blocks  # one expert's tensor, not numel // (global or local) expert count


def test_a_wrapped_block_is_seeded_under_the_name_of_the_unwrapped_block():
    # the activation-checkpoint wrapper is a module of its own whose name has no trailing dot: its own parameters (a modulation
    # table) must draw from the same generator as in the unwrapped model
    assert mb.clean_name("blocks.0._checkpoint_wrapped_module") == "blocks.0"
    assert mb.clean_name("blocks.0._checkpoint_wrapped_module.attn1.to_q") == "blocks.0.attn1.to_q"
    assert mb.clean_name("_orig_mod.blocks.3._fsdp_wrapped_module") == "blocks.3"
    assert mb.name_seed(7, "blocks.0._checkpoint_wrapped_module") == mb.name_seed(7, "blocks.0")


def test_build_meta_without_pp_is_refused_where_the_stage_build_is_not_validated(fresh_options):
    from primus.backends.diffusion.diffusers import components, options
    from primus.backends.diffusion.diffusers.distributed.pp import validate_pp

    components.load_all()
    options.load({"primus_diffusion_pp": {"build": "meta"}})
    validate_pp(1, "zero3", 1, 1, False, False, 1)
    with pytest.raises(ValueError, match="LoRA"):
        validate_pp(1, "zero3", 1, 1, True, False, 1)
    for sharding in ("ddp", "zero1"):
        with pytest.raises(ValueError, match=f"sharding: {sharding}"):
            validate_pp(1, sharding, 1, 1, False, False, 1)
    with pytest.raises(ValueError, match="tensor parallelism"):
        validate_pp(1, "zero3", 1, 2, False, False, 1)
    with pytest.raises(ValueError, match="context parallelism"):
        validate_pp(1, "zero3", 2, 1, False, False, 1)
    with pytest.raises(ValueError, match="low-precision"):
        validate_pp(1, "zero3", 1, 1, False, True, 1)
    # the default build at pp=1 is not restricted
    options.load({})
    validate_pp(1, "ddp", 1, 1, True, False, 1)


def test_a_partial_checkpoint_snapshot_is_not_a_meta_build_source(tmp_path, monkeypatch):
    ref = _reference("wan")
    ref.save_pretrained(str(tmp_path), max_shard_size=1 << 14)
    shards = sorted(tmp_path.glob("*.safetensors"))
    assert len(shards) > 2 and mb.checkpoint_files(str(tmp_path)) is not None
    shards[-1].unlink()
    assert mb.checkpoint_files(str(tmp_path)) is None
    assert mb.missing_shards(str(tmp_path)) == [shards[-1].name]
    assert mb.resolve_checkpoint(str(tmp_path), "") is None
    cls = type(ref)
    seen = []
    monkeypatch.setattr(mb._LOG, "warning", lambda msg, *a: seen.append(msg % a))
    assert (
        mb.pretrained_on_meta(cls, str(tmp_path), None, torch.float32, "auto") is None
    )  # auto: the caller builds in full
    assert len(seen) == 1 and shards[-1].name in seen[0]  # the fallback names the missing shard
    with pytest.raises(ValueError, match="local safetensors checkpoint directory") as err:
        mb.pretrained_on_meta(cls, str(tmp_path), None, torch.float32, "meta")
    assert shards[-1].name in str(err.value)


def test_two_slice_ranks_log_the_names_of_the_whole_models_moe_layers(fresh_options):
    """The two stages of a 2-stage slice of the token-choice Nucleus model each run the load-balance callback on the gates they
    hold: together they log the names the whole model logs, and no name twice (each stage numbered its layers from 0 before).
    """
    from primus.backends.diffusion.diffusers.distributed import ep_token_choice as tc
    from tests.unit_tests.backends.diffusion.diffusers.distributed.test_ep_token_choice import (
        _load,
    )

    _load(primus_diffusion_moe={"router": "token_choice", "metrics": "detailed"})
    arch = dict(NUCLEUS_ARCH, num_layers=6)  # block 0 is dense: MoE layers 0..4 are blocks 1..5

    def build(rank=None):
        model = PrimusNucleusMoEImageTransformer.load({"arch": arch, "seed": SEED}, torch.float32, meta=True)
        model.to_token_choice(top_k=2, shared_expert=True)
        if rank is not None:
            model = build_virtual_stage(model, 2, 1, rank)
        return mb.materialize(model, "cpu").train()

    def layer_names(model):
        cb = tc.TokenChoiceCallback()
        trainer = SimpleNamespace(engine=SimpleNamespace(module=model), grad_accum=1)
        cb.on_train_begin(trainer)
        cb.on_step_begin(trainer, 1)
        for gate in cb._gates:
            gate(torch.randn(30, gate.weight.shape[1], generator=torch.Generator().manual_seed(1)))
        cb.on_optimizer_step(trainer, 1)
        metrics = {}
        cb.on_step_end(trainer, 1, metrics)
        return sorted(n for n in metrics if n.endswith("/tokens"))

    whole = layer_names(build())
    first, second = layer_names(build(0)), layer_names(build(1))
    assert whole == [f"moe/layer_{i}/tokens" for i in range(5)]
    assert not set(first) & set(second), (first, second)
    assert sorted(first + second) == whole
