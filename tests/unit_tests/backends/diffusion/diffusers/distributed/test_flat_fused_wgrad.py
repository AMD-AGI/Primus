###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
# requires-diffusers

"""``primus_diffusion_parallel.flat_fused_wgrad`` without spawning: the option rules and the setup refusals, the
``MainGradLinear`` swap, the call-site keyword arguments, and the manager on a one-rank gloo group with a fake Primus-Turbo
that has the ``main_grad`` ops (``fixtures/fake_fp6_turbo.py``): the wiring, the hook that drops the placeholder, the
ownership log, the validation before the reduce-scatter, and the refusals that need a built manager. The 2-process runs with
the tiny Flux are in ``test_flat_fused_cpu.py``; the real ops run on a GPU."""

import copy
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

import torch.distributed as dist  # noqa: E402

from primus.backends.diffusion.diffusers import components, options  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ddp,
    flat_buckets,
    flat_wgrad,
)
from primus.backends.diffusion.diffusers.distributed.flat_buckets import (  # noqa: E402
    apply_flat,
    flat_of,
)
from primus.backends.diffusion.diffusers.quantization import (  # noqa: E402
    turbo,
    wgrad_args,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    fake_fp6_turbo as fake,
)

PARALLEL = "primus_diffusion_parallel"


@pytest.fixture(autouse=True)
def _declared(fresh_options):
    components.load_all()
    yield


@pytest.fixture
def turbo_fake(monkeypatch):
    return fake.install(monkeypatch)


def _load(compile_section=None, **parallel):
    sections = {PARALLEL: parallel} if parallel else {}
    if compile_section is not None:
        sections["primus_diffusion_compile"] = compile_section
    options.load(sections)
    options.validate()


def _validate(grad_accum=1, world=2):
    ddp.validate_sharding("zero1_flat", world, 1, 1, False, grad_accum)


# ------------------------------------------------------------------------------------------- option rules
def test_the_key_is_declared_default_off_and_a_boolean():
    _load(sharding="zero1_flat")
    assert flat_buckets.fused_wgrad_from_options() is False
    _load(sharding="zero1_flat", flat_fused_wgrad=True)
    assert flat_buckets.fused_wgrad_from_options() is True
    options.load({PARALLEL: {"sharding": "zero1_flat", "flat_fused_wgrad": "maybe"}})
    with pytest.raises(ValueError, match="flat_fused_wgrad"):
        flat_buckets.fused_wgrad_from_options()


@pytest.mark.parametrize("sharding", [None, "zero3", "zero2", "zero1", "ddp"])
def test_the_key_is_refused_without_zero1_flat(sharding, turbo_fake):
    _load(**({"sharding": sharding} if sharding else {}), flat_fused_wgrad=True)
    with pytest.raises(ValueError, match="flat_fused_wgrad.*zero1_flat"):
        ddp.validate_sharding(ddp.sharding_from_options(), 2, 1, 1, False)


@pytest.mark.parametrize("sharding", [None, "zero3", "zero1"])
def test_the_key_off_is_accepted_with_any_sharding(sharding):
    _load(**({"sharding": sharding} if sharding else {}), flat_fused_wgrad=False)
    ddp.validate_sharding(ddp.sharding_from_options(), 2, 1, 1, False)


def test_zero1_flat_accepts_the_key_with_one_micro_batch_per_step(turbo_fake):
    _load(sharding="zero1_flat", flat_fused_wgrad=True, flat_small_grad_bytes=1048576)
    _validate()
    _validate(grad_accum=1)


def test_gradient_accumulation_is_refused_at_setup(turbo_fake):
    _load(sharding="zero1_flat", flat_fused_wgrad=True)
    with pytest.raises(ValueError, match="gradient accumulation.*gradient_accumulation_steps is 2"):
        _validate(grad_accum=2)
    _load(sharding="zero1_flat")  # key off: accumulation is the bf16 buckets' business, as before
    _validate(grad_accum=2)


def test_the_trainer_passes_the_accumulation_steps_to_the_rules(monkeypatch, turbo_fake):
    from primus.backends.diffusion.diffusers.trainer.trainer import DiffusersTrainer

    _load(sharding="zero1_flat", flat_fused_wgrad=True)
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)
    monkeypatch.setattr(trainer, "_world_size", lambda: 2)
    for steps, ok in ((1, True), (2, False), (None, True)):
        training = {} if steps is None else {"gradient_accumulation_steps": steps}
        args = SimpleNamespace(sections={"parallelism": {}, "training": training})
        if ok:
            trainer._validate_sharding(args)
        else:
            with pytest.raises(ValueError, match="gradient accumulation"):
                trainer._validate_sharding(args)


def test_a_turbo_without_the_main_grad_ops_is_refused_by_signature(monkeypatch):
    fake.install(monkeypatch, wgrad_api=False)
    _load(sharding="zero1_flat", flat_fused_wgrad=True)
    with pytest.raises(ValueError) as err:
        _validate()
    text = str(err.value)
    assert "cannot write weight gradients into main_grad" in text
    assert "ops.gemm_fp6 without fuse_bgrad_accum_pattern, wgrad_overwrite" in text
    assert "ops.mlp_fp6 without" in text and "ops.mlp_proj_fp6" in text and "ops.linear_main_grad" in text
    assert "core.grad_ownership.validate_overwritten" in text  # the old fake has no ownership module either


def test_a_turbo_that_is_not_importable_is_refused(monkeypatch):
    monkeypatch.setitem(sys.modules, "primus_turbo", None)
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch", None)
    monkeypatch.setitem(sys.modules, "primus_turbo.pytorch.ops", None)
    _load(sharding="zero1_flat", flat_fused_wgrad=True)
    with pytest.raises(ValueError, match="Primus-Turbo is not importable"):
        _validate()


@pytest.mark.parametrize("mode", ["reduce-overhead", "max-autotune"])
def test_the_compile_modes_that_capture_cuda_graphs_are_refused(mode, turbo_fake):
    _load(compile_section={"enable": True, "mode": mode}, sharding="zero1_flat", flat_fused_wgrad=True)
    with pytest.raises(ValueError, match=f"mode: {mode} runs the compiled blocks in CUDA graphs"):
        _validate()


@pytest.mark.parametrize("backend", ["aot_eager", "aot_eager_decomp_partition", "cudagraphs"])
def test_a_compile_backend_that_would_run_the_ops_on_a_clone_of_the_buffer_is_refused(backend, turbo_fake):
    _load(compile_section={"enable": True, "backend": backend}, sharding="zero1_flat", flat_fused_wgrad=True)
    with pytest.raises(ValueError, match=f"backend: {backend} functionalizes the ops that write main_grad"):
        _validate()


@pytest.mark.parametrize(
    "section",
    [
        {"enable": True, "mode": "max-autotune-no-cudagraphs"},
        {"enable": True, "mode": "default"},
        {"enable": True},
        {"enable": True, "backend": "inductor"},
        {"enable": True, "backend": "eager"},
        {"enable": False, "backend": "aot_eager"},  # not compiled
        {"enable": False, "mode": "reduce-overhead"},  # not compiled: nothing is captured
    ],
)
def test_the_other_compile_settings_are_accepted(section, turbo_fake):
    _load(compile_section=section, sharding="zero1_flat", flat_fused_wgrad=True)
    _validate()


# ------------------------------------------------------------------------------- the schemas of the fake
TURBO = Path("/turbo/primus_turbo/pytorch")


def _signature(path, name):
    """``[(argument, default source or None)]`` of the top-level function ``name`` in the source file ``path``; the keyword-only
    options (``*, merged_act_pack=False, ...``) follow a ``("*", None)`` entry."""
    import ast

    tree = ast.parse(path.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    args = fn.args.args
    defaults = [None] * (len(args) - len(fn.args.defaults)) + [ast.unparse(d) for d in fn.args.defaults]
    sig = [(a.arg, d) for a, d in zip(args, defaults)]
    if fn.args.kwonlyargs:
        sig.append(("*", None))
        sig += [
            (a.arg, None if d is None else ast.unparse(d))
            for a, d in zip(fn.args.kwonlyargs, fn.args.kw_defaults)
        ]
    return sig


@pytest.mark.skipif(not TURBO.exists(), reason="needs real Primus-Turbo: a source tree mounted at /turbo")
@pytest.mark.parametrize(
    "name, relpath",
    [
        ("gemm_fp6", "ops/gemm_fp6.py"),
        ("mlp_fp6", "ops/mlp_fp6.py"),
        ("mlp_proj_fp6", "ops/mlp_proj_fp6.py"),
        ("linear_main_grad", "ops/linear_main_grad.py"),
    ],
)
def test_the_fake_ops_have_the_signature_of_the_turbo_tree(name, relpath):
    import inspect

    real = _signature(TURBO / relpath, name)
    got = []
    for p in inspect.signature(getattr(fake, name)).parameters.values():
        if p.kind is inspect.Parameter.KEYWORD_ONLY and ("*", None) not in got:
            got.append(("*", None))
        default = None if p.default is inspect.Parameter.empty else repr(p.default).replace("'", '"')
        got.append((p.name, default))
    norm = lambda sig: [(a, None if d is None else d.replace("'", '"')) for a, d in sig]  # noqa: E731
    assert norm(got) == norm(real)


@pytest.mark.skipif(not TURBO.exists(), reason="needs real Primus-Turbo: a source tree mounted at /turbo")
def test_the_fake_ownership_log_has_the_functions_and_the_algorithm_of_the_turbo_module():
    import ast

    src = (TURBO / "core/grad_ownership.py").read_text()
    names = {n.name for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}
    assert {"record_overwrite", "note_skipped", "validate_overwritten", "begin_step", "was_enabled"} <= names
    assert re.search(r"relevant = _skipped\.intersection\(slices\)", src)
    assert re.search(r"_raise_if_unwritten\(relevant - _written\)", src)
    # the log's key is built inline or by a helper, depending on the Turbo tree; either way it is this composition
    assert re.search(
        r"_written\.add\((key|\(main_grad\.data_ptr\(\), main_grad\.numel\(\), main_grad\.dtype\))\)", src
    )
    assert re.search(r"\(main_grad\.data_ptr\(\), main_grad\.numel\(\), main_grad\.dtype\)", src)


# ----------------------------------------------------------------------- call-site keyword arguments
class _M(torch.nn.Linear):
    pass


def _flagged(on=True):
    m = _M(2, 2)
    if on:
        setattr(m, wgrad_args.FUSED_WGRAD_FLAG, True)
    return m


def test_the_call_site_kwargs_are_empty_without_the_flag_and_constant_with_it():
    a, b, c = _flagged(False), _flagged(False), _flagged(False)
    assert wgrad_args.gemm_wgrad_kwargs(a) == {} and wgrad_args.mlp_wgrad_kwargs(a, b) == {}
    assert wgrad_args.mlp_proj_wgrad_kwargs(a, b, c) == {}
    a, b, c = _flagged(), _flagged(), _flagged()
    assert wgrad_args.gemm_wgrad_kwargs(a) == {
        "fuse_bgrad_accum_pattern": "megatron",
        "wgrad_overwrite": True,
    }
    assert wgrad_args.mlp_wgrad_kwargs(a, b) == {
        "fuse_bgrad_accum_pattern": "megatron",
        "wgrad_overwrite": (True, False, True),
        "bgrad_into_main_grad": False,
    }
    assert wgrad_args.mlp_proj_wgrad_kwargs(a, b, c) == {
        "fuse_bgrad_accum_pattern": "megatron",
        "wgrad_overwrite": (True, False, True, True),
        "bgrad_into_main_grad": False,
    }
    # all or none: a site with one unflagged linear is not fused
    assert (
        wgrad_args.mlp_wgrad_kwargs(a, _flagged(False)) == {}
        and wgrad_args.mlp_proj_wgrad_kwargs(a, b, _flagged(False)) == {}
    )


def test_a_fused_weight_is_passed_to_the_op_as_the_parameter_itself_and_converted_only_when_the_dtype_differs():
    """Turbo's ops read ``main_grad`` and ``grad_added_to_main_grad`` from the weight they are given; the compiler traces a same-dtype
    ``.to`` as a new tensor without them, so a fused weight that already has the compute dtype is not passed through ``.to``.
    """
    lin = _M(4, 4).to(torch.bfloat16)
    assert torch.equal(wgrad_args.weight_in(lin, torch.bfloat16), lin.weight)  # unfused: ``weight.to(dtype)``
    setattr(lin, wgrad_args.FUSED_WGRAD_FLAG, True)
    assert wgrad_args.weight_in(lin, torch.bfloat16) is lin.weight
    converted = wgrad_args.weight_in(lin, torch.float32)
    assert converted is not lin.weight and converted.dtype == torch.float32


def test_a_main_grad_linear_is_the_stock_linear_until_it_is_wired():
    torch.manual_seed(0)
    stock = torch.nn.Linear(8, 4).to(torch.bfloat16)
    mine = copy.deepcopy(stock)
    mine.__class__ = turbo.MainGradLinear
    x = torch.randn(3, 8).to(torch.bfloat16).requires_grad_()
    y0, y1 = stock(x), mine(x)
    assert torch.equal(y0, y1)
    g0 = torch.autograd.grad(y0.sum(), [x, stock.weight, stock.bias])
    g1 = torch.autograd.grad(y1.sum(), [x, mine.weight, mine.bias])
    assert all(torch.equal(a, b) for a, b in zip(g0, g1))


# --------------------------------------------------------------------------- the build hook of the swap
def test_the_swap_hook_sits_at_280_between_the_joint_stream_and_the_compile_preparation(turbo_fake):
    from primus.backends.diffusion.diffusers import models
    from primus.backends.diffusion.diffusers.models.flux import main_grad_linear
    from primus.backends.diffusion.diffusers.protocols import extension_points

    models.load_all(strict=True)
    hooks = {h.name: h.order for h in extension_points.model_build_hooks}
    assert hooks["flux_main_grad_linear"] == main_grad_linear.MAIN_GRAD_LINEAR_HOOK_ORDER == 280
    assert hooks["flux_joint_single_stream"] < 280 < hooks["compile_prepare"] < hooks["fsdp"]
    assert sum(1 for h in extension_points.model_build_hooks if h.name == "flux_main_grad_linear") == 1
    assert list(hooks.values()).count(280) == 1
    hook = main_grad_linear.MainGradLinearBuildHook()
    assert hook.applies(None, None) is False  # key off: no hook
    _load(sharding="zero1_flat", flat_fused_wgrad=True)
    assert hook.applies(None, None) is True


def _tiny_flux():
    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )
    from tests.unit_tests.backends.diffusion.diffusers.fixtures import tiny_models as tm

    torch.manual_seed(0)
    return PrimusFluxTransformer(**dict(tm.FLUX_CONFIG, num_layers=2, num_single_layers=3))


def test_the_swap_takes_the_76_kind_of_linears_and_nothing_else(turbo_fake):
    pytest.importorskip("diffusers")
    from primus.backends.diffusion.diffusers.models.flux import main_grad_linear

    model = _tiny_flux()
    before = {n: (m.weight, m.bias) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    swapped = main_grad_linear.modulation_linears(model)
    names = [n for n, _m in swapped]
    # 2 per double block (norm1, norm1_context) and 1 per single block (norm)
    assert len(names) == 2 * 2 + 3
    assert all(
        re.fullmatch(
            r"(transformer_blocks\.\d+\.norm1(_context)?|single_transformer_blocks\.\d+\.norm)\.linear", n
        )
        for n in names
    )
    assert main_grad_linear.swap(model) == len(names)
    now = {n: type(m).__name__ for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    assert {n for n, k in now.items() if k == "MainGradLinear"} == set(names)
    assert all(k == "Linear" for n, k in now.items() if n not in names)
    for n, m in model.named_modules():  # parameters, names and state_dict keys are untouched
        if isinstance(m, torch.nn.Linear):
            assert m.weight is before[n][0] and m.bias is before[n][1]
    assert main_grad_linear.swap(model) == 0  # idempotent: a MainGradLinear is no longer a stock linear


def test_a_modulation_linear_that_another_hook_already_converted_is_not_swapped(turbo_fake):
    pytest.importorskip("diffusers")
    from primus.backends.diffusion.diffusers.models.flux import main_grad_linear

    model = _tiny_flux()
    model.transformer_blocks[0].norm1.linear.__class__ = turbo.Float6Linear
    names = [n for n, _m in main_grad_linear.modulation_linears(model)]
    assert "transformer_blocks.0.norm1.linear" not in names and len(names) == 2 * 2 + 3 - 1


# ----------------------------------------------------------------------------- the manager, one rank
class _Block(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lin = turbo.Float6Linear(dim, dim)  # the MXFP6 linear: gemm_fp6
        self.mod = turbo.MainGradLinear(dim, dim)  # the adaLN modulation linear: linear_main_grad

    def forward(self, x):
        return self.lin(x) + self.mod(x)


class _Net(torch.nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.embed = torch.nn.Linear(4, dim)  # plain: not fused
        self.blocks = torch.nn.ModuleList(_Block(dim) for _ in range(3))
        self.head = torch.nn.Linear(dim, 2)  # plain: not fused

    def fsdp_wrap_units(self):
        return list(self.blocks)

    no_head_bias = (
        False  #: the head's bias takes no part: its bucket is one gradient short when the backward ends
    )

    def forward(self, x):
        x = self.embed(x)
        for block in self.blocks:
            x = torch.relu(block(x))
        if self.no_head_bias:
            return torch.nn.functional.linear(x, self.head.weight)
        return self.head(x)


@pytest.fixture(scope="module")
def group():
    if dist.is_initialized():  # left by another module: tear it down, so these tests never skip
        dist.destroy_process_group()
    dist.init_process_group("gloo", rank=0, world_size=1, store=dist.HashStore())
    yield dist.group.WORLD
    dist.destroy_process_group()


def _build(group, fused, net=None, bucket_mb=0.0003):
    torch.manual_seed(0)
    net = net if net is not None else _Net()
    pmesh = SimpleNamespace(dp_group=group, dp_rank=0, dp_size=1)
    apply_flat(net, pmesh, bucket_mb=bucket_mb, fused_wgrad=fused)
    return net, flat_of(net)


def _x(n=8, seed=1):
    return torch.randn(n, 4, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


def _step(net, flat, x):
    flat.zero_grad()
    net(x).float().square().mean().backward()
    flat.finish_grad_sync()


def test_the_wiring_gives_every_fused_weight_its_view_as_main_grad_and_marks_nothing_else(group, turbo_fake):
    net, flat = _build(group, True)
    assert flat.fused_wgrad and f"{6} of the {len(flat.params)} gradients" in flat.describe()
    fused = {i.name for i in flat.params if i.fused}
    assert fused == {f"blocks.{u}.{k}.weight" for u in range(3) for k in ("lin", "mod")}
    for info in flat.params:
        if info.fused:
            p = info.param
            assert p.main_grad is info.view and p.grad_added_to_main_grad is True
            assert p.main_grad.dtype == torch.bfloat16 and p.main_grad.is_contiguous()
            assert p.main_grad.shape == p.shape
            buf = flat.buckets[info.bucket].grad_buf
            assert p.main_grad.data_ptr() == buf.data_ptr() + info.offset * 2 and info.offset % 64 == 0
        else:
            assert not hasattr(info.param, "main_grad") and not hasattr(info.param, "grad_added_to_main_grad")
    flags = {n: getattr(m, wgrad_args.FUSED_WGRAD_FLAG, False) for n, m in net.named_modules()}
    assert {n for n, f in flags.items() if f} == {f"blocks.{u}.{k}" for u in range(3) for k in ("lin", "mod")}


def test_with_the_key_off_nothing_is_wired(group, turbo_fake):
    net, flat = _build(group, False)
    assert not flat.fused_wgrad and not any(i.fused for i in flat.params)
    assert not any(hasattr(i.param, "main_grad") for i in flat.params)
    assert not any(getattr(m, wgrad_args.FUSED_WGRAD_FLAG, False) for m in net.modules())
    assert "flat_fused_wgrad" not in flat.describe()


def test_the_key_defaults_from_the_options(group, turbo_fake):
    _load(sharding="zero1_flat", flat_fused_wgrad=True)
    net, flat = _build(group, None)
    assert flat.fused_wgrad
    _load(sharding="zero1_flat")
    net, flat = _build(group, None)
    assert not flat.fused_wgrad


def test_the_buckets_equal_the_copy_in_path_bit_for_bit_and_the_hook_copies_nothing(
    group, turbo_fake, monkeypatch
):
    x = _x()
    ref_net, ref = _build(group, False)
    _step(ref_net, ref, x)
    ref_bufs = [b.grad_buf.clone() for b in ref.buckets]
    ref_grads = ref.full_grads()

    fake.reset()
    net, flat = _build(group, True)
    writes = []
    real_copy = torch.Tensor.copy_

    def spy(self, src, *a, **kw):
        if not fake.IN_OP[0] and any(
            b.grad_buf.data_ptr() <= self.data_ptr() < b.grad_buf.data_ptr() + b.grad_buf.numel() * 2
            for b in flat.buckets
        ):
            writes.append(self.data_ptr())
        return real_copy(self, src, *a, **kw)

    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "copy_", spy)
        _step(net, flat, x)
    for a, b in zip(ref_bufs, flat.buckets):
        assert torch.equal(a, b.grad_buf)
    got = flat.full_grads()
    assert all(torch.equal(ref_grads[n], got[n]) for n in ref_grads)
    # only the plain linears' parameters (embed, head: weights and biases) and the biases of the fused linears are copied
    unfused = {i.view.data_ptr() for i in flat.params if not i.fused}
    assert set(writes) == unfused and len(writes) == len(unfused) == len(flat.params) - 6
    assert fake.STORES == [6, 0]  # one store per fused weight, no add
    assert all(i.param.grad is None for i in flat.params)  # the placeholders were dropped


def test_a_fused_weight_under_the_small_gradient_threshold_is_not_held_and_the_buffers_stay_bit_equal(
    group, turbo_fake, monkeypatch
):
    """The recipe has ``flat_small_grad_bytes`` at 1 MiB next to the key: a fused weight is dropped by the hook whatever its size, so it
    never enters a held list (where its placeholder would be copied over the op's store); the unfused small gradients are held as before.
    """
    _load(sharding="zero1_flat", flat_small_grad_bytes=1 << 20)
    x = _x()
    ref_net, ref = _build(group, False)
    assert all(i.small for i in ref.params)
    _step(ref_net, ref, x)
    ref_bufs = [b.grad_buf.clone() for b in ref.buckets]

    net, flat = _build(group, True)
    assert all(i.small for i in flat.params) and any(i.fused for i in flat.params)
    held = []
    real_flush = flat_buckets.FlatDataParallel._flush_held

    def spy(bucket):
        held.extend(v.data_ptr() for v in list(bucket.copy_dst) + list(bucket.add_dst))
        return real_flush(bucket)

    with monkeypatch.context() as m:
        m.setattr(flat_buckets.FlatDataParallel, "_flush_held", staticmethod(spy))
        _step(net, flat, x)
    fused_views = {i.view.data_ptr() for i in flat.params if i.fused}
    assert held and not (set(held) & fused_views)
    assert set(held) == {i.view.data_ptr() for i in flat.params if not i.fused}
    assert all(torch.equal(a, b.grad_buf) for a, b in zip(ref_bufs, flat.buckets))


def test_a_bucket_short_of_a_gradient_is_flushed_and_validated_when_finish_grad_sync_launches_it(
    group, turbo_fake
):
    """One bucket holds every parameter; the head's bias gets no gradient, so the bucket is never complete in the
    backward. ``finish_grad_sync`` launches it: the held small gradients of the unfused parameters and of the fused
    linears' biases are copied in then, and the fused views are validated before the reduce-scatter (all six stored).
    """
    _load(sharding="zero1_flat", flat_small_grad_bytes=1 << 20)
    x = _x()

    def step(fused):
        net, flat = _build(group, fused, bucket_mb=0.1)
        assert len(flat.buckets) == 1 and all(i.small for i in flat.params)
        net.no_head_bias = True
        flat.zero_grad()
        net(x).float().square().mean().backward()
        return net, flat

    ref_net, ref = step(False)
    ref.finish_grad_sync()
    net, flat = step(True)
    bucket = flat.buckets[0]
    assert bucket.copy_src and flat.stats["rs"] == 0  # held, not launched: the head's bias never arrived
    flat.finish_grad_sync()
    assert flat.stats["rs"] == 1 and not bucket.copy_src
    assert torch.equal(ref.buckets[0].grad_buf, bucket.grad_buf)
    held = [i for i in flat.params if not i.fused and i.name != "head.bias"]
    assert held and all(bucket.grad_buf[i.offset : i.offset + i.numel].abs().sum() > 0 for i in held)
    head_bias = next(i for i in flat.params if i.name == "head.bias")
    assert not bucket.grad_buf[head_bias.offset : head_bias.offset + head_bias.numel].any()


def test_a_second_step_overwrites_the_first_one_without_clearing_the_buffer(group, turbo_fake):
    net, flat = _build(group, True)
    _step(net, flat, _x(seed=1))
    first = [b.grad_buf.clone() for b in flat.buckets]
    _step(net, flat, _x(seed=2))
    second = [b.grad_buf.clone() for b in flat.buckets]
    ref_net, ref = _build(group, False)
    _step(ref_net, ref, _x(seed=2))
    assert any(not torch.equal(a, b) for a, b in zip(first, second))
    assert all(torch.equal(a, b.grad_buf) for a, b in zip(second, ref.buckets))  # not step 1 + step 2


def test_zero_grad_tells_the_ownership_log_which_views_to_expect_and_the_ops_report_them(group, turbo_fake):
    net, flat = _build(group, True)
    slices = {(i.view.data_ptr(), i.view.numel(), i.view.dtype) for i in flat.params if i.fused}
    assert len(slices) == 6 and flat._fused_all == frozenset(slices)
    flat.zero_grad()
    assert fake._skipped == slices and not fake._written
    net(_x()).float().square().mean().backward()
    assert fake._written == slices
    flat.finish_grad_sync()
    flat.zero_grad()  # the next step: the log is rotated and expects the views again
    assert fake._skipped == slices and not fake._written


def test_a_store_that_does_not_happen_raises_before_the_reduce_scatter(group, turbo_fake):
    net, flat = _build(group, True)
    victim = next(i for i in flat.params if i.fused and i.name.startswith("blocks.1.lin"))
    fake.SKIP_PTRS.add(victim.view.data_ptr())
    flat.zero_grad()
    with pytest.raises(RuntimeError, match="no overwrite arrived"):
        net(_x()).float().square().mean().backward()
    # backward order: buckets 0 (the last block) and 1 ... the victim's bucket never launched
    assert flat.stats["rs"] < len(flat.buckets) and flat.buckets[victim.bucket].rs_work is None
    flat.zero_grad()
    fake.SKIP_PTRS.clear()
    rs = flat.stats["rs"]
    _step(net, flat, _x())  # the next step is healthy again
    assert flat.stats["rs"] - rs == len(flat.buckets)


def test_a_fused_weight_whose_op_did_not_run_is_caught_by_the_validation(group, turbo_fake):
    """A call the fused op does not serve (here: fewer tokens than ``min_tokens``, which ``Float6Linear`` sends to
    ``F.linear``) hands autograd a real gradient. The hook drops it; the validation raises instead of reducing stale values.
    """
    net, flat = _build(group, True)
    flat.zero_grad()
    one_token = _x(n=1)
    with pytest.raises(RuntimeError, match="no overwrite arrived"):
        net(one_token).float().square().mean().backward()


def test_no_sync_is_refused_with_the_key_on_and_a_no_sync_gradient_in_the_hook_raises(group, turbo_fake):
    net, flat = _build(group, True)
    with pytest.raises(RuntimeError, match="no_sync"):
        with flat.no_sync():
            pass
    flat._sync = False  # what a no_sync context would have set
    flat.zero_grad()
    with pytest.raises(RuntimeError, match="no_sync micro-batch"):
        net(_x()).float().square().mean().backward()
    flat._sync = True
    flat.zero_grad()
    with _build(group, False)[1].no_sync():  # key off: still accepted
        pass


def test_a_backward_captured_in_a_cuda_graph_is_refused(group, turbo_fake, monkeypatch):
    net, flat = _build(group, True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    flat.zero_grad()
    with pytest.raises(RuntimeError, match="captured in a CUDA graph"):
        net(_x()).float().square().mean().backward()


def test_the_capture_check_runs_once_per_step_not_once_per_weight(group, turbo_fake, monkeypatch):
    net, flat = _build(group, True)
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: calls.append(1) or False)
    _step(net, flat, _x())
    _step(net, flat, _x())
    assert len(calls) == 2


# ---------------------------------------------------------------------------- refusals of the wiring
def test_a_parameter_reachable_from_two_modules_is_refused(group, turbo_fake):
    net = _Net()
    net.blocks[1].lin.weight = net.blocks[0].lin.weight  # tied: one Parameter, two owners
    with pytest.raises(ValueError, match="reachable from two modules"):
        _build(group, True, net)


def test_a_module_registered_twice_is_refused(group, turbo_fake):
    net = _Net()
    net.blocks = torch.nn.ModuleList([net.blocks[0], net.blocks[0], net.blocks[2]])
    with pytest.raises(ValueError, match="reachable from two modules"):
        _build(group, True, net)


def test_a_site_whose_weight_is_not_a_trainable_flat_parameter_is_refused(group, turbo_fake):
    net = _Net()
    net.blocks[1].lin.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="blocks.1.lin.weight is not a trainable flat parameter"):
        _build(group, True, net)


def test_a_model_with_no_site_is_refused(group, turbo_fake):
    net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Linear(8, 2))
    net.fsdp_wrap_units = lambda: [net[0], net[1]]
    with pytest.raises(ValueError, match="no weight Turbo can write into main_grad"):
        _build(group, True, net)


def test_a_turbo_without_the_ops_is_refused_when_the_manager_is_built(group, monkeypatch):
    fake.install(monkeypatch, wgrad_api=False)
    with pytest.raises(ValueError, match="cannot write weight gradients into main_grad"):
        _build(group, True)


def _turbo_whose_linear_act_fp6_lacks(monkeypatch, *absent):
    """The fake Primus-Turbo with the ``main_grad`` ops whose ``linear_act_fp6`` has no ``absent`` arguments (an older
    Turbo: the other ops are complete)."""
    import inspect

    fake.install(monkeypatch)

    def older(*args, **kwargs):
        raise AssertionError("not called")

    full = inspect.signature(fake.linear_act_fp6)
    older.__signature__ = full.replace(parameters=[p for n, p in full.parameters.items() if n not in absent])
    monkeypatch.setattr(sys.modules["primus_turbo.pytorch.ops"], "linear_act_fp6", older)


@pytest.mark.parametrize(
    "absent", [("wgrad_overwrite",), ("fuse_bgrad_accum_pattern", "bgrad_into_main_grad")]
)
def test_a_linear_act_fp6_without_the_main_grad_arguments_is_refused_with_fused_linear1(monkeypatch, absent):
    _turbo_whose_linear_act_fp6_lacks(monkeypatch, *absent)
    options.load(
        {
            PARALLEL: {"sharding": "zero1_flat", "flat_fused_wgrad": True},
            "primus_diffusion_flux": {"fused_linear1": True},
        }
    )
    options.validate()
    with pytest.raises(ValueError, match="cannot write weight gradients into main_grad") as err:
        _validate()
    text = str(err.value)
    assert f"ops.linear_act_fp6 without {', '.join(absent)}" in text
    assert (
        "ops.gemm_fp6 without" not in text
    )  # the ops of the other keys are complete: only this one is named


def test_the_linear_act_fp6_probe_is_skipped_with_fused_linear1_off_and_passes_with_it_on_and_a_full_turbo(
    monkeypatch,
):
    _turbo_whose_linear_act_fp6_lacks(monkeypatch, "wgrad_overwrite")
    _load(sharding="zero1_flat", flat_fused_wgrad=True)  # fused_linear1 off: linear_act_fp6 is not probed
    flat_wgrad.check_turbo()
    fake.install(monkeypatch)  # a full Turbo with the key on
    options.reset_for_tests()
    options.load(
        {
            PARALLEL: {"sharding": "zero1_flat", "flat_fused_wgrad": True},
            "primus_diffusion_flux": {"fused_linear1": True},
        }
    )
    options.validate()
    flat_wgrad.check_turbo()


def test_an_unaligned_view_is_refused(group, turbo_fake, monkeypatch):
    monkeypatch.setattr(
        flat_wgrad, "PARAM_ALIGN", 128
    )  # the wiring needs more alignment than the planner gave
    with pytest.raises(ValueError, match="is not aligned"):
        _build(group, True)


def test_the_fused_flags_do_not_change_what_a_second_manager_sees(group, turbo_fake):
    """Two managers on two copies of the model do not share ownership state: ``mark_fused`` is per manager."""
    net_a, flat_a = _build(group, True)
    net_b, flat_b = _build(group, False)
    assert flat_a.fused_wgrad and not flat_b.fused_wgrad
    assert flat_a._fused_all and not flat_b._fused_all
    assert flat_b._fused_by_bucket == {}
