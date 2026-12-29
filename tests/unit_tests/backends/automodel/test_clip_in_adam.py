###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Unit tests for folding the gradient-clip scale into the fused AdamW step (``primus_train.clip_in_adam``).

WHY THIS TEST EXISTS:
  The fold moves the clip multiply into the optimizer kernel (``g / grad_scale`` instead of ``g * coef``), so it must
  (1) return the same total norm, (2) leave the parameters within fp32 rounding of the usual path whether or not the
  clip is active, (3) never lose the clip: any optimizer other than one fused torch AdamW owning every clipped
  parameter (another torch optimizer, a plain Optimizer subclass, two optimizers, an optimizer outside torch.optim,
  a switch to one of those, or a clip made without the caller stating which optimizers it steps) gets the usual clip,
  bit for bit, (4) treat a non-finite norm as torch does, and (5) never leave ``grad_scale`` set after the step.
  Primus's ``TritonFusedAdamW`` takes the coefficient as ``clip_coef`` and multiplies, so its fold must match the usual
  clip bit for bit; and with ``primus_train.fast_grad_clip`` on as well, a folded clip skips its multiply while a clip
  that is not folded is applied by it.

Uses torch's fused AdamW on CPU (skipped where torch has none), ``TritonFusedAdamW`` on CPU (every tensor then takes
its torch fallback, so the clip goes through its multiply rather than the kernels; skipped without Triton), a stand-in
for AutoModel's ``_clip_grad_norm_impl`` and a stand-in for the diffusion recipe, whose loop clips and then steps
``self.optimizer``; one case needs a GPU.
"""

import types

import pytest

torch = pytest.importorskip("torch")

from primus.backends.automodel.training import clip_in_adam  # noqa: E402

STEPS = 3


def _impl(parameters, max_norm, **_):
    """Same shape as AutoModel's _clip_grad_norm_impl: total norm, then clip_grads_with_norm_ per group."""
    parameters = list(parameters)
    grads = [p.grad for p in parameters if p.grad is not None]
    total = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
    half = len(parameters) // 2  # two "sharding groups", as AutoModel calls it once per group
    torch.nn.utils.clip_grads_with_norm_(parameters[:half], max_norm, total, True)
    torch.nn.utils.clip_grads_with_norm_(parameters[half:], max_norm, total, True)
    return total


class _Recipe:
    """Stand-in for TrainDiffusionRecipe: its loop clips, then steps exactly ``self.optimizer``."""

    def __init__(self, optimizer, body):
        self.optimizer = optimizer
        self.body = body

    def run_train_validation_loop(self):
        return self.body(self)


def _install(utils):
    return clip_in_adam.install(utils_module=utils, recipe_cls=_Recipe)


@pytest.fixture(autouse=True)
def _enabled(set_option):
    """The fold reads the setting at every clip, as the patch's condition does at install."""
    set_option("primus_train.clip_in_adam", True)


@pytest.fixture(autouse=True)
def _uninstall():
    clip_in_adam.uninstall()
    yield
    clip_in_adam.uninstall()


def _has_cpu_fused_adamw():
    try:
        torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], fused=True)
    except (RuntimeError, ValueError, TypeError):
        return False
    return True


needs_fused = pytest.mark.skipif(not _has_cpu_fused_adamw(), reason="this torch has no CPU fused AdamW")


def _params(dtype=torch.float32):
    torch.manual_seed(0)
    return [torch.nn.Parameter(torch.randn(16, 8).to(dtype)) for _ in range(4)]


def _set_grads(params, step, scale, special=None):
    gen = torch.Generator().manual_seed(100 + step)
    for p in params:
        p.grad = (torch.randn(p.shape, generator=gen) * scale).to(p.dtype)
    if special is not None:
        params[1].grad[0, 0] = special


def _train(
    make_optimizers,
    fold,
    scale=10.0,
    special_at=None,
    special=None,
    observe=None,
    dtype=torch.float32,
    switch_at=None,
    make_after=None,
    folds=None,
):
    """``STEPS`` clip + step iterations of the stand-in recipe's loop; from ``switch_at`` on the recipe steps
    ``make_after(params)`` instead. Returns the norms and the final parameters. ``folds``, a list, gets one entry per
    step of a torch optimizer: whether that step took the clip (its ``grad_scale`` or ``clip_coef`` was set), so a
    match with the usual clip cannot come from a fold that never happened."""
    params = _params(dtype)
    utils = types.SimpleNamespace(_clip_grad_norm_impl=_impl)
    if fold:
        assert _install(utils)
    norms = []

    def took_the_clip(optimizer, args, kwargs):  # per-optimizer pre-hooks run after the global ones
        folds.append(any(getattr(optimizer, name, None) is not None for name in ("grad_scale", "clip_coef")))

    def body(recipe):
        for step in range(STEPS):
            if step == switch_at:
                recipe.optimizer = make_after(params)
            _set_grads(params, step, scale, special if step == special_at else None)
            raw = [p.grad.clone() for p in params]
            norms.append(utils._clip_grad_norm_impl(params, 1.0))
            if observe is not None:
                observe(step, params, raw)
            for opt in recipe.optimizer:
                spy = opt.register_step_pre_hook(took_the_clip) if folds is not None else None
                opt.step()
                if spy is not None:
                    spy.remove()
                assert getattr(opt, "grad_scale", None) is None
                assert getattr(opt, "clip_coef", None) is None

    try:
        _Recipe(make_optimizers(params), body).run_train_validation_loop()
    finally:
        clip_in_adam.uninstall()
    return norms, [p.detach().clone() for p in params]


def _fused_adamw(params):
    return [torch.optim.AdamW(params, lr=1e-2, weight_decay=0.01, fused=True)]


class PlainSGD(torch.optim.Optimizer):
    """A plain Optimizer subclass with its own step."""

    def __init__(self, params, lr=0.1):
        super().__init__(params, dict(lr=lr))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    p.add_(p.grad, alpha=-group["lr"])


class NotATorchOptimizer:
    """An optimizer outside torch.optim: the global step hooks never see its step."""

    def __init__(self, params, lr=0.1):
        self.params = list(params)
        self.lr = lr

    @torch.no_grad()
    def step(self):
        for p in self.params:
            p.add_(p.grad, alpha=-self.lr)


OTHER_OPTIMIZERS = {
    "adam": lambda params: [torch.optim.Adam(params, lr=1e-2)],
    "adamw_unfused": lambda params: [torch.optim.AdamW(params, lr=1e-2, fused=False)],
    "plain_subclass": lambda params: [PlainSGD(params)],
    "outside_torch": lambda params: [NotATorchOptimizer(params)],
    "two_adamw": lambda params: [
        torch.optim.AdamW(params[:2], lr=1e-2),
        torch.optim.AdamW(params[2:], lr=1e-2),
    ],
}


@pytest.mark.parametrize("name", sorted(OTHER_OPTIMIZERS))
def test_every_other_optimizer_gets_the_usual_clip_bit_for_bit(name):
    make = OTHER_OPTIMIZERS[name]
    norms_a, a = _train(make, fold=False)
    norms_b, b = _train(make, fold=True)
    for x, y in zip(norms_a, norms_b):
        assert torch.equal(x, y)
    for x, y in zip(a, b):
        assert torch.equal(x, y), name


@needs_fused
def test_two_fused_adamw_get_the_usual_clip_bit_for_bit():
    def make(params):
        return [
            torch.optim.AdamW(params[:2], lr=1e-2, fused=True),
            torch.optim.AdamW(params[2:], lr=1e-2, fused=True),
        ]

    _, a = _train(make, fold=False)
    _, b = _train(make, fold=True)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


@needs_fused
@pytest.mark.parametrize("scale", [10.0, 0.01])  # clip active / inactive
def test_fused_fold_matches_the_usual_multiply_within_fp32_rounding(scale):
    norms_a, a = _train(_fused_adamw, fold=False, scale=scale)
    folds = []
    norms_b, b = _train(_fused_adamw, fold=True, scale=scale, folds=folds)
    assert folds == [True] * STEPS
    for x, y in zip(norms_a, norms_b):
        assert torch.equal(x, y)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=0, atol=1e-6)


@needs_fused
def test_the_fold_defers_the_multiply_from_the_first_step_on(caplog):
    """The recipe's loop states which optimizer it steps, so every clip call leaves the gradients raw; the first fold
    is reported once."""
    seen = {}

    def observe(step, params, raw):
        seen[step] = all(torch.equal(p.grad, r) for p, r in zip(params, raw))

    folds = []
    with caplog.at_level("INFO", logger=clip_in_adam.logger.name):
        _train(_fused_adamw, fold=True, observe=observe, folds=folds)
    assert seen == {step: True for step in range(STEPS)}
    assert folds == [True] * STEPS
    folded = [r.getMessage() for r in caplog.records if "first gradient clip folded" in r.getMessage()]
    assert len(folded) == 1 and "AdamW.grad_scale" in folded[0]


@needs_fused
@pytest.mark.parametrize("after", ["outside_torch", "adam", "two_adamw"])
def test_switching_from_fused_adamw_to_another_optimizer_keeps_the_clip(after):
    """The fold follows the optimizers the loop steps now, not the ones it stepped before: after a switch away from
    the fused AdamW, the next clip is applied right after the call, including for an optimizer whose step the global
    hooks never see."""
    seen = {}

    def observe(step, params, raw):
        seen[step] = all(torch.equal(p.grad, r) for p, r in zip(params, raw))

    make_after = OTHER_OPTIMIZERS[after]
    _, a = _train(_fused_adamw, fold=False, switch_at=2, make_after=make_after)
    _, b = _train(_fused_adamw, fold=True, switch_at=2, make_after=make_after, observe=observe)
    assert seen == {0: True, 1: True, 2: False}
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=0, atol=1e-6)


@needs_fused
def test_a_clip_without_a_statement_of_the_optimizers_is_applied_right_away():
    """Outside the recipe's loop (another caller, another recipe) nothing says which optimizer steps next, so even
    with one fused AdamW around the clip is the usual one."""
    params = _params()
    opt = _fused_adamw(params)[0]
    utils = types.SimpleNamespace(_clip_grad_norm_impl=_impl)
    assert _install(utils)
    for step in range(2):
        _set_grads(params, step, 10.0)
        raw = [p.grad.clone() for p in params]
        total = utils._clip_grad_norm_impl(params, 1.0)
        assert clip_in_adam._state["pending"] is None
        coef = torch.clamp(1.0 / (total + 1e-6), max=1.0)
        for p, r in zip(params, raw):
            torch.testing.assert_close(p.grad, r * coef)
        opt.step()


@pytest.mark.parametrize("name", ["adam", "plain_subclass", "outside_torch"])
def test_other_optimizers_see_clipped_gradients_right_after_the_clip_call(name):
    seen = {}

    def observe(step, params, raw):
        seen[step] = all(torch.equal(p.grad, r) for p, r in zip(params, raw))

    _train(OTHER_OPTIMIZERS[name], fold=True, observe=observe)
    assert not any(seen.values())


@needs_fused
@pytest.mark.parametrize("special", [float("inf"), float("nan")])
def test_a_non_finite_norm_behaves_as_torchs_clip(special):
    """The non-finite gradient arrives on a folded step (the second)."""
    norms_a, a = _train(_fused_adamw, fold=False, special_at=1, special=special)
    folds = []
    norms_b, b = _train(_fused_adamw, fold=True, special_at=1, special=special, folds=folds)
    assert folds == [True] * STEPS
    assert not torch.isfinite(norms_a[1])
    torch.testing.assert_close(norms_a[1], norms_b[1], equal_nan=True)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=0, atol=1e-6, equal_nan=True)


@needs_fused
def test_a_clip_no_step_consumed_is_dropped_at_the_next_clip_call():
    """A skipped step leaves a clip pending; the next clip call replaces it with its own coefficient."""
    params = _params()
    opt = _fused_adamw(params)[0]
    utils = types.SimpleNamespace(_clip_grad_norm_impl=_impl)
    assert _install(utils)
    with clip_in_adam.steps_after_clip(lambda: [opt]):
        _set_grads(params, 0, 10.0)
        utils._clip_grad_norm_impl(params, 1.0)  # pending, and the step is skipped
        stale = clip_in_adam._state["pending"]["coef"]
        _set_grads(params, 1, 10.0)
        raw = [p.grad.clone() for p in params]
        total = utils._clip_grad_norm_impl(params, 1.0)
        fresh = torch.clamp(1.0 / (total + 1e-6), max=1.0)
        assert torch.equal(clip_in_adam._state["pending"]["coef"], fresh)
        assert not torch.equal(fresh, stale)
        for p, r in zip(params, raw):  # the stale clip was not applied
            assert torch.equal(p.grad, r)
        opt.step()
    assert clip_in_adam._state["pending"] is None


def test_install_is_idempotent_and_uninstall_restores_the_loop():
    utils = types.SimpleNamespace(_clip_grad_norm_impl=_impl)
    loop = _Recipe.run_train_validation_loop
    assert _install(utils)
    assert _Recipe.run_train_validation_loop is not loop
    assert not _install(utils)
    clip_in_adam.uninstall()
    assert utils._clip_grad_norm_impl is _impl
    assert _Recipe.run_train_validation_loop is loop


@pytest.fixture
def fast_grad_clip(set_option, monkeypatch):
    """``primus_train.fast_grad_clip`` on and installed, its fused multiply counted; torch's binding restored after."""
    from primus.backends.automodel.training import grad_clip

    calls = []
    fused = grad_clip.clip_grads_with_norm_

    def counted(*args):
        calls.append(1)
        return fused(*args)

    monkeypatch.setattr(torch.nn.utils, grad_clip._INSTALLED_FLAG, False, raising=False)
    monkeypatch.setattr(torch.nn.utils, "clip_grads_with_norm_", torch.nn.utils.clip_grads_with_norm_)
    monkeypatch.setattr(grad_clip, "clip_grads_with_norm_", counted)
    set_option("primus_train.fast_grad_clip", True)
    assert grad_clip.install()
    return calls


def test_installs_beside_fast_grad_clip(fast_grad_clip, caplog):
    utils = types.SimpleNamespace(_clip_grad_norm_impl=_impl)
    with caplog.at_level("INFO", logger=clip_in_adam.logger.name):
        assert _install(utils)
    assert utils._clip_grad_norm_impl is not _impl
    assert any("fast_grad_clip's multiply" in r.getMessage() for r in caplog.records)


@needs_fused
def test_a_folded_clip_skips_fast_grad_clips_multiply(fast_grad_clip):
    seen = {}

    def observe(step, params, raw):
        seen[step] = all(torch.equal(p.grad, r) for p, r in zip(params, raw))

    _, a = _train(_fused_adamw, fold=False)
    assert len(fast_grad_clip) == 2 * STEPS  # one call per sharding group of the stand-in
    folds = []
    _, b = _train(_fused_adamw, fold=True, observe=observe, folds=folds)
    assert folds == [True] * STEPS
    assert len(fast_grad_clip) == 2 * STEPS
    assert seen == {step: True for step in range(STEPS)}
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=0, atol=1e-6)


@pytest.mark.parametrize("name", ["adam", "outside_torch"])
def test_a_clip_that_is_not_folded_is_applied_by_fast_grad_clip(fast_grad_clip, name):
    _, a = _train(OTHER_OPTIMIZERS[name], fold=False)
    _, b = _train(OTHER_OPTIMIZERS[name], fold=True)
    assert len(fast_grad_clip) == 2 * 2 * STEPS
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_a_clip_that_is_not_folded_is_logged_once_per_reason(caplog):
    with caplog.at_level("WARNING", logger=clip_in_adam.logger.name):
        _train(OTHER_OPTIMIZERS["adam"], fold=True)
        _train(OTHER_OPTIMIZERS["two_adamw"], fold=True)
    messages = [r.getMessage() for r in caplog.records if "applied the usual way" in r.getMessage()]
    assert len(messages) == 2
    assert "Adam is not a fused torch AdamW" in messages[0] and "2 optimizers" in messages[1]


class TestPatchCondition:
    def _enabled(self):
        import importlib

        return importlib.import_module("primus.backends.automodel.patches.clip_in_adam_patches")._enabled

    def test_off_by_default(self, set_option):
        set_option("primus_train.clip_in_adam", None)  # the module's autouse fixture turns it on
        assert self._enabled()(None) is False

    def test_on_for_any_model(self, set_option):
        set_option("primus_train.clip_in_adam", True)
        assert self._enabled()(None) is True


@needs_fused
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_low_precision_gradients_get_the_usual_clip_bit_for_bit(dtype):
    """The usual clip rounds ``g * c`` to the gradient's dtype before Adam reads it; the fold would not."""
    try:
        torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2, dtype=dtype))], fused=True).step()
    except (RuntimeError, ValueError, TypeError):
        pytest.skip(f"this torch has no CPU fused AdamW for {dtype}")
    _, a = _train(_fused_adamw, fold=False, dtype=dtype)
    _, b = _train(_fused_adamw, fold=True, dtype=dtype)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


@needs_fused
def test_an_optimizer_that_also_owns_unclipped_gradients_gets_the_usual_clip_bit_for_bit():
    """``grad_scale`` applies to every gradient the optimizer owns, so a gradient outside the clip must not be scaled."""
    extras = []

    def make(params):
        extra = torch.nn.Parameter(torch.ones(4))
        extra.grad = torch.full((4,), 10.0)
        extras.append(extra)
        return [torch.optim.AdamW([*params, extra], lr=1e-2, fused=True)]

    _, a = _train(make, fold=False)
    _, b = _train(make, fold=True)
    for x, y in zip(a, b):
        assert torch.equal(x, y)
    assert torch.equal(extras[0], extras[1])


def test_the_fold_needs_fp32_gradients_and_exactly_the_clipped_parameters():
    params = _params()
    for p in params:
        p.grad = torch.zeros_like(p)
    opt = torch.optim.AdamW(params, lr=1e-2)
    assert clip_in_adam._fp32_grads(params)
    assert clip_in_adam._clips_exactly_its_params(opt, params)
    assert not clip_in_adam._clips_exactly_its_params(opt, params[:2])  # owns gradients outside the clip
    params[3].grad = None
    assert clip_in_adam._clips_exactly_its_params(
        opt, params[:3]
    )  # a parameter without a gradient does not count
    assert not clip_in_adam._clips_exactly_its_params(torch.optim.AdamW(params[:2], lr=1e-2), params)
    low = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    low.grad = torch.zeros_like(low)
    assert not clip_in_adam._fp32_grads([*params, low])


@needs_fused
def test_a_folded_step_that_raises_is_retried_with_the_clip():
    """A step that raises after the global pre-hook, before Adam reads the gradients, keeps the pending clip, so its
    retry folds it again instead of using unclipped gradients."""

    def run(fold):
        params = _params()
        opt = torch.optim.AdamW(params, lr=1e-2, fused=True)
        fail = {"once": False}

        def flaky(optimizer, args, kwargs):  # per-optimizer pre-hooks run after the global ones
            if fail["once"]:
                fail["once"] = False
                raise RuntimeError("transient")

        opt.register_step_pre_hook(flaky)
        utils = types.SimpleNamespace(_clip_grad_norm_impl=_impl)
        if fold:
            assert _install(utils)
        try:
            with clip_in_adam.steps_after_clip(lambda: [opt]):
                for step in range(STEPS):
                    _set_grads(params, step, 10.0)
                    utils._clip_grad_norm_impl(params, 1.0)
                    if step == STEPS - 1:
                        fail["once"] = True
                        with pytest.raises(RuntimeError, match="transient"):
                            opt.step()
                    opt.step()
                    assert getattr(opt, "grad_scale", None) is None
        finally:
            clip_in_adam.uninstall()
        return [p.detach().clone() for p in params]

    for x, y in zip(run(False), run(True)):
        torch.testing.assert_close(x, y, rtol=0, atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("fast", [False, True], ids=["torch_clip", "fast_grad_clip"])
@pytest.mark.parametrize("optimizer", ["fused_adamw", "triton_adamw"])
def test_dtensor_gradients_with_automodels_clip_match_the_usual_clip(optimizer, fast, request):
    """FSDP2's case: CUDA DTensor parameters and gradients, AutoModel's own clip (FP64 norm), torch's fused AdamW or
    the Triton AdamW on its kernels, with or without fast_grad_clip; the fold matches the usual clip over several
    steps (the Triton AdamW bit for bit) and defers the multiply on every step."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Shard

    fake_pg = pytest.importorskip("torch.testing._internal.distributed.fake_pg")
    am_utils = pytest.importorskip("nemo_automodel.components.training.utils")
    make = _triton_adamw if optimizer == "triton_adamw" else _fused_adamw
    if fast:
        request.getfixturevalue("fast_grad_clip")
    if dist.is_initialized():
        pytest.skip("a process group is already initialized")
    dist.init_process_group("fake", store=fake_pg.FakeStore(), rank=0, world_size=4)
    try:
        mesh = init_device_mesh("cuda", (4,))

        def run(fold):
            torch.manual_seed(0)
            local = [torch.randn(16, 8, device="cuda") for _ in range(4)]
            params = [
                torch.nn.Parameter(DTensor.from_local(t, mesh, [Shard(0)], run_check=False)) for t in local
            ]
            opt = make(params)[0]
            utils = types.SimpleNamespace(_clip_grad_norm_impl=am_utils._clip_grad_norm_impl)
            if fold:
                assert _install(utils)
            deferred, norms, took = [], [], []
            try:
                with clip_in_adam.steps_after_clip(lambda: [opt]):
                    _dtensor_steps(params, opt, utils, mesh, deferred, norms, took)
            finally:
                clip_in_adam.uninstall()
            return norms, deferred, took, [p.detach().to_local().clone() for p in params]

        norms_a, deferred_a, took_a, a = run(False)
        norms_b, deferred_b, took_b, b = run(True)
        assert not any(deferred_a) and not any(took_a)
        assert deferred_b == [True] * STEPS
        assert took_b == [True] * STEPS  # every step took the clip, so the match below is the fold's
        for x, y in zip(norms_a, norms_b):
            assert torch.equal(x, y)
        for x, y in zip(a, b):
            if optimizer == "triton_adamw":
                assert torch.equal(x, y)
            else:
                torch.testing.assert_close(x, y, rtol=0, atol=1e-6)
    finally:
        dist.destroy_process_group()


def _dtensor_steps(params, opt, utils, mesh, deferred, norms, took):
    from torch.distributed.tensor import DTensor, Shard

    def took_the_clip(optimizer, args, kwargs):  # per-optimizer pre-hooks run after the global ones
        took.append(any(getattr(optimizer, name, None) is not None for name in ("grad_scale", "clip_coef")))

    spy = opt.register_step_pre_hook(took_the_clip)
    for step in range(STEPS):
        gen = torch.Generator(device="cuda").manual_seed(100 + step)
        for p in params:
            g = torch.randn(p.to_local().shape, generator=gen, device="cuda") * 10.0
            p.grad = DTensor.from_local(g, mesh, [Shard(0)], run_check=False)
        raw = [p.grad.to_local().clone() for p in params]
        norm = utils._clip_grad_norm_impl(params, 1.0)
        norms.append(norm.full_tensor() if isinstance(norm, DTensor) else norm)
        deferred.append(all(torch.equal(p.grad.to_local(), r) for p, r in zip(params, raw)))
        opt.step()
        assert getattr(opt, "grad_scale", None) is None
        assert getattr(opt, "clip_coef", None) is None
    spy.remove()


def test_install_wraps_the_diffusion_recipes_loop_after_the_deferred_host_sync_rewrite(monkeypatch):
    """On the real recipe class: the loop rewrite of primus_train.defer_host_sync (lower patch priority) reads the
    loop's source, so it runs first; this wrapper then states the recipe's optimizers around whatever loop is there,
    and uninstall puts that loop back."""
    import sys

    before = set(sys.modules)
    try:
        _check_the_real_recipe(monkeypatch)
    finally:  # other tests fake AutoModel's recipes package; leave no real recipe module imported behind
        for name in set(sys.modules) - before:
            if name.startswith("nemo_automodel.recipes"):
                del sys.modules[name]


def _check_the_real_recipe(monkeypatch):
    train = pytest.importorskip("nemo_automodel.components.training.utils")
    recipe_mod = pytest.importorskip("nemo_automodel.recipes.diffusion.train")
    from primus.backends.automodel.training import deferred_host_sync

    recipe_cls = recipe_mod.TrainDiffusionRecipe
    # restored at teardown: the loop, the rewrite's flag on the class, and AutoModel's clip
    monkeypatch.setattr(recipe_cls, "run_train_validation_loop", recipe_cls.run_train_validation_loop)
    monkeypatch.setattr(recipe_cls, deferred_host_sync._PATCH_FLAG, False, raising=False)
    monkeypatch.setattr(train, "_clip_grad_norm_impl", train._clip_grad_norm_impl)
    deferred_host_sync.patch_recipe(recipe_cls)
    rewritten = recipe_cls.run_train_validation_loop
    assert clip_in_adam.install(utils_module=train)
    wrapped = recipe_cls.run_train_validation_loop
    assert wrapped is not rewritten and wrapped.__wrapped__ is rewritten
    clip_in_adam.uninstall()
    assert recipe_cls.run_train_validation_loop is rewritten


@needs_fused
def test_a_later_job_that_turns_the_fold_off_gets_the_usual_clip(set_option):
    """The wrapper an earlier job installed stays; the setting is read at every clip."""
    params = _params()
    opt = _fused_adamw(params)[0]
    utils = types.SimpleNamespace(_clip_grad_norm_impl=_impl)
    assert _install(utils)
    set_option("primus_train.clip_in_adam", False)
    with clip_in_adam.steps_after_clip(lambda: [opt]):
        _set_grads(params, 0, 10.0)
        raw = [p.grad.clone() for p in params]
        total = utils._clip_grad_norm_impl(params, 1.0)
        assert clip_in_adam._state["pending"] is None
        coef = torch.clamp(1.0 / (total + 1e-6), max=1.0)
        for p, r in zip(params, raw):
            torch.testing.assert_close(p.grad, r * coef)


@needs_fused
def test_a_step_replaced_on_the_instance_is_not_folded_unless_it_wraps_adamws():
    params = _params()
    opt = _fused_adamw(params)[0]
    assert clip_in_adam._foldable(opt)
    opt.step = lambda closure=None: None  # updates nothing through AdamW's hooked step
    assert not clip_in_adam._foldable(opt)

    opt = _fused_adamw(_params())[0]
    torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)  # torch's schedulers wrap the instance's step
    assert clip_in_adam._foldable(opt)


@needs_fused
def test_uninstall_after_a_failed_folded_step_clears_its_scale():
    params = _params()
    opt = _fused_adamw(params)[0]

    def fail(optimizer, args, kwargs):
        raise RuntimeError("transient")

    handle = opt.register_step_pre_hook(fail)
    utils = types.SimpleNamespace(_clip_grad_norm_impl=_impl)
    assert _install(utils)
    with clip_in_adam.steps_after_clip(lambda: [opt]):
        _set_grads(params, 0, 10.0)
        utils._clip_grad_norm_impl(params, 1.0)
        with pytest.raises(RuntimeError):
            opt.step()
    assert opt.grad_scale is not None
    clip_in_adam.uninstall()
    assert getattr(opt, "grad_scale", None) is None
    handle.remove()


@needs_fused
def test_a_failed_folded_step_leaves_no_scale_when_the_next_clip_folds_into_another_optimizer():
    """A's folded step raises; the next clip is stated for B and folded into it. A's scale is cleared, so a later step
    of A (or after uninstall) does not divide fresh gradients by the stale clip scale."""
    params_a, params_b = _params(), _params()
    opt_a, opt_b = _fused_adamw(params_a)[0], _fused_adamw(params_b)[0]

    def fail(optimizer, args, kwargs):
        raise RuntimeError("transient")

    handle = opt_a.register_step_pre_hook(fail)
    utils = types.SimpleNamespace(_clip_grad_norm_impl=_impl)
    assert _install(utils)
    stated = [opt_a]
    with clip_in_adam.steps_after_clip(lambda: stated):
        _set_grads(params_a, 0, 10.0)
        utils._clip_grad_norm_impl(params_a, 1.0)
        with pytest.raises(RuntimeError):
            opt_a.step()
        assert opt_a.grad_scale is not None
        handle.remove()
        stated[:] = [opt_b]
        _set_grads(params_b, 1, 10.0)
        utils._clip_grad_norm_impl(params_b, 1.0)
        assert getattr(opt_a, "grad_scale", None) is None
        opt_b.step()
    assert getattr(opt_a, "grad_scale", None) is None and getattr(opt_b, "grad_scale", None) is None


@needs_fused
def test_a_pass_through_wrapper_on_the_instance_step_stays_foldable():
    """The diffusion profiler hooks the optimizer's step with a functools.wraps pass-through, so the fold still sees
    AdamW's step behind it (and keeps folding with profiling on)."""
    import functools

    opt = _fused_adamw(_params())[0]
    orig = opt.step

    @functools.wraps(orig)
    def step_and_profile(*args, **kwargs):
        return orig(*args, **kwargs)

    opt.step = step_and_profile
    assert clip_in_adam._foldable(opt)


# --- Primus's TritonFusedAdamW: the coefficient as clip_coef, multiplied ---


def _triton_cls():
    pytest.importorskip("triton")
    from primus.backends.torchtitan.components.optimizer.triton_adamw import (
        TritonFusedAdamW,
    )

    return TritonFusedAdamW


def _triton_adamw(params, **kwargs):
    return [_triton_cls()(params, lr=1e-2, weight_decay=0.01, **kwargs)]


@pytest.mark.parametrize("scale", [10.0, 0.01])  # clip active / inactive
def test_triton_fold_matches_the_usual_clip_bit_for_bit(scale, caplog):
    seen = {}

    def observe(step, params, raw):
        seen[step] = all(torch.equal(p.grad, r) for p, r in zip(params, raw))

    norms_a, a = _train(_triton_adamw, fold=False, scale=scale)
    folds = []
    with caplog.at_level("INFO", logger=clip_in_adam.logger.name):
        norms_b, b = _train(_triton_adamw, fold=True, scale=scale, observe=observe, folds=folds)
    assert seen == {step: True for step in range(STEPS)}
    assert folds == [True] * STEPS
    for x, y in zip(norms_a, norms_b):
        assert torch.equal(x, y)
    for x, y in zip(a, b):
        assert torch.equal(x, y)
    folded = [r.getMessage() for r in caplog.records if "first gradient clip folded" in r.getMessage()]
    assert len(folded) == 1 and "TritonFusedAdamW.clip_coef" in folded[0]


@pytest.mark.parametrize("special", [float("inf"), float("nan")])
def test_triton_fold_with_a_non_finite_norm_matches_the_usual_clip(special):
    norms_a, a = _train(_triton_adamw, fold=False, special_at=1, special=special)
    folds = []
    norms_b, b = _train(_triton_adamw, fold=True, special_at=1, special=special, folds=folds)
    assert folds == [True] * STEPS
    assert not torch.isfinite(norms_a[1])
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=0, atol=0, equal_nan=True)


def test_triton_fold_composes_with_fast_grad_clip(fast_grad_clip):
    _, a = _train(_triton_adamw, fold=False)
    folds = []
    _, b = _train(_triton_adamw, fold=True, folds=folds)
    assert folds == [True] * STEPS
    assert len(fast_grad_clip) == 2 * STEPS  # only the run without the fold multiplies
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_which_triton_optimizers_take_the_fold():
    opt = _triton_adamw(_params())[0]
    assert clip_in_adam._fold_attr(opt) == "clip_coef"
    torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)  # a pass-through wrapper of the instance's step
    assert clip_in_adam._fold_attr(opt) == "clip_coef"
    opt.clip_coef = torch.ones(())  # someone else's coefficient
    assert clip_in_adam._fold_attr(opt) is None
    assert clip_in_adam._fold_attr(_triton_adamw(_params(), amsgrad=True)[0]) is None  # the stock step
    opt = _triton_adamw(_params())[0]
    opt.step = lambda closure=None: None
    assert clip_in_adam._fold_attr(opt) is None

    class OwnStep(_triton_cls()):
        def step(self, closure=None):
            return super().step(closure)

    assert clip_in_adam._fold_attr(OwnStep(_params(), lr=1e-2)) is None


@pytest.mark.parametrize("positional", [False, True], ids=["keyword", "positional"])
def test_a_triton_step_with_a_closure_gets_the_usual_clip(positional, caplog):
    """A closure recomputes the gradients, so the pending clip is applied before the step instead of folded. The hooks
    get the step's positional arguments with the optimizer first, so a positional closure is the second of them.
    """

    def closure():
        return None

    def run(fold):
        params = _params()
        opt = _triton_adamw(params)[0]
        utils = types.SimpleNamespace(_clip_grad_norm_impl=_impl)
        if fold:
            assert _install(utils)
        try:
            with clip_in_adam.steps_after_clip(lambda: [opt]):
                for step in range(STEPS):
                    _set_grads(params, step, 10.0)
                    utils._clip_grad_norm_impl(params, 1.0)
                    if positional:
                        opt.step(closure)
                    else:
                        opt.step(closure=closure)
                    assert opt.clip_coef is None
        finally:
            clip_in_adam.uninstall()
        return [p.detach().clone() for p in params]

    a = run(False)
    with caplog.at_level("WARNING", logger=clip_in_adam.logger.name):
        b = run(True)
    for x, y in zip(a, b):
        assert torch.equal(x, y)
    assert sum("called with a closure" in r.getMessage() for r in caplog.records) == 1


def test_the_hooks_find_the_closure_after_the_optimizer():
    """torch's step hooks see the step's positional arguments with the optimizer itself first. Reading the first of
    them as the closure made every step look like a closure step, so no clip was ever folded."""
    from torch.optim.optimizer import register_optimizer_step_pre_hook

    params = _params()
    for p in params:
        p.grad = torch.zeros_like(p)
    opt = torch.optim.SGD(params, lr=0.1)
    seen = []

    def spy(optimizer, args, kwargs):
        seen.append(clip_in_adam._closure(optimizer, args, kwargs))

    def closure():
        return None

    handle = register_optimizer_step_pre_hook(spy)
    try:
        opt.step()
        opt.step(closure)
        opt.step(closure=closure)
    finally:
        handle.remove()
    assert seen == [None, closure, closure]


@needs_fused
def test_another_optimizer_that_steps_first_applies_the_kept_clip(caplog):
    """The safeguard: a torch optimizer other than the stated one that steps while a clip is kept applies the clip
    first, the usual way, and says so once; the stated optimizer then steps on the clipped gradients."""
    params = _params()
    opt = _fused_adamw(params)[0]
    other = torch.optim.SGD([torch.nn.Parameter(torch.zeros(2))], lr=0.1)
    utils = types.SimpleNamespace(_clip_grad_norm_impl=_impl)
    assert _install(utils)
    with caplog.at_level("WARNING", logger=clip_in_adam.logger.name):
        with clip_in_adam.steps_after_clip(lambda: [opt]):
            _set_grads(params, 0, 10.0)
            raw = [p.grad.clone() for p in params]
            total = utils._clip_grad_norm_impl(params, 1.0)
            assert clip_in_adam._state["pending"] is not None
            other.step()
            assert clip_in_adam._state["pending"] is None
            coef = torch.clamp(1.0 / (total + 1e-6), max=1.0)
            for p, r in zip(params, raw):
                torch.testing.assert_close(p.grad, r * coef)
            opt.step()
            assert getattr(opt, "grad_scale", None) is None
    messages = [r.getMessage() for r in caplog.records if "applied the usual way" in r.getMessage()]
    assert len(messages) == 1 and "SGD stepped while the clip was kept for another optimizer" in messages[0]


def test_triton_adamw_refuses_a_closure_with_clip_coef_set():
    params = _params()
    opt = _triton_adamw(params)[0]
    _set_grads(params, 0, 1.0)
    opt.clip_coef = torch.full((), 0.5)
    with pytest.raises(ValueError, match="closure"):
        opt.step(closure=lambda: None)
