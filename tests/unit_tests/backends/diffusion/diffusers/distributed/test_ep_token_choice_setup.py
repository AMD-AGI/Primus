###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""Setup-level behaviour of ``primus_diffusion_moe.router: token_choice`` at any ``ep_size`` : the expert backend
default and its application to the experts, the base ``load`` signature, the refusals and the policy pins at ``ep_size`` 1."""

import inspect

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.distributed import ep  # noqa: E402
from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_token_choice as tc,
)
from primus.backends.diffusion.diffusers.perf import policy as pol  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_token_choice_worker as worker,
)
from tests.unit_tests.backends.diffusion.diffusers.distributed.test_ep_token_choice import (  # noqa: E402
    _load,
    _moe,
)

TC = {"router": "token_choice"}


def _validate_tc(**kw):
    base = dict(ep=1, sharding="zero3", dp_replicate=1, cp=1, lora=False, quantized=False)
    base.update(kw)
    ep.validate_ep(**base)


# ---------------------------------------------------------------- the backend option reaches the experts


def test_the_token_choice_default_backend_is_loop_and_expert_choice_stays_bmm(fresh_options):
    _load(primus_diffusion_moe=TC)
    assert ep.EpConfig.from_options().expert_backend == "loop"
    _load()
    assert ep.EpConfig.from_options().expert_backend == "bmm"


def test_bmm_is_refused_explicitly_with_token_choice(fresh_options):
    _load(primus_diffusion_moe={**TC, "expert_backend": "bmm"})
    with pytest.raises(ValueError, match="bmm is the expert-choice backend"):
        ep.EpConfig.from_options()


@pytest.mark.parametrize("backend", ["loop", "grouped_mm"])
@pytest.mark.parametrize("router", ["token_choice"])
def test_the_build_hook_sets_the_backend_on_every_experts_module_at_ep1(
    fresh_options, monkeypatch, backend, router
):
    monkeypatch.setattr(tc, "turbo_grouped_gemm", worker.fake_turbo_grouped_gemm)
    _load(primus_diffusion_moe={**TC, "expert_backend": backend})
    model = torch.nn.Sequential(_moe(), _moe())
    assert [m.experts.backend for m in tc.token_choice_moes(model)] == ["loop", "loop"]
    hook = ep.TokenChoiceBackendHook()
    assert hook.applies(model, None)
    hook.apply(model, None)
    assert [m.experts.backend for m in tc.token_choice_moes(model)] == [backend, backend]


def test_the_hook_does_not_apply_to_expert_choice_and_refuses_a_model_without_blocks(fresh_options):
    _load()
    assert not ep.TokenChoiceBackendHook().applies(torch.nn.Linear(2, 2), None)
    _load(primus_diffusion_moe=TC)
    with pytest.raises(ValueError, match="no TokenChoiceMoE"):
        ep.TokenChoiceBackendHook().apply(torch.nn.Linear(2, 2), None)


@pytest.mark.parametrize("key,value", [("top_k", 3), ("shared_expert", False)])
def test_top_k_and_shared_expert_are_refused_for_a_model_without_the_swap(fresh_options, key, value):
    _load(primus_diffusion_moe={**TC, key: value})
    with pytest.raises(ValueError, match=f"{key} set, but Sequential has no to_token_choice"):
        ep.TokenChoiceBackendHook().apply(torch.nn.Sequential(_moe(), _moe()), None)

    class Swapped(torch.nn.Sequential):
        def to_token_choice(self, top_k=None, shared_expert=None):
            """the model's own swap would read both keys"""

    ep.TokenChoiceBackendHook().apply(Swapped(_moe(), _moe()), None)
    _load(primus_diffusion_moe=TC)  # not set: a model without the swap is fine
    ep.TokenChoiceBackendHook().apply(torch.nn.Sequential(_moe(), _moe()), None)


def test_router_dtype_does_not_reach_a_token_choice_gate_and_bf16_gather_is_not_refused_for_it(fresh_options):
    class Planned(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.moe = _moe()

        def ep_plan(self):
            return [self.moe]

    gate_class = type(_moe().gate)
    model = ep.apply_fp32_router(Planned())
    assert type(model.moe.gate) is gate_class  # the gate computes its own fp32 logits
    _load(primus_diffusion_parallel={"bf16_all_gather": "blocks"}, primus_diffusion_moe=TC)
    ep.validate_router(True)
    _load(primus_diffusion_parallel={"bf16_all_gather": "blocks"})
    with pytest.raises(ValueError, match="router weight would be gathered in bf16"):
        ep.validate_router(True)


def test_the_hook_is_registered_before_the_experts_are_distributed():
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.protocols import extension_points

    components.load_all()
    hooks = {h.name: h.order for h in extension_points.model_build_hooks}
    assert hooks["token_choice_expert_backend"] < hooks["expert_parallel"]


# ---------------------------------------------------------------- ep_slice on the base load()


def test_the_base_load_accepts_ep_slice():
    from primus.backends.diffusion.diffusers.interface import PrimusDiffusionModel

    assert "ep_slice" in inspect.signature(PrimusDiffusionModel.load).parameters

    seen, built = {}, torch.nn.Linear(1, 1)

    class M(PrimusDiffusionModel):
        @classmethod
        def from_pretrained(cls, path, subfolder=None, **kw):
            seen.update(path=path, kw=kw)
            # the default load asks for the loading info and refuses a checkpoint whose keys differ
            return built, {"missing_keys": [], "unexpected_keys": []}

    out = M.load({"load_from_pretrained_path": "p"}, torch_dtype=torch.float32, ep_slice=(1, 2))
    assert out is built  # ignored: the full model, apply_ep slices it
    assert seen == {"path": "p", "kw": {"torch_dtype": torch.float32, "output_loading_info": True}}


# ---------------------------------------------------------------- refusals and pins at ep_size 1


def test_nothing_is_refused_at_ep1_for_the_default_router(fresh_options):
    _load(primus_diffusion_compile={"enable": True})
    _validate_tc()  # expert-choice, ep 1: unchanged (no refusal here)


def test_a_clean_token_choice_setup_passes_at_ep1(fresh_options):
    _load(primus_diffusion_moe=TC)
    _validate_tc()


def test_token_choice_accepts_compile_at_ep1(fresh_options):
    """Compile with the MoE layers run eagerly (``test_moe_compile_unit.py``): the setup refusal is gone."""
    _load(primus_diffusion_moe=TC, primus_diffusion_compile={"enable": True})
    _validate_tc()


@pytest.mark.parametrize(
    "kw, sections, match",
    [
        (dict(objective="dpo"), {}, "'dpo' objective"),
        (
            {},
            {
                "primus_diffusion_parallel": {
                    "activation_checkpointing": True,
                    "keep_self_attention_outputs": True,
                }
            },
            "selective-AC",
        ),
    ],
)
def test_token_choice_refusals_hold_at_ep1(fresh_options, kw, sections, match):
    _load(primus_diffusion_moe=TC, **sections)
    with pytest.raises(ValueError, match=match):
        _validate_tc(**kw)


def test_mutant_without_validate_token_choice_ep1_accepts_dpo(fresh_options, monkeypatch):
    _load(primus_diffusion_moe=TC)
    monkeypatch.setattr(ep, "validate_token_choice", lambda *a, **k: None)
    _validate_tc(objective="dpo")  # without the refusal this setup would be accepted


def test_the_policy_pins_compile_and_sync_free_off_for_token_choice_at_ep1(fresh_options):
    # the default turns sync-free on (SYNC_FREE_DEFAULT_ON) only while per-block compile is off
    _load(primus_diffusion_perf={"policy": "performance"}, primus_diffusion_compile={"enable": False})
    plain = pol.resolve(pol.Facts(fsdp=True), {})
    assert plain.value(pol.K_SYNC) is True
    _load(primus_diffusion_perf={"policy": "performance"})
    tcf = pol.resolve(pol.Facts(fsdp=True, token_choice=True), {})
    assert tcf.value(pol.K_SYNC) is False and pol.K_SYNC in tcf.pinned()
    assert tcf.value(pol.K_FOLD) is False and tcf.value(pol.K_COMPILE) is False


def test_an_explicit_sync_free_or_fold_is_refused_for_token_choice(fresh_options):
    _load(primus_diffusion_perf={"sync_free": True})
    with pytest.raises(ValueError, match="token_choice"):
        pol.resolve(pol.Facts(fsdp=True, token_choice=True), {})
    sec, key = pol.K_FOLD.split(".")
    _load(**{sec: {key: True}})
    with pytest.raises(ValueError, match="token_choice"):
        pol.resolve(pol.Facts(fsdp=True, token_choice=True), {})
