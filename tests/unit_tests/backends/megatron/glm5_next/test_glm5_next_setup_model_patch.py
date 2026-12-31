###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""The GLM-5.3 ``setup_model_and_optimizer`` wrapper must take Megatron's call.

Megatron-core 0.19 defines ``setup_model_and_optimizer(model_type,
model_provider_func=None, checkpointing_context=None, *, cfg_container,
pg_collection)`` and ``pretrain`` calls it with the provider as a keyword. A
wrapper with the older ``(model_provider_func, model_type, ...)`` order fails
with ``TypeError: got multiple values for argument 'model_provider_func'``.
"""

import inspect
from types import SimpleNamespace

import pytest

from primus.core.patches import PatchContext


def _ctx(**params):
    params.setdefault("model_type", "glm5_next")
    return PatchContext(
        backend="megatron",
        phase="before_train",
        extra={"module_config": SimpleNamespace(params=SimpleNamespace(**params))},
    )


@pytest.fixture
def training(monkeypatch):
    from megatron.training import training as training_module

    for env in ("PRIMUS_GLM5_HF_LOAD", "PRIMUS_GLM5_LOGPROB_EVAL_INPUT", "PRIMUS_GLM5_LOGPROB_EVAL_OUTPUT"):
        monkeypatch.delenv(env, raising=False)
    # Restores the real function after the test; the patch rebinds the attribute.
    monkeypatch.setattr(
        training_module, "setup_model_and_optimizer", training_module.setup_model_and_optimizer
    )
    return training_module


def _megatron_call(fn, model_type, provider):
    """Call ``fn`` exactly the way Megatron's ``pretrain`` calls ``setup_model_and_optimizer``."""
    return fn(
        model_type,
        model_provider_func=provider,
        checkpointing_context={},
        cfg_container=None,
        pg_collection="pgs",
    )


def test_megatron_signature_is_the_one_the_wrapper_targets(training):
    params = list(inspect.signature(training.setup_model_and_optimizer).parameters)
    assert params[:3] == ["model_type", "model_provider_func", "checkpointing_context"]


def test_training_path_forwards_megatron_call(training, monkeypatch):
    from primus.backends.megatron.patches.glm5_next_patches import (
        patch_glm5_next_hf_load,
    )

    calls = []

    def fake_original(model_type, model_provider_func=None, checkpointing_context=None, **kw):
        calls.append((model_type, model_provider_func, checkpointing_context, kw))
        return "model", None, "sched"

    monkeypatch.setattr(training, "setup_model_and_optimizer", fake_original)
    # A resumed run (iteration > 0) skips the HF load, so only the forwarding is exercised.
    monkeypatch.setattr(training, "get_args", lambda: SimpleNamespace(iteration=5))
    patch_glm5_next_hf_load(_ctx(glm5_hf_load_path="/hf"))
    assert training.setup_model_and_optimizer is not fake_original

    provider = object()
    result = _megatron_call(training.setup_model_and_optimizer, "enc_dec", provider)

    assert result == ("model", None, "sched")
    assert calls == [("enc_dec", provider, {}, {"cfg_container": None, "pg_collection": "pgs"})]


def test_logprob_eval_path_builds_model_from_megatron_call(training, monkeypatch):
    import torch.distributed as dist

    from primus.backends.megatron.core.models.glm5_next import glm5_next_hf_loader
    from primus.backends.megatron.patches import glm5_next_patches

    built = []

    def fake_get_model(model_provider_func, model_type=None, wrap_with_ddp=True, **kw):
        built.append((model_provider_func, model_type, wrap_with_ddp))
        return ["model"]

    monkeypatch.setattr(training, "get_model", fake_get_model)
    monkeypatch.setattr(glm5_next_hf_loader, "load_glm5_next_hf_checkpoint", lambda model, path: 0)
    monkeypatch.setattr(glm5_next_patches, "_run_logprob_eval", lambda model, inp, out: None)
    monkeypatch.setattr(dist, "barrier", lambda *a, **k: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda *a, **k: None)
    glm5_next_patches.patch_glm5_next_hf_load(
        _ctx(glm5_hf_load_path="/hf", glm5_logprob_eval_input="in.jsonl")
    )

    provider = object()
    with pytest.raises(SystemExit) as exit_info:
        _megatron_call(training.setup_model_and_optimizer, "enc_dec", provider)

    assert exit_info.value.code == 0
    assert built == [(provider, "enc_dec", False)]
