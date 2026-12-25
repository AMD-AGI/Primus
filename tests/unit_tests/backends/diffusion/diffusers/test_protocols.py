###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

import pytest

from primus.backends.diffusion.diffusers.protocols import (
    BaseStepCallback,
    Engine,
    ExtensionPoints,
    Objective,
    Sampler,
    WeightExporter,
)


class Hook:
    def __init__(self, name, order, applies=True, log=None):
        self.name, self.order, self._applies, self.log = name, order, applies, log

    def applies(self, model, config):
        return self._applies

    def apply(self, model, config):
        self.log.append(self.name)
        return model


class State:
    def __init__(self, name):
        self.name, self.value = name, 0

    def state_dict(self):
        return {"value": self.value}

    def load_state_dict(self, s):
        self.value = s["value"]


def test_hooks_run_in_order_and_respect_applies():
    log = []
    ep = ExtensionPoints()
    ep.add_model_build_hook(Hook("fsdp", 400, log=log))
    ep.add_model_build_hook(Hook("attn", 100, log=log))
    ep.add_model_build_hook(Hook("skipped", 150, applies=False, log=log))
    ep.add_model_build_hook(Hook("quant", 200, log=log))
    sentinel = object()
    assert ep.build_model(sentinel, None) is sentinel
    assert log == ["attn", "quant", "fsdp"]
    with pytest.raises(ValueError, match="already registered"):
        ep.add_model_build_hook(Hook("attn", 1, log=log))


def test_state_providers_roundtrip():
    ep = ExtensionPoints()
    a = State("loader")
    ep.add_state_provider(a)
    a.value = 7
    saved = ep.collect_state()
    a.value = 0
    ep.restore_state(saved)
    assert a.value == 7
    with pytest.raises(KeyError, match="unregistered"):
        ep.restore_state({"other": {}})
    with pytest.raises(ValueError, match="already registered"):
        ep.add_state_provider(State("loader"))


def test_step_callbacks_fire():
    seen = []

    class CB(BaseStepCallback):
        def on_step_end(self, trainer, step, metrics):
            seen.append((step, metrics["loss"]))

    ep = ExtensionPoints()
    ep.add_step_callback(CB())
    ep.add_step_callback(BaseStepCallback())  # no-op defaults
    ep.fire("on_train_begin", None)
    ep.fire("on_step_end", None, 3, {"loss": 0.5})
    assert seen == [(3, 0.5)]


def test_protocols_are_structural():
    class Complete:
        def compute_loss(self, model, batch, *, generator=None): ...

    assert isinstance(Complete(), Objective)  # a real implementation satisfies the protocol
    assert not isinstance(object(), Engine)
    for p in (Objective, Sampler, WeightExporter):
        assert not isinstance(object(), p)


def test_engine_protocol_matches_verl_method_set():
    """Guards the veRL BaseEngine shape the RL plugin engine wraps."""
    expected = {
        "initialize", "train_mode", "eval_mode", "optimizer_zero_grad", "optimizer_step",
        "lr_scheduler_step", "forward_backward_batch", "train_batch", "infer_batch",
        "disable_adapter", "get_per_tensor_param", "to", "save_checkpoint", "load_checkpoint",
        "compute_log_probs",
    }  # fmt: skip
    members = {n for n in dir(Engine) if not n.startswith("_")}
    assert expected <= members


def test_engine_signatures_match_verl():
    import inspect

    sig = inspect.signature(Engine.save_checkpoint)
    assert list(sig.parameters)[1:5] == ["local_path", "hdfs_path", "global_step", "max_ckpt_to_keep"]
    sig = inspect.signature(Engine.load_checkpoint)
    assert list(sig.parameters)[1:4] == ["local_path", "hdfs_path", "del_local_after_load"]
    assert list(inspect.signature(Engine.to).parameters)[1:] == ["device", "model", "optimizer", "grad"]
    assert "get_data_parallel_size" in dir(Engine) and "is_mp_src_rank_with_outputs" in dir(Engine)


def test_module_level_registration():
    from primus.backends.diffusion.diffusers import protocols

    before = list(protocols.extension_points.step_callbacks)
    cb = protocols.register_step_callback(BaseStepCallback())
    try:
        assert cb in protocols.extension_points.step_callbacks
    finally:
        protocols.extension_points.step_callbacks[:] = before


def test_capability_requests_merge_skips_none_and_takes_the_largest_degree():
    from primus.backends.diffusion.diffusers.protocols import ExtensionPoints

    class Req:
        def __init__(self, name, requests):
            self.name, self.order, self._requests = name, 10, requests

        def capability_requests(self, config=None):
            return self._requests

    points = ExtensionPoints()
    points.add_model_build_hook(Req("a", {"cp": 2, "fp8": None, "lora": False}))
    points.add_model_build_hook(Req("b", {"cp": None, "fp8": True, "lora": True}))
    points.add_model_build_hook(Req("c", {"cp": 4, "tp": None}))
    points.add_model_build_hook(Req("d", {"cp": None, "tp": None}))
    assert points.capability_requests() == {"cp": 4, "fp8": True, "lora": True}


class _Requests:
    def __init__(self, name, requests, order=0):
        self.name, self.order, self._requests = name, order, requests

    def capability_requests(self, config=None):
        return self._requests


def _merged(*requests):
    ext = ExtensionPoints()
    for i, r in enumerate(requests):
        ext.add_model_build_hook(_Requests(f"h{i}", r, order=10 + i))
    return ext.capability_requests()


def test_capability_requests_degree_false_does_not_override_a_degree():
    assert _merged({"cp": 4}, {"cp": False})["cp"] == 4
    assert _merged({"cp": False}, {"cp": 4})["cp"] == 4
    assert _merged({"cp": True}, {"cp": 1})["cp"] == 1
    assert _merged({"tp": "2"}, {"tp": "false"})["tp"] == 2


def test_capability_requests_flags_are_parsed_not_truth_tested():
    assert _merged({"fp8": "false"}, {"fp8": "off"})["fp8"] is False
    assert _merged({"fp8": "false"}, {"fp8": "true"})["fp8"] is True
    assert _merged({"lora": False}, {"lora": True})["lora"] is True
    with pytest.raises(ValueError):
        _merged({"mx": "maybe"})


def test_capability_requests_a_bad_flag_after_a_true_one_still_raises():
    with pytest.raises(ValueError, match="true or false"):
        _merged({"mx": True}, {"mx": "maybe"})


def test_capability_requests_a_hook_returning_none_is_skipped():
    assert _merged(None, {"cp": 2}) == {"cp": 2}


def test_capability_requests_pp_and_varlen_merge_like_their_kind():
    assert _merged({"pp": 2}, {"pp": "4"}, {"pp": False}) == {"pp": 4}
    assert _merged({"varlen": "false"}, {"varlen": True}) == {"varlen": True}


def test_registry_and_protocols_parse_degrees_the_same_way():
    from primus.backends.diffusion.diffusers import registry

    for text, merged_value in [("off", 0), ("true", 1), ("", 0), ("3", 3), (False, 0), (2, 2)]:
        assert _merged({"cp": text}).get("cp", 0) == merged_value
        assert registry._degree(text) is (merged_value > 1)
    for bad in ("2.0", "many"):
        with pytest.raises(ValueError, match="degree"):
            _merged({"cp": bad})
        with pytest.raises(ValueError, match="degree"):
            registry._degree(bad)
