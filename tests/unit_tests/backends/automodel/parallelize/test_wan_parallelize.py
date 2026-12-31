###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Unit and contract tests for the Wan sidecar repair."""

import functools
import types

import pytest

from primus.backends.automodel.models.wan import parallelize as wan
from tests.unit_tests.backends.automodel.parallelize._support import (
    FakeDeviceMesh,
    install_stub_automodel,
    is_checkpoint_wrapped,
    patch_context,
    registered_patch,
    requires_automodel,
    tiny_wan,
)


@pytest.fixture
def automodel(monkeypatch):
    rec = install_stub_automodel(monkeypatch)
    rec.registry["WanTransformer3DModel"] = rec.WanModelParallelizer()
    wan.install()
    rec.sidecar = rec.registry["WanTransformer3DModel"]
    return rec


def _model(n=2):
    return types.SimpleNamespace(blocks=[f"b{i}" for i in range(n)])


class TestInstall:
    def test_upstream_wan_sidecar_is_the_base(self, automodel):
        assert isinstance(automodel.sidecar, automodel.WanModelParallelizer)

    def test_install_is_idempotent(self, automodel):
        wan.install()
        assert automodel.registry["WanTransformer3DModel"] is automodel.sidecar


class TestActivationCheckpointing:
    def test_selective_takes_the_selective_branch(self, automodel):
        automodel.sidecar._apply(_model(), activation_checkpointing="selective")
        assert automodel.selective == [["b0", "b1"]]
        assert automodel.apply[-1]["activation_checkpointing"] is False, "parent must not wrap again"
        assert automodel.full == []

    def test_full_is_left_to_the_parent(self, automodel):
        automodel.sidecar._apply(_model(), activation_checkpointing=True)
        assert automodel.full == [["b0", "b1"]]
        assert automodel.selective == []

    @pytest.mark.parametrize("raw", ["false", "off", "0"])
    def test_false_like_strings_do_not_enable_ac(self, automodel, raw):
        automodel.sidecar._apply(_model(), activation_checkpointing=raw)
        assert automodel.apply[-1]["activation_checkpointing"] is False
        assert automodel.full == [] and automodel.selective == []

    def test_a_misspelled_value_is_refused(self, automodel):
        with pytest.raises(ValueError, match="not recognised"):
            automodel.sidecar._apply(_model(), activation_checkpointing="selectve")

    def test_selective_steps_aside_under_tensor_parallelism(self, automodel, caplog):
        """Wrapping first would land the parent's TP edits on the wrapper."""
        with caplog.at_level("WARNING"):
            automodel.sidecar._apply(
                _model(), device_mesh=FakeDeviceMesh(2), activation_checkpointing="selective"
            )
        assert automodel.selective == []
        assert automodel.apply[-1]["activation_checkpointing"] == "selective"
        assert automodel.full == [["b0", "b1"]], "the parent's own (full) AC applies"
        assert "tp_size=2" in caplog.text

    def test_a_tp_size_of_one_does_not_step_aside(self, automodel):
        automodel.sidecar._apply(
            _model(), device_mesh=FakeDeviceMesh(1), activation_checkpointing="selective"
        )
        assert automodel.selective == [["b0", "b1"]]


class TestKeepSelfAttention:
    """The ``primus_wan.ac_keep_*`` branches: where they apply, and the warning when a setting is ignored."""

    @pytest.fixture
    def keeps(self, monkeypatch):
        calls = {"keep": [], "safe": [], "kept_linear": [], "routed": 2}
        monkeypatch.setattr(
            wan.ac,
            "apply_keeping_self_attention",
            lambda *a, **k: calls["keep"].append(k.get("extra_ops"))
            or calls["safe"].append(k.get("reuse_safe_ops")),
        )
        from primus.backends.automodel.models.wan import kept_linear

        monkeypatch.setattr(
            kept_linear, "install", lambda model, **k: calls["kept_linear"].append(k) or calls["routed"]
        )
        monkeypatch.setattr(kept_linear, "routed_ops", lambda model: ("ns::routed.default",))
        return calls

    def test_full_ac_keeps_self_attention(self, automodel, keeps, set_option):
        set_option("primus_wan.ac_keep_self_attention", True)
        automodel.sidecar._apply(_model(), activation_checkpointing=True)
        assert keeps["keep"] == [()] and keeps["kept_linear"] == []
        assert automodel.apply[-1]["activation_checkpointing"] is False, "parent must not wrap again"
        assert automodel.full == []

    def test_kept_linears_are_installed_and_their_ops_kept(self, automodel, keeps, set_option):
        from primus.backends.automodel.models.wan import kept_linear

        set_option("primus_wan.ac_keep_self_attention", True)
        set_option("primus_wan.ac_keep_ffn_up", True)
        automodel.sidecar._apply(_model(), activation_checkpointing=True)
        assert keeps["kept_linear"] == [{"ffn_up": True, "qkv": False, "log_prefix": wan._LOG_PREFIX}]
        assert keeps["keep"] == [("ns::routed.default",)], "only the ops the routed linears call"
        assert keeps["safe"] == [kept_linear.REUSE_SAFE_OPS]

    def test_no_routed_linear_keeps_no_linear_op(self, automodel, keeps, set_option):
        """Only the kept ops the blocks call are passed: one nobody routed would only cost the safe compile."""
        set_option("primus_wan.ac_keep_self_attention", True)
        set_option("primus_wan.ac_keep_qkv", True)
        keeps["routed"] = 0
        automodel.sidecar._apply(_model(), activation_checkpointing=True)
        assert keeps["keep"] == [()] and keeps["safe"] == [()]

    def test_tensor_parallelism_falls_back_to_full_ac(self, automodel, keeps, set_option, caplog):
        set_option("primus_wan.ac_keep_self_attention", True)
        with caplog.at_level("WARNING"):
            automodel.sidecar._apply(_model(), device_mesh=FakeDeviceMesh(2), activation_checkpointing=True)
        assert keeps["keep"] == []
        assert automodel.full == [["b0", "b1"]]
        assert "ac_keep_self_attention is ignored" in caplog.text

    @pytest.mark.parametrize(
        "value, reason", [(False, "activation checkpointing is off"), ("selective", "is selective")]
    )
    def test_keeps_outside_full_ac_are_reported(self, automodel, keeps, set_option, caplog, value, reason):
        set_option("primus_wan.ac_keep_self_attention", True)
        set_option("primus_wan.ac_keep_qkv", True)
        with caplog.at_level("WARNING"):
            automodel.sidecar._apply(_model(), activation_checkpointing=value)
        assert keeps["keep"] == []
        assert "primus_wan.ac_keep_self_attention, primus_wan.ac_keep_qkv ignored" in caplog.text
        assert reason in caplog.text

    def test_linear_keeps_without_self_attention_are_reported(self, automodel, keeps, set_option, caplog):
        set_option("primus_wan.ac_keep_ffn_up", True)
        with caplog.at_level("WARNING"):
            automodel.sidecar._apply(_model(), activation_checkpointing=True)
        assert keeps["keep"] == [] and keeps["kept_linear"] == []
        assert automodel.full == [["b0", "b1"]]
        assert "primus_wan.ac_keep_ffn_up ignored" in caplog.text

    @pytest.fixture
    def wrapped(self, monkeypatch):
        seen = []
        monkeypatch.setattr(
            wan.ac, "apply_keeping_self_attention", lambda *a, **k: seen.append(k["wrap_blocks"])
        )
        return seen

    @pytest.mark.parametrize(
        "setting, passed", [(None, None), (0, None), ("0", None), (1, 1), (34, 34), ("34", 34), (40, 40)]
    )
    def test_wrap_blocks_reaches_the_keep_wrapper(self, automodel, wrapped, set_option, setting, passed):
        set_option("primus_wan.ac_keep_self_attention", True)
        set_option("primus_wan.ac_wrap_blocks", setting)
        automodel.sidecar._apply(_model(40), activation_checkpointing=True)
        assert wrapped == [passed]
        assert automodel.apply[-1]["activation_checkpointing"] is False, "parent must not wrap again"
        assert automodel.full == []

    @pytest.mark.parametrize("bad", [-1, "x", True, "2.5", 41])
    def test_a_bad_wrap_blocks_is_refused_before_the_model_is_changed(
        self, automodel, wrapped, set_option, monkeypatch, bad
    ):
        from primus.backends.automodel.models.wan import ffn_down_fused, kept_linear

        changed = []
        monkeypatch.setattr(kept_linear, "install", lambda model, **k: changed.append("kept_linear"))
        monkeypatch.setattr(ffn_down_fused, "ensure", lambda: changed.append("ffn_down_fused") or True)
        for key in ("primus_wan.ac_keep_self_attention", "primus_wan.ac_keep_qkv"):
            set_option(key, True)
        set_option("primus_perf.wan_ac_keep_ffn_down_fused", True)
        set_option("primus_wan.ac_wrap_blocks", bad)
        with pytest.raises(ValueError, match=r"^primus_wan\.ac_wrap_blocks must be"):
            automodel.sidecar._apply(_model(40), activation_checkpointing=True)
        assert wrapped == [] and changed == []

    @pytest.mark.parametrize("setting", [34, -1, "x", False])
    @pytest.mark.parametrize(
        "value, reason, parent_wraps",
        [
            (False, "activation checkpointing is off", False),
            ("selective", "is selective", False),
            (True, "needs primus_wan.ac_keep_self_attention", True),
        ],
    )
    def test_wrap_blocks_outside_the_keep_path_is_reported_never_refused(
        self, automodel, wrapped, set_option, caplog, setting, value, reason, parent_wraps
    ):
        set_option("primus_wan.ac_wrap_blocks", setting)
        with caplog.at_level("WARNING"):
            automodel.sidecar._apply(_model(), activation_checkpointing=value)
        assert wrapped == []
        assert automodel.full == ([["b0", "b1"]] if parent_wraps else [])
        assert "primus_wan.ac_wrap_blocks ignored: " in caplog.text and reason in caplog.text

    @pytest.mark.parametrize("setting", [34, -1, "x"])
    def test_wrap_blocks_is_reported_under_tensor_parallelism(
        self, automodel, wrapped, set_option, caplog, setting
    ):
        set_option("primus_wan.ac_keep_self_attention", True)
        set_option("primus_wan.ac_wrap_blocks", setting)
        with caplog.at_level("WARNING"):
            automodel.sidecar._apply(_model(), device_mesh=FakeDeviceMesh(2), activation_checkpointing=True)
        assert wrapped == []
        assert automodel.full == [["b0", "b1"]]
        assert "primus_wan.ac_wrap_blocks ignored: tensor parallelism is on" in caplog.text

    def test_an_unset_or_zero_wrap_blocks_is_not_reported(self, automodel, wrapped, set_option, caplog):
        for setting in (None, 0, "0", ""):
            set_option("primus_wan.ac_wrap_blocks", setting)
            with caplog.at_level("WARNING"):
                automodel.sidecar._apply(_model(), activation_checkpointing=False)
        assert "ac_wrap_blocks" not in caplog.text

    def test_nothing_is_reported_without_keeps(self, automodel, keeps, caplog):
        with caplog.at_level("WARNING"):
            automodel.sidecar._apply(_model(), activation_checkpointing=False)
        assert "ignored" not in caplog.text


class TestKeepFfnDownFused:
    """``primus_perf.wan_ac_keep_ffn_down_fused``: the keep list gets the op only when ``ffn_down_fused.ensure()`` says
    the block forward calls it; otherwise a warning, and full AC keeping self-attention still applies."""

    @pytest.fixture
    def keeping(self, automodel, monkeypatch, set_option):
        from primus.backends.automodel.distributed import activation_checkpointing as ac

        set_option("primus_wan.ac_keep_self_attention", True)
        set_option("primus_perf.wan_ac_keep_ffn_down_fused", True)
        calls = []
        monkeypatch.setattr(
            ac, "apply_keeping_self_attention", lambda helpers, model, attrs, **kw: calls.append(kw)
        )
        return calls

    def _ensure(self, monkeypatch, result):
        from primus.backends.automodel.models.wan import ffn_down_fused

        called = []
        monkeypatch.setattr(ffn_down_fused, "ensure", lambda: called.append(True) or result)
        return called, ffn_down_fused

    def test_ensure_adds_the_kept_op(self, automodel, keeping, monkeypatch):
        called, ffn_down_fused = self._ensure(monkeypatch, True)
        automodel.sidecar._apply(_model(), activation_checkpointing=True)
        assert called == [True]
        assert set(ffn_down_fused.KEPT_OPS) <= set(keeping[-1]["extra_ops"])
        assert set(ffn_down_fused.REUSE_SAFE_OPS) <= set(keeping[-1]["reuse_safe_ops"])
        assert automodel.apply[-1]["activation_checkpointing"] is False

    def test_a_declined_ensure_warns_and_keeps_no_op(self, automodel, keeping, monkeypatch, caplog):
        _, ffn_down_fused = self._ensure(monkeypatch, False)
        with caplog.at_level("WARNING"):
            automodel.sidecar._apply(_model(), activation_checkpointing=True)
        assert not set(ffn_down_fused.KEPT_OPS) & set(keeping[-1]["extra_ops"])
        assert "the FFN down-projection is not kept" in caplog.text

    def test_not_asked_without_full_ac(self, automodel, keeping, monkeypatch, caplog):
        called, _ = self._ensure(monkeypatch, True)
        with caplog.at_level("WARNING"):
            automodel.sidecar._apply(_model(), activation_checkpointing=False)
        assert called == [] and keeping == []
        assert (
            "primus_perf.wan_ac_keep_ffn_down_fused ignored: activation checkpointing is off" in caplog.text
        )

    def test_a_later_model_does_not_inherit_the_decision(self, automodel, keeping, monkeypatch):
        """The decision is made per model: after a model that uses the op, one with AC off runs the stock path."""
        from primus.backends.automodel.models.wan import ffn_down_fused

        monkeypatch.setattr(ffn_down_fused, "_state", {"in_use": True, "op": object()})
        automodel.sidecar._apply(_model(), activation_checkpointing=False)
        assert ffn_down_fused.in_use() is False

    def test_not_asked_under_tensor_parallelism(self, automodel, keeping, monkeypatch):
        called, _ = self._ensure(monkeypatch, True)
        automodel.sidecar._apply(_model(), device_mesh=FakeDeviceMesh(2), activation_checkpointing=True)
        assert called == [] and keeping == []


class TestReshardAfterForward:
    @pytest.mark.parametrize("value", [False, True])
    def test_value_reaches_the_sharding_call(self, automodel, value):
        automodel.sidecar._apply(_model(), reshard_after_forward=value)
        _args, kwargs = automodel.sharding[-1]
        assert kwargs["reshard_after_forward"] is value

    def test_none_leaves_the_call_untouched(self, automodel):
        automodel.sidecar._apply(_model(), reshard_after_forward=None)
        _args, kwargs = automodel.sharding[-1]
        assert "reshard_after_forward" not in kwargs

    def test_sharding_helper_is_restored(self, automodel):
        original = automodel.registry_module.apply_fsdp2_sharding_recursively
        automodel.sidecar._apply(_model(), reshard_after_forward=False)
        assert automodel.registry_module.apply_fsdp2_sharding_recursively is original

    def test_an_upstream_fix_wins(self, automodel, monkeypatch, caplog):
        """Once the parent passes the value itself, the repair must not override it."""
        module = automodel.registry_module

        def fixed_apply(self, model, reshard_after_forward=None, **kwargs):
            module.apply_fsdp2_sharding_recursively(
                model, None, None, None, True, 2, 1, reshard_after_forward
            )
            return model

        monkeypatch.setattr(automodel.WanModelParallelizer, "_apply", fixed_apply)
        fixed_apply.__module__ = module.__name__
        with caplog.at_level("INFO"):
            automodel.sidecar._apply(_model(), reshard_after_forward=True)
        args, kwargs = automodel.sharding[-1]
        assert args[7] is True and "reshard_after_forward" not in kwargs
        assert "nothing to forward" in caplog.text

    def test_a_parent_that_stops_calling_the_helper_is_reported(self, automodel, monkeypatch, caplog):
        def no_sharding(self, model, **kwargs):
            return model

        no_sharding.__module__ = automodel.registry_module.__name__
        monkeypatch.setattr(automodel.WanModelParallelizer, "_apply", no_sharding)
        with caplog.at_level("WARNING"):
            automodel.sidecar._apply(_model(), reshard_after_forward=False)
        assert "re-check this repair" in caplog.text


class TestPatchRegistration:
    @pytest.mark.parametrize(
        "transformer_cls, runs",
        [("WanTransformer3DModel", True), ("FluxTransformer2DModel", False), (None, True)],
    )
    def test_it_runs_unless_another_model_is_configured(self, transformer_cls, runs):
        patch = registered_patch("automodel.models.wan.parallelize")
        assert patch.condition(patch_context(transformer_cls)) is runs


@requires_automodel
class TestUpstreamContract:
    """Upstream's real WanModelParallelizer with only fully_shard recorded."""

    @pytest.fixture
    def sidecar(self, monkeypatch):
        from nemo_automodel._diffusers import parallelization

        monkeypatch.setattr(parallelization, "_PARALLELIZERS", dict(parallelization._PARALLELIZERS))
        assert wan.install() is True
        instance = parallelization._PARALLELIZERS["WanTransformer3DModel"]
        assert isinstance(instance, parallelization.WanModelParallelizer)

        calls, root = [], []
        real_sharding = parallelization.apply_fsdp2_sharding_recursively

        # wraps() keeps the real signature visible, which is what the repair reads.
        @functools.wraps(real_sharding)
        def record_sharding(*a, **kw):
            calls.append((a, kw))

        monkeypatch.setattr(parallelization, "apply_fsdp2_sharding_recursively", record_sharding)
        monkeypatch.setattr(parallelization, "fully_shard", lambda model, **kw: root.append(kw) or model)
        monkeypatch.setattr(parallelization, "get_fsdp_dp_mesh", lambda *a, **kw: None)
        instance.calls = calls
        instance.root = root
        return instance

    @staticmethod
    def mesh():
        return {"tp": types.SimpleNamespace(size=lambda: 1)}

    def test_selective_and_reshard_both_take_effect(self, sidecar):
        from nemo_automodel.components.distributed.activation_checkpointing import (
            SELECTIVE_AC_WRAPPER_FLAG,
        )

        model = tiny_wan()
        sidecar._apply(
            model,
            self.mesh(),
            activation_checkpointing="selective",
            reshard_after_forward=False,
            enable_compile=False,
        )
        assert all(getattr(b, SELECTIVE_AC_WRAPPER_FLAG, False) for b in model.blocks)
        (_args, kwargs) = sidecar.calls[-1]
        assert kwargs["reshard_after_forward"] is False

    def test_the_root_keeps_upstreams_setting(self, sidecar):
        """Only the per-block call is filled; the root stays False, FSDP2's root default."""
        sidecar._apply(tiny_wan(), self.mesh(), reshard_after_forward=True)
        (_args, kwargs) = sidecar.calls[-1]
        assert kwargs["reshard_after_forward"] is True
        assert sidecar.root[-1]["reshard_after_forward"] is False

    def test_full_stays_upstreams(self, sidecar):
        from nemo_automodel.components.distributed.activation_checkpointing import (
            SELECTIVE_AC_WRAPPER_FLAG,
        )

        model = tiny_wan()
        sidecar._apply(model, self.mesh(), activation_checkpointing=True)
        assert all(is_checkpoint_wrapped(b) for b in model.blocks)
        assert not any(getattr(b, SELECTIVE_AC_WRAPPER_FLAG, False) for b in model.blocks)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
