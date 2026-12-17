###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU tests for ``primus_perf.inductor_combo_kernels`` / ``primus_perf.inductor_coordinate_descent_tuning``.

WHAT THESE ARE DEFENDING:
  A key set to true turns the Inductor option of the same name on, before the recipe compiles anything,
  and every rank logs ``[PrimusInductorOptions] on: <names>``. A key left false (the default) leaves
  Inductor alone: no import, no log line, and an option already set from elsewhere (the environment,
  another feature) stays set. Nothing here compiles, so no GPU is needed.
"""

import pytest

pytest.importorskip("torch")
import torch._inductor.config as inductor_config  # noqa: E402

from primus.backends.automodel import options  # noqa: E402
from primus.backends.automodel.patches import (  # noqa: E402
    inductor_options_patches as P,
)
from primus.core.patches import PatchContext  # noqa: E402
from primus.core.patches.patch_registry import PatchRegistry  # noqa: E402

KEYS = {name: P.KEY_PREFIX + name for name in P.INDUCTOR_OPTIONS}


@pytest.fixture
def inductor(monkeypatch):
    """Inductor's config with both options off; monkeypatch restores what was there."""
    for name in P.INDUCTOR_OPTIONS:
        monkeypatch.setattr(inductor_config, name, False)
    return inductor_config


@pytest.fixture
def logged(monkeypatch):
    lines = []
    monkeypatch.setattr(P, "log_rank_all", lambda msg, *args, **kwargs: lines.append(msg))
    return lines


def _ctx():
    return PatchContext(backend="automodel", phase="before_train", extra={})


class TestKeysOff:
    @pytest.mark.parametrize("off_keys", [(), (KEYS["combo_kernels"],), tuple(KEYS.values())])
    def test_false_touches_nothing(self, off_keys, set_option, inductor, logged, monkeypatch):
        for key in off_keys:
            set_option(key, False)
        monkeypatch.setattr(P, "_inductor_config", lambda: pytest.fail("Inductor's config was touched"))
        assert P.apply_inductor_options() == []
        assert logged == []
        assert inductor.combo_kernels is False and inductor.coordinate_descent_tuning is False

    def test_patch_is_skipped(self, set_option):
        set_option(KEYS["combo_kernels"], False)
        patch = PatchRegistry.get("automodel.inductor_options")
        assert patch is not None and patch.phase == "before_train"
        assert P._enabled(_ctx()) is False

    @pytest.mark.parametrize("name", P.INDUCTOR_OPTIONS)
    def test_option_set_elsewhere_stays_set(self, name, set_option, inductor, logged, monkeypatch):
        monkeypatch.setattr(inductor, name, True)  # e.g. TORCHINDUCTOR_COMBO_KERNELS=1 where torch reads it
        for key in KEYS.values():
            set_option(key, False)
        assert P.apply_inductor_options() == []
        assert getattr(inductor, name) is True
        assert all(getattr(inductor, other) is False for other in P.INDUCTOR_OPTIONS if other != name)
        assert logged == []


class TestKeysOn:
    @pytest.mark.parametrize("name", P.INDUCTOR_OPTIONS)
    def test_true_sets_only_its_option(self, name, set_option, inductor, logged):
        set_option(KEYS[name], True)
        assert P.apply_inductor_options() == [name]
        assert getattr(inductor, name) is True
        assert all(getattr(inductor, other) is False for other in P.INDUCTOR_OPTIONS if other != name)
        assert logged == [f"[PrimusInductorOptions] on: {name}"]

    def test_combo_kernels_log_line(self, set_option, inductor, logged):
        set_option("primus_perf.inductor_combo_kernels", True)
        P.apply_inductor_options()
        assert logged == ["[PrimusInductorOptions] on: combo_kernels"]

    def test_both_on_one_line(self, set_option, inductor, logged):
        for key in KEYS.values():
            set_option(key, True)
        assert P.apply_inductor_options() == list(P.INDUCTOR_OPTIONS)
        assert inductor.combo_kernels is True and inductor.coordinate_descent_tuning is True
        assert logged == ["[PrimusInductorOptions] on: combo_kernels, coordinate_descent_tuning"]

    def test_string_value_from_the_command_line(self, set_option, inductor, logged):
        set_option(KEYS["combo_kernels"], "true")
        assert P.apply_inductor_options() == ["combo_kernels"]
        assert inductor.combo_kernels is True

    def test_malformed_value_raises(self, set_option, inductor):
        set_option(KEYS["combo_kernels"], "maybe")
        with pytest.raises(ValueError, match="inductor_combo_kernels"):
            P.apply_inductor_options()
        assert inductor.combo_kernels is False

    def test_patch_applies(self, set_option, inductor, logged):
        set_option(KEYS["combo_kernels"], True)
        patch = PatchRegistry.get("automodel.inductor_options")
        assert P._enabled(_ctx()) is True
        patch.apply(_ctx())
        assert inductor.combo_kernels is True
        assert logged == ["[PrimusInductorOptions] on: combo_kernels"]


def test_keys_are_declared():
    options.load({"primus_perf": dict.fromkeys((k.split(".", 1)[1] for k in KEYS.values()), True)})
    assert options.undeclared() == []
