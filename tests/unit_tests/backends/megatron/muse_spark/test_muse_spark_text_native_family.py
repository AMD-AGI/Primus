###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""CPU tests of the Muse Spark (``muse_spark_text``) family registration as the posttrain hook
uses it, beyond the detection and option tests in ``test_muse_spark_cpu.py``:

* the family's option and its ``dtype_from_config`` hook reach ``convert()`` through the
  hook's ``_native_main``, and the keywords of the hook's actual call bind to the real
  ``convert()`` signature;
* registering the families (``load_family_modules()``) imports no Muse Spark loader or model
  code, nor torch / megatron, beyond what importing the registry itself already did (fresh
  interpreter).
"""

import importlib
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import primus
from primus.backends.megatron.checkpoint import native_convert_common as common
from primus.backends.megatron.checkpoint import native_loader_muse_spark as conv
from primus.backends.megatron.checkpoint import (
    native_loader_muse_spark_text as conv_text,
)
from primus.backends.megatron.checkpoint import native_registry as registry
from tests.unit_tests.backends.megatron.muse_spark.test_muse_spark_cpu import (
    _convert_hook,
)

_REPO = Path(primus.__file__).resolve().parent.parent


def _registered_muse_spark_family():
    """The registered muse_spark family. A test elsewhere (test_native_family_registry.py)
    can restore a registry snapshot taken before native_families/muse_spark.py was imported,
    while the module stays in sys.modules (load_family_modules() is then a no-op): reload the
    registration module so this test does not depend on the order the tests run in."""
    registry.load_family_modules()
    if "muse_spark" not in registry._FAMILIES:
        importlib.reload(importlib.import_module(f"{registry.FAMILY_PACKAGE}.muse_spark"))
    return registry.get_family("muse_spark")


def test_the_hook_passes_the_option_and_text_dtype_to_convert(tmp_path, monkeypatch):
    # end to end through the hook's _native_main: native_ckpt_max_params (the family's
    # NativeOption) reaches convert(max_params=...), and the dtype convert() gets comes from
    # the family's dtype_from_config: text_config's dtype (fp32), not the wrapper's dtype
    # (fp16) nor the registry's default (bf16). The keywords the hook actually passes must
    # bind to the real convert()'s signature (a keyword the hook adds later and convert()
    # lacks fails here, not at conversion time).
    real_signature = inspect.signature(conv_text.convert)
    _registered_muse_spark_family()
    hook = _convert_hook()
    monkeypatch.setattr(common, "ensure_megatron_on_path", lambda: "")
    monkeypatch.setattr(common, "apply_convert_patches", lambda **k: 0)
    # prepare's fail-fast fit check parses the training config: not under test here
    monkeypatch.setattr(conv, "check_training_fits", lambda ctx, **k: None)
    monkeypatch.setattr(hook, "_config_reader", lambda config_file: {"native_ckpt_max_params": 10**12}.get)
    monkeypatch.setenv("NODE_RANK", "0")
    calls = []

    def convert(*args, **kwargs):
        real_signature.bind(*args, **kwargs)  # TypeError if the real convert() cannot take it
        calls.append(kwargs)
        (tmp_path / "out" / "release").mkdir(parents=True)
        (tmp_path / "out" / common.TRACKER_FILENAME).write_text("release")

    monkeypatch.setattr(conv_text, "convert", convert)
    cfg = {
        "architectures": ["MuseSparkForConditionalGeneration"],
        "model_type": "muse_spark",
        "dtype": "float16",
        "text_config": {"model_type": "muse_spark_text", "dtype": "float32"},
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    experiment = {"tp": 1, "pp": 1, "ep": 1, "ckpt_format": "torch_dist"}
    out = str(tmp_path / "out")
    hook._native_main(str(tmp_path), {"out": out, "ckpt_format": None}, experiment, config_file="exp.yaml")
    assert len(calls) == 1
    assert calls[0]["max_params"] == 10**12
    assert calls[0]["dtype"] == "fp32"


# Run in a fresh interpreter. Importing the registry already imports torch and the primus
# package's own modules (package __init__ side effects), so the check compares sys.modules
# before and after load_family_modules(): what the registration step itself imports.
_FRESH_REGISTRATION_CHECK = """
import sys
from primus.backends.megatron.checkpoint import native_registry as r
before = set(sys.modules)
r.load_family_modules()
assert 'muse_spark' in r._FAMILIES, r._LOAD_ERRORS
new = sorted(set(sys.modules) - before)
heavy = ('torch', 'megatron', 'transformer_engine')
bad = [
    m for m in new
    if ('muse_spark' in m and '.native_families.' not in m) or m.split('.')[0] in heavy
]
assert not bad, bad
"""


def test_registering_the_families_imports_no_muse_spark_code():
    # load_family_modules() registers muse_spark, but imports neither its converter nor the
    # Muse Spark model / transformer / patch modules, nor torch or megatron: the registration
    # names the converter and its hooks as strings, imported only when it converts
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [str(_REPO), os.environ.get("PYTHONPATH")])),
    }
    proc = subprocess.run(
        [sys.executable, "-c", _FRESH_REGISTRATION_CHECK],
        cwd=_REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
