###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The CPU guard of the parity tools (``tools/diffusion_parity``, outside the package): the fp32 M1 gradient
census on a tiny Wan against the native Wan, and the Flux P3 loss check on tiny models in fp32. The rest of the parity
tests live next to the tools (``pytest tools/diffusion_parity/tests``). This guard takes about 10 s and sits in the unit
directory; it needs the pinned diffusers, so the stock CI image skips it."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("triton")  # the native Flux layers import triton at import time

_TOOLS = Path(__file__).resolve().parents[5] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from diffusion_parity import wan_census as wc  # noqa: E402
from diffusion_parity.tests.test_flux_loss_parity import (  # noqa: E402,F401
    test_p3_loss_matches_the_native_pipeline_with_real_tiny_models_fp32 as test_flux_p3_tiny_loss_fp32,
)
from diffusion_parity.tests.wan_traj_helpers import make_tiny_run  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return make_tiny_run(tmp_path_factory.mktemp("m1tiny"))


def _cudnn_flags_settable() -> bool:
    """``False`` when torch froze its global backend flags (``torch.backends.disable_global_flags()``).

    Importing ``torch.testing._internal.common_utils`` (a test module that does so is collected in the full
    ``tests/unit_tests`` run) freezes them for the whole process; the census then cannot set ``cudnn.allow_tf32``.
    """
    try:
        torch.backends.cudnn.allow_tf32 = torch.backends.cudnn.allow_tf32
    except RuntimeError:
        return False
    return True


def test_wan_m1_fp32_gradient_census_on_a_tiny_wan(tiny, tmp_path, fresh_options):
    if not _cudnn_flags_settable():
        pytest.skip(
            "torch global backend flags are frozen in this process (disable_global_flags); the census sets them"
        )
    meta = wc.run(
        wc.parse_args(["--weights", tiny[0], "--data", tiny[1], "--seed", "5", "--out", str(tmp_path)])
    )
    assert meta["status"] == "ok", meta.get("traceback")
    assert meta["verdict"]["M1"]["pass"], meta["verdict"]["M1"]
    assert (tmp_path / "census.json").exists()
