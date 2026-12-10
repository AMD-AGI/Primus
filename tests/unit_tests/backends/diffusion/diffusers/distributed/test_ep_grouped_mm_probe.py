###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################
"""The standalone grouped_mm check (``tools/diffusion_parity/grouped_mm_probe.py``) on CPU with the slicing reference instead of Turbo: its
cases, its zero-group check and its refusal check run, and a broken grouped path is reported as a failure. The real op on a GPU is not covered here."""

import importlib.util
import os

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from primus.backends.diffusion.diffusers.distributed import (  # noqa: E402
    ep_token_choice as tc,
)

_PATH = os.path.join(
    os.path.dirname(__file__), *([".."] * 6), "tools", "diffusion_parity", "grouped_mm_probe.py"
)
_spec = importlib.util.spec_from_file_location("grouped_mm_probe", os.path.abspath(_PATH))
gmm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gmm)


@pytest.fixture(autouse=True)
def _small_shapes(monkeypatch):
    monkeypatch.setitem(gmm.SHAPES, "tiny", dict(E=8, H=32, I=16, T=64, k=2))


@pytest.mark.parametrize("mix", ["balanced", "zero_groups", "skewed", "one_hot", "single_expert"])
def test_probe_case_passes_with_the_reference_gemm(mix):
    rec = gmm.run_case("tiny", mix, "cpu", iters=2, use_reference_gemm=True)
    assert rec["passed"], rec
    if mix in ("zero_groups", "one_hot"):
        assert rec["zero_experts"] >= 2 and rec["empty_expert_wgrad_exactly_zero"] is True
    assert rec["ms_grouped"] > 0 and "host_reads_loop_tolist" in rec


def test_probe_single_expert_zero_tokens_expects_the_documented_error():
    rec = gmm.run_case("tiny", "single_expert_zero", "cpu", use_reference_gemm=True)
    assert rec["passed"] and "#764" in rec["error"]


def test_probe_counts_are_exact_and_zero_groups_are_several():
    for mix in ("zero_groups", "one_hot"):
        counts = gmm.make_counts(mix, 16, 500)
        assert sum(counts) == 500 and sum(c == 0 for c in counts) >= 2


def test_probe_reports_a_broken_grouped_path(monkeypatch):
    def broken(a, b, group_lens, group_offs):
        return gmm.reference_grouped_gemm(a, b, group_lens, group_offs) * 1.2

    monkeypatch.setattr(tc, "turbo_grouped_gemm", lambda: broken)
    # run_case swaps in the reference when asked; without it the (patched) factory is used as the "real" op
    rec = gmm.run_case("tiny", "balanced", "cpu", iters=2, time_it=False)
    assert not rec["passed"]


def test_probe_main_cpu_selftest(capsys, tmp_path):
    rc = gmm.main(
        [
            "--device",
            "cpu",
            "--reference-gemm",
            "--shapes",
            "reduced",
            "--mixes",
            "balanced,zero_groups",
            "--iters",
            "2",
            "--out",
            str(tmp_path),
        ]
    )
    assert rc == 0
    assert (tmp_path / "grouped_mm_probe.json").exists()
    assert "failed=[]" in capsys.readouterr().out


def test_probe_zero_groups_needs_four_experts_and_main_skips_them(capsys):
    with pytest.raises(ValueError, match="at least 4 experts"):
        gmm.make_counts("zero_groups", 2, 100)
    rc = gmm.main(
        [
            "--device",
            "cpu",
            "--reference-gemm",
            "--shapes",
            "reduced_ep4",
            "--mixes",
            "zero_groups,balanced",
            "--iters",
            "2",
            "--no-time",
        ]
    )
    out = capsys.readouterr().out
    assert (
        rc == 0 and len([ln for ln in out.splitlines() if ln.startswith("GMM_CHECK ")]) == 1
    )  # only "balanced" ran
