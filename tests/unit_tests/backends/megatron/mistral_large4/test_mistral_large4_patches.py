###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Mistral Large 4: CPU tests of the patches, the shared layout helpers, the PP latent carrier,
the posttrain hook's family resolution and the model-provider registration."""

import importlib.util
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# isort: split
# the modules under test import Megatron-LM: skip (not error) where it is not installed
pytest.importorskip("megatron.core")
# isort: split

from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
    RUN_MARK,
    is_mistral_large4_run,
    kv_carrier_needed,
    kv_sharing_active,
    moe_layer_freq_list,
)
from primus.backends.megatron.patches import (
    mistral_large4_args_patches,
    mistral_large4_pp_shape_patches,
)
from primus.core.patches.context import PatchContext
from primus.core.utils.flag_utils import config_flag

RELEASE_KV = [*range(39), 35, 40, 41, 42, 35] + [x for i in range(44, 72, 4) for x in (i, i + 1, i + 2, 35)]
REPO = Path(__file__).resolve().parents[5]


# the real lookup, before the autouse fixture below replaces it in each test
_REAL_GLOBAL_ARGS = mistral_large4_pp_shape_patches._global_args


@pytest.fixture(autouse=True)
def _pp_carrier_run(monkeypatch):
    """The PP shape wrappers decide at call time from Megatron's global args (``_global_args``).
    Each test runs with the args of a PP 2 run with KV sharing (the wrappers add the rows); a test
    that needs another run replaces ``holder["args"]`` (None: no global args)."""
    holder = {
        "args": SimpleNamespace(
            pipeline_model_parallel_size=2,
            num_layers=4,
            kv_source_layers=[0, 1, 2, 1],
            no_rope_layers=[1, 0, 1, 0],
            **{RUN_MARK: True},  # this model's run after get_model (model_type is then an enum)
        )
    }
    monkeypatch.setattr(mistral_large4_pp_shape_patches, "_global_args", lambda: holder["args"])
    return holder


@pytest.fixture(autouse=True)
def _fresh_run_layout(monkeypatch):
    """Each test starts with no recorded layout, and a layout one test records (the layer-lists
    patch writes the module-level ``_RUN_LAYOUT``) is dropped after it, not seen by later tests."""
    monkeypatch.setattr(
        mistral_large4_args_patches, "_RUN_LAYOUT", {"cfg_file": None, "num_layers": None, "cfg": None}
    )
    monkeypatch.setattr(mistral_large4_args_patches, "_SAVE_RUN", {"params": None})
    # the ROCm-only workspace patch's condition reads torch.version.hip; tests run as on ROCm (a
    # test of the CUDA case replaces it)
    monkeypatch.setattr(mistral_large4_args_patches, "_on_rocm", lambda: True)


def _ctx(phase, backend_args=None, params=None):
    return PatchContext(
        backend="megatron",
        phase=phase,
        extra={"backend_args": backend_args, "module_config": SimpleNamespace(params=params)},
    )


# ---- shared layout helpers ------------------------------------------------------------------
@pytest.mark.parametrize(
    "k,n,experts,want",
    [
        (1, 4, 8, [0, 1, 1, 1]),
        (0, 3, 8, [1, 1, 1]),
        (4, 4, 8, [0, 0, 0, 0]),
        (None, 3, 8, [0, 1, 1]),
        (1, 3, 0, [0, 0, 0]),
        (1, 3, None, [0, 0, 0]),
        ("", 3, 8, [0, 1, 1]),  # blank: unset, as in normalize_layer_list
        ("2", 4, 8, [0, 0, 1, 1]),
        (2.0, 4, 8, [0, 0, 1, 1]),
    ],
)
def test_moe_layer_freq_list(k, n, experts, want):
    assert moe_layer_freq_list(k, n, experts) == want


def test_moe_layer_freq_list_num_experts_and_all_dense():
    assert moe_layer_freq_list(4, 4, 8) == [0, 0, 0, 0]  # the patch warns about this case
    with pytest.raises(ValueError, match="first_k_dense_replace 100 > num_layers 4"):
        moe_layer_freq_list(100, 4, 8)  # a mistyped depth: refused, not a dense model
    assert moe_layer_freq_list(100, 4, None) == [0, 0, 0, 0]  # no experts: dense anyway
    assert moe_layer_freq_list(1, 4, " ") == [0, 0, 0, 0]  # blank: unset, as everywhere here
    # num_experts is parsed as first_k_dense_replace is: an env-substituted "8" is taken
    assert moe_layer_freq_list("2", 4, "8") == [0, 0, 1, 1]
    for bad in (-1, "x", 1.5, True):
        with pytest.raises(ValueError, match="num_experts"):
            moe_layer_freq_list(1, 4, bad)
    with pytest.raises(ValueError, match="num_layers"):
        moe_layer_freq_list(1, -1, 8)
    # a bad first_k_dense_replace is refused also without experts
    for experts in (None, 0):
        with pytest.raises(ValueError, match="first_k_dense_replace"):
            moe_layer_freq_list(2.7, 4, experts)
    # kv_sharing_active parses num_layers the same way: "4.0" taken, 4.7 refused (not truncated),
    # also when the list is unset
    assert kv_sharing_active([0, 1, 2, 1], "4.0") is True
    with pytest.raises(ValueError, match="num_layers"):
        kv_sharing_active([0, 1, 2, 1], 4.7)
    for bad in (-1, "x"):
        with pytest.raises(ValueError, match="num_layers"):
            kv_sharing_active(None, bad)
    # the lists are checked whatever the PP size and whether or not KV is shared
    with pytest.raises(ValueError, match="num_layers"):
        kv_carrier_needed([0, 5], "x", 1)
    with pytest.raises(ValueError, match="no_rope_layers"):
        kv_sharing_active(None, 2, [7, 7])
    # kv_carrier_needed parses the pipeline size the same way
    assert kv_carrier_needed([0, 1, 2, 1], 4, "2.0") is True
    assert kv_carrier_needed([0, 1, 2, 1], 4, None) is False  # unset: PP 1
    for bad in (2.7, 1.9, 0, -3):
        with pytest.raises(ValueError, match="pipeline_model_parallel_size"):
            kv_carrier_needed([0, 1, 2, 1], 4, bad)


def test_hf_layer_lists_checks_num_hidden_layers():
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        hf_layer_lists,
    )

    with pytest.raises(ValueError, match="num_hidden_layers"):
        hf_layer_lists({})
    with pytest.raises(ValueError, match="num_hidden_layers"):
        hf_layer_lists({"num_hidden_layers": 2.7})


def test_holds_megatron_checkpoint_empty_path_is_not_the_cwd(tmp_path, monkeypatch):
    from pathlib import Path

    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        holds_megatron_checkpoint,
    )

    (tmp_path / "latest_checkpointed_iteration.txt").write_text("release")
    monkeypatch.chdir(tmp_path)
    for empty in (Path(""), "", " ", None, ".", "./", " . "):
        assert holds_megatron_checkpoint(empty) is False
    assert holds_megatron_checkpoint(tmp_path) is True


def test_normalize_layer_list_refuses_bad_num_layers_and_odd_literals():
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        normalize_layer_list,
    )

    with pytest.raises(ValueError, match="num_layers -1"):
        normalize_layer_list([0, 1], -1, "x", int)
    with pytest.raises(ValueError, match="not a list literal"):
        normalize_layer_list("{[1]: 2}", 2, "x", int)


@pytest.mark.parametrize("value", [None, "3", 3, "[1, ", "[None, 1]", [], [1.7, 0.2], [True, False]])
def test_normalize_layer_list_refuses(value):
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        normalize_layer_list,
    )

    with pytest.raises(ValueError, match="no_rope_layers"):
        normalize_layer_list(value, 2, "no_rope_layers", int)


@pytest.mark.parametrize("value", [None, "", "  "])
def test_kv_sharing_active_blank_is_unset(value):
    """A blank kv_source_layers (or no_rope_layers) is unset, as for the model config."""
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        kv_sharing_active,
    )

    assert kv_sharing_active(value, 4) is False
    assert kv_sharing_active([0, 1, 2, 1], 4, no_rope_layers=value) is True


@pytest.mark.parametrize("value", [None, "", "  "])
def test_normalize_layer_list_blank_is_unset(value):
    """A blank string (an unset env-substituted value) takes the default, like None."""
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        normalize_layer_list,
    )

    assert normalize_layer_list(value, 3, "no_rope_layers", int, 1) == [1, 1, 1]


def test_normalize_layer_list_accepts_any_sequence_and_integral_entries():
    """A ListConfig-like sequence and numpy integers are accepted; entries come back as int."""
    import collections.abc

    import numpy as np

    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        normalize_layer_list,
    )

    class Seq(collections.abc.Sequence):  # what an OmegaConf ListConfig looks like to the check
        def __init__(self, items):
            self._items = items

        def __getitem__(self, i):
            return self._items[i]

        def __len__(self):
            return len(self._items)

    out = normalize_layer_list(Seq([np.int64(1), np.int32(0)]), 2, "no_rope_layers", int)
    assert out == [1, 0] and all(type(v) is int for v in out)
    assert normalize_layer_list(Seq(["full", "shared"]), 2, "indexer_types", str) == ["full", "shared"]


def test_moe_layer_freq_list_refuses_negative_k():
    with pytest.raises(ValueError):
        moe_layer_freq_list(-2, 4, 8)


def test_first_k_dense_count_reads_integral_text():
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        first_k_dense_count,
    )

    assert first_k_dense_count("1.0") == 1 and first_k_dense_count(" 2 ") == 2
    for bad in ("1.5", "inf", "nan"):
        with pytest.raises(ValueError, match="first_k_dense_replace"):
            first_k_dense_count(bad)


def test_check_layer_list_refuses_a_leading_shared_indexer():
    """The layout helper applies the model config's rule: layer 0 cannot be a 'shared' indexer
    layer (no earlier top-k to reuse); a later 'shared' layer is accepted."""
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        check_layer_list,
    )

    with pytest.raises(ValueError, match="layer 0 has no earlier top-k"):
        check_layer_list("indexer_types", ["shared", "full"])
    assert check_layer_list("indexer_types", ["full", "shared"]) == ["full", "shared"]


def test_normalize_layer_list_takes_a_numpy_array():
    np = pytest.importorskip("numpy")
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        normalize_layer_list,
    )

    assert normalize_layer_list(np.array([1, 1, 0]), 3, "no_rope_layers", int) == [1, 1, 0]


@pytest.mark.parametrize("bad", [(-5, 512, 7168), (2.7, 512, 7168), (8, 512, 0), (True, 512, 7168)])
def test_kv_carrier_rows_refuses_bad_sizes(bad):
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        kv_carrier_rows,
    )

    with pytest.raises(ValueError, match="kv_carrier_rows"):
        kv_carrier_rows(*bad)
    assert kv_carrier_rows(0, 512, 7168) == 0 and kv_carrier_rows(8, 512, 7168) == 1


@pytest.mark.parametrize("k", [2.7, "x", True])
def test_moe_layer_freq_list_refuses_a_non_integral_k(k):
    with pytest.raises(ValueError, match="first_k_dense_replace"):
        moe_layer_freq_list(k, 4, 8)


def test_kv_sharing_helpers():
    assert len(RELEASE_KV) == 72
    assert kv_sharing_active(RELEASE_KV, 72) and not kv_sharing_active(RELEASE_KV, 39)
    assert kv_sharing_active(str(RELEASE_KV), 40)
    assert not kv_sharing_active(None, 4)
    assert kv_carrier_needed(RELEASE_KV, 72, 6) and not kv_carrier_needed(RELEASE_KV, 72, 1)
    assert not kv_carrier_needed(RELEASE_KV, 8, 2)


# ---- args patches ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "n,k_args,k_params,want",
    [
        (4, 1, None, [0, 1, 1, 1]),
        (8, None, 1, [0] + [1] * 7),
        (3, 3, None, [0, 0, 0]),
        (2, None, None, [0, 1]),
    ],
)
def test_moe_layer_freq_patch(n, k_args, k_params, want, monkeypatch):
    # build_args: model_type and first_k_dense_replace are Primus keys, only in the module params
    args = SimpleNamespace(num_layers=n, num_experts=16, moe_layer_freq=1)  # the preset's value
    if k_args is not None:
        args.first_k_dense_replace = k_args
    params = SimpleNamespace(model_type="mistral_large4", moe_layer_freq=1)
    if k_params is not None:
        params.first_k_dense_replace = k_params
    ctx = _ctx("build_args", args, params)
    assert mistral_large4_args_patches._is_mistral_large4(ctx)
    warned = []
    monkeypatch.setattr(mistral_large4_args_patches, "warning_rank_0", lambda m, *a, **k: warned.append(m))
    mistral_large4_args_patches.patch_mistral_large4_moe_layer_freq(ctx)
    assert args.moe_layer_freq == want
    assert params.moe_layer_freq == want  # written to the module params too
    # every layer dense with experts set: one warning saying so
    assert (len(warned) == 1 and "every layer is dense" in warned[0]) is (1 not in want)


# the GPU-only packages megatron.training.arguments imports (through its model imports)
_GPU_ONLY_DEPENDENCIES = ("fla", "mamba_ssm", "causal_conv1d", "transformer_engine")


@pytest.fixture
def megatron_moe_freq_type():
    """Megatron's real ``moe_freq_type`` (``megatron.training.arguments``), the parser the patch
    calls; the tests that need it are skipped, naming the error, only where a GPU-only dependency
    (fla, mamba_ssm, ...) is missing or needs a GPU at import; any other import error fails."""
    try:
        import megatron.training.arguments  # noqa: F401
    except ModuleNotFoundError as e:
        # only a missing optional GPU dependency skips; a missing Megatron or a renamed module fails
        if (e.name or "").split(".")[0] not in _GPU_ONLY_DEPENDENCIES:
            raise
        pytest.skip(f"Megatron's parser (megatron.training.arguments) does not import here: {e!r}")
    except RuntimeError as e:
        # a GPU-only dependency (mamba_ssm through fla) queries the device at import on a host
        # without a GPU: torch says "No CUDA GPUs are available" or, on ROCm, "No HIP GPUs are available"
        if not re.search(r"No (CUDA|HIP) GPUs are available", str(e)):
            raise
        pytest.skip(f"Megatron's parser (megatron.training.arguments) needs a GPU to import: {e!r}")


_ACCEPTS = [
    (1, 1, [0, 1, 1, 1]),  # the preset (Megatron's default): derived
    (1, 2, [0, 0, 1, 1]),  # a non-default k (user or checkpoint) needs no moe_layer_freq override
    ("([0]*1+[1]*3)", 1, [0, 1, 1, 1]),
    ("[0, 0, 1, 1]", 2, [0, 0, 1, 1]),
    ([0, 1, 1, 1], 1, [0, 1, 1, 1]),
    ("1", 1, [0, 1, 1, 1]),  # the CLI / env spelling of the default
    (" 1 ", 2, [0, 0, 1, 1]),
    ("[1]*4", 0, [1, 1, 1, 1]),  # Megatron's other expression spellings
    ("[0]+[1]*3", 1, [0, 1, 1, 1]),
]


def _accepts(given, k, want):
    params = SimpleNamespace(model_type="mistral_large4")
    args = SimpleNamespace(num_layers=4, num_experts=16, first_k_dense_replace=k, moe_layer_freq=given)
    mistral_large4_args_patches.patch_mistral_large4_moe_layer_freq(_ctx("build_args", args, params))
    assert args.moe_layer_freq == want


# only a string reaches Megatron's moe_freq_type: the int / list cases run without it (on a CPU
# host too), the string cases need the fixture
@pytest.mark.parametrize("given,k,want", [c for c in _ACCEPTS if not isinstance(c[0], str)])
def test_moe_layer_freq_patch_accepts(given, k, want):
    _accepts(given, k, want)


@pytest.mark.parametrize("given,k,want", [c for c in _ACCEPTS if isinstance(c[0], str)])
def test_moe_layer_freq_patch_accepts_expression(given, k, want, megatron_moe_freq_type):
    _accepts(given, k, want)


DISAGREES = "disagrees with first_k_dense_replace"
NOT_SUPPORTED = "is not supported"
NOT_01 = "is not a list of 0 / 1"
NOT_EXPR = "Megatron list expression"


_REFUSES = [
    ([1, 1, 1, 1], DISAGREES),
    ("([0]*1+[1]*1)*2", DISAGREES),  # evaluates, but to a different layout
    ("([0]*1+[1]*71)", DISAGREES),  # wrong length
    ([0, 1, 1, 1, 1], DISAGREES),
    ("([0]*3+[1]*N)", NOT_EXPR),
    ("garbage", NOT_EXPR),
    ("__import__('os')", NOT_EXPR),
    ("[1]*'4'", NOT_EXPR),
    ("1 0", NOT_EXPR),  # a missing separator, not the number 10
    ("[0, 1 1, 1]", NOT_EXPR),
    (2, NOT_SUPPORTED),
    ("2", NOT_SUPPORTED),
    ([False, True, True, True], NOT_01),
    ([None, 1, 1, 1], NOT_01),
]


def _refuses(given, match):
    """A list that disagrees with first_k_dense_replace, a wrong length or an unparsable value
    raises (never silently replaced), each with the message of its branch."""
    params = SimpleNamespace(model_type="mistral_large4")
    args = SimpleNamespace(num_layers=4, num_experts=16, first_k_dense_replace=1, moe_layer_freq=given)
    with pytest.raises(ValueError, match=re.escape(match)):
        mistral_large4_args_patches.patch_mistral_large4_moe_layer_freq(_ctx("build_args", args, params))


@pytest.mark.parametrize("given,match", [c for c in _REFUSES if not isinstance(c[0], str)])
def test_moe_layer_freq_patch_refuses(given, match):
    _refuses(given, match)


@pytest.mark.parametrize("given,match", [c for c in _REFUSES if isinstance(c[0], str)])
def test_moe_layer_freq_patch_refuses_expression(given, match, megatron_moe_freq_type):
    _refuses(given, match)


def test_moe_layer_freq_patch_other_models():
    """The registered patch's condition (not only the helper) is False for another model and True
    for this one, with the same args."""
    from primus.core.patches.patch_registry import PatchRegistry

    args = SimpleNamespace(num_layers=2, num_experts=16, first_k_dense_replace=1, moe_layer_freq=1)
    ctx = _ctx("build_args", args, SimpleNamespace(model_type="gpt"))
    patch = PatchRegistry.get("megatron.mistral_large4.moe_layer_freq")
    assert patch.condition(ctx) is False
    # the same args on this model: selected
    assert patch.condition(_ctx("build_args", args, SimpleNamespace(model_type="mistral_large4"))) is True


@pytest.mark.parametrize(
    "tp,etp,ep,deepep,hit",
    [
        (1, None, 1, True, True),
        (2, None, 1, True, False),
        (2, 1, 1, True, True),  # TP2 with expert-TP 1 and EP1: one expert rank (the proxy's TP2 layout)
        (1, None, 8, True, False),
        (2, 1, 4, True, False),
        (1, None, 1, False, False),
    ],
)
def test_deepep_single_rank(tp, etp, ep, deepep, hit, monkeypatch):
    monkeypatch.setattr(
        mistral_large4_args_patches, "turbo_enabled", lambda a: config_flag(a, "enable_primus_turbo", False)
    )
    params = SimpleNamespace(
        enable_primus_turbo=True,
        model_type="mistral_large4",
        tensor_model_parallel_size=tp,
        expert_tensor_parallel_size=etp,
        expert_model_parallel_size=ep,
        use_turbo_deepep=deepep,
        moe_token_dispatcher_type="flex",
        moe_enable_deepep=True,
    )
    ctx = _ctx("setup", params=params)
    assert mistral_large4_args_patches._deepep_unusable(ctx) is hit
    params.model_type = "deepseek_v3"  # the same layout on another model: never selected
    assert not mistral_large4_args_patches._deepep_unusable(ctx)
    params.model_type = "mistral_large4"
    # Primus-Turbo off (master switch): Megatron's own DeepEP is not touched
    params.enable_primus_turbo = False
    assert not mistral_large4_args_patches._deepep_unusable(ctx)
    params.enable_primus_turbo = True
    if hit:
        mistral_large4_args_patches.patch_mistral_large4_deepep_single_rank(ctx)
        assert params.use_turbo_deepep is False and params.moe_token_dispatcher_type == "alltoall"
        assert params.moe_enable_deepep is False
        # any dispatcher other than flex (user-set allgather, unset) is left as it is; DeepEP is
        # turned off whatever the dispatcher
        for kept in ("allgather", "alltoall", None):
            params.use_turbo_deepep, params.moe_token_dispatcher_type = True, kept
            params.moe_enable_deepep = True
            mistral_large4_args_patches.patch_mistral_large4_deepep_single_rank(ctx)
            assert params.use_turbo_deepep is False and params.moe_token_dispatcher_type == kept
            assert params.moe_enable_deepep is False


@pytest.mark.parametrize(
    "overrides,hit",
    [
        ({}, False),  # plain training: Primus-Turbo grouped GEMM
        ({"use_megatron_fsdp": True}, True),
        ({"ckpt_format": "torch_dist", "save": "/ckpt"}, True),
        ({"ckpt_format": "torch_dist", "load": "CKPT"}, True),
        ({"ckpt_format": "torch_dist", "pretrained_checkpoint": "CKPT"}, True),  # SFT from a checkpoint
        # a load / pretrained_checkpoint directory that holds no checkpoint (resume-if-exists): nothing loaded
        ({"ckpt_format": "torch_dist", "load": "EMPTY"}, False),
        ({"ckpt_format": "torch_dist", "pretrained_checkpoint": "/nonexistent"}, False),
        ({"ckpt_format": "torch_dist", "save": "/ckpt", "use_distributed_optimizer": True}, False),
        ({"ckpt_format": "torch", "save": "/ckpt"}, False),
        ({"ckpt_format": " Torch ", "save": "/ckpt"}, False),  # env-substituted spelling
        ({"ckpt_format": "", "save": "/ckpt"}, True),  # blank: unset, Megatron's default torch_dist
        ({"ckpt_format": None, "save": "/ckpt"}, True),  # unset: Megatron's default torch_dist
        ({"ckpt_format": "torch_dist"}, False),  # nothing saved or loaded: Turbo grouped GEMM kept
        ({"use_megatron_fsdp": True, "use_turbo_grouped_gemm": False}, False),
        ({"tensor_model_parallel_size": 8, "expert_tensor_parallel_size": 8}, True),
        ({"tensor_model_parallel_size": 8, "expert_tensor_parallel_size": 1}, False),
        ({"tensor_model_parallel_size": 2, "expert_tensor_parallel_size": None}, True),  # ETP defaults to TP
        # Primus-Turbo off: its grouped linear is never built, so nothing falls back
        (
            {"enable_primus_turbo": False, "tensor_model_parallel_size": 2, "expert_tensor_parallel_size": 2},
            False,
        ),
        ({"enable_primus_turbo": False, "use_megatron_fsdp": True}, False),
        # moe_grouped_gemm off: the grouped linear is never built, nothing to fall back from
        ({"use_megatron_fsdp": True, "moe_grouped_gemm": False}, False),
        # a save directory that is never written (no periodic save, final save disabled)
        (
            {"ckpt_format": "torch_dist", "save": "/ckpt", "save_interval": 0, "disable_last_saving": True},
            False,
        ),
        (
            {"ckpt_format": "torch_dist", "save": "/ckpt", "save_interval": 100, "disable_last_saving": True},
            True,
        ),
        (
            {
                "ckpt_format": "torch_dist",
                "save": "/ckpt",
                "save_interval": None,
                "disable_last_saving": False,
            },
            True,
        ),
    ],
)
def test_turbo_grouped_gemm_fallback(overrides, hit, monkeypatch, tmp_path):
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_layout as layout,
    )

    ckpt, empty = tmp_path / "ckpt", tmp_path / "empty"
    ckpt.mkdir()
    empty.mkdir()
    (ckpt / "latest_checkpointed_iteration.txt").write_text("release")
    overrides = {k: {"CKPT": str(ckpt), "EMPTY": str(empty)}.get(v, v) for k, v in overrides.items()}

    monkeypatch.setattr(layout.importlib.util, "find_spec", lambda name: object())
    params = SimpleNamespace(
        model_type="mistral_large4",
        enable_primus_turbo=True,
        use_turbo_grouped_gemm=True,
        moe_grouped_gemm=True,
        use_megatron_fsdp=False,
        use_distributed_optimizer=False,
        ckpt_format="torch",
        save=None,
        load=None,
        pretrained_checkpoint=None,
        tensor_model_parallel_size=1,
        expert_tensor_parallel_size=1,
    )
    for k, v in overrides.items():
        setattr(params, k, v)
    ctx = _ctx("setup", params=params)
    assert mistral_large4_args_patches._turbo_grouped_gemm_unusable(ctx) is hit
    params.model_type = "deepseek_v3"  # the same settings on another model: never selected
    assert not mistral_large4_args_patches._turbo_grouped_gemm_unusable(ctx)
    params.model_type = "mistral_large4"
    if hit:
        warned = []
        monkeypatch.setattr(mistral_large4_args_patches, "warning_rank_0", warned.append)
        reason = mistral_large4_args_patches._turbo_grouped_gemm_unusable_reason(params)
        mistral_large4_args_patches.patch_mistral_large4_turbo_grouped_gemm_fallback(ctx)
        assert params.use_turbo_grouped_gemm is False and params.moe_grouped_gemm is False
        assert len(warned) == 1 and reason in warned[0]  # the one reason that applies, as a warning


# ---- PP shape patch -------------------------------------------------------------------------
@pytest.mark.parametrize(
    "model,pp,n,want",
    [
        ("mistral_large4", 6, 72, True),
        ("mistral_large4", 1, 72, False),
        ("mistral_large4", 2, 8, False),
        ("gpt", 6, 72, False),
    ],
)
def test_pp_shape_condition(model, pp, n, want):
    params = SimpleNamespace(
        model_type=model, pipeline_model_parallel_size=pp, num_layers=n, kv_source_layers=str(RELEASE_KV)
    )
    assert (
        mistral_large4_pp_shape_patches._wants_mistral_large4_pp_shape_patch(
            _ctx("before_train", params=params)
        )
        is want
    )


def test_pp_shape_patch_adds_the_latent_rows(monkeypatch):
    """The P2P shape gets ceil(s * kv_lora_rank / h) rows for the packed latent (here s 1024,
    r 16, h 64: 256 rows), on the 1F1B path (stage-local s) and the interleaved path (its
    seq_length, divided by CP and, with SP, TP inside the schedule)."""
    import megatron.core.pipeline_parallel.schedules as sched

    monkeypatch.setattr(sched, "get_tensor_shapes", lambda *a, **k: [(1024, 1, 64), ()])
    monkeypatch.setattr(sched, "forward_backward_pipelining_with_interleaving", lambda **k: k)
    params = SimpleNamespace(
        model_type="mistral_large4",
        pipeline_model_parallel_size=2,
        num_layers=4,
        kv_source_layers=[0, 1, 2, 1],
        kv_lora_rank=16,
        hidden_size=64,
        sequence_parallel=True,
    )
    pgs = SimpleNamespace(cp=SimpleNamespace(size=lambda: 2), tp=SimpleNamespace(size=lambda: 2))
    mistral_large4_pp_shape_patches.patch_mistral_large4_pp_tensor_shape(_ctx("before_train", params=params))
    assert sched.get_tensor_shapes() == [(1024 + 256, 1, 64), ()]
    # 4096 // (cp 2 * tp 2) = 1024 local rows -> 1280; the schedule divides 5120 by 4 again
    out = sched.forward_backward_pipelining_with_interleaving(seq_length=4096, pg_collection=pgs)
    assert out["seq_length"] == 1280 * 4
    # applied again in the same process: not sized twice
    mistral_large4_pp_shape_patches.patch_mistral_large4_pp_tensor_shape(_ctx("before_train", params=params))
    assert sched.get_tensor_shapes() == [(1280, 1, 64), ()]
    assert (
        sched.forward_backward_pipelining_with_interleaving(seq_length=4096, pg_collection=pgs)["seq_length"]
        == 5120
    )
    # another model's wrapper is refused, not taken as already sized
    from primus.backends.megatron.patches.kimi_k3_pp_shape_patches import (
        _make_k3_get_tensor_shapes,
    )

    monkeypatch.setattr(sched, "get_tensor_shapes", _make_k3_get_tensor_shapes(lambda: [(8, 1, 4)], 2))
    with pytest.raises(RuntimeError, match="another patch"):
        mistral_large4_pp_shape_patches.patch_mistral_large4_pp_tensor_shape(
            _ctx("before_train", params=params)
        )


@pytest.mark.parametrize("sequence_parallel,want", [(True, 1282 * 4), (False, 2563 * 2)])
def test_pp_shape_interleaved_divides_by_tp_only_with_sp(monkeypatch, sequence_parallel, want):
    """The interleaved schedule's seq_length is divided by cp x tp with sequence parallelism and by
    cp alone without it (TP 2, CP 2). seq_length 4100 makes the two differ: with SP the stage-local
    s is 1025 (+ ceil(1025 * 16 / 64) = 257 rows), without SP 2050 (+ 513 rows)."""
    import megatron.core.pipeline_parallel.schedules as sched

    monkeypatch.setattr(sched, "get_tensor_shapes", lambda *a, **k: [(1024, 1, 64)])
    monkeypatch.setattr(sched, "forward_backward_pipelining_with_interleaving", lambda **k: k)
    params = SimpleNamespace(
        model_type="mistral_large4",
        pipeline_model_parallel_size=2,
        num_layers=4,
        kv_source_layers=[0, 1, 2, 1],
        kv_lora_rank=16,
        hidden_size=64,
        sequence_parallel=sequence_parallel,
    )
    pgs = SimpleNamespace(cp=SimpleNamespace(size=lambda: 2), tp=SimpleNamespace(size=lambda: 2))
    mistral_large4_pp_shape_patches.patch_mistral_large4_pp_tensor_shape(_ctx("before_train", params=params))
    out = sched.forward_backward_pipelining_with_interleaving(seq_length=4100, pg_collection=pgs)
    assert out["seq_length"] == want
    # the model chunks' config decides at call time, as the schedule reads it (not the args value):
    # applied again with the opposite args value, the wrapper is rebuilt with that value as its
    # fallback, and the chunk's config still decides
    chunk = torch.nn.Module()
    chunk.config = SimpleNamespace(sequence_parallel=sequence_parallel, hidden_size=64)
    params.sequence_parallel = not sequence_parallel
    mistral_large4_pp_shape_patches.patch_mistral_large4_pp_tensor_shape(_ctx("before_train", params=params))
    wrapper = sched.forward_backward_pipelining_with_interleaving
    assert mistral_large4_pp_shape_patches._wire_params(wrapper)["sequence_parallel"] is (
        not sequence_parallel
    )
    out = wrapper(seq_length=4100, pg_collection=pgs, model=[chunk])
    assert out["seq_length"] == want
    # without a model config the rebuilt wrapper's fallback (the new args value) applies
    other = 2563 * 2 if sequence_parallel else 1282 * 4
    assert wrapper(seq_length=4100, pg_collection=pgs)["seq_length"] == other
    # a call without seq_length cannot be sized: refused
    with pytest.raises(TypeError, match="seq_length"):
        sched.forward_backward_pipelining_with_interleaving(pg_collection=pgs)


def test_pp_shape_patch_reapplied_with_other_values_resizes(monkeypatch, _pp_carrier_run):
    """A second application in the same process with another kv_lora_rank / hidden_size rebuilds
    both wrappers from the unwrapped functions (no stale closure values, no double sizing); the
    interleaved wrapper takes h from the model chunks' config, as the 1F1B one takes it from the
    schedule's shape."""
    import megatron.core.pipeline_parallel.schedules as sched

    m = mistral_large4_pp_shape_patches
    monkeypatch.setattr(sched, "get_tensor_shapes", lambda *a, **k: [(1024, 1, 64)])
    monkeypatch.setattr(sched, "forward_backward_pipelining_with_interleaving", lambda **k: k)
    params = SimpleNamespace(
        model_type="mistral_large4",
        pipeline_model_parallel_size=2,
        num_layers=4,
        kv_source_layers=[0, 1, 2, 1],
        kv_lora_rank=16,
        hidden_size=64,
        sequence_parallel=False,
    )
    pgs = SimpleNamespace(cp=SimpleNamespace(size=lambda: 1), tp=SimpleNamespace(size=lambda: 1))
    m.patch_mistral_large4_pp_tensor_shape(_ctx("before_train", params=params))
    assert sched.get_tensor_shapes() == [(1024 + 256, 1, 64)]
    params.kv_lora_rank = 32
    m.patch_mistral_large4_pp_tensor_shape(_ctx("before_train", params=params))
    assert sched.get_tensor_shapes() == [(1024 + 512, 1, 64)]
    assert sched.forward_backward_pipelining_with_interleaving(seq_length=1024, pg_collection=pgs)[
        "seq_length"
    ] == (1024 + 512)
    # h from the model's config (128) over the args fallback (64): ceil(1024 * 32 / 128) = 256
    chunk = torch.nn.Module()
    chunk.config = SimpleNamespace(sequence_parallel=False, hidden_size=128)
    assert sched.forward_backward_pipelining_with_interleaving(
        seq_length=1024, pg_collection=pgs, model=[chunk]
    )["seq_length"] == (1024 + 256)
    # our wrapper under a benign one is kept (not rebuilt); it reads kv_lora_rank from the live
    # args at call time, so a later run with another rank still gets its own rows
    monkeypatch.setattr(sched, "get_tensor_shapes", _benign_wraps(sched.get_tensor_shapes))
    kept = sched.get_tensor_shapes
    params.kv_lora_rank = 16
    m.patch_mistral_large4_pp_tensor_shape(_ctx("before_train", params=params))
    assert sched.get_tensor_shapes is kept
    _pp_carrier_run["args"] = SimpleNamespace(
        model_type="mistral_large4",
        pipeline_model_parallel_size=2,
        num_layers=4,
        kv_source_layers=[0, 1, 2, 1],
        kv_lora_rank=16,
    )
    assert sched.get_tensor_shapes() == [(1024 + 256, 1, 64)]


def _benign_wraps(fn):
    """A decorator that does not change the shape (profiling / NVTX style)."""
    import functools

    @functools.wraps(fn)
    def wrapper(*a, **k):
        return fn(*a, **k)

    return wrapper


def test_pp_shape_patch_wrapper_ownership(monkeypatch):
    """A benign functools.wraps wrapper (no wire mark) does not stop the patch; our own wrapper
    under a benign one is recognised (not sized twice); a wire-changing wrapper of another model on
    the interleaved schedule is refused like one on get_tensor_shapes."""
    import megatron.core.pipeline_parallel.schedules as sched

    m = mistral_large4_pp_shape_patches
    params = SimpleNamespace(
        model_type="mistral_large4",
        pipeline_model_parallel_size=2,
        num_layers=4,
        kv_source_layers=[0, 1, 2, 1],
        kv_lora_rank=16,
        hidden_size=64,
        sequence_parallel=False,
    )
    ctx = _ctx("before_train", params=params)
    pgs = SimpleNamespace(cp=SimpleNamespace(size=lambda: 1), tp=SimpleNamespace(size=lambda: 1))

    # benign wrappers on both functions: the patch applies on top
    monkeypatch.setattr(sched, "get_tensor_shapes", _benign_wraps(lambda *a, **k: [(1024, 1, 64)]))
    monkeypatch.setattr(sched, "forward_backward_pipelining_with_interleaving", _benign_wraps(lambda **k: k))
    m.patch_mistral_large4_pp_tensor_shape(ctx)
    assert sched.get_tensor_shapes() == [(1280, 1, 64)]
    assert getattr(sched.get_tensor_shapes, m.WIRE_OWNER_ATTR) == "mistral_large4"

    # a benign wrapper over our wrappers: recognised as ours, not sized twice
    monkeypatch.setattr(sched, "get_tensor_shapes", _benign_wraps(sched.get_tensor_shapes))
    monkeypatch.setattr(
        sched,
        "forward_backward_pipelining_with_interleaving",
        _benign_wraps(sched.forward_backward_pipelining_with_interleaving),
    )
    m.patch_mistral_large4_pp_tensor_shape(ctx)
    assert sched.get_tensor_shapes() == [(1280, 1, 64)]
    assert (
        sched.forward_backward_pipelining_with_interleaving(seq_length=1024, pg_collection=pgs)["seq_length"]
        == 1280
    )

    # another wire-changing patch on the interleaved schedule only: refused
    def foreign(**k):
        return k

    setattr(foreign, m.WIRE_OWNER_ATTR, "another_model")
    monkeypatch.setattr(sched, "get_tensor_shapes", lambda *a, **k: [(1024, 1, 64)])
    monkeypatch.setattr(sched, "forward_backward_pipelining_with_interleaving", foreign)
    with pytest.raises(RuntimeError, match="forward_backward_pipelining_with_interleaving"):
        m.patch_mistral_large4_pp_tensor_shape(ctx)


@pytest.mark.parametrize("mark", ["_k3_pp_seq_mult", "_v4_pp_shape_patched", "_v4_pp_interleaved_patched"])
def test_pp_wire_foreign_wrapper_over_ours_is_refused(mark):
    """Another model's wire patch that wraps ours (functools.wraps copies our marks onto it) is
    foreign, not ours: its mark is checked before ours."""
    import functools

    from primus.backends.megatron.patches import mistral_large4_pp_shape_patches as m

    ours = m.make_get_tensor_shapes(lambda *a, **k: [(8, 1, 8)], 4)
    assert m._wire_state(ours) == "ours"
    assert m._wire_state(_benign_wraps(ours)) == "ours"

    @functools.wraps(ours)
    def theirs(*a, **k):
        return ours(*a, **k)

    setattr(theirs, mark, True)
    assert m._wire_state(theirs) == "foreign"
    assert m._wire_state(_benign_wraps(theirs)) == "foreign"


def test_pp_wire_without_global_args_decides_from_the_model_config(_pp_carrier_run):
    """Without global args the wrappers do not assume this model. The config the
    schedule passes decides: a Mistral Large 4 config with KV sharing over PP 2 gets the rows; any
    other config, or none, gets Megatron's own shapes."""
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_transformer_config import (
        MistralLarge4TransformerConfig,
    )
    from primus.backends.megatron.patches import mistral_large4_pp_shape_patches as m

    _pp_carrier_run["args"] = None
    ml4 = MistralLarge4TransformerConfig.__new__(MistralLarge4TransformerConfig)
    ml4.kv_source_layers, ml4.no_rope_layers = [0, 1, 2, 1], [1, 0, 1, 0]
    ml4.num_layers, ml4.pipeline_model_parallel_size = 4, 2
    assert m._current_run_needs_carrier(ml4) is True
    ml4.pipeline_model_parallel_size = 1
    assert m._current_run_needs_carrier(ml4) is False
    other = SimpleNamespace(
        kv_source_layers=[0, 1, 2, 1],
        no_rope_layers=[1, 0, 1, 0],
        num_layers=4,
        pipeline_model_parallel_size=2,
    )
    assert m._current_run_needs_carrier(other) is False
    assert m._current_run_needs_carrier(None) is False
    shapes = m.make_get_tensor_shapes(lambda *a, **k: [(8, 1, 8)], 4)
    assert shapes(config=None) == [(8, 1, 8)]
    # the rank comes from the same config as the decision, not the install-time
    # fallback (4): ceil(8 * 8 / 8) = 8 rows for kv_lora_rank 8
    ml4.pipeline_model_parallel_size = 2
    ml4.kv_lora_rank = 8
    assert shapes(config=ml4) == [(8 + 8, 1, 8)]
    # a positional call without a carrier run (no global args, no keyword config): Megatron's call,
    # unchanged (another model or PP 1 is never stopped by this wrapper)
    assert shapes(ml4) == [(8, 1, 8)]


def test_pp_wire_passes_through_for_a_later_run_without_carrier(_pp_carrier_run):
    """The wrappers stay installed after their run and decide at call time from Megatron's global
    args: a Mistral Large 4 PP run with KV sharing gets the rows, also once get_model has replaced
    model_type with a ModelType enum; a later run in the same process without the lists (another
    model), with PP 1, or with no global args gets Megatron's own shapes and seq_length."""
    from primus.backends.megatron.patches import mistral_large4_pp_shape_patches as m

    shapes = m.make_get_tensor_shapes(lambda *a, **k: [(8, 1, 8)], 4)
    seen = {}

    def original(*a, **k):
        seen.update(k)

    schedule = m.make_interleaved_schedule(original, 4, 8, False)
    lists = dict(
        num_layers=8, no_rope_layers=[1, 1, 1, 0, 1, 1, 1, 0], kv_source_layers=[0, 1, 2, 3, 4, 5, 6, 3]
    )
    mark = {RUN_MARK: True}
    runs = (
        (
            SimpleNamespace(model_type=object(), pipeline_model_parallel_size=2, **mark, **lists),
            4,
        ),  # enum model_type
        # another family's run whose args carry lists of the same names (no RUN_MARK): no rows
        (SimpleNamespace(model_type=object(), pipeline_model_parallel_size=2, **lists), 0),
        (SimpleNamespace(model_type="mistral_large4", pipeline_model_parallel_size=2, **lists), 4),
        (
            SimpleNamespace(model_type=object(), pipeline_model_parallel_size=2, num_layers=8),
            0,
        ),  # another model
        (SimpleNamespace(model_type=object(), pipeline_model_parallel_size=1, **mark, **lists), 0),  # PP 1
        (None, 0),  # no global args and no Mistral Large 4 config passed: Megatron's own shapes
    )
    for args, want_rows in runs:
        _pp_carrier_run["args"] = args
        assert shapes() == [(8 + want_rows, 1, 8)]
        seen.clear()  # each run must call Megatron's schedule itself
        schedule(seq_length=8, pg_collection=SimpleNamespace(cp=_Size(1), tp=_Size(1)))
        assert seen["seq_length"] == 8 + want_rows
    # a later run with another kv_lora_rank: its own rank sizes the rows (ceil(8 * 8 / 8) = 8),
    # not the installing run's 4
    _pp_carrier_run["args"] = SimpleNamespace(
        model_type=object(), pipeline_model_parallel_size=2, kv_lora_rank=8, **mark, **lists
    )
    assert shapes() == [(16, 1, 8)]
    # keyword-only, as Megatron's: in a run that carries the latent, a positional call is refused
    with pytest.raises(TypeError, match="keyword arguments only"):
        shapes(None)
    schedule(seq_length=8, pg_collection=SimpleNamespace(cp=_Size(1), tp=_Size(1)))
    assert seen["seq_length"] == 16
    # no model config: the run's global args size the carrier (sequence parallelism and the hidden
    # size), over the installing run's values (SP off, h 8). SP with TP 2: s = 8 // 2 = 4 local rows,
    # h 16: ceil(4 * 8 / 16) = 2 carrier rows, so (4 + 2) * 2 = 12
    _pp_carrier_run["args"] = SimpleNamespace(
        model_type=object(),
        pipeline_model_parallel_size=2,
        kv_lora_rank=8,
        sequence_parallel=True,
        hidden_size=16,
        **mark,
        **lists,
    )
    schedule(seq_length=8, pg_collection=SimpleNamespace(cp=_Size(1), tp=_Size(2)))
    assert seen["seq_length"] == 12


def test_pp_wire_global_args_lookup(monkeypatch):
    """_global_args reads Megatron's global args from sys.modules without importing it: None when
    the module is not loaded or its args are not initialised."""
    import sys
    import types

    monkeypatch.delitem(sys.modules, "megatron.training.global_vars", raising=False)
    assert _REAL_GLOBAL_ARGS() is None
    fake = types.ModuleType("megatron.training.global_vars")

    def not_initialized():
        raise AssertionError("args is not initialized.")

    fake.get_args = not_initialized
    monkeypatch.setitem(sys.modules, "megatron.training.global_vars", fake)
    assert _REAL_GLOBAL_ARGS() is None
    args = SimpleNamespace(pipeline_model_parallel_size=2)
    fake.get_args = lambda: args
    assert _REAL_GLOBAL_ARGS() is args


class _Size:
    def __init__(self, n):
        self.n = n

    def size(self):
        return self.n


@pytest.mark.parametrize(
    "s,r,h,want", [(2048, 512, 6144, 171), (4096, 512, 6144, 342), (3, 4, 8, 2), (1, 1, 8, 1)]
)
def test_kv_carrier_rows(s, r, h, want):
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        kv_carrier_rows,
    )

    assert kv_carrier_rows(s, r, h) == want


@pytest.mark.parametrize("flag", ["patch_zero_bubble", "patch_primus_pipeline"])
def test_pp_shape_patch_refuses_zero_bubble(flag):
    params = SimpleNamespace(
        model_type="mistral_large4",
        pipeline_model_parallel_size=2,
        num_layers=4,
        kv_source_layers=[0, 1, 2, 1],
    )
    setattr(params, flag, True)
    with pytest.raises(NotImplementedError, match=flag):
        mistral_large4_pp_shape_patches.patch_mistral_large4_pp_tensor_shape(
            _ctx("before_train", params=params)
        )


def test_patch_modules_import_without_megatron():
    """Primus imports every patch module before Megatron is on sys.path."""
    import subprocess
    import sys

    code = (
        "import sys; sys.path = [p for p in sys.path if 'Megatron-LM' not in p]; "
        "import primus.backends.megatron.patches.mistral_large4_args_patches, "
        "primus.backends.megatron.patches.mistral_large4_pp_shape_patches; "
        "assert 'megatron.core' not in sys.modules"
    )
    env = {"PYTHONPATH": str(REPO), "PATH": "/usr/bin:/bin"}
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(REPO), env=env)


# ---- config validation ----------------------------------------------------------------------
def _cfg(**kw):
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_transformer_config import (
        MistralLarge4TransformerConfig,
    )

    base = dict(
        num_layers=4,
        hidden_size=64,
        num_attention_heads=4,
        kv_channels=16,
        q_lora_rank=None,
        kv_lora_rank=16,
        qk_head_dim=8,
        qk_pos_emb_head_dim=8,
        v_head_dim=16,
        mscale_all_dim=0.0,
        use_cpu_initialization=True,
    )
    base.update(kw)
    return MistralLarge4TransformerConfig(**base)


def test_final_logit_softcapping_validated():
    """An unset cap warns (the release caps at 30), a cap <= 0 is refused, a positive cap is kept."""
    assert _cfg(final_logit_softcapping=30.0).final_logit_softcapping == 30.0
    with pytest.warns(UserWarning, match="not softcapped"):
        _cfg(final_logit_softcapping=None)
    for bad in (0, 0.0, -1.0):
        with pytest.raises(ValueError, match="must be a finite number > 0"):
            _cfg(final_logit_softcapping=bad)
    for null in ("none", " Null ", "~"):  # YAML null spellings from an env substitution: unset
        with pytest.warns(UserWarning, match="not softcapped"):
            assert _cfg(final_logit_softcapping=null).final_logit_softcapping is None


def test_rope_type_must_be_yarn():
    """Unset is this model's YaRN; another rope type (or a typo) is refused, not built."""
    assert _cfg(rope_type=None).rope_type == "yarn"
    assert _cfg(rope_type="yarn").rope_type == "yarn"
    for bad in ("rope", "mrope", "yran"):
        with pytest.raises(ValueError, match="rope_type must be 'yarn'"):
            _cfg(rope_type=bad)


def test_indexer_sizes_and_eps_are_parsed():
    """index_topk / index_n_heads / index_head_dim follow the whole-number rule (an env-substituted
    "32" is 32), index_norm_eps is a finite float > 0; anything else is refused naming the key."""
    cfg = _cfg(index_topk="64", index_n_heads="4", index_head_dim=8.0, index_norm_eps="1e-6")
    assert (cfg.index_topk, cfg.index_n_heads, cfg.index_head_dim) == (64, 4, 8)
    assert all(type(v) is int for v in (cfg.index_topk, cfg.index_n_heads, cfg.index_head_dim))
    assert cfg.index_norm_eps == 1e-6 and type(cfg.index_norm_eps) is float
    for name in ("index_topk", "index_n_heads", "index_head_dim"):
        for bad in (None, "", "x", 2.5, True, 0, -1):
            with pytest.raises(ValueError, match=f"{name} must be a whole number > 0"):
                _cfg(**{name: bad})
    for bad in (None, "", "x", True, 0, -1e-6, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="index_norm_eps must be a finite number > 0"):
            _cfg(index_norm_eps=bad)


def test_q_lora_rank_defaults_to_none():
    """The config has no Q-LoRA by default (Megatron's MLA default is 512); a set rank is refused."""
    base = _cfg()
    assert base.q_lora_rank is None
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_transformer_config import (
        MistralLarge4TransformerConfig,
    )

    kw = {
        k: getattr(base, k)
        for k in (
            "num_layers",
            "hidden_size",
            "num_attention_heads",
            "kv_channels",
            "kv_lora_rank",
            "qk_head_dim",
            "qk_pos_emb_head_dim",
            "v_head_dim",
        )
    }
    assert (
        MistralLarge4TransformerConfig(**kw, mscale_all_dim=0.0, use_cpu_initialization=True).q_lora_rank
        is None
    )
    with pytest.raises(ValueError, match="no Q-LoRA"):
        _cfg(q_lora_rank=32)


@pytest.mark.parametrize(
    "srcs,rope,exc,match",
    [
        ([0, 1, 2, -1], [0, 0, 0, 0], ValueError, "breaks the rule 0 <= s"),
        ([0, 1, 3, 3], [0, 0, 0, 0], ValueError, "breaks the rule 0 <= s"),
        ([0, 0, 2, 2], [0, 0, 0, 0], NotImplementedError, "more than one source layer"),
        ([0, 1, 2, 1], [1, 1, 1, 0], ValueError, "rope/NoPE kinds differ"),
    ],
)
def test_kv_source_validation(srcs, rope, exc, match):
    with pytest.raises(exc, match=match):
        _cfg(kv_source_layers=srcs, no_rope_layers=rope)


@pytest.mark.parametrize(
    "value,expected",
    [(True, True), (False, False), ("off", False), ("no", False), ("0", False), ("yes", True)],
)
def test_fused_lerope_read_strictly(value, expected):
    """An env-substituted 'off' / 'no' / '0' turns the fused LeRoPE kernel off (not truthy)."""
    assert _cfg(fused_lerope=value).fused_lerope is expected


@pytest.mark.parametrize("value,expected", [("no", False), ("false", False), ("on", True), (True, True)])
def test_fp8_experts_only_read_strictly(value, expected):
    """The built config reads fp8_experts_only strictly (an env-substituted
    'false' is False, not truthy); the dataclass default alone is checked in test_mistral_large4_fp8."""
    assert _cfg(fp8_experts_only=value).fp8_experts_only is expected


def test_fused_lerope_refuses_other_values():
    with pytest.raises(ValueError, match="fused_lerope"):
        _cfg(fused_lerope="maybe")


def test_single_kv_source():
    cfg = _cfg(kv_source_layers=[0, 1, 2, 1], no_rope_layers=[1, 0, 1, 0])
    assert cfg.shared_kv_layer == 1 and cfg.stores_kv(1) and cfg.multi_latent_attention


# ---- posttrain hook family resolution and the model-provider registration ---------------------
def _hook():
    path = REPO / "runner/helpers/hooks/train/posttrain/megatron/01_convert_checkpoints.py"
    spec = importlib.util.spec_from_file_location("ml4_convert_hook", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hook_hands_the_conversion_to_build_args(tmp_path, capsys):
    """The ordering posttrain_needs_checkpoint relies on: the posttrain hook prints
    ``extra.pretrained_checkpoint=<converted dir>`` (execute_hooks.sh turns it into
    ``--pretrained_checkpoint``, the trainer's build_args then sees it), and with it the refusal
    does not fire, whatever hf_path holds."""
    from primus.core.patches.patch_registry import PatchRegistry

    conv = tmp_path / "conv"  # a finished conversion: Megatron's tracker file beside release/
    conv.mkdir()
    (conv / "latest_checkpointed_iteration.txt").write_text("release")
    _hook()._emit_native_checkpoint_args(conv)
    lines = dict(
        line.split("=", 1) for line in capsys.readouterr().out.splitlines() if line.startswith("extra.")
    )
    assert lines["extra.pretrained_checkpoint"] == str(tmp_path / "conv")
    patch = PatchRegistry.get("megatron.mistral_large4.posttrain_needs_checkpoint")
    params = SimpleNamespace(
        model_type="mistral_large4",
        stage="sft",
        hf_path="mistralai/Mistral-Large-4-1T-A52B",
        pretrained_checkpoint=lines["extra.pretrained_checkpoint"],
    )
    assert not patch.condition(_ctx("build_args", SimpleNamespace(), params))


@pytest.mark.parametrize(
    "cfg",
    [
        {"architectures": ["MistralLarge4ForConditionalGeneration"]},
        {"model_type": "mistral_large4"},
        {"model_type": "mistral_large4_text"},
    ],
)
def test_hook_family(tmp_path, cfg):
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert _hook()._detect_native_family(str(tmp_path)) == "mistral_large4"


def test_registry_selects_the_family_for_the_release_config():
    """native_families/mistral_large4.py registers the family for the release's config.json
    (top-level architectures / model_type, and the text decoder's model_type alone); the
    converter is built with the mistral_large4 model provider."""
    from primus.backends.megatron.checkpoint import native_registry

    release = {
        "architectures": ["MistralLarge4ForConditionalGeneration"],
        "model_type": "mistral_large4",
        "dtype": "bfloat16",
        "text_config": {"model_type": "mistral_large4_text"},
    }
    for cfg in (release, {"model_type": "mistral_large4_text"}):
        fam = native_registry.family_for_config(cfg)
        assert fam is not None and fam.name == "mistral_large4"
    assert fam.converter == "primus.backends.megatron.checkpoint.native_loader_mistral_large4_text"
    assert native_registry.model_type_for("mistral_large4") == "mistral_large4"
    assert fam.options == ()  # no native_ckpt_* options: convert() gets only the hook's layout keys
    # the release's dtype is a top-level "dtype" (no torch_dtype): the family's hook reads it
    assert native_registry.dtype_name(fam.hook("dtype_from_config")(release)) == "bf16"
    assert fam.hook("dtype_from_config")({"text_config": {"dtype": "float32"}}) == "float32"


def test_hook_dtype_from_the_release_config(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["MistralLarge4ForConditionalGeneration"], "dtype": "float32"})
    )
    hook = _hook()
    assert hook._detect_native_family(str(tmp_path)) == "mistral_large4"
    assert hook._native_dtype_from_config(str(tmp_path), None, "mistral_large4") == "fp32"
    assert hook._native_dtype_from_config(str(tmp_path), "bf16", "mistral_large4") == "bf16"


def test_hook_dispatches_to_the_mistral_loader(tmp_path, monkeypatch):
    """native_convert_checkpoint's family branch imports native_loader_mistral_large4_text (not
    the DeepSeek fallback) and calls its convert with the hook's options."""
    import sys
    import types

    from primus.backends.megatron.checkpoint import native_convert_common as common

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral_large4"}))
    hook = _hook()
    calls = []
    fake = types.ModuleType("primus.backends.megatron.checkpoint.native_loader_mistral_large4_text")
    fake.convert = lambda hf, out, **kw: calls.append(("mistral", hf, out, kw))
    other = types.ModuleType("primus.backends.megatron.checkpoint.native_loader_deepseek")
    other.convert = lambda *a, **kw: calls.append(("deepseek",))
    import primus.backends.megatron.checkpoint as ckpt_pkg

    for name, mod in ((fake.__name__, fake), (other.__name__, other)):
        monkeypatch.setitem(sys.modules, name, mod)
        monkeypatch.setattr(ckpt_pkg, name.rsplit(".", 1)[1], mod, raising=False)
    monkeypatch.setattr(common, "ensure_megatron_on_path", lambda: "")
    monkeypatch.setattr(common, "apply_convert_patches", lambda **kw: 0)
    monkeypatch.setattr(hook, "_native_dtype_from_config", lambda path, override, family=None: "bf16")
    hook.native_convert_checkpoint(str(tmp_path), str(tmp_path / "out"), {})
    assert calls == [
        (
            "mistral",
            str(tmp_path),
            str(tmp_path / "out"),
            {
                "dtype": "bf16",
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "expert_parallel_size": 1,
                "ckpt_format": "torch_dist",
            },
        )
    ]


def test_model_provider_registration():
    from primus.backends.megatron.core.models.builder import model_provider
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )
    from primus.core.utils.import_utils import get_model_provider

    provider = get_model_provider("mistral_large4")
    # registry.py: the shared Primus provider bound to this model's own builder
    assert provider.func is model_provider and provider.args == (b.mistral_large4_builder,)
    assert b.model_provider.default_builder is b.mistral_large4_builder


@pytest.mark.parametrize(
    "model_type",
    ["mistral_large4_text", "mistral-large4", "mistral_large_4_1t_a52b", "mistral", "gpt", "llama", None],
)
def test_model_type_other_than_mistral_large4_with_its_layout_is_refused(model_type):
    """Any model_type other than mistral_large4 (a typo, the HF name, the repo id, None) with this
    model's per-layer lists is refused at build_args, before the GPT provider would be chosen;
    without the lists (another model) nothing is refused, and mistral_large4 itself passes."""
    from primus.core.patches.patch_registry import PatchRegistry

    patch = PatchRegistry.get("megatron.mistral_large4.model_type_check")
    lists = {
        "no_rope_layers": "[1, 1, 1, 0]",
        "indexer_types": '["full"] * 4',
        "kv_source_layers": "[0, 1, 2, 3]",
    }
    params = SimpleNamespace(model_type=model_type, fused_lerope=True, **lists)
    c = _ctx("build_args", SimpleNamespace(), params)
    assert patch.condition(c)
    with pytest.raises(ValueError, match="model_type 'mistral_large4'"):
        patch.handler(c)
    # the three generic list names without this model's preset marker (another family) pass
    other = SimpleNamespace(model_type=model_type, **lists)
    assert not patch.condition(_ctx("build_args", SimpleNamespace(), other))
    # one generic list alone (no_rope_layers is also an HF key of other families) is not this layout
    for k, v in lists.items():
        assert not patch.condition(
            _ctx("build_args", SimpleNamespace(), SimpleNamespace(model_type=model_type, **{k: v}))
        )
    assert not patch.condition(_ctx("build_args", SimpleNamespace(), SimpleNamespace(model_type=model_type)))
    # mistral_large4 itself, with all three lists (the layout the condition looks for), passes
    ok = SimpleNamespace(model_type="mistral_large4", fused_lerope=True, **lists)
    assert not patch.condition(_ctx("build_args", SimpleNamespace(), ok))


@pytest.mark.parametrize(
    "flags,want",
    [
        ({}, True),
        ({"use_distributed_optimizer": True}, False),
        ({"use_megatron_fsdp": True}, False),
        ({"use_torch_fsdp2": True}, False),
    ],
)
def test_experts_marked_expert_parallel(flags, want):
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    args = SimpleNamespace(use_distributed_optimizer=False, use_megatron_fsdp=False, use_torch_fsdp2=False)
    for k, v in flags.items():
        setattr(args, k, v)
    assert b._experts_on_expert_groups(args) is want


def test_mark_experts_expert_parallel():
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    model = torch.nn.Module()
    model.layer = torch.nn.Module()
    model.layer.mlp = torch.nn.Module()
    model.layer.mlp.experts = torch.nn.Linear(2, 2, bias=False)
    model.layer.mlp.shared_experts = torch.nn.Linear(2, 2, bias=False)
    model.layer.mlp.router = torch.nn.Linear(2, 2, bias=False)
    model.layer.mlp.experts.weight.allreduce = True
    model.decoder = model.layer  # parameters are named once
    assert b.mark_experts_expert_parallel(model) == 1
    assert model.layer.mlp.experts.weight.allreduce is False
    assert getattr(model.layer.mlp.shared_experts.weight, "allreduce", True)
    assert getattr(model.layer.mlp.router.weight, "allreduce", True)


def test_freeze_routed_experts():
    """Only the routed experts are frozen; shared expert, router, attention and head stay trainable."""
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    model = torch.nn.Module()
    model.decoder = torch.nn.Module()
    model.decoder.layers = torch.nn.ModuleList()
    for _ in range(2):
        layer = torch.nn.Module()
        layer.mlp = torch.nn.Module()
        layer.mlp.experts = torch.nn.Module()
        layer.mlp.experts.local_experts = torch.nn.ModuleList([torch.nn.Linear(2, 2, bias=False)] * 1)
        layer.mlp.experts.local_experts.append(torch.nn.Linear(2, 2, bias=False))
        layer.mlp.shared_experts = torch.nn.Linear(2, 2, bias=False)
        layer.mlp.router = torch.nn.Linear(2, 2, bias=False)
        layer.self_attention = torch.nn.Linear(2, 2, bias=False)
        model.decoder.layers.append(layer)
    model.output_layer = torch.nn.Linear(2, 2, bias=False)
    assert b.freeze_routed_experts(model) == 4  # 2 layers x 2 local experts
    for name, p in model.named_parameters():
        assert p.requires_grad is (".mlp.experts." not in name), name
    assert any(p.requires_grad for n, p in model.named_parameters() if "shared_experts" in n)
    assert all(p.requires_grad for n, p in model.named_parameters() if ".router." in n)


def test_freeze_without_matching_experts_on_a_moe_stage_raises(monkeypatch):
    """freeze_routed_experts on a stage that builds MoE layers but has no '.mlp.experts.' parameter
    (a renamed expert module): refused, instead of training every expert silently."""
    import sys
    import types

    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    training = types.ModuleType("megatron.training")
    training.print_rank_0 = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "megatron.training", training)
    model = torch.nn.Module()
    model.decoder = torch.nn.Module()
    model.decoder.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2)])  # no .mlp.experts.
    cfg = b.MistralLarge4TransformerConfig.__new__(b.MistralLarge4TransformerConfig)
    cfg.no_rope_layers, cfg.indexer_types, cfg.kv_source_layers = [1], ["full"], [0]
    monkeypatch.setattr(b, "build_mistral_large4_model", lambda config, **k: model)
    monkeypatch.setattr(b, "check_indexer_source", lambda args, config, sparse=None: None)
    args = SimpleNamespace(
        padded_vocab_size=8,
        max_position_embeddings=8,
        untie_embeddings_and_output_weights=True,
        spec=None,
        seq_length=8,
        freeze_routed_experts=True,
        use_distributed_optimizer=True,
    )
    monkeypatch.setattr(b, "_stage_has_routed_experts", lambda config, vp_stage: True)
    with pytest.raises(RuntimeError, match="no parameter named"):
        b.mistral_large4_builder(args, True, True, config=cfg)
    # a stage without MoE layers (e.g. only the dense layer 0) has nothing to freeze
    monkeypatch.setattr(b, "_stage_has_routed_experts", lambda config, vp_stage: False)
    assert b.mistral_large4_builder(args, True, True, config=cfg) is model


def test_stage_has_routed_experts_follows_moe_layer_freq(monkeypatch):
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    cfg = SimpleNamespace(num_moe_experts=8, moe_layer_freq=[0, 1, 1, 1])
    monkeypatch.setattr(b, "get_num_layers_to_build", lambda config, vp_stage=None: 1)
    monkeypatch.setattr(b, "get_transformer_layer_offset", lambda config, vp_stage=None: 0)
    assert not b._stage_has_routed_experts(cfg, None)  # only dense layer 0
    monkeypatch.setattr(b, "get_transformer_layer_offset", lambda config, vp_stage=None: 2)
    assert b._stage_has_routed_experts(cfg, None)
    assert not b._stage_has_routed_experts(SimpleNamespace(num_moe_experts=None), None)


def _tiny_moe_model():
    model = torch.nn.Module()
    model.decoder = torch.nn.Module()
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.experts = torch.nn.Linear(2, 2, bias=False)
    layer.mlp.shared_experts = torch.nn.Linear(2, 2, bias=False)
    layer.mlp.router = torch.nn.Linear(2, 2, bias=False)
    model.decoder.layers = torch.nn.ModuleList([layer])
    return model


@pytest.mark.parametrize(
    "freeze,frozen",
    [(True, True), (False, False), (None, False), ("yes", True), ("off", False), ("0", False)],
)
@pytest.mark.parametrize("distributed_optimizer", [True, False])
def test_builder_applies_freeze_and_expert_marks(monkeypatch, freeze, frozen, distributed_optimizer):
    """mistral_large4_builder reads args.freeze_routed_experts strictly (an env value such as 'off' is
    false) and freezes the routed experts, and marks them expert-parallel with the plain optimizer."""
    import sys
    import types

    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    training = types.ModuleType("megatron.training")
    training.print_rank_0 = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "megatron.training", training)
    model = _tiny_moe_model()
    cfg = b.MistralLarge4TransformerConfig.__new__(b.MistralLarge4TransformerConfig)
    cfg.no_rope_layers, cfg.indexer_types, cfg.kv_source_layers = [1], ["full"], [0]
    monkeypatch.setattr(b, "build_mistral_large4_model", lambda config, **k: model)
    monkeypatch.setattr(b, "check_indexer_source", lambda args, config, sparse=None: None)
    args = SimpleNamespace(
        padded_vocab_size=8,
        max_position_embeddings=8,
        untie_embeddings_and_output_weights=True,
        spec=None,
        seq_length=8,
        freeze_routed_experts=freeze,
        use_distributed_optimizer=distributed_optimizer,
    )
    assert b.mistral_large4_builder(args, True, True, config=cfg) is model
    # the run mark the training-time patches read after get_model replaces args.model_type
    assert getattr(args, b.RUN_MARK) is True
    experts = model.decoder.layers[0].mlp.experts.weight
    assert experts.requires_grad is (not frozen)
    assert model.decoder.layers[0].mlp.shared_experts.weight.requires_grad
    assert model.decoder.layers[0].mlp.router.weight.requires_grad
    assert getattr(experts, "allreduce", True) is distributed_optimizer
    assert getattr(model.decoder.layers[0].mlp.shared_experts.weight, "allreduce", True)

    args.freeze_routed_experts = "maybe"
    with pytest.raises(ValueError, match="freeze_routed_experts"):
        b.mistral_large4_builder(args, True, True, config=cfg)
    # a generic --spec would replace the per-layer block spec: refused
    args.freeze_routed_experts, args.spec = False, "megatron.core.models.gpt.gpt_layer_specs.x"
    with pytest.raises(ValueError, match="spec="):
        b.mistral_large4_builder(args, True, True, config=cfg)
    # a refused build leaves no run mark on the args the training-time patches read
    fresh = SimpleNamespace(**{k: v for k, v in vars(args).items() if k != b.RUN_MARK})
    with pytest.raises(ValueError, match="spec="):
        b.mistral_large4_builder(fresh, True, True, config=cfg)
    assert not hasattr(fresh, b.RUN_MARK)
    # nor does a model construction that fails
    fresh.spec = None

    def failing_build(config, **k):
        raise RuntimeError("build failed")

    monkeypatch.setattr(b, "build_mistral_large4_model", failing_build)
    with pytest.raises(RuntimeError, match="build failed"):
        b.mistral_large4_builder(fresh, True, True, config=cfg)
    assert not hasattr(fresh, b.RUN_MARK)


@pytest.mark.parametrize(
    "flags,raises",
    [
        ({}, False),
        ({"reset_position_ids": True}, True),
        ({"reset_attention_mask": True}, True),
        ({"reset_position_ids": True, "use_packed_attention": True}, False),
        ({"reset_attention_mask": True, "use_packed_attention": True}, False),
    ],
)
def test_check_position_layout(flags, raises):
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    args = SimpleNamespace(**flags)
    if raises:
        with pytest.raises(NotImplementedError):
            b.check_position_layout(args)
    else:
        b.check_position_layout(args)


# ---- PP carrier of the shared latent (split / join of the decoder block) ----------------------
def _stage(layers, pre, post, kv=(0, 1, 2, 1)):
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_block import (
        MistralLarge4TransformerBlock,
    )

    blk = MistralLarge4TransformerBlock.__new__(MistralLarge4TransformerBlock)
    blk.config = SimpleNamespace(
        kv_lora_rank=4, num_layers=4, kv_source_layer=lambda i: kv[i], sequence_parallel=False
    )
    one = SimpleNamespace(size=lambda: 1)
    blk.pg_collection = SimpleNamespace(cp=one, tp=one)  # set by TransformerBlock.__init__
    blk.kv_carrier_needed, blk.shared_kv_layer, blk.layer_indices = True, 1, list(layers)
    blk._set_source_position()  # as __init__ does
    blk.pre_process, blk.post_process = pre, post
    return blk


@pytest.mark.parametrize("s,b,r,h", [(3, 1, 4, 8), (5, 3, 4, 8), (7, 2, 3, 8), (4, 1, 8, 8)])
def test_pp_carrier_packs_densely_and_passes_gradients(s, b, r, h):
    """Batch > 1, a latent width that does not divide h: each sample's latent round-trips exactly,
    the wire has s + ceil(s * r / h) rows, and gradients reach both the hidden states and the latent."""
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        kv_carrier_rows,
    )

    first, second = _stage([0, 1], True, False), _stage([2, 3], False, True)
    for blk in (first, second):
        blk.config.kv_lora_rank = r
    hid = torch.randn(s, b, h, requires_grad=True)
    lat = torch.randn(s, b, r, requires_grad=True)
    wire = first._join_output(hid, lat)
    assert wire.shape == (s + kv_carrier_rows(s, r, h), b, h)
    h2, lat2 = second._split_input(wire)
    assert torch.equal(h2, hid) and torch.equal(lat2, lat)
    (h2.sum() + (2 * lat2).sum()).backward()
    assert torch.equal(hid.grad, torch.ones_like(hid)) and torch.equal(lat.grad, 2 * torch.ones_like(lat))


def test_pp_carrier_checks_the_wire_against_seq_length():
    """With the sequence length known, a P2P tensor without the latent's rows is refused instead of
    being split at an s that happens to fit (5 rows = 3 + ceil(3 * 4 / 8) without the check)."""
    h, lat = torch.randn(5, 1, 8), torch.randn(5, 1, 4)
    first, second = _stage([0, 1], True, False), _stage([2, 3], False, True)
    second.config.pp_carrier_seq_length = 5
    wire = first._join_output(h, lat)
    h2, lat2 = second._split_input(wire)  # the sized wire: 5 + 3 rows
    assert torch.equal(h2, h) and torch.equal(lat2, lat)
    with pytest.raises(RuntimeError, match="pp_tensor_shape patch did not size"):
        second._split_input(h)  # hidden states only: no carrier rows
    # sequence parallelism: the stage-local s is seq_length // tp
    second.config.pp_carrier_seq_length, second.config.sequence_parallel = 10, True
    second.pg_collection = SimpleNamespace(
        cp=SimpleNamespace(size=lambda: 1), tp=SimpleNamespace(size=lambda: 2)
    )
    h2, lat2 = second._split_input(wire)
    assert torch.equal(h2, h) and torch.equal(lat2, lat)
    # variable_seq_lengths: no fixed length, the split is derived from the received rows
    second.config.variable_seq_lengths = True
    second.config.pp_carrier_seq_length = 999
    assert torch.equal(second._split_input(wire)[0], h)


def test_pp_carrier_before_source_and_missing_latent():
    h = torch.randn(3, 1, 8)
    before = _stage([0], True, False)  # layer 1 (the source) runs on a later stage
    assert torch.count_nonzero(before._join_output(h, None)[3:]) == 0
    assert _stage([1], False, False)._split_input(torch.zeros(5, 1, 8))[1] is None
    # the source ran on this stage but no latent reached the carrier
    with pytest.raises(RuntimeError, match="latent should reach later stages"):
        _stage([0, 1], True, False)._join_output(h, None)


def _chain_stages(chunks, kv, src):
    """Run the P2P carrier through ``chunks`` (lists of layer indices, in the schedule's transfer
    order); return the latent each consumer layer read."""
    s, b, h, r = 3, 1, 8, 4
    lat_src = torch.randn(s, b, r)
    seen, wire = {}, None
    for n, layers in enumerate(chunks):
        blk = _stage(layers, n == 0, n == len(chunks) - 1, kv=kv)
        blk.shared_kv_layer = src
        blk._set_source_position()
        blk.config.kv_lora_rank = r
        blk._check_latent_reachable()
        hid = torch.randn(s, b, h)
        latent = None
        if wire is not None:
            hid, latent = blk._split_input(wire)
        for i in layers:
            if i == src:
                latent = lat_src
            elif kv[i] == src:
                seen[i] = latent
        wire = blk._join_output(hid, latent)
    return lat_src, seen


@pytest.mark.parametrize(
    "chunks",
    [
        [[0, 1, 2, 3], [4, 5, 6, 7]],  # even PP2
        [[0], [1, 2, 3, 4, 5], [6, 7]],  # uneven (decoder_first/last_pipeline_num_layers)
        [[0, 1], [2, 3], [4, 5], [6, 7]],  # VPP: PP2 x vp2 in transfer order (0,0) (1,0) (0,1) (1,1)
        [[0, 1, 2], [3], [], [4, 5, 6, 7]],  # pipeline_model_parallel_layout with an empty stage
        [[0, 1, 2, 3, 4, 5], [6, 7]],  # source and first consumer in one stage
    ],
)
def test_pp_carrier_reaches_every_consumer_for_any_layout(chunks):
    """The carrier does not depend on the split (every P2P tensor carries the rows when PP > 1),
    so each consumer of layer 3's latent gets it for even, uneven, VPP and layout splits."""
    kv = (0, 1, 2, 3, 4, 3, 6, 3)
    lat, seen = _chain_stages(chunks, kv, 3)
    assert set(seen) == {5, 7}
    assert all(v is not None and torch.equal(v, lat) for v in seen.values())


def test_pp_carrier_unreachable_latent_refused_at_build():
    """A consumer on a later stage without the carrier is refused when the block is built."""
    blk = _stage([2, 3], False, True)
    blk.kv_carrier_needed = False
    with pytest.raises(RuntimeError, match="does not carry the latent"):
        blk._check_latent_reachable()


def test_pp_carrier_empty_stage_forwards_the_latent():
    """A stage that builds no layers (e.g. a pipeline_model_parallel_layout entry with none)
    passes the received latent on unchanged instead of sending zeros."""
    h = torch.randn(3, 1, 8)
    lat = torch.randn(3, 1, 4)
    wire = _stage([0, 1], True, False)._join_output(h, lat)  # the source (layer 1) ran first
    empty = _stage([], False, False)
    h2, lat2 = empty._split_input(wire)
    assert torch.equal(h2, h) and torch.equal(lat2, lat)
    out = empty._join_output(h2, lat2)
    assert torch.equal(out, wire)
    h3, lat3 = _stage([2, 3], False, True)._split_input(out)  # the consumer stage still gets it
    assert torch.equal(lat3, lat)


# ---- converter (CPU): fields, single-rank check, fp32-kept tensors -----------------------------
def _release_text_config(**over):
    t = {
        "num_hidden_layers": 4,
        "hidden_size": 64,
        "intermediate_size": 96,
        "num_attention_heads": 4,
        "head_dim": 8,
        "qk_rope_head_dim": 8,
        "qk_nope_head_dim": 8,
        "v_head_dim": 16,
        "kv_lora_rank": 16,
        "rms_norm_eps": 1e-5,
        "vocab_size": 128,
        "rope_parameters": {
            "rope_type": "yarn",
            "factor": 2048,
            "original_max_position_embeddings": 512,
            "rope_theta": 10000.0,
            "attention_factor": 1.0,
        },
        "n_routed_experts": 4,
        "moe_intermediate_size": 24,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "no_rope_layers": [1, 1, 1, 0],
        "indexer_types": ["full"] * 4,
        "kv_source_layers": [0, 1, 2, 3],
        "index_n_heads": 2,
        "index_head_dim": 16,
        "index_topk": 8,
        "first_k_dense_replace": 1,
    }
    t.update(over)
    return {"text_config": t}


@pytest.mark.parametrize("value,want", [(None, [0, 1, 1, 1]), (0, [1, 1, 1, 1]), (2, [0, 0, 1, 1])])
def test_converter_first_k_dense_replace(value, want):
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    cfg = _release_text_config(first_k_dense_replace=value)
    if value is None:
        del cfg["text_config"]["first_k_dense_replace"]  # missing: the model's default (layer 0 dense)
    f = conv.derive_megatron_fields(cfg)
    assert f["moe_layer_freq"] == want


def test_expert_reads_stop_at_the_first_failure():
    """A failing expert read cancels the queued ones and is raised (no read of every expert first)."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    ran, gate = [], threading.Event()

    def read(e):
        if e == 0:
            raise OSError("bad shard")
        gate.wait(0.2)
        ran.append(e)

    with ThreadPoolExecutor(max_workers=2) as pool:
        with pytest.raises(OSError, match="bad shard"):
            conv._run_all_or_cancel(pool, read, range(64))
        gate.set()
    assert len(ran) < 64  # the queued reads were cancelled
    ok = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        conv._run_all_or_cancel(pool, ok.append, range(8))
    assert sorted(ok) == list(range(8))


def test_converter_kv_channels_is_the_rope_slice():
    """kv_channels is config.json's head_dim, the rope slice: a missing head_dim takes
    qk_rope_head_dim explicitly; a head_dim of another size is refused."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    assert conv.derive_megatron_fields(_release_text_config())["kv_channels"] == 8
    cfg = _release_text_config()
    del cfg["text_config"]["head_dim"]
    assert conv.derive_megatron_fields(cfg)["kv_channels"] == 8
    with pytest.raises(ValueError, match="head_dim 16 differs from qk_rope_head_dim 8"):
        conv.derive_megatron_fields(_release_text_config(head_dim=16))


def test_converter_accepts_sharded_layouts_for_torch_dist():
    """torch_dist is written unsharded and resharded by Megatron at load (AMD-AGI/Primus#1400): a
    TP 4 / EP 2 (or PP 3) fine-tune is converted; only legacy torch needs TP = PP = EP = 1."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    def args(fmt, tp=1, pp=1, ep=1):
        return SimpleNamespace(
            tensor_parallel_size=tp, pipeline_parallel_size=pp, expert_parallel_size=ep, ckpt_format=fmt
        )

    for layout in ({"tp": 4, "ep": 2}, {"tp": 8, "pp": 3, "ep": 4}, {}):
        conv._check_layout(args("torch_dist", **layout))
    conv._check_layout(args("torch"))
    for k in ("tp", "pp", "ep"):
        with pytest.raises(ValueError, match="legacy torch checkpoint loads only at TP = PP = EP = 1"):
            conv._check_layout(args("torch", **{k: 2}))


def test_hook_converts_a_tp4_ep2_experiment(tmp_path, monkeypatch):
    """A TP 4 / EP 2 torch_dist experiment is accepted: the posttrain hook resolves
    torch_dist for it (AMD-AGI/Primus#1400) and the Mistral Large 4 converter's layout check, run
    with the options the hook passes, accepts it."""
    import sys
    import types

    from primus.backends.megatron.checkpoint import native_convert_common as common
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    hook = _hook()
    experiment = {"tp": 4, "pp": 1, "ep": 2, "ckpt_format": "torch_dist"}
    assert hook._resolve_native_ckpt_format(None, experiment) == "torch_dist"

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral_large4"}))
    seen = []
    fake = types.ModuleType(conv.__name__)
    fake.convert = lambda hf, out, **kw: (conv._check_layout(SimpleNamespace(**kw)), seen.append(kw))
    import primus.backends.megatron.checkpoint as ckpt_pkg

    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    monkeypatch.setattr(ckpt_pkg, fake.__name__.rsplit(".", 1)[1], fake, raising=False)
    monkeypatch.setattr(common, "ensure_megatron_on_path", lambda: "")
    monkeypatch.setattr(common, "apply_convert_patches", lambda **kw: 0)
    monkeypatch.setattr(hook, "_native_dtype_from_config", lambda path, override, family=None: "bf16")
    opts = {"tensor_parallel_size": 4, "expert_parallel_size": 2, "ckpt_format": "torch_dist"}
    hook.native_convert_checkpoint(str(tmp_path), str(tmp_path / "out"), opts)
    assert seen and seen[0]["tensor_parallel_size"] == 4 and seen[0]["expert_parallel_size"] == 2


def test_converter_keeps_fp32_tensors_exact():
    """lerope.alpha, the indexer SSMax and the indexer weights_proj land in the model's fp32
    tensors with their exact fp32 values; bf16 tensors (the attention SSMax, the norms) are
    rounded once."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    exact = torch.tensor([3.1415927, 1.0001234567, -2.7182817, 0.3333333], dtype=torch.float32)
    W = {
        "tok_embeddings.weight": torch.randn(8, 4),
        "norm.weight": torch.full((4,), 1.0001234567),
        "output.weight": torch.randn(8, 4),
        "lerope.alpha": exact.clone(),
        "layers.0.attention_norm.weight": torch.ones(4),
        "layers.0.ffn_norm.weight": torch.ones(4),
        "layers.0.attention.wq.weight": torch.randn(4, 4),
        "layers.0.attention.wkv_a_with_mqa.weight": torch.randn(4, 4),
        "layers.0.attention.kv_a_norm.weight": torch.ones(4),
        "layers.0.attention.wkv_b.weight": torch.randn(4, 4),
        "layers.0.attention.wo.weight": torch.randn(4, 4),
        "layers.0.attention.ssmax_scaling.s": exact.clone(),
        "layers.0.attention.ssmax_scaling.b": exact.clone(),
        "layers.0.feed_forward.w1.weight": torch.randn(2, 4),
        "layers.0.feed_forward.w3.weight": torch.randn(2, 4),
        "layers.0.feed_forward.w2.weight": torch.randn(4, 2),
    }
    idx = {
        "q_input_norm.weight": torch.ones(4),
        "q_input_norm.bias": torch.zeros(4),
        "wq_b.weight": torch.randn(4, 4),
        "wk.weight": torch.randn(4, 4),
        "k_norm.weight": torch.ones(4),
        "k_norm.bias": torch.zeros(4),
        "weights_proj.weight": exact.view(1, 4).repeat(4, 1).clone(),
        "ssmax_scaling.s": exact.clone(),
        "ssmax_scaling.b": exact.clone(),
    }
    W.update({f"layers.0.attention.indexer.{k}": v for k, v in idx.items()})
    fp32_keys = {
        "decoder.rotary.alpha",
        "decoder.layers.0.self_attention.indexer.weights_proj",
        "decoder.layers.0.self_attention.indexer.ssmax_s",
        "decoder.layers.0.self_attention.indexer.ssmax_b",
    }
    # the attention SSMax is created in params_dtype (attention.py): the converter rounds it once
    attn_ssmax = ("decoder.layers.0.self_attention.ssmax_s", "decoder.layers.0.self_attention.ssmax_b")
    shapes = {
        "embedding.word_embeddings.weight": (8, 4),
        "decoder.final_layernorm.weight": (4,),
        "output_layer.weight": (8, 4),
        "decoder.rotary.alpha": (4,),
        "decoder.layers.0.input_layernorm.weight": (4,),
        "decoder.layers.0.pre_mlp_layernorm.weight": (4,),
        "decoder.layers.0.self_attention.linear_q_proj.weight": (4, 4),
        "decoder.layers.0.self_attention.linear_kv_down_proj.weight": (4, 4),
        "decoder.layers.0.self_attention.kv_layernorm.weight": (4,),
        "decoder.layers.0.self_attention.linear_kv_up_proj.weight": (4, 4),
        "decoder.layers.0.self_attention.linear_proj.weight": (4, 4),
        "decoder.layers.0.self_attention.ssmax_s": (4,),
        "decoder.layers.0.self_attention.ssmax_b": (4,),
        "decoder.layers.0.mlp.linear_fc1.weight": (4, 4),
        "decoder.layers.0.mlp.linear_fc2.weight": (4, 2),
    }
    for mine, theirs in (
        ("q_norm_weight", (4,)),
        ("q_norm_bias", (4,)),
        ("wq_b", (4, 4)),
        ("wk", (4, 4)),
        ("k_norm_weight", (4,)),
        ("k_norm_bias", (4,)),
        ("weights_proj", (4, 4)),
        ("ssmax_s", (4,)),
        ("ssmax_b", (4,)),
    ):
        shapes[f"decoder.layers.0.self_attention.indexer.{mine}"] = theirs
    own = {
        k: torch.zeros(v, dtype=torch.float32 if k in fp32_keys else torch.bfloat16)
        for k, v in shapes.items()
    }

    class _Model:
        config = SimpleNamespace(
            kv_source_layer=lambda i: i, index_source_layer=lambda i: i, uses_rope=lambda i: True
        )

        def state_dict(self):
            return own

    class _Store:
        def get(self, name, dtype):
            assert dtype == torch.float32  # every tensor is read in fp32, never through bf16
            return W[name].to(dtype)

        def all_keys(self):
            return set(W)

    margs = SimpleNamespace(params_dtype=torch.bfloat16, num_layers=1, num_experts=0, moe_layer_freq=[0])
    # release tensors outside the text decoder (vision, DSpark MTP) and a layer past num_layers (a
    # depth-reduced conversion): consumed (recognised), never mapped into the model
    skipped = {
        "vision_encoder.transformer.layers.0.attention.wq.weight": torch.zeros(2, 2),
        "patch_merger.merging_layer.weight": torch.zeros(2, 2),
        "mtp_dspark.output.weight": torch.zeros(2, 2),
        "layers.1.attention.wq.weight": torch.zeros(2, 2),
    }
    W.update(skipped)
    logged = []
    sd, consumed = conv.build_mcore_state_dict(_Model(), _Store(), margs, {}, logged.append)
    assert consumed == set(W)
    assert not set(skipped) & set(sd) and not any(k.startswith(("vision", "mtp")) for k in sd)
    assert any("not part of this text model" in str(x) and "4 tensors" in str(x) for x in logged), logged
    for k in fp32_keys:
        assert sd[k] is own[k] and sd[k].dtype == torch.float32
        assert torch.equal(sd[k].reshape(-1, 4)[0], exact), k
    for k in attn_ssmax:
        assert sd[k] is own[k] and sd[k].dtype == torch.bfloat16
        assert torch.equal(sd[k], exact.to(torch.bfloat16)), k
    assert sd["decoder.final_layernorm.weight"].dtype == torch.bfloat16
    assert torch.equal(sd["decoder.final_layernorm.weight"], W["norm.weight"].to(torch.bfloat16))


def test_block_position_and_mask_checks():
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_block import (
        MistralLarge4TransformerBlock as B,
    )

    pos = torch.arange(6)
    B._check_position_ids(None, pos)
    B._check_position_ids(torch.arange(6)[None].expand(2, -1), pos)
    with pytest.raises(NotImplementedError):  # reset_position_ids: positions restart mid-sequence
        B._check_position_ids(torch.tensor([[0, 1, 2, 0, 1, 2]]), pos)
    B._check_sparse_mask(None, 6)
    B._check_sparse_mask(torch.ones(6, 6, dtype=torch.bool).triu(1)[None, None], 6)
    reset = torch.ones(6, 6, dtype=torch.bool).triu(1)
    reset[3:, :3] = True  # reset_attention_mask: a second document
    with pytest.raises(NotImplementedError):
        B._check_sparse_mask(reset[None, None], 6)
    # every sample is checked, not only the first
    causal = torch.ones(6, 6, dtype=torch.bool).triu(1)
    with pytest.raises(NotImplementedError):
        B._check_sparse_mask(torch.stack([causal, reset])[:, None], 6)
    with pytest.raises(NotImplementedError):
        B._check_position_ids(torch.stack([torch.arange(6), torch.tensor([0, 1, 2, 0, 1, 2])]), pos)
    # the O(s) row test agrees with a full [s, s] comparison on near-causal masks
    g = torch.Generator().manual_seed(0)
    for s in (1, 2, 5, 9):
        causal = torch.ones(s, s, dtype=torch.bool).triu(1)
        variants = [causal, ~causal, torch.zeros(s, s, dtype=torch.bool), torch.ones(s, s, dtype=torch.bool)]
        for _ in range(40):
            m = causal.clone()
            flips = torch.randint(0, s * s, (int(torch.randint(1, 3, (1,), generator=g)),), generator=g)
            m.view(-1)[flips] ^= True
            variants.append(m)
        for m in variants:
            want = bool((m == causal).all())
            try:
                B._check_sparse_mask(m[None, None], s)
                got = True
            except NotImplementedError:
                got = False
            assert got == want, (s, m)


def test_check_indexer_source_refuses_random_sparse_selection(tmp_path):
    """seq_length > index_topk selects keys with the frozen indexer: refused without a checkpoint
    (it would stay random), accepted with load / pretrained_checkpoint, for a model whose weights
    are filled after the build, and at seq_length <= index_topk (dense causal)."""
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    cfg = SimpleNamespace(index_topk=2048)
    b.check_indexer_source(SimpleNamespace(seq_length=2048), cfg)
    # an unset index_topk gets the model's error, not a bare TypeError
    for bad in (None, "2048", 0, True):
        with pytest.raises(ValueError, match="index_topk must be a whole number"):
            b.check_indexer_source(SimpleNamespace(seq_length=4096), SimpleNamespace(index_topk=bad))
    with pytest.raises(ValueError, match="frozen indexer"):
        b.check_indexer_source(SimpleNamespace(seq_length=4096, load=None), cfg)
    # an unknown seq_length is refused, not read as the dense path
    for bad in (None, "", 0, "x"):
        with pytest.raises(ValueError, match="seq_length must be a whole number > 0"):
            b.check_indexer_source(SimpleNamespace(seq_length=bad), cfg)
        with pytest.raises(ValueError, match="seq_length must be a whole number > 0"):
            b.check_stage_starts(SimpleNamespace(seq_length=bad), cfg)
    b.check_indexer_source(SimpleNamespace(seq_length="2048"), cfg)  # env-substituted: parsed
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    # a load / pretrained_checkpoint that holds no checkpoint (no tracker file: the load == save
    # auto-resume pattern on its first run, a stale path) is no loaded indexer
    for key in ("load", "pretrained_checkpoint"):
        with pytest.raises(ValueError, match="frozen indexer"):
            b.check_indexer_source(SimpleNamespace(seq_length=4096, **{key: str(ckpt)}), cfg)
    (ckpt / "latest_checkpointed_iteration.txt").write_text("release")
    b.check_indexer_source(SimpleNamespace(seq_length=4096, load=str(ckpt)), cfg)
    b.check_indexer_source(SimpleNamespace(seq_length=4096, pretrained_checkpoint=str(ckpt)), cfg)
    import sys
    import types

    fake = types.ModuleType("megatron.training")
    logged = []
    fake.print_rank_0 = logged.append
    old = sys.modules.get("megatron.training")
    sys.modules["megatron.training"] = fake
    try:
        # weights filled after the build: accepted with a log line (the forward check follows)
        b.check_indexer_source(SimpleNamespace(seq_length=4096, perform_initialization=False), cfg)
        assert logged and "perform_initialization" in logged[-1]
        # read strictly too: an env-substituted "false" is false
        logged.clear()
        b.check_indexer_source(SimpleNamespace(seq_length=4096, perform_initialization="false"), cfg)
        assert logged and "perform_initialization" in logged[-1]
        b.check_indexer_source(SimpleNamespace(seq_length=4096, allow_untrained_indexer=True), cfg)
        # read strictly, as freeze_routed_experts: an env-substituted string is not taken by
        # truthiness ('no' / 'off' / '0' / 'false' refuse, 'yes' accepts, other text raises)
        for off in ("no", "off", "0", "false", "False"):
            with pytest.raises(ValueError, match="seq_length 4096"):
                b.check_indexer_source(SimpleNamespace(seq_length=4096, allow_untrained_indexer=off), cfg)
        b.check_indexer_source(SimpleNamespace(seq_length=4096, allow_untrained_indexer="yes"), cfg)
        with pytest.raises(ValueError, match="allow_untrained_indexer=.* is not a boolean"):
            b.check_indexer_source(SimpleNamespace(seq_length=4096, allow_untrained_indexer="maybe"), cfg)
    finally:
        if old is None:
            del sys.modules["megatron.training"]
        else:
            sys.modules["megatron.training"] = old


def test_sparse_forward_refuses_an_indexer_at_init():
    """The forward half of the guard: an indexer still at its init values (never loaded: also a
    run resumed from its own from-scratch checkpoint) is refused at the first sparse forward;
    loaded weights, or allow_untrained_indexer, pass. Checked once per layer."""
    from primus.backends.megatron.core.transformer.mistral_large4.attention import (
        MistralLarge4Attention,
        MistralLarge4Indexer,
    )

    # only the tensors at_init reads, at the values __init__ gives them
    idx = MistralLarge4Indexer.__new__(MistralLarge4Indexer)
    torch.nn.Module.__init__(idx)
    for name, shape, value in (
        ("q_norm_weight", (8,), 1.0),
        ("k_norm_weight", (4,), 1.0),
        ("ssmax_s", (2,), 0.0),
    ):
        idx.register_buffer(name, torch.full(shape, value))
    assert idx.at_init()
    att = SimpleNamespace(indexer=idx, layer_idx=3, config=SimpleNamespace(allow_untrained_indexer=False))
    with pytest.raises(RuntimeError, match="initial weights"):
        MistralLarge4Attention._check_indexer_loaded(att)
    assert not getattr(att, "_indexer_checked", False)  # a caught refusal does not mark it checked
    att.config.allow_untrained_indexer = "off"  # a string is read strictly, not by truthiness
    with pytest.raises(RuntimeError, match="initial weights"):
        MistralLarge4Attention._check_indexer_loaded(att)
    att.config.allow_untrained_indexer = True
    MistralLarge4Attention._check_indexer_loaded(att)
    idx.ssmax_s.fill_(0.25)  # loaded weights
    assert not idx.at_init()
    att.config.allow_untrained_indexer = False
    MistralLarge4Attention._check_indexer_loaded(att)
    assert att._indexer_checked


_RELEASE_INDEXER_TYPES = ["full"] * 17 + (["shared", "shared", "full", "full"] * 14)[:55]


def _pp_config(pp, vp=None, first=None, last=None, num_layers=72):
    return SimpleNamespace(
        num_layers=num_layers,
        pipeline_model_parallel_size=pp,
        virtual_pipeline_model_parallel_size=vp,
        pipeline_model_parallel_layout=None,
        num_layers_in_first_pipeline_stage=first,
        num_layers_in_last_pipeline_stage=last,
        account_for_embedding_in_pipeline_split=False,
        account_for_loss_in_pipeline_split=False,
        indexer_types=_RELEASE_INDEXER_TYPES[:num_layers],
        index_topk=2048,
    )


@pytest.mark.parametrize(
    "pp,vp,first,last,bad",
    [
        (1, None, None, None, None),
        (2, None, None, None, None),
        (3, None, None, None, None),
        (6, None, None, None, None),
        (9, None, None, None, None),
        (4, None, None, None, [18, 54]),
        (8, None, None, None, [18, 45, 54]),
        (12, None, None, None, [18, 30, 42, 54, 66]),
        (2, 2, None, None, [18, 54]),
        (3, 2, None, None, None),
        (3, None, 20, 20, None),  # stages start at 0, 20, 52
        (3, None, 18, None, [18, 45]),  # stages start at 0, 18, 45
    ],
)
def test_check_stage_starts_before_build(pp, vp, first, last, bad):
    """A stage starting on a 'shared' indexer layer is refused from the config alone, before the
    model is built, when seq_length > index_topk; the dense path (seq_length <= index_topk) accepts it."""
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    cfg = _pp_config(pp, vp, first, last)
    starts = b.stage_start_layers(cfg)
    assert starts[0] == 0 and starts == sorted(set(starts))
    b.check_stage_starts(SimpleNamespace(seq_length=2048), cfg)  # dense path only: always allowed
    if bad is None:
        b.check_stage_starts(SimpleNamespace(seq_length=4096), cfg)
    else:
        assert [i for i in starts if cfg.indexer_types[i] == "shared"] == bad
        with pytest.raises(ValueError, match=r"start on layers \[" + str(bad[0])):
            b.check_stage_starts(SimpleNamespace(seq_length=4096), cfg)


@pytest.mark.parametrize(
    "pp,layout,starts,bad",
    [
        # two stages of 36: starts 0, 36 (both full)
        (2, "Et*36|t*36L", [0, 36], None),
        # an empty stage is left out: starts 0, 36
        (3, "Et*36||t*36L", [0, 36], None),
        # second stage starts on layer 18 (shared)
        (2, "Et*18|t*54L", [0, 18], [18]),
        # VPP through the layout (2 x 2 virtual stages): stage order is vstage-major
        (2, "Et*18|t*18|t*18|t*18L", [0, 18, 36, 54], [18, 54]),
        # a list layout, as Megatron accepts it
        (2, [["embedding"] + ["decoder"] * 36, ["decoder"] * 36 + ["loss"]], [0, 36], None),
    ],
)
def test_stage_start_layers_from_a_layout(pp, layout, starts, bad):
    """stage_start_layers follows an explicit pipeline_model_parallel_layout (str or list): offsets
    per (virtual) stage in Megatron's order, empty stages skipped; check_stage_starts refuses a
    layout stage starting on a 'shared' indexer layer when the sparse path can run."""
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    cfg = _pp_config(pp)
    cfg.pipeline_model_parallel_layout = layout
    assert b.stage_start_layers(cfg) == starts
    b.check_stage_starts(SimpleNamespace(seq_length=2048), cfg)
    if bad is None:
        b.check_stage_starts(SimpleNamespace(seq_length=4096), cfg)
    else:
        with pytest.raises(ValueError, match=r"start on layers " + re.escape(str(bad))):
            b.check_stage_starts(SimpleNamespace(seq_length=4096), cfg)


def test_token_dispatcher_names_lists_the_built_dispatchers():
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    class PrimusTurboDeepEPTokenDispatcher:
        pass

    class Moe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.token_dispatcher = PrimusTurboDeepEPTokenDispatcher()

    model = torch.nn.Sequential(torch.nn.Linear(2, 2), Moe(), Moe())
    assert b.token_dispatcher_names(model) == ["PrimusTurboDeepEPTokenDispatcher"]
    assert b.token_dispatcher_names(torch.nn.Linear(2, 2)) == []


def test_valid_even_pp_sizes_from_the_config():
    """The PP sizes the refusal suggests are computed from the config, not fixed to the release."""
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    assert b.valid_even_pp_sizes(_pp_config(1)) == [1, 2, 3, 6, 9, 18]
    assert b.valid_even_pp_sizes(_pp_config(1, num_layers=20)) == [1, 2, 4, 5]
    with pytest.raises(ValueError, match=r"these 72 layers with an even split: PP \[1, 2, 3, 6, 9, 18\]"):
        b.check_stage_starts(SimpleNamespace(seq_length=4096), _pp_config(4))


def test_check_stage_starts_runs_before_the_build(monkeypatch):
    """The builder refuses the split before build_mistral_large4_model allocates the stage: with
    check_stage_starts raising, the model builder is never called."""
    import sys
    import types

    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    training = types.ModuleType("megatron.training")
    training.print_rank_0 = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "megatron.training", training)
    config = b.MistralLarge4TransformerConfig.__new__(b.MistralLarge4TransformerConfig)
    config.no_rope_layers, config.indexer_types, config.kv_source_layers = [1], ["full"], [0]
    for name in ("check_position_layout", "check_sparse_context_parallel", "check_indexer_source"):
        monkeypatch.setattr(b, name, lambda *a, **k: None)
    calls = []

    def refuse(args, cfg, sparse=None):
        calls.append("check")
        raise ValueError("bad split")

    monkeypatch.setattr(b, "_runs_sparse", lambda args, cfg: True)

    monkeypatch.setattr(b, "check_stage_starts", refuse)
    monkeypatch.setattr(b, "build_mistral_large4_model", lambda *a, **k: calls.append("build"))
    args = SimpleNamespace(use_legacy_models=False, spec=None)
    with pytest.raises(ValueError, match="bad split"):
        b.mistral_large4_builder(args, True, True, config=config)
    assert calls == ["check"]


def test_layer_lists_from_checkpoint_refuses_user_overrides(tmp_path, monkeypatch):
    """A user value (not the preset's) that disagrees with the checkpoint's config.json is refused;
    the preset's own value, or one that agrees, is replaced / kept."""
    cut = {
        "text_config": {
            "num_hidden_layers": 4,
            "no_rope_layers": [1, 1, 1, 0],
            "indexer_types": ["full", "full", "full", "full"],
            "kv_source_layers": [0, 1, 2, 3],
            "first_k_dense_replace": 1,
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(cut))
    preset = {
        "no_rope_layers": "[1, 0, 1, 0, 1, 0]",
        "indexer_types": None,
        "kv_source_layers": None,
        "first_k_dense_replace": 2,
    }
    monkeypatch.setattr(mistral_large4_args_patches, "_preset_values", lambda params: dict(preset))

    def run(**given):
        args = SimpleNamespace(num_layers=4, **given)
        params = SimpleNamespace(model_type="mistral_large4", hf_path=str(tmp_path), model="x.yaml")
        mistral_large4_args_patches.patch_mistral_large4_layer_lists_from_checkpoint(
            _ctx("build_args", args, params)
        )
        return args

    # the preset's values: replaced by the checkpoint's, with a warning naming both
    warned = []
    monkeypatch.setattr(mistral_large4_args_patches, "warning_rank_0", lambda m, *a, **k: warned.append(m))
    a = run(no_rope_layers=preset["no_rope_layers"], first_k_dense_replace=2)
    assert a.no_rope_layers == [1, 1, 1, 0] and a.first_k_dense_replace == 1
    assert any(
        "first_k_dense_replace: 2 (the preset's value) replaced by the checkpoint's 1" in w for w in warned
    )
    # a user value that agrees with the checkpoint: kept
    assert run(no_rope_layers=[1, 1, 1, 0, 1]).no_rope_layers == [1, 1, 1, 0]
    # user values that disagree: refused
    with pytest.raises(ValueError, match="no_rope_layers"):
        run(no_rope_layers=[0, 1, 1, 1])
    with pytest.raises(ValueError, match="first_k_dense_replace"):
        run(first_k_dense_replace=3)
    with pytest.raises(ValueError, match="kv_source_layers"):
        run(kv_source_layers="[0, 1, 2, 1]")


def test_layer_lists_from_checkpoint(tmp_path, monkeypatch):
    cut = {
        "text_config": {
            "num_hidden_layers": 4,
            "no_rope_layers": [1, 1, 0, 0],
            "indexer_types": ["full", "full", "shared", "full"],
            "kv_source_layers": [0, 1, 2, 2],
            "first_k_dense_replace": 1,
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(cut))
    # the preset's own value (the release's first entries): replaced by the checkpoint's
    preset = "[0, 1, 2, 3, 4, 5]"
    monkeypatch.setattr(
        mistral_large4_args_patches,
        "_preset_values",
        lambda params: {
            "kv_source_layers": preset,
            "no_rope_layers": None,
            "indexer_types": None,
            "first_k_dense_replace": 1,
        },
    )
    args = SimpleNamespace(num_layers=4, kv_source_layers=preset)
    params = SimpleNamespace(
        model_type="mistral_large4", stage="sft", hf_path=str(tmp_path), kv_source_layers=preset
    )
    ctx = _ctx("build_args", args, params)
    from primus.core.patches.patch_registry import PatchRegistry

    patch = PatchRegistry.get("megatron.mistral_large4.layer_lists_from_checkpoint")
    assert patch.condition(ctx)
    mistral_large4_args_patches.patch_mistral_large4_layer_lists_from_checkpoint(ctx)
    assert args.kv_source_layers == [0, 1, 2, 2] and params.kv_source_layers == [0, 1, 2, 2]
    assert args.indexer_types == ["full", "full", "shared", "full"] and args.first_k_dense_replace == 1
    args.num_layers = 2  # the checkpoint's first 2 layers: lists taken, cut to the run's 2 layers
    args.kv_source_layers = args.indexer_types = args.no_rope_layers = None
    params.first_k_dense_replace = args.first_k_dense_replace = None
    mistral_large4_args_patches.patch_mistral_large4_layer_lists_from_checkpoint(ctx)
    assert args.kv_source_layers == [0, 1] and args.no_rope_layers == [1, 1]
    assert params.kv_source_layers == [0, 1] and params.no_rope_layers == [1, 1]
    assert args.indexer_types == ["full", "full"] and args.first_k_dense_replace == 1
    assert params.first_k_dense_replace == 1
    args.num_layers = 6
    with pytest.raises(ValueError):  # the checkpoint has 4 layers
        mistral_large4_args_patches.patch_mistral_large4_layer_lists_from_checkpoint(ctx)
    # no local config.json (a Hub id, or no hf_path): the preset's lists stay
    # stage sft: only the local-config clause makes the condition false
    assert not patch.condition(
        _ctx("build_args", args, SimpleNamespace(model_type="mistral_large4", stage="sft", hf_path="org/x"))
    )
    assert not patch.condition(
        _ctx(
            "build_args", args, SimpleNamespace(model_type="deepseek_v3", stage="sft", hf_path=str(tmp_path))
        )
    )
    # pretraining (no stage) with a local hf_path (e.g. for the tokenizer) keeps the preset's layout
    assert not patch.condition(
        _ctx("build_args", args, SimpleNamespace(model_type="mistral_large4", hf_path=str(tmp_path)))
    )
    # a user value that disagrees with the checkpoint is refused, also without a readable preset
    monkeypatch.setattr(mistral_large4_args_patches, "_preset_values", lambda params: None)
    args.num_layers, args.kv_source_layers = 4, "[0, 1, 2, 1]"
    with pytest.raises(ValueError, match="disagrees with the checkpoint"):
        mistral_large4_args_patches.patch_mistral_large4_layer_lists_from_checkpoint(ctx)
    # a checkpoint whose KV sharing breaks the rule is refused before anything is set
    args.kv_source_layers = None
    for bad, match in (
        ([0, 1, 5, 1], "breaks the rule"),  # out of range / forward
        ([0, 1, 2, 1], "rope/NoPE kinds differ"),  # NoPE layer 3 would reuse rope layer 1's KV
    ):
        cut["text_config"]["kv_source_layers"] = bad
        cut["text_config"]["no_rope_layers"] = [1, 1, 1, 0]
        (tmp_path / "config.json").write_text(json.dumps(cut))
        with pytest.raises(ValueError, match=match):
            mistral_large4_args_patches.patch_mistral_large4_layer_lists_from_checkpoint(ctx)


def test_layer_lists_from_the_converted_checkpoint_without_hf_path(tmp_path, monkeypatch):
    """A fine-tune from an already converted checkpoint (no hf_path) takes the per-layer layout
    from the config.json copy the converter writes beside it, not the preset's release lists; a
    checkpoint without that copy keeps the warning."""
    from primus.backends.megatron.checkpoint.native_loader_mistral_large4_text import (
        write_checkpoint_config,
    )
    from primus.core.patches.patch_registry import PatchRegistry

    P = mistral_large4_args_patches
    monkeypatch.setattr(P, "_preset_values", lambda params: None)
    snap, ckpt = tmp_path / "snap", tmp_path / "ckpt"
    snap.mkdir(), ckpt.mkdir()
    cut = {
        "text_config": {
            "num_hidden_layers": 4,
            "no_rope_layers": [1, 1, 1, 0],
            "indexer_types": ["full", "full", "shared", "full"],
            "kv_source_layers": [0, 1, 2, 3],
            "first_k_dense_replace": 1,
        }
    }
    (snap / "config.json").write_text(json.dumps(cut))
    (ckpt / "latest_checkpointed_iteration.txt").write_text("release")
    lists = PatchRegistry.get("megatron.mistral_large4.layer_lists_from_checkpoint")
    warn = PatchRegistry.get("megatron.mistral_large4.warn_preset_layer_lists")
    args = SimpleNamespace(num_layers=4)
    params = SimpleNamespace(model_type="mistral_large4", stage="sft", pretrained_checkpoint=str(ckpt))
    ctx = _ctx("build_args", args, params)
    # no copy yet: the preset's lists, with the warning
    assert not lists.condition(ctx) and warn.condition(ctx)
    write_checkpoint_config(str(snap), str(ckpt))
    assert lists.condition(ctx) and not warn.condition(ctx)
    P.patch_mistral_large4_layer_lists_from_checkpoint(ctx)
    assert args.no_rope_layers == [1, 1, 1, 0] and args.indexer_types == ["full", "full", "shared", "full"]


def test_the_loaded_checkpoint_config_wins_over_hf_path(tmp_path, monkeypatch):
    """A fine-tune that loads a converted depth-cut checkpoint while hf_path names the full release
    (e.g. for the tokenizer) takes the per-layer layout of the loaded checkpoint (its converter copy),
    not the release's; load wins over pretrained_checkpoint; hf_path is the fallback."""
    from primus.backends.megatron.checkpoint.native_loader_mistral_large4_text import (
        write_checkpoint_config,
    )

    P = mistral_large4_args_patches
    monkeypatch.setattr(P, "_preset_values", lambda params: None)
    full, cut_snap, cut_ckpt, resume = (tmp_path / n for n in ("full", "cut", "cut_ckpt", "resume"))
    for d in (full, cut_snap, cut_ckpt, resume):
        d.mkdir()
    release = {
        "text_config": {
            "num_hidden_layers": 4,
            "no_rope_layers": [1, 1, 1, 1],
            "indexer_types": ["full"] * 4,
            "kv_source_layers": [0, 1, 2, 3],
            "first_k_dense_replace": 1,
        }
    }
    cut = {
        "text_config": {
            "num_hidden_layers": 4,
            "no_rope_layers": [1, 1, 1, 0],
            "indexer_types": ["full", "full", "shared", "full"],
            "kv_source_layers": [0, 1, 2, 3],
            "first_k_dense_replace": 1,
        }
    }
    (full / "config.json").write_text(json.dumps(release))
    (cut_snap / "config.json").write_text(json.dumps(cut))
    (cut_ckpt / "latest_checkpointed_iteration.txt").write_text("release")
    write_checkpoint_config(str(cut_snap), str(cut_ckpt))
    params = SimpleNamespace(
        model_type="mistral_large4", stage="sft", hf_path=str(full), pretrained_checkpoint=str(cut_ckpt)
    )
    ctx = _ctx("build_args", SimpleNamespace(num_layers=4), params)
    assert P._layout_config_file(ctx) == str(cut_ckpt / "mistral_large4_config.json")
    P.patch_mistral_large4_layer_lists_from_checkpoint(ctx)
    assert ctx.extra["backend_args"].no_rope_layers == [1, 1, 1, 0]
    # load (resume) holds a checkpoint with its own copy: it wins over pretrained_checkpoint
    (resume / "latest_checkpointed_iteration.txt").write_text("10")
    write_checkpoint_config(str(full), str(resume))
    params.load = str(resume)
    assert P._layout_config_file(ctx) == str(resume / "mistral_large4_config.json")
    # a load without a checkpoint (first run of load == save) falls through to pretrained_checkpoint
    params.load = str(tmp_path / "empty")
    assert P._layout_config_file(ctx) == str(cut_ckpt / "mistral_large4_config.json")
    # no copy beside any loaded checkpoint: the local hf_path's config.json
    params.pretrained_checkpoint = None
    assert P._layout_config_file(ctx) == str(full / "config.json")


def test_load_without_copy_never_reads_pretrained_checkpoints_copy(tmp_path, monkeypatch):
    """Megatron resumes from ``load`` first: when ``load`` holds a checkpoint without the layout copy,
    the copy beside ``pretrained_checkpoint`` (a checkpoint not loaded) is never read in its place,
    and both helpers name ``load``. The resume scenario of a fine-tune (save = load) works: the
    first run's save writes the layout copy (cut to its depth) beside its save, the resumed run
    reads it."""
    from primus.backends.megatron.checkpoint.native_loader_mistral_large4_text import (
        write_checkpoint_config,
    )

    P = mistral_large4_args_patches
    monkeypatch.setattr(P, "_preset_values", lambda params: None)
    monkeypatch.setattr(P, "_RUN_LAYOUT", {"cfg_file": None, "num_layers": None})
    snap, conv, save = (tmp_path / n for n in ("snap", "conv", "save"))
    for d in (snap, conv):
        d.mkdir()
    cut = {
        "text_config": {
            "num_hidden_layers": 4,
            "no_rope_layers": [1, 1, 1, 0],
            "indexer_types": ["full", "full", "shared", "full"],
            "kv_source_layers": [0, 1, 2, 3],
            "first_k_dense_replace": 1,
        }
    }
    (snap / "config.json").write_text(json.dumps(cut))
    (conv / "latest_checkpointed_iteration.txt").write_text("release")
    write_checkpoint_config(str(snap), str(conv))
    params = SimpleNamespace(
        model_type="mistral_large4",
        stage="sft",
        hf_path="org/hub-id",
        pretrained_checkpoint=str(conv),
        load=str(save),
        save=str(save),
    )
    # first run: save/ holds no checkpoint yet, the converted checkpoint is loaded
    ctx = _ctx("build_args", SimpleNamespace(num_layers=2), params)
    assert P._layout_config_file(ctx) == str(conv / "mistral_large4_config.json")
    P.patch_mistral_large4_layer_lists_from_checkpoint(ctx)
    assert not (save / "mistral_large4_config.json").exists()  # nothing at argument time
    # the run saved a checkpoint; the save-time hook writes the copy, cut to 2 layers
    save.mkdir()
    (save / "latest_checkpointed_iteration.txt").write_text("10")
    monkeypatch.setattr(P, "log_rank_0", lambda *a, **k: None)
    P._write_layout_beside_save(str(save))
    assert (
        json.loads((save / "mistral_large4_config.json").read_text())["text_config"]["num_hidden_layers"] == 2
    )
    ctx = _ctx("build_args", SimpleNamespace(num_layers=2), params)
    assert P._layout_config_file(ctx) == str(save / "mistral_large4_config.json")
    assert P._loaded_checkpoint_without_copy(ctx) is None
    P.patch_mistral_large4_layer_lists_from_checkpoint(ctx)
    assert ctx.extra["backend_args"].no_rope_layers[:2] == [1, 1]
    # a save without the copy (written by an older run): pretrained_checkpoint's copy is not used
    (save / "mistral_large4_config.json").unlink()
    params = SimpleNamespace(
        model_type="mistral_large4",
        stage="sft",
        hf_path="org/hub-id",
        pretrained_checkpoint=str(conv),
        load=str(save),
    )
    ctx = _ctx("build_args", SimpleNamespace(num_layers=4), params)
    assert P._loaded_checkpoint_without_copy(ctx) == str(save)
    assert P._layout_config_file(ctx) is None  # hf_path is a Hub id: nothing local to read
    # with a local hf_path, it is read only as the fallback, and only at equal depth
    params.hf_path = str(snap)
    assert P._layout_config_file(ctx) == str(snap / "config.json")
    P.patch_mistral_large4_layer_lists_from_checkpoint(ctx)
    with pytest.raises(ValueError, match="has no mistral_large4_config.json"):
        P.patch_mistral_large4_layer_lists_from_checkpoint(
            _ctx("build_args", SimpleNamespace(num_layers=2), params)
        )


def test_layout_copy_is_written_at_save_time_cut_to_the_trained_depth(tmp_path, monkeypatch):
    """The layout copy beside ``save`` is written only after a checkpoint is saved there (never at
    argument time, never by a refused run), cut to the run's num_layers, replacing a stale copy with a
    warning, and keeping an identical one."""
    P = mistral_large4_args_patches
    monkeypatch.setattr(P, "_preset_values", lambda params: None)
    monkeypatch.setattr(P, "_RUN_LAYOUT", {"cfg_file": None, "num_layers": None})
    snap, save = tmp_path / "snap", tmp_path / "save"
    snap.mkdir()
    release = {
        "text_config": {
            "num_hidden_layers": 8,
            "no_rope_layers": [1, 1, 1, 0] * 2,
            "indexer_types": ["full"] * 8,
            "kv_source_layers": list(range(8)),
            "first_k_dense_replace": 1,
        }
    }
    (snap / "config.json").write_text(json.dumps(release))
    params = SimpleNamespace(model_type="mistral_large4", stage="sft", hf_path=str(snap), save=str(save))
    # a refused run (user override that disagrees) records nothing and writes nothing
    args = SimpleNamespace(num_layers=4, no_rope_layers="[1, 1, 1, 1]")
    with pytest.raises(ValueError, match="disagrees with the checkpoint"):
        P.patch_mistral_large4_layer_lists_from_checkpoint(_ctx("build_args", args, params))
    assert P._RUN_LAYOUT["cfg_file"] is None and not save.exists()
    # an accepted depth-reduced run: nothing written at argument time
    args = SimpleNamespace(num_layers=4)
    P.patch_mistral_large4_layer_lists_from_checkpoint(_ctx("build_args", args, params))
    assert P._RUN_LAYOUT["cfg_file"] == str(snap / "config.json") and P._RUN_LAYOUT["num_layers"] == 4
    assert P._RUN_LAYOUT["cfg"]["text_config"]["num_hidden_layers"] == 4 and not save.exists()

    # the save-time wrapper around Megatron's save_checkpoint (the real module, its function faked)
    training = pytest.importorskip("megatron.training.training")

    def fake_save(*a, **k):
        save.mkdir(exist_ok=True)
        (save / "latest_checkpointed_iteration.txt").write_text("10")

    monkeypatch.setattr(training, "save_checkpoint", fake_save)
    warned = []
    monkeypatch.setattr(P, "warning_rank_0", lambda m, *a, **k: warned.append(m))
    monkeypatch.setattr(P, "log_rank_0", lambda *a, **k: None)
    ctx = _ctx("before_train", params=SimpleNamespace(model_type="mistral_large4", save=str(save)))
    patch = mistral_large4_args_patches.patch_mistral_large4_save_layout_config
    patch(ctx)
    patch(ctx)  # idempotent: wrapped once
    dst = save / "mistral_large4_config.json"
    training.save_checkpoint(1)
    written = json.loads(dst.read_text())["text_config"]
    assert written["num_hidden_layers"] == 4
    assert written["no_rope_layers"] == [1, 1, 1, 0] and len(written["indexer_types"]) == 4
    assert warned == []
    assert {p.name for p in save.iterdir()} == {
        "latest_checkpointed_iteration.txt",
        "mistral_large4_config.json",
    }
    mtime = dst.stat().st_mtime_ns
    training.save_checkpoint(2)  # identical: kept
    assert dst.stat().st_mtime_ns == mtime and warned == []
    dst.write_text('{"old": 1}')  # a stale copy (reused save dir): replaced with a warning
    training.save_checkpoint(3)
    assert json.loads(dst.read_text())["text_config"]["num_hidden_layers"] == 4
    assert len(warned) == 1 and "another layout" in warned[0]
    # a resumed run from that save reads the cut copy: a deeper num_layers is refused at argument time
    params2 = SimpleNamespace(model_type="mistral_large4", stage="sft", hf_path="org/hub", load=str(save))
    with pytest.raises(ValueError, match="exceeds the checkpoint's num_hidden_layers 4"):
        P.patch_mistral_large4_layer_lists_from_checkpoint(
            _ctx("build_args", SimpleNamespace(num_layers=8), params2)
        )


def test_layout_copy_is_not_written_beside_an_untracked_save(tmp_path, monkeypatch):
    """A save that wrote no tracker (skipped, or async not yet finalized): nothing written."""
    P = mistral_large4_args_patches
    src = tmp_path / "c.json"
    src.write_text(json.dumps({"num_hidden_layers": 2, "no_rope_layers": [1, 0]}))
    monkeypatch.setattr(P, "_RUN_LAYOUT", {"cfg_file": str(src), "num_layers": 2})
    save = tmp_path / "save"
    save.mkdir()
    P._write_layout_beside_save(str(save))
    assert not (save / "mistral_large4_config.json").exists()
    (save / "latest_checkpointed_iteration.txt").write_text("release")
    P._write_layout_beside_save(str(save))
    assert json.loads((save / "mistral_large4_config.json").read_text())["num_hidden_layers"] == 2


def test_second_run_in_a_process_does_not_reuse_the_first_runs_layout(tmp_path, monkeypatch):
    """Two Mistral Large 4 runs in one process, through the build_args patches in priority order:
    the first takes its layout from a checkpoint config (recorded for its saves); the second has
    no checkpoint config, so it records nothing and writes no copy beside its save."""
    from primus.core.patches.patch_runner import run_patches

    P = mistral_large4_args_patches
    monkeypatch.setattr(P, "_RUN_LAYOUT", {"cfg_file": None, "num_layers": None})
    monkeypatch.setattr(P, "_preset_values", lambda params: None)
    monkeypatch.setattr(P, "log_rank_0", lambda *a, **k: None)
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "num_hidden_layers": 4,
                    "no_rope_layers": [1, 1, 1, 0],
                    "indexer_types": ["full"] * 4,
                    "kv_source_layers": [0, 1, 2, 3],
                    "first_k_dense_replace": 1,
                }
            }
        )
    )
    ids = [P._RESET_RUN_LAYOUT_PATCH_ID, P._LAYER_LISTS_PATCH_ID]

    def build_args(params):
        extra = {
            "backend_args": SimpleNamespace(num_layers=4),
            "module_config": SimpleNamespace(params=params),
        }
        run_patches(backend="megatron", phase="build_args", extra=extra, enabled_ids=ids)

    build_args(SimpleNamespace(model_type="mistral_large4", stage="sft", hf_path=str(snap), save="/x"))
    assert P._RUN_LAYOUT["cfg_file"] == str(snap / "config.json") and P._RUN_LAYOUT["num_layers"] == 4
    save = tmp_path / "save2"
    params2 = SimpleNamespace(model_type="mistral_large4", stage="pretrain", save=str(save))
    build_args(params2)
    assert P._RUN_LAYOUT == {"cfg_file": None, "num_layers": None, "cfg": None}
    assert not P._wants_save_layout_config(_ctx("before_train", params=params2))
    save.mkdir()
    (save / "latest_checkpointed_iteration.txt").write_text("10")
    P._write_layout_beside_save(str(save))
    assert not (save / "mistral_large4_config.json").exists()


def test_layout_copy_follows_an_async_save_finalize(tmp_path, monkeypatch):
    """With async_save the tracker is written in a finalize function of the save's request: the copy
    is added as the request's last finalize function, so it is written after that save's tracker
    (also for the last, or only, async save), not one save behind; a sync save is unchanged."""
    P = mistral_large4_args_patches
    training = pytest.importorskip("megatron.training.training")
    checkpointing = pytest.importorskip("megatron.training.checkpointing")
    src = tmp_path / "c.json"
    src.write_text(json.dumps({"num_hidden_layers": 2, "no_rope_layers": [1, 0]}))
    monkeypatch.setattr(P, "_RUN_LAYOUT", {"cfg_file": str(src), "num_layers": 2})
    monkeypatch.setattr(P, "log_rank_0", lambda *a, **k: None)
    save = tmp_path / "save"
    dst = save / "mistral_large4_config.json"
    scheduled = []

    class Request:
        def __init__(self):
            self.finalize_fns = []

        def add_finalize_fn(self, fn):
            self.finalize_fns.append(fn)

    def fake_schedule(request):
        scheduled.append(request)

    def fake_save(*a, **k):
        # Megatron's async save: the tracker is written by a finalize function, run later
        save.mkdir(exist_ok=True)
        req = Request()
        req.add_finalize_fn(lambda: (save / "latest_checkpointed_iteration.txt").write_text("10"))
        checkpointing.schedule_async_save(req)

    monkeypatch.setattr(training, "save_checkpoint", fake_save)
    monkeypatch.setattr(checkpointing, "schedule_async_save", fake_schedule)
    params = SimpleNamespace(model_type="mistral_large4", save=str(save), async_save=True)
    async_on = [True]
    monkeypatch.setattr(P, "_async_save_on", lambda p: async_on[0])
    P.patch_mistral_large4_save_layout_config(_ctx("before_train", params=params))
    training.save_checkpoint(1)
    assert checkpointing.schedule_async_save is fake_schedule  # restored after the save
    assert len(scheduled) == 1 and len(scheduled[0].finalize_fns) == 2
    assert not dst.exists()  # the save is not finalized yet
    for fn in scheduled[0].finalize_fns:  # maybe_finalize_async_save runs them in order
        fn()
    assert json.loads(dst.read_text())["num_hidden_layers"] == 2
    # a sync save of the same run (async_save off) writes the copy right after the save
    dst.unlink()
    async_on[0] = False
    training.save_checkpoint(2)
    # the copy is written by the wrapper itself (the fake save still schedules a request, whose
    # finalize functions were not given the copy's writer)
    assert dst.is_file() and len(scheduled) == 2 and len(scheduled[1].finalize_fns) == 1


def test_save_wrapper_follows_the_current_runs_save_dir(tmp_path, monkeypatch):
    """The save wrapper is installed once per process; a second run that applies the patch again
    gets its copy beside its own save directory, not the first run's."""
    P = mistral_large4_args_patches
    training = pytest.importorskip("megatron.training.training")
    src = tmp_path / "c.json"
    src.write_text(json.dumps({"num_hidden_layers": 2, "no_rope_layers": [1, 0]}))
    monkeypatch.setattr(P, "_RUN_LAYOUT", {"cfg_file": str(src), "num_layers": 2})
    monkeypatch.setattr(P, "_SAVE_RUN", {"params": None})
    monkeypatch.setattr(P, "_async_save_on", lambda p: False)
    monkeypatch.setattr(P, "log_rank_0", lambda *a, **k: None)
    target = {}

    def fake_save(*a, **k):
        d = target["dir"]
        d.mkdir(exist_ok=True)
        (d / "latest_checkpointed_iteration.txt").write_text("1")

    monkeypatch.setattr(training, "save_checkpoint", fake_save)
    for name in ("first", "second"):
        d = tmp_path / name
        target["dir"] = d
        P.patch_mistral_large4_save_layout_config(
            _ctx("before_train", params=SimpleNamespace(model_type="mistral_large4", save=str(d)))
        )
        training.save_checkpoint(1)
        assert (d / "mistral_large4_config.json").is_file()
    assert {p.name for p in (tmp_path / "first").iterdir()} == {
        "latest_checkpointed_iteration.txt",
        "mistral_large4_config.json",
    }


def test_a_later_run_of_another_model_writes_no_layout_copy(tmp_path, monkeypatch):
    """The save wrapper stays installed in the process: a later run of another model (whose
    build_args runs no Mistral patch, so the recorded state is left) saves through the wrapper
    untouched: no copy beside either save directory, and the old config file is not read."""
    P = mistral_large4_args_patches
    training = pytest.importorskip("megatron.training.training")
    src = tmp_path / "c.json"
    src.write_text(json.dumps({"num_hidden_layers": 2, "no_rope_layers": [1, 0]}))
    monkeypatch.setattr(P, "_RUN_LAYOUT", {"cfg_file": str(src), "num_layers": 2})
    monkeypatch.setattr(P, "_SAVE_RUN", {"params": None})
    monkeypatch.setattr(P, "_async_save_on", lambda p: False)
    monkeypatch.setattr(P, "log_rank_0", lambda *a, **k: None)
    first, other = tmp_path / "first", tmp_path / "other"
    target = {"dir": first}

    def fake_save(*a, **k):
        target["dir"].mkdir(exist_ok=True)
        (target["dir"] / "latest_checkpointed_iteration.txt").write_text("1")

    monkeypatch.setattr(training, "save_checkpoint", fake_save)
    P.patch_mistral_large4_save_layout_config(
        _ctx("before_train", params=SimpleNamespace(model_type="mistral_large4", save=str(first)))
    )
    training.save_checkpoint(1)
    assert (first / "mistral_large4_config.json").is_file()
    (first / "mistral_large4_config.json").unlink()
    # a GPT run in the same process: no Mistral patch runs at its build_args, so the recorded state
    # is left; the wrapper reads the saving run's model_type (Megatron's live args) and passes through
    gv = pytest.importorskip("megatron.training.global_vars")
    monkeypatch.setattr(gv, "get_args", lambda: SimpleNamespace(model_type="gpt", save=str(other)))
    target["dir"] = other
    training.save_checkpoint(2)
    assert not (other / "mistral_large4_config.json").exists()
    assert not (first / "mistral_large4_config.json").exists()
    # a cfg_file removed since is not read for the other model's save either
    src.unlink()
    training.save_checkpoint(3)
    assert not (other / "mistral_large4_config.json").exists()


def test_layout_copy_is_written_when_megatron_args_hold_the_model_type_enum(tmp_path, monkeypatch):
    """In a real run Megatron's get_model has replaced args.model_type with its ModelType enum before
    any save: the builder's RUN_MARK on the live args identifies this model, so the copy is written;
    live args with the enum and no mark (another model's run) pass through."""
    P = mistral_large4_args_patches
    training = pytest.importorskip("megatron.training.training")
    gv = pytest.importorskip("megatron.training.global_vars")
    from megatron.core.enums import ModelType

    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        RUN_MARK,
    )

    src = tmp_path / "c.json"
    src.write_text(json.dumps({"num_hidden_layers": 2, "no_rope_layers": [1, 0]}))
    monkeypatch.setattr(P, "_RUN_LAYOUT", {"cfg_file": str(src), "num_layers": 2})
    monkeypatch.setattr(P, "_SAVE_RUN", {"params": None})
    monkeypatch.setattr(P, "_async_save_on", lambda p: False)
    monkeypatch.setattr(P, "log_rank_0", lambda *a, **k: None)
    save = tmp_path / "save"

    def fake_save(*a, **k):
        save.mkdir(exist_ok=True)
        (save / "latest_checkpointed_iteration.txt").write_text("1")

    monkeypatch.setattr(training, "save_checkpoint", fake_save)
    live = SimpleNamespace(model_type=ModelType.encoder_or_decoder, save=str(save))
    monkeypatch.setattr(gv, "get_args", lambda: live)
    P.patch_mistral_large4_save_layout_config(
        _ctx("before_train", params=SimpleNamespace(model_type="mistral_large4", save=str(save)))
    )
    # no mark: the enum alone does not name this model
    training.save_checkpoint(1)
    assert not (save / "mistral_large4_config.json").exists()
    # the builder's mark: this model's run, the copy is written
    setattr(live, RUN_MARK, True)
    training.save_checkpoint(2)
    assert (save / "mistral_large4_config.json").is_file()


def test_layout_copy_uses_the_build_time_snapshot_and_never_fails_a_save(tmp_path, monkeypatch):
    """The layout is read and cut at build_args; a save hours later does not re-read the file. A
    failure to write the copy after a successful save is a warning, not an exception."""
    P = mistral_large4_args_patches
    warned = []
    monkeypatch.setattr(P, "warning_rank_0", lambda m, *a, **k: warned.append(m))
    monkeypatch.setattr(P, "log_rank_0", lambda *a, **k: None)
    snapshot = {"num_hidden_layers": 2, "no_rope_layers": [1, 0]}
    monkeypatch.setattr(
        P, "_RUN_LAYOUT", {"cfg_file": str(tmp_path / "gone.json"), "num_layers": 2, "cfg": snapshot}
    )
    save = tmp_path / "save"
    save.mkdir()
    (save / "latest_checkpointed_iteration.txt").write_text("1")
    P._write_layout_after_save(str(save))  # the source file is gone: the snapshot is written
    assert json.loads((save / "mistral_large4_config.json").read_text()) == snapshot and warned == []

    def broken(*a, **k):
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr(P, "write_layout_config", broken)
    (save / "mistral_large4_config.json").unlink()
    P._write_layout_after_save(str(save))  # warned, not raised
    assert len(warned) == 1 and "was not written" in warned[0]


def test_async_save_on_reads_megatron_args_then_params(monkeypatch):
    """Megatron's live args decide (its check may turn async_save off); without them, the params."""
    P = mistral_large4_args_patches
    gv = pytest.importorskip("megatron.training.global_vars")
    monkeypatch.setattr(gv, "get_args", lambda: SimpleNamespace(async_save=False))
    assert P._async_save_on(SimpleNamespace(async_save=True)) is False

    def unset():
        raise AssertionError("args is not initialized.")

    monkeypatch.setattr(gv, "get_args", unset)
    assert P._async_save_on(SimpleNamespace(async_save=True)) is True
    assert P._async_save_on(SimpleNamespace()) is False
    # env-substituted text is parsed, not taken by truthiness
    assert P._async_save_on(SimpleNamespace(async_save="false")) is False
    assert P._async_save_on(SimpleNamespace(async_save="0")) is False
    assert P._async_save_on(SimpleNamespace(async_save="true")) is True


def test_layout_copy_is_readable_by_others_and_fsynced(tmp_path, monkeypatch):
    """write_layout_config gives the copy the mode a plain open would (0o666 minus the umask), not
    mkstemp's 0o600, and fsyncs it before the rename; no temporary file is left."""
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_layout as L,
    )

    synced = []
    real_fsync = os.fsync
    monkeypatch.setattr(L.os, "fsync", lambda fd: (synced.append(fd), real_fsync(fd)))
    old = os.umask(0o022)
    try:
        dst = L.write_layout_config({"a": 1}, str(tmp_path / "d"))
    finally:
        os.umask(old)
    assert (os.stat(dst).st_mode & 0o777) == 0o644
    assert json.loads(open(dst).read()) == {"a": 1}
    assert synced  # the file (and, where allowed, its directory) was fsynced
    assert os.listdir(tmp_path / "d") == ["mistral_large4_config.json"]
    old = os.umask(0o027)
    try:
        dst = L.write_layout_config({"a": 2}, str(tmp_path / "d"))
    finally:
        os.umask(old)
    assert (os.stat(dst).st_mode & 0o777) == 0o640


def test_a_loaded_checkpoint_without_its_copy_does_not_take_a_deeper_layout(tmp_path, monkeypatch):
    """A loaded converted checkpoint without the converter's layout copy (an older conversion): the
    hf_path config.json is used only when its depth equals num_layers; a deeper hf_path (the full
    release beside a depth cut) is refused, as are the preset's lists for a run shallower than the
    preset; with nothing loaded, a deeper hf_path is still cut to num_layers (the hook converts it)."""
    P = mistral_large4_args_patches
    monkeypatch.setattr(P, "_preset_values", lambda params: None)
    full, ckpt = tmp_path / "full", tmp_path / "ckpt"
    full.mkdir(), ckpt.mkdir()
    release = {
        "text_config": {
            "num_hidden_layers": 8,
            "no_rope_layers": [1, 1, 1, 0] * 2,
            "indexer_types": ["full"] * 8,
            "kv_source_layers": list(range(8)),
            "first_k_dense_replace": 1,
        }
    }
    (full / "config.json").write_text(json.dumps(release))
    (ckpt / "latest_checkpointed_iteration.txt").write_text("release")
    params = SimpleNamespace(
        model_type="mistral_large4", stage="sft", hf_path=str(full), pretrained_checkpoint=str(ckpt)
    )
    ctx = _ctx("build_args", SimpleNamespace(num_layers=4), params)
    with pytest.raises(ValueError, match="has no mistral_large4_config.json"):
        P.patch_mistral_large4_layer_lists_from_checkpoint(ctx)
    # same depth: hf_path's lists are the checkpoint's own
    ctx = _ctx("build_args", SimpleNamespace(num_layers=8), params)
    P.patch_mistral_large4_layer_lists_from_checkpoint(ctx)
    assert ctx.extra["backend_args"].no_rope_layers == [1, 1, 1, 0] * 2
    # nothing loaded: the hook converts hf_path itself, a depth-reduced run is allowed
    params.pretrained_checkpoint = None
    ctx = _ctx("build_args", SimpleNamespace(num_layers=4), params)
    P.patch_mistral_large4_layer_lists_from_checkpoint(ctx)  # does not raise (the model config cuts to 4)
    assert ctx.extra["backend_args"].no_rope_layers[:4] == [1, 1, 1, 0]
    # no hf_path config either: the preset's lists are refused for a shallower run, warned otherwise
    params.hf_path, params.pretrained_checkpoint = "org/hub-id", str(ckpt)
    monkeypatch.setattr(P, "_preset_num_layers", lambda params: 72)
    warned = []
    monkeypatch.setattr(P, "warning_rank_0", lambda m, *a, **k: warned.append(m))
    with pytest.raises(ValueError, match="fewer than the preset's 72 layers"):
        P.patch_mistral_large4_warn_preset_layer_lists(
            _ctx("build_args", SimpleNamespace(num_layers=16), params)
        )
    P.patch_mistral_large4_warn_preset_layer_lists(_ctx("build_args", SimpleNamespace(num_layers=72), params))
    assert len(warned) == 1


def test_converter_writes_the_layout_config_before_the_checkpoint(tmp_path, monkeypatch):
    """The layout config is in place before the tracker file is written; a failed copy stops before
    any weight is written; a failed save removes the config; an earlier conversion is refused
    without touching its config."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    snap, out = tmp_path / "snap", tmp_path / "out"
    snap.mkdir()
    (snap / "config.json").write_text("{}")
    cfg = out / "mistral_large4_config.json"
    order = []

    def save(model, sd, consumed, store, margs, save_dir, log):
        order.append(cfg.exists())
        (out / "latest_checkpointed_iteration.txt").write_text("release")

    monkeypatch.setattr(conv, "_save_with_retry", save)
    conv._save_with_layout_config(None, {}, set(), None, None, str(snap), str(out), lambda *a: None)
    assert order == [True] and cfg.exists()
    # an earlier conversion is refused, its config kept
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        conv._save_with_layout_config(None, {}, set(), None, None, str(snap), str(out), lambda *a: None)
    assert cfg.exists()

    # a failed save leaves no config without a checkpoint
    out2 = tmp_path / "out2"

    def fails(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(conv, "_save_with_retry", fails)
    with pytest.raises(RuntimeError, match="disk full"):
        conv._save_with_layout_config(None, {}, set(), None, None, str(snap), str(out2), lambda *a: None)
    assert not (out2 / "mistral_large4_config.json").exists()

    # a release without config.json: refused before any write
    called = []
    monkeypatch.setattr(conv, "_save_with_retry", lambda *a, **k: called.append(1))
    (snap / "config.json").unlink()
    with pytest.raises(FileNotFoundError):
        conv._save_with_layout_config(
            None, {}, set(), None, None, str(snap), str(tmp_path / "out3"), lambda *a: None
        )
    assert called == [] and not (tmp_path / "out3" / "mistral_large4_config.json").exists()


def test_setup_rewrites_run_first():
    """the setup-phase arg rewrites have an explicit priority that runs them before
    every other setup patch of this backend (the Turbo patches that read the flags run later, at
    before_train)."""
    from primus.core.patches.patch_registry import PatchRegistry

    P = mistral_large4_args_patches
    ids = (
        P._DEEPEP_PATCH_ID,
        P._TURBO_ATTENTION_CP_PATCH_ID,
        P._TURBO_DETERMINISTIC_PATCH_ID,
        P._TURBO_FALLBACK_PATCH_ID,
        P._FP8_BLOCKWISE_TE_CHECK_PATCH_ID,
    )
    rewrites = [PatchRegistry.get(i) for i in ids]
    assert all(p.phase == "setup" and p.priority == P.PRIORITY_SETUP_ARG_REWRITES for p in rewrites)
    others = [p for p in PatchRegistry.iter_patches("megatron", "setup") if p.id not in ids]
    assert all(p.priority > P.PRIORITY_SETUP_ARG_REWRITES for p in others)


def test_layer_lists_order_and_hf_defaults(tmp_path, monkeypatch):
    """build_args order: the checkpoint's lists (and first_k_dense_replace) before moe_layer_freq,
    by explicit priorities; a checkpoint without a list gets the HF default (no NoPE, no sharing),
    not the preset's release list."""
    from primus.core.patches.patch_registry import PatchRegistry

    P = mistral_large4_args_patches
    lists = PatchRegistry.get("megatron.mistral_large4.layer_lists_from_checkpoint")
    freq = PatchRegistry.get("megatron.mistral_large4.moe_layer_freq")
    assert lists.priority == P.PRIORITY_LAYER_LISTS < freq.priority == P.PRIORITY_MOE_LAYER_FREQ
    refuse = PatchRegistry.get("megatron.mistral_large4.posttrain_needs_checkpoint")
    assert refuse.priority == P.PRIORITY_NEEDS_CHECKPOINT < lists.priority  # refused before any read
    assert freq.priority < 50  # explicit: not the registry default

    (tmp_path / "config.json").write_text(
        json.dumps({"text_config": {"num_hidden_layers": 4, "first_k_dense_replace": 2}})
    )
    release = "[0, 1, 2, 1]"
    args = SimpleNamespace(num_layers=4, kv_source_layers=release, num_experts=4, moe_layer_freq=1)
    params = SimpleNamespace(
        model_type="mistral_large4", stage="sft", hf_path=str(tmp_path), kv_source_layers=release
    )
    # the preset's own value (not a user override): replaced by the checkpoint's
    monkeypatch.setattr(
        P,
        "_preset_values",
        lambda params: {
            "kv_source_layers": release,
            "no_rope_layers": None,
            "indexer_types": None,
            "first_k_dense_replace": None,
        },
    )
    ctx = _ctx("build_args", args, params)
    for patch in sorted((lists, freq), key=lambda p: p.priority):
        patch.handler(ctx)
    assert args.kv_source_layers == [0, 1, 2, 3]
    assert args.no_rope_layers == [1, 1, 1, 1] and args.indexer_types == ["full"] * 4
    assert args.moe_layer_freq == [0, 0, 1, 1]  # the checkpoint's first_k_dense_replace

    # first_k_dense_replace missing in the checkpoint: the converter's default (1), with a warning
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 4}}))
    args.moe_layer_freq, args.first_k_dense_replace = 1, None
    params.first_k_dense_replace = None
    args.kv_source_layers = release
    for patch in sorted((lists, freq), key=lambda p: p.priority):
        patch.handler(ctx)
    assert args.first_k_dense_replace == 1 and args.moe_layer_freq == [0, 1, 1, 1]


def test_posttrain_without_checkpoint_is_refused(tmp_path):
    """SFT (stage set) with no pretrained_checkpoint / load: refused at argument time with what to
    set (the hook would take the Bridge path or train from random weights). With the converted
    checkpoint the hook passes, or for pretraining (no stage), nothing is refused."""
    from primus.core.patches.patch_registry import PatchRegistry

    patch = PatchRegistry.get("megatron.mistral_large4.posttrain_needs_checkpoint")

    def ctx(**kw):
        params = SimpleNamespace(model_type="mistral_large4", **kw)
        return _ctx("build_args", SimpleNamespace(), params)

    c = ctx(stage="sft", hf_path=None, pretrained_checkpoint=None, load=None)
    assert patch.condition(c)
    with pytest.raises(ValueError, match="no hf_path is set. Pass --hf_path <local snapshot"):
        patch.handler(c)
    # a Hub id: the hook cannot detect the family there; the message names it and does not ask
    # for --hf_path again
    c = ctx(stage="sft", hf_path="mistralai/Mistral-Large-4-1T-A52B", pretrained_checkpoint=None, load=None)
    assert patch.condition(c)
    with pytest.raises(ValueError, match="'mistralai/Mistral-Large-4-1T-A52B' is not a local directory") as e:
        patch.handler(c)
    assert "Pass --hf_path" not in str(e.value)
    # a local snapshot that no conversion reached (trainer run without the posttrain hook)
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text("{}")
    c = ctx(stage="sft", hf_path=str(snap), pretrained_checkpoint=None, load=None)
    assert patch.condition(c)
    with pytest.raises(ValueError, match="is a local checkpoint, but no conversion of it reached this run"):
        patch.handler(c)
    # what the hook passes after converting hf_path (extra.pretrained_checkpoint): not refused,
    # with a local or a Hub hf_path alike
    conv = tmp_path / "conv"
    conv.mkdir()
    (conv / "latest_checkpointed_iteration.txt").write_text("release")
    for hf in (str(snap), "mistralai/Mistral-Large-4-1T-A52B"):
        assert not patch.condition(ctx(stage="sft", hf_path=hf, pretrained_checkpoint=str(conv)))
    assert not patch.condition(ctx(stage="sft", pretrained_checkpoint=str(conv)))
    # pretrained_checkpoint is held to the same rule as load: a mistyped or stale path, or the
    # empty output directory of a failed conversion, is refused (Megatron would only warn and
    # start from random weights)
    (tmp_path / "empty").mkdir()  # exists, holds no tracker file
    for bad in ("/nonexistent/ckpt", str(tmp_path / "empty")):
        c = ctx(stage="sft", hf_path=None, pretrained_checkpoint=bad, load=None)
        assert patch.condition(c)
        with pytest.raises(ValueError, match="no pretrained_checkpoint or load directory"):
            patch.handler(c)
    # load: a checkpoint only when it holds Megatron's tracker file (the load == save auto-resume
    # pattern names an empty or missing directory on the first run)
    resume = tmp_path / "resume"
    assert patch.condition(ctx(stage="sft", load=str(resume)))
    resume.mkdir()
    assert patch.condition(ctx(stage="sft", load=str(resume)))
    (resume / "latest_checkpointed_iteration.txt").write_text("release")
    assert not patch.condition(ctx(stage="sft", load=str(resume)))
    assert not patch.condition(ctx(finetune=True))  # pretraining: pre_trainer.yaml defaults finetune true
    # only the post-training stages (sft, posttrain) are post-training: pretrain, MLPerf's
    # mlperf_pretrain, a typo or another stage name is not
    for stage in ("pretrain", "Pretrain", "", "mlperf_pretrain", "pretraining", "eval"):
        assert not patch.condition(ctx(stage=stage, load=None))
    for stage in ("sft", "SFT", "posttrain"):
        assert patch.condition(ctx(stage=stage, load=None))
    assert not patch.condition(
        _ctx("build_args", SimpleNamespace(), SimpleNamespace(model_type="deepseek_v3", stage="sft"))
    )


@pytest.mark.parametrize("case", ["missing", "no_model", "path_traversal", "missing_extends_target"])
def test_preset_values_cases(case, monkeypatch):
    """A model preset that does not exist, or no model, reads as None (the caller then refuses a
    disagreeing value); a path outside primus/configs raises ValueError; an existing preset whose
    ``extends`` target is missing is a broken preset and raises, not silently None."""
    P = mistral_large4_args_patches
    if case == "missing":
        assert P._preset_values(SimpleNamespace(model="no_such_model_preset.yaml")) is None
        assert P._preset_values(SimpleNamespace(model="dir/")) is None
    elif case == "no_model":
        assert P._preset_values(SimpleNamespace(model=None)) is None
    elif case == "path_traversal":
        with pytest.raises(ValueError, match="path traversal"):
            P._preset_values(SimpleNamespace(model="../../../../etc/passwd"))
    else:

        import primus.core.config.preset_loader as loader

        def broken(path):
            raise FileNotFoundError(2, "No such file or directory", "/x/missing_base.yaml")

        monkeypatch.setattr(loader, "parse_yaml", broken)
        with pytest.raises(FileNotFoundError, match="missing_base"):
            P._preset_values(SimpleNamespace(model="mistral_Large_4_1T_A52B.yaml"))


def test_preset_values_reads_the_real_preset():
    """The success path: the shipped preset resolves inside primus/configs/models/megatron/, loads
    through PresetLoader (with its extends) and gives exactly the per-layer keys."""
    import ast

    from primus.backends.megatron.patches import mistral_large4_args_patches as P

    values = P._preset_values(SimpleNamespace(model="mistral_Large_4_1T_A52B.yaml"))
    assert set(values) == set(P.PRESET_LAYER_KEYS)
    lists = {
        k: ast.literal_eval(values[k]) if isinstance(values[k], str) else values[k] for k in P.LAYER_LISTS
    }
    assert len(lists["no_rope_layers"]) == 72 and lists["no_rope_layers"][3] == 0
    assert lists["indexer_types"][17] == "shared" and lists["kv_source_layers"][39] == 35
    assert int(values["first_k_dense_replace"]) == 1
    # the name without its suffix resolves to the same file
    assert P._preset_values(SimpleNamespace(model="mistral_Large_4_1T_A52B")) == values


def test_preset_values_reads_what_the_launcher_reads(monkeypatch):
    """The patch resolves ``model`` with the launcher's own call
    (PresetLoader.load(model, "megatron")), so a name the launcher loads is the same preset here."""
    from primus.backends.megatron.patches import mistral_large4_args_patches as P
    from primus.core.config.preset_loader import PresetLoader

    calls = []
    real = PresetLoader.load

    def spy(*a, **k):
        calls.append((a, k))
        return real(*a, **k)

    monkeypatch.setattr(PresetLoader, "load", staticmethod(spy))
    name = "../megatron/mistral_Large_4_1T_A52B.yaml"
    assert P._preset_values(SimpleNamespace(model=name)) is not None
    assert calls == [((name,), {"framework": "megatron"})]


def test_block_context_shares_keep_with_moved_layer_copies():
    """A full-indexer layer on another device writes its keep mask through _local_ctx's copy;
    a following shared layer (also on a moved device) reads it from the same dict."""
    from primus.backends.megatron.core.transformer.mistral_large4.attention import (
        MistralLarge4Attention as A,
    )

    ctx = {
        "positions": torch.arange(4),
        "freqs": torch.zeros(4, 1, 1, 2),
        "topk": {},
        "keep": {},
        "sparse": True,
    }
    local = A._local_ctx(ctx, torch.device("meta"))  # a different device: a copy of the dict
    assert local is not ctx and local["positions"].device.type == "meta"
    local["keep"][0] = "mask of layer 0"
    local["topk"][0] = "topk of layer 0"
    shared = A._local_ctx(ctx, torch.device("meta"))
    assert shared["keep"][0] == "mask of layer 0" and shared["topk"][0] == "topk of layer 0"


def test_block_context_creates_keep(monkeypatch):
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_block import (
        MistralLarge4TransformerBlock,
    )

    blk = MistralLarge4TransformerBlock.__new__(MistralLarge4TransformerBlock)
    torch.nn.Module.__init__(blk)
    one = SimpleNamespace(size=lambda: 1)
    blk.config = SimpleNamespace(sequence_parallel=False, index_topk=8)
    blk.pg_collection = SimpleNamespace(tp=one, cp=one)
    blk.rotary = SimpleNamespace(dim=0)
    blk._stage_starts_on_shared = False
    ctx = blk._context(torch.zeros(4, 1, 2), None, None, None)
    assert ctx["keep"] == {} and ctx["topk"] == {} and ctx["sparse"] is False
    # packed THD: the longest document decides dense vs sparse, not the pack length
    packed = SimpleNamespace(
        qkv_format="thd", max_seqlen_q=4, cu_seqlens_q=torch.tensor([0, 4, 8, 12]), cu_seqlens_q_padded=None
    )
    ctx = blk._context(torch.zeros(12, 1, 2), packed, None, None)
    assert ctx["sparse"] is False
    # rope / SSMax positions restart per document
    assert ctx["positions"].tolist() == [0, 1, 2, 3] * 3
    assert torch.allclose(ctx["log_pos"], (torch.tensor([0, 1, 2, 3] * 3).float() + 1).log())
    # uneven documents
    packed.cu_seqlens_q, packed.max_seqlen_q = torch.tensor([0, 3, 4, 12]), 8
    ctx = blk._context(torch.zeros(12, 1, 2), packed, None, None)
    assert ctx["positions"].tolist() == [0, 1, 2, 0, 0, 1, 2, 3, 4, 5, 6, 7]
    # padded documents: cu_seqlens_q_padded (the token layout) wins over cu_seqlens_q
    packed.cu_seqlens_q = torch.tensor([0, 3, 7, 10])
    packed.cu_seqlens_q_padded = torch.tensor([0, 4, 8, 12])
    packed.max_seqlen_q = 4
    ctx = blk._context(torch.zeros(12, 1, 2), packed, None, None)
    assert ctx["positions"].tolist() == [0, 1, 2, 3] * 3


def test_block_context_refuses_sparse_with_cp_or_a_shared_stage_start(monkeypatch):
    """The first sparse micro-batch (sequence > index_topk) refuses context
    parallelism and a stage that starts on a 'shared' indexer layer (the build-time checks
    check_sparse_context_parallel / check_stage_starts are the first line; these are the guards)."""
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_block as m,
    )

    blk = m.MistralLarge4TransformerBlock.__new__(m.MistralLarge4TransformerBlock)
    torch.nn.Module.__init__(blk)
    one = SimpleNamespace(size=lambda: 1)
    two = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    blk.config = SimpleNamespace(sequence_parallel=False, index_topk=8)
    blk.rotary = SimpleNamespace(dim=0)
    blk._stage_starts_on_shared = False
    monkeypatch.setattr(m, "positions_for", lambda n, device, cp, packed: torch.arange(n))
    blk.pg_collection = SimpleNamespace(tp=one, cp=two)
    with pytest.raises(NotImplementedError, match="context parallelism"):
        blk._context(torch.zeros(6, 1, 2), None, None, None)  # 6 x CP 2 = 12 > index_topk 8
    blk.pg_collection = SimpleNamespace(tp=one, cp=one)
    blk._stage_starts_on_shared = True
    with pytest.raises(RuntimeError, match="'shared' indexer layer"):
        blk._context(torch.zeros(12, 1, 2), None, None, None)


def test_consolidated_store_refuses_other_layouts(tmp_path):
    """Without the consolidated index (the default name, or the one config.json's
    transformers_weights names) the store refuses the directory with a clear error: an HF-layout
    copy has none of the Mistral-native names the converter maps."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral_large4"}))
    torch.save({"model.norm.weight": torch.ones(4)}, tmp_path / "pytorch_model.bin")
    with pytest.raises(FileNotFoundError, match="consolidated.safetensors.index.json .*the default"):
        conv.ConsolidatedStore(str(tmp_path))
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "mistral_large4", "transformers_weights": "other.index.json"})
    )
    with pytest.raises(FileNotFoundError, match="other.index.json .*transformers_weights"):
        conv.ConsolidatedStore(str(tmp_path))


def test_layer_lists_from_config_are_validated():
    """config.json lists go through the model config's parsing and checks (one policy): a string is
    a list literal (not split into characters), a list shorter than num_hidden_layers and a value
    outside the allowed set are refused; the model config refuses no_rope_layers other than 0 / 1."""
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        hf_layer_lists,
    )

    lists, defaulted = hf_layer_lists({"num_hidden_layers": 4, "no_rope_layers": "[1, 0, 1, 0]"})
    assert lists["no_rope_layers"] == [1, 0, 1, 0] and "no_rope_layers" not in defaulted
    # a blank string (an unset env-substituted value) is unset, as in normalize_layer_list
    lists, defaulted = hf_layer_lists({"num_hidden_layers": 4, "no_rope_layers": "  "})
    assert lists["no_rope_layers"] == [1, 1, 1, 1] and "no_rope_layers" in defaulted
    for bad, match in (
        ({"no_rope_layers": [1, 0]}, "fewer than num_layers"),
        ({"indexer_types": "full"}, "not a list literal"),
        ({"indexer_types": ["full", "shard", "full", "full"]}, r"indexer_types\[1\] = 'shard'"),
        ({"no_rope_layers": [1, 2, 1, 0]}, r"no_rope_layers\[1\] = 2"),
        ({"kv_source_layers": [0, 1, "2", 3]}, "not all int"),
    ):
        with pytest.raises(ValueError, match=match):
            hf_layer_lists({"num_hidden_layers": 4, **bad})
    with pytest.raises(ValueError, match=r"no_rope_layers\[0\] = -1"):
        _cfg(no_rope_layers=[-1, 1, 1, 0])


def test_converter_layer_lists_default_like_training():
    """A config.json without the per-layer lists converts with the HF defaults (all rope, own KV,
    own indexer): the same policy as the training-side patch (one shared function)."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        hf_layer_lists,
    )

    cfg = _release_text_config()
    for k in ("no_rope_layers", "indexer_types", "kv_source_layers"):
        del cfg["text_config"][k]
    f = conv.derive_megatron_fields(cfg)
    assert f["no_rope_layers"] == [1, 1, 1, 1]
    assert f["kv_source_layers"] == [0, 1, 2, 3] and f["indexer_types"] == ["full"] * 4
    lists, defaulted = hf_layer_lists(cfg["text_config"])
    assert {k: f[k] for k in lists} == lists and len(defaulted) == 3


def test_block_checks_each_run_once_when_they_apply():
    """A dense first micro-batch does not consume the sparse-mask check; a later sparse one runs it.
    Each check runs once per block (no host sync on every micro-batch)."""
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_block import (
        MistralLarge4TransformerBlock,
    )

    blk = MistralLarge4TransformerBlock.__new__(MistralLarge4TransformerBlock)
    torch.nn.Module.__init__(blk)
    one = SimpleNamespace(size=lambda: 1)
    blk.config = SimpleNamespace(sequence_parallel=False, index_topk=4)
    blk.pg_collection = SimpleNamespace(tp=one, cp=one)
    blk.rotary = SimpleNamespace(dim=0)
    blk._stage_starts_on_shared = False
    blk._context(torch.zeros(3, 1, 2), None, None, None)  # dense (3 <= 4), no position ids
    reset = torch.ones(6, 6, dtype=torch.bool).triu(1)
    reset[3:, :3] = True
    with pytest.raises(NotImplementedError):  # sparse (6 > 4) with a non-causal mask: still checked
        blk._context(torch.zeros(6, 1, 2), None, None, reset[None, None])
    with pytest.raises(NotImplementedError):  # position ids still checked on their first appearance
        blk._context(torch.zeros(3, 1, 2), None, torch.tensor([[0, 1, 0]]), None)
    # once a check passed, later micro-batches are not re-checked (no per-micro-batch host sync):
    # the guarantee is check_position_layout's build-time refusal (test_check_position_layout)
    blk2 = MistralLarge4TransformerBlock.__new__(MistralLarge4TransformerBlock)
    torch.nn.Module.__init__(blk2)
    blk2.config, blk2.pg_collection, blk2.rotary = blk.config, blk.pg_collection, blk.rotary
    blk2._stage_starts_on_shared = False
    causal = torch.ones(6, 6, dtype=torch.bool).triu(1)
    blk2._context(torch.zeros(6, 1, 2), None, torch.arange(6)[None], causal[None, None])
    synced = []
    real = MistralLarge4TransformerBlock._assert
    MistralLarge4TransformerBlock._assert = staticmethod(lambda ok, msg: synced.append(msg))
    try:
        blk2._context(torch.zeros(6, 1, 2), None, torch.arange(6)[None], causal[None, None])
    finally:
        MistralLarge4TransformerBlock._assert = real
    assert synced == []


def test_converter_save_retries_only_write_failures(tmp_path, monkeypatch):
    """A started write that fails (CheckpointException or Megatron's async 'Worker failure'
    RuntimeError) is retried after removing only the directory it wrote (release/ for torch_dist); a mapping error (nothing written)
    is not; an earlier conversion is never overwritten and no write is attempted then."""
    import shutil

    from torch.distributed.checkpoint.api import CheckpointException

    from primus.backends.megatron.checkpoint import native_convert_common as common
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    keep = tmp_path / "other.txt"
    keep.write_text("user data")
    iter_dir = tmp_path / "release"  # torch_dist is saved straight into release/
    margs = SimpleNamespace(iteration=1, ckpt_format="torch_dist")
    save = lambda: conv._save_with_retry(None, {}, set(), None, margs, str(tmp_path), lambda *a: None)

    for err in (
        CheckpointException("write", {0: (RuntimeError("unexpected pos"), None)}),
        RuntimeError("Worker failure: unexpected pos"),
    ):
        calls = []

        def flaky(*a, _err=err, **kw):
            calls.append(1)
            assert not iter_dir.exists()  # the failed attempt's directory was removed
            iter_dir.mkdir()
            if len(calls) < 2:
                (iter_dir / "partial").write_text("x")
                raise _err

        monkeypatch.setattr(common, "load_validate_save", flaky)
        save()
        assert len(calls) == 2 and keep.read_text() == "user data"
        shutil.rmtree(iter_dir)

    calls = []

    def always_fails(*a, **kw):
        calls.append(1)
        iter_dir.mkdir(exist_ok=True)
        raise RuntimeError("Worker failure")

    monkeypatch.setattr(common, "load_validate_save", always_fails)
    with pytest.raises(RuntimeError, match="Worker failure"):
        save()
    assert len(calls) == conv.SAVE_ATTEMPTS and not iter_dir.exists()  # no partial dir left

    calls = []

    def bad_mapping(*a, **kw):
        calls.append(1)
        raise RuntimeError("native conversion mapping incomplete/incorrect")

    monkeypatch.setattr(common, "load_validate_save", bad_mapping)
    with pytest.raises(RuntimeError, match="mapping"):
        save()
    assert len(calls) == 1  # a mapping error is not retried

    # a started write that fails deterministically (full disk, validation) is not retried
    for err in (
        OSError(28, "No space left on device"),
        RuntimeError("Worker failure: No space left on device"),
        ValueError("validation failed"),
    ):
        calls = []

        def started_then_fails(*a, _err=err, **kw):
            calls.append(1)
            iter_dir.mkdir(exist_ok=True)
            raise _err

        monkeypatch.setattr(common, "load_validate_save", started_then_fails)
        with pytest.raises(type(err)):
            save()
        assert len(calls) == 1 and not iter_dir.exists()

    # what load_validate_save really raises: RuntimeError(...) from the writer's error; the cause
    # chain decides (an intermittent writer failure is retried, a full disk or quota is not)
    def wrapped(inner):
        try:
            raise inner
        except BaseException as e:  # noqa: BLE001 - as load_validate_save catches the writer's error
            try:
                raise RuntimeError(f"writing the torch_dist checkpoint failed ({e!r})") from e
            except RuntimeError as outer:
                return outer

    cases = (
        (CheckpointException("write", {0: (RuntimeError("unexpected pos"), None)}), True),
        (RuntimeError("Worker failure"), True),
        (OSError(28, "No space left on device"), False),
        (OSError(122, "Disk quota exceeded"), False),
        (CheckpointException("write", {0: (OSError(28, "No space left on device"), None)}), False),
        # transient network-filesystem errors are retried
        (OSError(5, "Input/output error"), True),
        (OSError(116, "Stale file handle"), True),
        (CheckpointException("write", {0: (OSError(110, "Connection timed out"), None)}), True),
    )
    for inner, retry in cases:
        assert conv._retryable_write_failure(wrapped(inner)) is retry, inner
    # deterministic failures are never retried, even when DCP wraps them in its exception or
    # Megatron's 'Worker failure' text: a whole-checkpoint rewrite would fail again
    deterministic = (
        OSError(13, "Permission denied"),
        OSError(30, "Read-only file system"),
        PermissionError(13, "Permission denied"),
        RuntimeError("Worker failure: No space left on device"),
        RuntimeError("Worker failure: Disk quota exceeded"),
        RuntimeError("Worker failure: Read-only file system"),
        RuntimeError("Worker failure: unexpected pos; No space left on device"),
        CheckpointException("write", {0: (OSError(13, "Permission denied"), None)}),
        CheckpointException("write", {1: (TypeError("cannot pickle '_thread.lock' object"), None)}),
        CheckpointException("write", {0: (RuntimeError("some other writer error"), None)}),
    )
    for inner in deterministic:
        assert conv._retryable_write_failure(wrapped(inner)) is False, inner
        assert conv._retryable_write_failure(inner) is False, inner
    # the rank error of a CheckpointException decides even when its own text does not name it
    ce = CheckpointException("write", {0: (RuntimeError("unexpected pos 10 vs 5"), None)})
    assert conv._retryable_write_failure(ce) is True

    # an interrupted release/ (no tracker file) is set aside before the first attempt (kept as
    # release.incomplete-*): a failing write is then retried and its partial release/ removed
    iter_dir.mkdir()
    (iter_dir / "old").write_text("x")
    calls = []
    monkeypatch.setattr(common, "load_validate_save", always_fails)
    with pytest.raises(RuntimeError, match="Worker failure"):
        save()
    aside = [p for p in tmp_path.iterdir() if p.name.startswith("release.incomplete-")]
    assert len(calls) == conv.SAVE_ATTEMPTS and not iter_dir.exists()
    assert len(aside) == 1 and (aside[0] / "old").read_text() == "x"
    shutil.rmtree(aside[0])

    # same leftover, the first write fails once and the retry succeeds
    iter_dir.mkdir()
    (iter_dir / "old").write_text("x")
    calls = []

    def fails_once(*a, **kw):
        calls.append(1)
        assert not iter_dir.exists()
        iter_dir.mkdir()
        if len(calls) < 2:
            raise RuntimeError("Worker failure unexpected pos")

    monkeypatch.setattr(common, "load_validate_save", fails_once)
    save()
    assert len(calls) == 2
    for p in tmp_path.iterdir():
        if p.name.startswith("release"):
            shutil.rmtree(p)

    # an earlier complete conversion (tracker file) is refused before any write
    calls = []
    monkeypatch.setattr(common, "load_validate_save", lambda *a, **kw: calls.append(1))
    for earlier in ("release", "1"):
        (tmp_path / common.TRACKER_FILENAME).write_text(earlier)
        with pytest.raises(RuntimeError, match="refusing to overwrite"):
            save()
        assert calls == []
    (tmp_path / common.TRACKER_FILENAME).unlink()

    # torch format writes iter_<n>: an existing one is refused
    margs.ckpt_format = "torch"
    (tmp_path / "iter_0000001").mkdir()
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        save()
    assert calls == [] and (tmp_path / "iter_0000001").is_dir()


def test_full_recompute_backward_order_restores_shared_topk(monkeypatch):
    """Full recompute (block method): chunks are recomputed last-first in backward. A shared
    layer whose source full layer sits in an earlier chunk must still find that layer's top-k
    after a later full layer replaced ctx's single entry."""
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_block as blkmod,
    )
    from primus.backends.megatron.core.transformer.mistral_large4.attention import (
        MistralLarge4Attention as A,
    )

    s = 6
    topks = {i: torch.randint(0, s, (1, s, 2)) for i in (0, 2)}

    def attention(idx, src):
        att = A.__new__(A)
        torch.nn.Module.__init__(att)
        att.config = SimpleNamespace(sequence_parallel=False)
        att._indexer_checked = True  # a stub indexer (the loaded-weights check has its own test)
        att.layer_idx, att.index_source_idx = idx, src
        att.consumes_kv = att.stores_kv = False
        att.kv_source_idx = idx
        att.has_indexer = src == idx
        att.indexer = (lambda *a, _i=idx: topks[_i]) if src == idx else None
        return att

    atts = [attention(0, 0), attention(1, 0), attention(2, 2)]  # full, shared, full
    layers = [SimpleNamespace(self_attention=t) for t in atts]
    seen = []

    blk = blkmod.MistralLarge4TransformerBlock.__new__(blkmod.MistralLarge4TransformerBlock)
    torch.nn.Module.__init__(blk)
    blk.layers = layers
    blk.pre_process = True
    blk.final_layernorm = None
    blk.config = SimpleNamespace(
        sequence_parallel=False,
        recompute_granularity="full",
        recompute_method="block",
        recompute_num_layers=3,
        distribute_saved_activations=False,
    )
    blk.training = True
    ctx = {
        "positions": torch.arange(s),
        "freqs": None,
        "topk": {},
        "keep": {},
        "causal_keep": torch.ones(s, s, dtype=torch.bool).tril_(),
    }
    monkeypatch.setattr(blk, "_split_input", lambda h: (h, None))
    monkeypatch.setattr(blk, "_join_output", lambda h, lat: h)
    monkeypatch.setattr(blk, "_context", lambda *a: ctx)

    def run_layer(layer, h, latent, c, *a):
        keep = layer.self_attention._keep(h, c)
        seen.append((layer.self_attention.layer_idx, keep.clone()))
        return h, None

    monkeypatch.setattr(blk, "_run_layer", run_layer)
    runs = []

    def checkpoint(fn, distribute, *args):  # record the chunk to replay it in backward order
        runs.append((fn, args))
        return fn(*args)

    monkeypatch.setattr(blkmod.tensor_parallel, "checkpoint", checkpoint)
    blk.forward(torch.zeros(s, 1, 2), None)
    forward = dict(seen)
    assert torch.equal(forward[1], forward[0])  # the shared layer used layer 0's mask
    seen.clear()
    for fn, args in reversed(runs):  # backward: last chunk first
        fn(*args)
    recomputed = dict(seen)
    for i in range(3):
        assert torch.equal(recomputed[i], forward[i]), i


def test_converter_checks_vocab_against_tokenizer():
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    conv.check_vocab(204800, {"vocab_size": 204800}, "hf")
    with pytest.raises(ValueError, match="fewer rows"):
        conv.check_vocab(131072, {"vocab_size": 204800}, "hf")


def test_consolidated_store_dequantises_fp8_blocks(tmp_path):
    """The release layout: consolidated.safetensors.index.json (named by config.json's
    transformers_weights), FP8 weights with a 128x128 qscale_weight; read_weight dequantises and
    marks both names consumed; an unquantised tensor is read as stored."""
    from safetensors.torch import save_file

    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    w = (torch.randn(256, 384) * 4).to(torch.float8_e4m3fn)
    scale = torch.tensor([[2.0**-3, 2.0**-2, 2.0**-1], [1.0, 2.0, 4.0]], dtype=torch.float32)
    norm = torch.randn(384, dtype=torch.bfloat16)
    save_file(
        {"layers.0.attention.wq.weight": w, "layers.0.attention.wq.qscale_weight": scale},
        str(tmp_path / "consolidated-00001-of-00002.safetensors"),
    )
    save_file({"norm.weight": norm}, str(tmp_path / "consolidated-00002-of-00002.safetensors"))
    index = {
        "weight_map": {
            "layers.0.attention.wq.weight": "consolidated-00001-of-00002.safetensors",
            "layers.0.attention.wq.qscale_weight": "consolidated-00001-of-00002.safetensors",
            "norm.weight": "consolidated-00002-of-00002.safetensors",
        }
    }
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / "config.json").write_text(
        json.dumps(
            {"model_type": "mistral_large4", "transformers_weights": "consolidated.safetensors.index.json"}
        )
    )
    store = conv.ConsolidatedStore(str(tmp_path))
    assert store.all_keys() == set(index["weight_map"])
    consumed = set()
    got = conv.read_weight(store, "layers.0.attention.wq.weight", torch.float32, consumed)
    want = w.float() * scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
    assert torch.equal(got, want)
    assert consumed == {"layers.0.attention.wq.weight", "layers.0.attention.wq.qscale_weight"}
    assert torch.equal(conv.read_weight(store, "norm.weight", torch.bfloat16, consumed), norm)
    assert consumed == set(index["weight_map"])

    # an FP8 tensor whose scale is missing (renamed key, missing shard) is refused, not cast unscaled
    save_file({"layers.0.attention.wo.weight": w}, str(tmp_path / "consolidated-00003.safetensors"))
    index["weight_map"]["layers.0.attention.wo.weight"] = "consolidated-00003.safetensors"
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps(index))
    store = conv.ConsolidatedStore(str(tmp_path))
    with pytest.raises(RuntimeError, match="stored in FP8 but has no block scale"):
        conv.read_weight(store, "layers.0.attention.wo.weight", torch.float32, set())
    # the same through the plain HF-layout store (build_mcore_state_dict reads every store this way)
    plain = tmp_path / "plain"
    plain.mkdir()
    save_file({"w.weight": w}, str(plain / "model.safetensors"))
    with pytest.raises(RuntimeError, match="stored in FP8"):
        conv.read_weight(conv.common.SafetensorsStore(str(plain)), "w.weight", torch.float32, set())
    # a weight already dequantised to bf16 that kept its scale is refused, not scaled a second time
    deq = tmp_path / "deq"
    deq.mkdir()
    save_file(
        {"a.weight": torch.ones(128, 128, dtype=torch.bfloat16), "a.qscale_weight": torch.full((1, 1), 2.0)},
        str(deq / "model.safetensors"),
    )
    with pytest.raises(RuntimeError, match="is not stored in FP8"):
        conv.read_weight(conv.common.SafetensorsStore(str(deq)), "a.weight", torch.float32, set())


def test_consolidated_store_close_releases_descriptors(tmp_path):
    """close() (and the context manager) closes every cached descriptor and drops the safe_open
    handles; it is idempotent, and a later read opens the file again."""
    import os

    from safetensors.torch import save_file

    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    norm = torch.randn(64, dtype=torch.bfloat16)
    save_file({"norm.weight": norm}, str(tmp_path / "consolidated-00001-of-00001.safetensors"))
    index = {"weight_map": {"norm.weight": "consolidated-00001-of-00001.safetensors"}}
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / "config.json").write_text(
        json.dumps(
            {"model_type": "mistral_large4", "transformers_weights": "consolidated.safetensors.index.json"}
        )
    )
    with conv.ConsolidatedStore(str(tmp_path)) as store:
        assert torch.equal(conv.read_weight(store, "norm.weight", torch.bfloat16, set()), norm)
        fds = list(store._fds.values())
        assert fds
    assert store._fds == {} and store._headers == {}
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)
    store.close()  # idempotent
    assert torch.equal(conv.read_weight(store, "norm.weight", torch.bfloat16, set()), norm)
    store.close()


@pytest.mark.parametrize("case", ["shape", "missing_key"])
def test_state_dict_mapping_errors_fail_fast(case):
    """A mapped tensor whose shape differs from the model's, or a key the model lacks, is raised by
    the first assignment (layer 0), before any later layer is read."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    own = {"embedding.word_embeddings.weight": torch.zeros(8, 4)}
    reads = []

    class _Own(dict):  # the embedding row count is read first; a missing key is then refused
        def __contains__(self, k):
            return case == "shape" and dict.__contains__(self, k)

    class _Model:
        config = SimpleNamespace()

        def state_dict(self):
            return _Own(own)

    class _Store:
        def get(self, name, dtype):
            reads.append(name)
            return torch.zeros(8, 3 if case == "shape" else 4)

        def has(self, name):
            return False

        def all_keys(self):
            return set()

    margs = SimpleNamespace(params_dtype=torch.float32, num_layers=4, num_experts=0, moe_layer_freq=[0] * 4)
    match = "does not match the model" if case == "shape" else "the model has no such tensor"
    with pytest.raises(RuntimeError, match=match):
        conv.build_mcore_state_dict(_Model(), _Store(), margs, {}, lambda *a: None)
    assert reads == ["tok_embeddings.weight"]


def test_finalize_config_refuses_a_carrier_length_other_than_seq_length():
    """The P2P buffers are sized from args.seq_length: a config that already carries another
    pp_carrier_seq_length is refused; the same length, or an unset one, is kept / filled."""
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as builders,
    )

    with pytest.raises(ValueError, match="pp_carrier_seq_length 4096 differs from seq_length 8192"):
        builders._finalize_config(
            SimpleNamespace(pp_carrier_seq_length=4096), SimpleNamespace(seq_length=8192)
        )
    cfg = SimpleNamespace(pp_carrier_seq_length=4096)
    builders._finalize_config(cfg, SimpleNamespace(seq_length=4096))
    assert cfg.pp_carrier_seq_length == 4096
    cfg = SimpleNamespace(pp_carrier_seq_length=None)
    builders._finalize_config(cfg, SimpleNamespace(seq_length=8192))
    assert cfg.pp_carrier_seq_length == 8192
    # an env-substituted length is stored as an int; a blank one is unknown; a non-whole one refused
    cfg = SimpleNamespace(pp_carrier_seq_length=None)
    builders._finalize_config(cfg, SimpleNamespace(seq_length="2048"))
    assert cfg.pp_carrier_seq_length == 2048 and isinstance(cfg.pp_carrier_seq_length, int)
    cfg = SimpleNamespace(pp_carrier_seq_length=None)
    builders._finalize_config(cfg, SimpleNamespace(seq_length=" "))
    assert cfg.pp_carrier_seq_length is None
    with pytest.raises(ValueError, match="seq_length must be a whole number > 0"):
        builders._finalize_config(
            SimpleNamespace(pp_carrier_seq_length=None), SimpleNamespace(seq_length="2k")
        )


@pytest.mark.parametrize("value", [None, "", "   "])
def test_an_unset_moe_layer_freq_is_not_a_user_list(value):
    """None or blank text (an env-substituted value left empty) is unset, as everywhere in this
    model: the layout then comes from first_k_dense_replace."""
    assert mistral_large4_args_patches._as_freq_list(value) is None


def test_config_from_args_keeps_args_and_sets_yarn_and_carrier(monkeypatch):
    """mistral_large4_config_from_args: Megatron gets a copy of args with MLA off and no rope_type
    (the caller's args unchanged); the result has rope_type yarn and pp_carrier_seq_length from
    seq_length (None when unset); another rope_type, or another config class, is refused."""
    import sys
    import types

    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as builders,
    )

    Cfg = builders.MistralLarge4TransformerConfig
    seen = []
    result = {"cls": Cfg}

    class Other:  # a config class other than the requested one
        pass

    def fake(args, config_class=None):
        seen.append((args, config_class))
        return object.__new__(result["cls"])

    mod = types.ModuleType("megatron.training.arguments")
    mod.core_transformer_config_from_args = fake
    monkeypatch.setitem(sys.modules, "megatron.training.arguments", mod)

    args = SimpleNamespace(multi_latent_attention=True, rope_type="yarn", seq_length=128)
    cfg = builders.mistral_large4_config_from_args(args)
    local, cls = seen[-1]
    assert cls is Cfg and local is not args
    assert local.multi_latent_attention is False and local.rope_type is None
    assert args.multi_latent_attention is True and args.rope_type == "yarn"  # caller's args unchanged
    assert cfg.rope_type == "yarn" and cfg.pp_carrier_seq_length == 128

    cfg = builders.mistral_large4_config_from_args(
        SimpleNamespace(multi_latent_attention=True, seq_length=None)
    )
    assert cfg.pp_carrier_seq_length is None

    with pytest.raises(ValueError, match="YaRN"):
        builders.mistral_large4_config_from_args(SimpleNamespace(rope_type="rope", seq_length=8))

    result["cls"] = Other
    with pytest.raises(TypeError, match="not MistralLarge4TransformerConfig"):
        builders.mistral_large4_config_from_args(SimpleNamespace(seq_length=8))


@pytest.mark.parametrize(
    "model,cp,turbo,hit",
    [
        ("mistral_large4", 2, True, True),
        ("mistral_large4", 1, True, False),
        ("mistral_large4", 2, False, False),
        ("deepseek_v3", 2, True, False),
    ],
)
def test_turbo_attention_off_with_cp(model, cp, turbo, hit, monkeypatch):
    monkeypatch.setattr(
        mistral_large4_args_patches, "turbo_enabled", lambda a: config_flag(a, "enable_primus_turbo", False)
    )
    params = SimpleNamespace(
        model_type=model, context_parallel_size=cp, use_turbo_attention=turbo, enable_primus_turbo=True
    )
    ctx = _ctx("setup", params=params)
    assert mistral_large4_args_patches._turbo_attention_with_cp(ctx) is hit
    params.enable_primus_turbo = False  # Primus-Turbo off: nothing to switch
    assert not mistral_large4_args_patches._turbo_attention_with_cp(ctx)
    params.enable_primus_turbo = True
    if hit:
        mistral_large4_args_patches.patch_mistral_large4_turbo_attention_cp(ctx)
        assert params.use_turbo_attention is False


@pytest.mark.parametrize(
    "model,fp8,recipe,experts_only,turbo,gemm,tp,hit",
    [
        ("mistral_large4", "e4m3", "blockwise", False, True, False, 1, True),  # dense linears on TE
        (
            "mistral_large4",
            "e4m3",
            "blockwise",
            False,
            False,
            True,
            1,
            True,
        ),  # Turbo off: TE whatever use_turbo_gemm
        ("mistral_large4", "e4m3", "blockwise", False, True, False, 2, True),  # TP 2: TE
        ("mistral_large4", "e4m3", "blockwise", False, True, True, 1, False),  # on Turbo's GEMM
        ("mistral_large4", "e4m3", "blockwise", False, True, True, 2, True),  # TP 2: Turbo GEMM needs TP 1
        ("mistral_large4", "hybrid", "tensorwise", False, True, False, 1, False),  # TE runs tensorwise
        ("mistral_large4", None, "blockwise", False, True, False, 1, False),  # BF16
        ("mistral_large4", "false", "blockwise", False, True, False, 1, False),  # env-substituted 'false'
        ("mistral_large4", "e4m3", "blockwise", True, True, False, 1, False),  # experts-only: dense BF16
        ("deepseek_v3", "e4m3", "blockwise", False, True, False, 1, False),  # this model only
    ],
)
def test_blockwise_fp8_on_te_warns_and_keeps_use_turbo_gemm(
    monkeypatch, model, fp8, recipe, experts_only, turbo, gemm, tp, hit
):
    """use_turbo_gemm is the user's switch and is never changed. A blockwise FP8 run
    whose dense linears run on TE (no blockwise kernel on gfx950) gets one warning naming the fix."""
    monkeypatch.setattr(mistral_large4_args_patches, "turbo_enabled", lambda args: turbo)
    warned = []
    monkeypatch.setattr(
        mistral_large4_args_patches, "warning_rank_0", lambda msg, *a, **k: warned.append(msg)
    )
    params = SimpleNamespace(
        model_type=model,
        fp8=fp8,
        fp8_recipe=recipe,
        fp8_experts_only=experts_only,
        enable_primus_turbo=turbo,
        use_turbo_gemm=gemm,
        tensor_model_parallel_size=tp,
    )
    ctx = _ctx("setup", params=params)
    assert mistral_large4_args_patches._blockwise_fp8_dense_linears_on_te(ctx) is hit
    if hit:
        mistral_large4_args_patches.patch_mistral_large4_fp8_blockwise_te_check(ctx)
        assert len(warned) == 1 and "blockwise" in warned[0]
        assert ("set use_turbo_gemm: true" in warned[0]) is (tp == 1 and turbo)
        assert ("enable Primus-Turbo" in warned[0]) is (tp == 1 and not turbo)
    assert params.use_turbo_gemm is gemm  # never overwritten


def test_reduced_sft_examples_put_the_dense_linears_on_turbo_gemm():
    """The one-node examples (TP 1) set use_turbo_gemm themselves: on by default on MI355X (the
    blockwise FP8 path on gfx950), opt-in on gfx942 (MI300X / MI325X), where it was not measured."""
    for sku, default in (("MI300X", "false"), ("MI325X", "false"), ("MI355X", "true")):
        text = (
            REPO / f"examples/megatron/configs/{sku}/mistral_Large_4_1T_A52B-BF16-sft-reduced.yaml"
        ).read_text()
        assert (
            f"use_turbo_gemm: ${{PRIMUS_TURBO_GEMM:{default}}}" in text
            and "tensor_model_parallel_size: ${PRIMUS_TP:1}" in text
        )


@pytest.mark.parametrize(
    "model,det,attn,rms,hit",
    [
        ("mistral_large4", True, True, True, True),
        ("mistral_large4", True, True, False, True),
        ("mistral_large4", True, False, True, True),
        ("mistral_large4", True, False, False, False),
        ("mistral_large4", False, True, True, False),  # outside deterministic mode Turbo is kept
        ("deepseek_v3", True, True, True, False),  # this model only
    ],
)
def test_turbo_kernels_off_in_deterministic_mode(model, det, attn, rms, hit, monkeypatch):
    monkeypatch.setattr(
        mistral_large4_args_patches, "turbo_enabled", lambda a: config_flag(a, "enable_primus_turbo", False)
    )
    params = SimpleNamespace(
        enable_primus_turbo=True,
        model_type=model,
        deterministic_mode=det,
        use_turbo_attention=attn,
        use_turbo_rms_norm=rms,
        use_turbo_grouped_gemm=True,
        use_turbo_deepep=True,
    )
    ctx = _ctx("setup", params=params)
    assert mistral_large4_args_patches._turbo_kernels_in_deterministic_mode(ctx) is hit
    params.enable_primus_turbo = False  # Primus-Turbo off: nothing to switch
    assert not mistral_large4_args_patches._turbo_kernels_in_deterministic_mode(ctx)
    params.enable_primus_turbo = True
    if hit:
        mistral_large4_args_patches.patch_mistral_large4_turbo_deterministic(ctx)
        assert params.use_turbo_attention is False and params.use_turbo_rms_norm is False
        # grouped GEMM and DeepEP are deterministic: kept
        assert params.use_turbo_grouped_gemm is True and params.use_turbo_deepep is True


def test_warn_preset_layer_lists_warns_for_a_hub_id(tmp_path, monkeypatch):
    from primus.core.patches.patch_registry import PatchRegistry

    patch = PatchRegistry.get("megatron.mistral_large4.warn_preset_layer_lists")
    args = SimpleNamespace(num_layers=4)
    hub = _ctx(
        "build_args", args, SimpleNamespace(model_type="mistral_large4", stage="sft", hf_path="mistralai/X")
    )
    local = _ctx(
        "build_args", args, SimpleNamespace(model_type="mistral_large4", stage="sft", hf_path=str(tmp_path))
    )
    (tmp_path / "config.json").write_text("{}")
    assert patch.condition(hub) and not patch.condition(local)
    # no hf_path (an SFT run from an already converted pretrained_checkpoint): also warned
    assert patch.condition(
        _ctx("build_args", args, SimpleNamespace(model_type="mistral_large4", stage="sft"))
    )
    # pretraining reads no checkpoint: no warning about its layout
    assert not patch.condition(
        _ctx("build_args", args, SimpleNamespace(model_type="mistral_large4", hf_path="mistralai/X"))
    )
    seen = []
    monkeypatch.setattr(mistral_large4_args_patches, "warning_rank_0", seen.append)
    mistral_large4_args_patches.patch_mistral_large4_warn_preset_layer_lists(hub)
    assert "mistralai/X" in seen[0]


def test_sparse_core_attention_recompute_passes_only_tensors(monkeypatch):
    """Selective core_attn recompute on the sparse path: Megatron's CheckpointFunction saves its
    positional args with save_for_backward (tensors only), so softmax_scale must be bound, not
    passed. The stand-in checkpoint saves its args the same way and runs a backward."""
    from primus.backends.megatron.core.transformer.mistral_large4 import (
        attention as attn_mod,
    )

    class Saving(torch.autograd.Function):
        @staticmethod
        def forward(ctx, fn, *args):
            ctx.fn = fn
            ctx.save_for_backward(*args)  # TypeError for a float, as in Megatron
            with torch.no_grad():
                return fn(*args)

        @staticmethod
        def backward(ctx, grad):
            args = [t.detach().requires_grad_(t.is_floating_point()) for t in ctx.saved_tensors]
            with torch.enable_grad():
                out = ctx.fn(*args)
            torch.autograd.backward(out, grad)
            return (None,) + tuple(t.grad if t.is_floating_point() else None for t in args)

    calls = []

    def checkpoint(fn, distribute, *args):
        calls.append(args)
        return Saving.apply(fn, *args)

    monkeypatch.setattr(attn_mod.tensor_parallel, "checkpoint", checkpoint)
    s, b, n, d = 6, 1, 2, 4
    att = attn_mod.MistralLarge4Attention.__new__(attn_mod.MistralLarge4Attention)
    torch.nn.Module.__init__(att)
    att.softmax_scale = 0.5
    att.config = SimpleNamespace(attention_dropout=0.0)
    att.checkpoint_core_attention = True
    att.recompute_up_proj = False
    att.training = True
    q, k, v = (torch.randn(s, b, n, d, requires_grad=True) for _ in range(3))
    # a sparse top-k keep (not the full causal mask), so a recompute that ignored it would differ
    g = torch.Generator().manual_seed(0)
    keep = (torch.rand(b, s, s, generator=g) < 0.5) | torch.eye(s, dtype=torch.bool)[None]
    keep = keep & torch.ones(s, s, dtype=torch.bool).tril_()[None]
    att._ctx = {"sparse": True}
    monkeypatch.setattr(att, "_local_ctx", lambda ctx, device: ctx, raising=False)
    monkeypatch.setattr(att, "_qkv", lambda h, ctx: (q, k, v), raising=False)
    monkeypatch.setattr(att, "_keep", lambda h, ctx: keep, raising=False)
    att.linear_proj = lambda core: (core, None)
    out, _ = att.forward(torch.zeros(s, b, 8), None)
    assert all(torch.is_tensor(x) for x in calls[0])  # no float among the saved args
    out.sum().backward()
    # the gradients of the recompute equal those of a direct sparse attention (same scale, same keep)
    qr, kr, vr = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    ref = attn_mod.sparse_topk_attention(qr, kr, vr, keep, 0.5)
    ref.sum().backward()
    torch.testing.assert_close(out, ref.detach())
    for got, want in ((q.grad, qr.grad), (k.grad, kr.grad), (v.grad, vr.grad)):
        assert got is not None
        torch.testing.assert_close(got, want)


def _sparse_att_stub(monkeypatch, attention_dropout, calls=None):
    """A MistralLarge4Attention built with __new__ on the sparse path: _qkv / _keep stubbed (q, k,
    v, keep returned), linear_proj the identity; ``calls`` records _qkv calls."""
    from primus.backends.megatron.core.transformer.mistral_large4 import (
        attention as attn_mod,
    )

    s, b, n, d = 6, 1, 2, 4
    att = attn_mod.MistralLarge4Attention.__new__(attn_mod.MistralLarge4Attention)
    torch.nn.Module.__init__(att)
    att.softmax_scale = 0.5
    att.config = SimpleNamespace(attention_dropout=attention_dropout)
    att.checkpoint_core_attention = False
    att.recompute_up_proj = False
    att.training = True
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(s, b, n, d, generator=g) for _ in range(3))
    keep = torch.ones(s, s, dtype=torch.bool).tril_()[None]
    att._ctx = {"sparse": True}

    def qkv(h, ctx):
        if calls is not None:
            calls.append("qkv")
        return q, k, v

    monkeypatch.setattr(att, "_local_ctx", lambda ctx, device: ctx, raising=False)
    monkeypatch.setattr(att, "_qkv", qkv, raising=False)
    monkeypatch.setattr(att, "_keep", lambda h, ctx: keep, raising=False)
    att.linear_proj = lambda core: (core, None)
    return attn_mod, att, (q, k, v, keep)


def test_sparse_core_attention_dropout_runs_in_the_rng_fork(monkeypatch):
    """With attention_dropout > 0 in training, the sparse core runs its dropout
    inside the tensor-parallel RNG tracker's fork with dropout_p passed; a replay with the same
    seed (as a recompute from the tracker's saved state) gives the same output; p = 0 or eval do
    not fork."""
    import contextlib

    forks = []

    class Tracker:
        @contextlib.contextmanager
        def fork(self):
            forks.append(1)
            state = torch.get_rng_state()
            torch.manual_seed(1234)  # the tracker's own stream, the same on every replay
            try:
                yield
            finally:
                torch.set_rng_state(state)

    attn_mod, att, (q, k, v, keep) = _sparse_att_stub(monkeypatch, 0.5)
    monkeypatch.setattr(attn_mod.tensor_parallel, "get_cuda_rng_tracker", lambda: Tracker())
    seen = []
    real = attn_mod.sparse_topk_attention

    def spy(*args, **kwargs):
        seen.append(kwargs.get("dropout_p", 0.0))
        return real(*args, **kwargs)

    monkeypatch.setattr(attn_mod, "sparse_topk_attention", spy)
    out1, _ = att.forward(torch.zeros(6, 1, 8), None)
    out2, _ = att.forward(torch.zeros(6, 1, 8), None)
    assert forks == [1, 1] and seen == [0.5, 0.5]
    torch.testing.assert_close(out1, out2)  # same tracker state: identical dropout masks
    no_drop = real(q, k, v, keep, 0.5)
    assert not torch.allclose(out1, no_drop)  # dropout changed the output
    att.training = False
    out3, _ = att.forward(torch.zeros(6, 1, 8), None)
    assert forks == [1, 1] and seen[-1] == 0.0
    torch.testing.assert_close(out3, no_drop)


def test_dense_thd_passes_3d_qkv_to_core_attention(monkeypatch):
    """Dense path with packed THD sequences: q / k / v reach core attention as [t, n, d] (TE's
    thd layout), and the output comes back as [t, 1, n * d]."""
    _, att, (q, k, v, _) = _sparse_att_stub(monkeypatch, 0.0)
    att._ctx = {"sparse": False}
    seen = []

    def core(query, key, value, mask, attn_mask_type=None, attention_bias=None, packed_seq_params=None):
        seen.append((query.shape, key.shape, value.shape))
        return query.reshape(query.size(0), -1)  # TE's thd output: [t, n * d]

    att.core_attention = core
    att.attn_mask_type = None
    thd = SimpleNamespace(qkv_format="thd")
    out, _ = att.forward(torch.zeros(6, 1, 8), None, packed_seq_params=thd)
    t, _, n, d = q.shape
    assert seen == [((t, n, d),) * 3]
    assert out.shape == (t, 1, n * d)


def test_sparse_attention_refuses_packed_sequences(monkeypatch):
    """Sparse attention with packed sequences (THD) is refused before the
    projections run (else documents would attend across their boundaries)."""
    calls = []
    _, att, _ = _sparse_att_stub(monkeypatch, 0.0, calls)
    with pytest.raises(NotImplementedError, match="packed sequences"):
        att.forward(torch.zeros(6, 1, 8), None, packed_seq_params=SimpleNamespace(qkv_format="thd"))
    assert calls == []


def test_attention_ssmax_is_tp_sharded_in_dist_checkpoints(monkeypatch):
    """ssmax_s / ssmax_b hold this TP rank's heads: the attention's sharded_state_dict gives them
    the TP axis 0 (rank 1 of 2 writes the second half), not Megatron's TP-replicated default."""
    from megatron.core.transformer.multi_latent_attention import MLASelfAttention

    from primus.backends.megatron.core.transformer.mistral_large4.attention import (
        MistralLarge4Attention,
    )

    class Group:
        def __init__(self, rank, size):
            self._rank, self._size = rank, size

        def rank(self):
            return self._rank

        def size(self):
            return self._size

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(MLASelfAttention, "sharded_state_dict", lambda self, prefix, offsets, metadata: {})
    attn = torch.nn.Module.__new__(MistralLarge4Attention)
    torch.nn.Module.__init__(attn)
    attn.ssmax_s = torch.nn.Parameter(torch.zeros(4))
    attn.ssmax_b = torch.nn.Parameter(torch.ones(4))
    attn.tp_group = Group(1, 2)
    sd = MistralLarge4Attention.sharded_state_dict(
        attn, "decoder.layers.0.self_attention.", (), {"dp_cp_group": Group(0, 1)}
    )
    for name in ("ssmax_s", "ssmax_b"):
        st = sd[f"decoder.layers.0.self_attention.{name}"]
        assert tuple(st.global_shape) == (8,) and tuple(st.global_offset) == (4,), (name, st)


@pytest.mark.parametrize(
    "pp_rank,pp_size,vp_stage,main",
    [(0, 1, None, True), (0, 3, 0, True), (1, 3, None, False), (2, 3, 1, False), (0, 3, 1, False)],
)
def test_block_rotary_alpha_has_one_main_replica_over_pp(pp_rank, pp_size, vp_stage, main, monkeypatch):
    """Every pipeline stage holds the same LeRoPE ``rotary.alpha``: only the first stage's copy is the
    main replica of the torch_dist checkpoint (else PP > 1 fails sharding validation)."""
    from megatron.core.dist_checkpointing.mapping import ShardedTensor, is_main_replica
    from megatron.core.transformer.transformer_block import TransformerBlock

    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_block import (
        MistralLarge4TransformerBlock,
    )

    class Group:
        def __init__(self, rank, size):
            self._rank, self._size = rank, size

        def rank(self):
            return self._rank

        def size(self):
            return self._size

    alpha = torch.zeros(4)
    st = ShardedTensor.from_rank_offsets("decoder.rotary.alpha", alpha, replica_id=(0, 0, 0))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(
        TransformerBlock,
        "sharded_state_dict",
        lambda self, prefix, offsets, metadata: {f"{prefix}rotary.alpha": st},
    )
    blk = torch.nn.Module.__new__(MistralLarge4TransformerBlock)
    torch.nn.Module.__init__(blk)
    blk.pg_collection = SimpleNamespace(pp=Group(pp_rank, pp_size))
    blk.vp_stage = vp_stage
    sd = MistralLarge4TransformerBlock.sharded_state_dict(blk, "decoder.", (), None)
    rid = sd["decoder.rotary.alpha"].replica_id
    assert is_main_replica(rid) is main, rid
    assert rid[1:] == (0, 0)


@pytest.mark.parametrize("tp,want", [(1, 128), (2, 256), (8, 1024), (None, 128)])
def test_vocab_divisor_takes_the_training_tp(tp, want, monkeypatch):
    """The conversion runs at TP 1 but pads the vocab as training at tensor_parallel_size pads it:
    build_margs returns margs whose make_vocab_size_divisible_by is the divisor x TP."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    args = SimpleNamespace(
        make_vocab_size_divisible_by=128,
        tensor_parallel_size=tp,
        hf_dir="/nonexistent",
        save_dir="/nonexistent",
        seq_length=64,
        dtype="bf16",
        ckpt_format="torch_dist",
    )
    assert conv.vocab_divisor(args) == want
    # Megatron's argument module imports GPU-only packages on import: a stand-in parser with the
    # attributes build_margs reads, and validate_args as identity (build_margs' own output is checked)
    import sys
    import types

    def add_megatron_arguments(p):
        p.set_defaults(make_vocab_size_divisible_by=128)
        return p

    fake = types.ModuleType("megatron.training.arguments")
    fake.add_megatron_arguments = add_megatron_arguments
    fake.validate_args = lambda m, *a, **kw: m
    monkeypatch.setitem(sys.modules, "megatron.training.arguments", fake)
    margs = conv.build_margs(conv.derive_megatron_fields(_release_text_config()), args)
    assert margs.make_vocab_size_divisible_by == want
    assert margs.tensor_model_parallel_size == 1  # converted unsharded


def test_converter_refuses_yarn_scaling_the_model_does_not_apply():
    """Transformers' YaRN scales cos / sin by attention_factor, which it derives when the config
    omits it (0.1 ln(factor) + 1, ~1.76 for 2048) or from mscale / mscale_all_dim. The model applies
    none, so only configs whose scale resolves to 1.0 (the release: attention_factor 1.0) convert."""
    import math

    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    def cfg(**rope):
        c = _release_text_config()
        c["text_config"]["rope_parameters"] = {
            "rope_type": "yarn",
            "factor": 2048,
            "original_max_position_embeddings": 512,
            "rope_theta": 10000.0,
            **rope,
        }
        return c

    conv.derive_megatron_fields(cfg(attention_factor=1.0))  # the release
    assert conv.yarn_attention_factor({"factor": 2048}) == pytest.approx(0.1 * math.log(2048) + 1)
    with pytest.raises(ValueError, match="attention_factor 1.76"):
        conv.derive_megatron_fields(cfg())  # omitted: transformers' default, not 1.0
    with pytest.raises(ValueError, match="attention_factor"):
        conv.derive_megatron_fields(cfg(attention_factor=1.2))
    with pytest.raises(ValueError, match="mscale_all_dim"):
        conv.derive_megatron_fields(cfg(mscale=1.0, mscale_all_dim=1.0))  # ratio 1 but softmax mscale
    with pytest.raises(ValueError, match="attention_factor"):
        conv.derive_megatron_fields(cfg(mscale=2.0, mscale_all_dim=1.0))
    # the mscale / mscale_all_dim ratio itself (transformers' get_mscale: 0.1 * m * ln(f) + 1)
    ratio = (0.2 * math.log(2048) + 1) / (0.1 * math.log(2048) + 1)
    assert conv.yarn_attention_factor(
        {"factor": 2048, "mscale": 2.0, "mscale_all_dim": 1.0}
    ) == pytest.approx(ratio)
    assert conv.yarn_attention_factor(
        {"factor": 2048, "mscale": 1.0, "mscale_all_dim": 1.0}
    ) == pytest.approx(1.0)
    with pytest.raises(ValueError, match=f"attention_factor {ratio:.6g}"):
        conv.derive_megatron_fields(cfg(mscale=2.0, mscale_all_dim=1.0))
    # the inlined formula equals Megatron's (the converter no longer imports its private helper)
    yarn = pytest.importorskip("megatron.core.models.common.embeddings.yarn_rotary_pos_embedding")
    assert conv.yarn_attention_factor({"factor": 2048}) == pytest.approx(yarn._yarn_get_mscale(2048))


def test_converter_yarn_betas_and_routed_scaling_defaults():
    """beta_fast / beta_slow default as transformers' YaRN does (32 / 1, also for an explicit null);
    routed_scaling_factor defaults to 1.0 when absent and an explicit null is refused."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    c = _release_text_config()
    rope = c["text_config"]["rope_parameters"]
    rope.pop("beta_fast", None)
    rope["beta_slow"] = None
    f = conv.derive_megatron_fields(c)
    assert (f["beta_fast"], f["beta_slow"]) == (32.0, 1.0)
    c = _release_text_config()
    c["text_config"].pop("routed_scaling_factor", None)
    assert conv.derive_megatron_fields(c)["moe_router_topk_scaling_factor"] == 1.0
    c["text_config"]["routed_scaling_factor"] = 2.5
    assert conv.derive_megatron_fields(c)["moe_router_topk_scaling_factor"] == 2.5
    c["text_config"]["routed_scaling_factor"] = None
    with pytest.raises(ValueError, match="routed_scaling_factor None"):
        conv.derive_megatron_fields(c)


def test_converter_refuses_q_lora():
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    c = _release_text_config()
    c["text_config"]["q_lora_rank"] = 1536
    with pytest.raises(ValueError, match="q_lora_rank 1536 is not supported"):
        conv.derive_megatron_fields(c)
    c["text_config"]["q_lora_rank"] = None  # the release's value
    conv.derive_megatron_fields(c)


def test_converter_rope_theta_layouts():
    """rope_theta is read from the rope dict or the top-level text config (rope_scaling layout);
    both missing, or both set and different, is an error, never a silent 10000."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    cfg = _release_text_config()
    assert conv.derive_megatron_fields(cfg)["rotary_base"] == 10000.0
    legacy = _release_text_config(rope_theta=1e6)
    rope = legacy["text_config"].pop("rope_parameters")
    del rope["rope_theta"]
    legacy["text_config"]["rope_scaling"] = rope
    assert conv.derive_megatron_fields(legacy)["rotary_base"] == 1e6
    same = _release_text_config(rope_theta=10000.0)
    assert conv.derive_megatron_fields(same)["rotary_base"] == 10000.0
    with pytest.raises(ValueError, match="!= top-level"):
        conv.derive_megatron_fields(_release_text_config(rope_theta=1e6))
    del legacy["text_config"]["rope_theta"]
    with pytest.raises(ValueError, match="no rope_theta"):
        conv.derive_megatron_fields(legacy)


@pytest.mark.parametrize("shape", [(256, 384), (130, 200), (130, 260), (128, 128)])
def test_dequant_block_fp8_fast_path_matches_the_formula(shape):
    """The broadcast path (dims multiples of 128) and the general path give W = fp8 * scale per tile."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    torch.manual_seed(0)
    rows, cols = shape
    w = torch.randn(rows, cols)
    scale = torch.rand((rows + 127) // 128, (cols + 127) // 128) + 0.5
    want = torch.empty(rows, cols)
    for i in range(rows):
        for j in range(0, cols, 128):
            want[i, j : j + 128] = w[i, j : j + 128] * scale[i // 128, j // 128]
    w_in = w.clone()
    got = conv.dequant_block_fp8(w_in, scale)
    assert torch.equal(got, want)
    assert torch.equal(w_in, w)  # the input (possibly a store's cached tensor) is not modified


@pytest.mark.parametrize(
    "shape,scale_shape", [((256, 256), (4, 4)), ((130, 200), (1, 2)), ((256, 256), (2, 1))]
)
def test_dequant_block_fp8_refuses_a_scale_on_another_grid(shape, scale_shape):
    """A scale whose grid is not [ceil(r/128), ceil(c/128)] is refused on both paths, not truncated."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    with pytest.raises(ValueError, match="block-FP8 scale shape"):
        conv.dequant_block_fp8(torch.ones(*shape), torch.ones(*scale_shape))


def test_converter_dtype_validated():
    """bf16 / fp16 / fp32 and their torch / HF names are accepted; anything else is refused."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    for raw, want in (
        ("bf16", "bf16"),
        ("bfloat16", "bf16"),
        ("torch.bfloat16", "bf16"),
        ("fp16", "fp16"),
        ("float16", "fp16"),
        ("FP32", "fp32"),
        ("float32", "fp32"),
    ):
        assert conv.conversion_dtype(raw) == want
    for bad in ("bf61", "int8", "", None):
        with pytest.raises(ValueError, match="unknown dtype"):
            conv.conversion_dtype(bad)
    with pytest.raises(ValueError, match="unknown dtype"):
        conv.convert("/nonexistent", "/nonexistent-out", dtype="bfloat61")


@pytest.mark.parametrize("value", [3, "3", "{[1]: 0}", "abc"])
def test_layer_list_value_not_a_list_names_the_key(value):
    """A scalar or a non-list literal for a per-layer list raises ValueError naming the key."""
    with pytest.raises(ValueError, match="no_rope_layers .* is not a list literal"):
        mistral_large4_args_patches._comparable(value, "no_rope_layers", 4)


@pytest.mark.parametrize("value", ["one", "1.5", [1], 2.7, True])
def test_first_k_dense_replace_not_an_integer_names_the_key(value):
    """A non-integral first_k_dense_replace raises ValueError naming the key (the layout's
    first_k_dense_count: 2.7 is refused, not truncated)."""
    with pytest.raises(ValueError, match="first_k_dense_replace .* is not a whole number"):
        mistral_large4_args_patches._comparable(value, "first_k_dense_replace", 4)


@pytest.mark.parametrize("value", [2, "2", "2.0", 2.0])
def test_first_k_dense_replace_integral_values_compare_equal(value):
    """An env-substituted "2.0" and the int 2 compare equal (one parser for config.json and overrides)."""
    assert mistral_large4_args_patches._comparable(value, "first_k_dense_replace", 4) == 2


def _without_rope_key(*keys):
    def edit(cfg):
        for k in keys:
            del cfg["text_config"]["rope_parameters"][k]

    return edit


def _set_text(**kw):
    def edit(cfg):
        cfg["text_config"].update(kw)

    return edit


@pytest.mark.parametrize(
    "edit,match",
    [
        (_set_text(n_group=8), "n_group=8"),
        (_set_text(topk_group=4), "topk_group=4"),
        (_set_text(scoring_func="sigmoid"), "scoring_func 'sigmoid'"),
        (_set_text(norm_topk_prob=False), "norm_topk_prob false"),
        (_set_text(topk_method="noaux_tc"), "topk_method 'noaux_tc'"),
        (_set_text(e_score_correction_bias=[0.0]), "e_score_correction_bias"),
        (_set_text(moe_router_enable_expert_bias=True), "expert bias"),
        (_set_text(use_expert_bias=True), "use_expert_bias"),
        (_set_text(tie_word_embeddings=True), "tied embeddings"),
        (lambda cfg: cfg.update(tie_word_embeddings=True), "tied embeddings"),  # top-level key
        (lambda cfg: cfg["text_config"].pop("rope_parameters"), "expects YaRN rope parameters"),
        (
            _set_text(rope_parameters={"rope_type": "default", "rope_theta": 1e4}),
            "expects YaRN rope, got 'default'",
        ),
        (_without_rope_key("factor"), "lack \\['factor'\\]"),
        (
            _without_rope_key("original_max_position_embeddings"),
            "lack \\['original_max_position_embeddings'\\]",
        ),
    ],
)
def test_converter_refuses_configs_it_does_not_implement(edit, match):
    """Each routing, embedding and rope setting the model does not implement is refused with its
    own message (never converted with other semantics)."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    conv.derive_megatron_fields(_release_text_config())  # the release's values convert
    cfg = _release_text_config()
    edit(cfg)
    with pytest.raises(ValueError, match=match):
        conv.derive_megatron_fields(cfg)


@pytest.mark.parametrize("topk_method", [None, "greedy"])
def test_converter_accepts_release_routing_values(topk_method):
    """n_group / topk_group 1, softmax, norm_topk_prob true and greedy (or absent) top-k convert."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    cfg = _release_text_config(
        n_group=1,
        topk_group=1,
        scoring_func="softmax",
        norm_topk_prob=True,
        topk_method=topk_method,
        num_experts_per_tok=3,
        routed_scaling_factor=1.5,
    )
    fields = conv.derive_megatron_fields(cfg)
    assert fields["moe_router_topk"] == 3
    assert fields["moe_router_topk_scaling_factor"] == 1.5


def test_check_kv_sources_refuses_a_short_no_rope_list():
    """A no_rope_layers shorter than kv_source_layers is a ValueError naming both lists."""
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        check_kv_sources,
    )

    with pytest.raises(
        ValueError, match="no_rope_layers has 1 entries, fewer than the 3 of kv_source_layers"
    ):
        check_kv_sources([0, 0, 0], [1])


def test_kv_sharing_predicates_refuse_invalid_sources():
    """kv_sharing_active / kv_carrier_needed (which size the PP wire) refuse a kv_source_layers that
    points forward, out of range, or at a layer that does not own its KV."""
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        kv_carrier_needed,
        kv_sharing_active,
    )

    assert kv_carrier_needed([0, 1, 2, 1], 4, 2) is True
    assert kv_sharing_active([0, 1, 2, 3], 4) is False
    for bad in ([0, 1, 5, 1], [0, 2, 2, 3], [-1, 1, 2, 3]):
        with pytest.raises(ValueError, match="breaks the rule"):
            kv_carrier_needed(bad, 4, 2)
    # layer 2 reuses layer 1, which itself reuses layer 0: the message names the non-owner
    with pytest.raises(ValueError, match=r"layer 1 does not own its KV \(kv_source_layers\[1\] = 0\)"):
        kv_carrier_needed([0, 0, 1, 3], 4, 2)
    # no_rope_layers is checked as the model config checks it: 0 / 1 values only
    with pytest.raises(ValueError, match="no_rope_layers"):
        kv_sharing_active([0, 0], 2, [2, 2])
    # with no_rope_layers (as the decoder block and the PP shape patch pass it), the rope / NoPE
    # kind rule of the model config too: layer 3 (rope) cannot reuse layer 1's NoPE latent
    assert kv_carrier_needed([0, 1, 2, 1], 4, 2, [1, 0, 1, 0]) is True
    with pytest.raises(ValueError, match="rope/NoPE kinds differ"):
        kv_carrier_needed([0, 1, 2, 1], 4, 2, [1, 0, 1, 1])


def test_turbo_modules_follow_enable_primus_turbo(monkeypatch):
    """The layer spec's TE provider takes a Primus-Turbo module only with enable_primus_turbo on
    (and primus_turbo installed), as the shared megatron.turbo patches do; otherwise the use_turbo_*
    switches are read as off, so attention and grouped experts are TE's. The provider module is a
    stand-in (the real one imports Transformer Engine, which needs a GPU)."""
    import sys
    import types

    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_layer_specs as specs,
    )
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_layout as layout,
    )

    on = dict(
        use_turbo_gemm=True,
        use_turbo_norm_te_linear=True,
        use_turbo_attention=True,
        use_turbo_grouped_gemm=True,
        moe_use_legacy_grouped_gemm=False,
    )
    primus_args = {}

    class Provider:
        def __init__(self):
            self.cfg = primus_args["cfg"]

    fake = types.ModuleType("primus.backends.megatron.core.extensions.transformer_engine_spec_provider")
    fake.PrimusTurboSpecProvider = Provider
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    cfg = SimpleNamespace(transformer_impl="transformer_engine")

    primus_args["cfg"] = SimpleNamespace(enable_primus_turbo=False, **on)
    p = specs._backend(cfg)
    assert not any(getattr(p.cfg, k) for k in specs.TURBO_MODULE_SWITCHES)
    assert primus_args["cfg"].use_turbo_attention  # the global args are not modified

    primus_args["cfg"] = SimpleNamespace(enable_primus_turbo=True, **on)
    monkeypatch.setattr(layout.importlib.util, "find_spec", lambda name: None)  # not installed
    assert not specs._backend(cfg).cfg.use_turbo_grouped_gemm
    monkeypatch.setattr(layout.importlib.util, "find_spec", lambda name: object())
    p = specs._backend(cfg)
    assert p.cfg is primus_args["cfg"] and p.cfg.use_turbo_attention and p.cfg.use_turbo_grouped_gemm


# ---- TE GEMM workspace: PRIMUS_TE_GEMM_WORKSPACE_MIB, defaulted by this model's patch ----
def _ws_params(**kw):
    base = dict(
        model_type="mistral_large4",
        num_experts=128,
        enable_primus_turbo=True,
        use_turbo_grouped_gemm=True,
        moe_grouped_gemm=True,
        use_megatron_fsdp=False,
        expert_tensor_parallel_size=1,
        tensor_model_parallel_size=1,
        ckpt_format="torch",
        use_distributed_optimizer=True,
    )
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.mark.parametrize(
    "value,want", [("no", False), ("0", False), ("off", False), ("yes", True), (True, True)]
)
def test_turbo_switches_are_parsed_strictly(value, want, monkeypatch):
    """enable_primus_turbo / use_turbo_grouped_gemm / moe_grouped_gemm from an env substitution
    ('no', '0', 'off') read as off, not as a truthy string; a typo raises."""
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_layout as layout,
    )

    monkeypatch.setattr(layout.importlib.util, "find_spec", lambda name: object())
    assert layout.turbo_enabled(SimpleNamespace(enable_primus_turbo=value)) is want
    on = dict(enable_primus_turbo=True, use_turbo_grouped_gemm=True, moe_grouped_gemm=True)
    for key in ("use_turbo_grouped_gemm", "moe_grouped_gemm"):
        cfg = SimpleNamespace(**{**on, key: value})
        assert layout.experts_on_turbo_grouped_gemm(cfg) is want
    with pytest.raises(ValueError, match="enable_primus_turbo"):
        layout.turbo_enabled(SimpleNamespace(enable_primus_turbo="ture"))


def _stub_te_gemm(monkeypatch, mib=64):
    """A stand-in for TE's gemm module (size getter + memoized workspace) in sys.modules."""
    import functools
    import sys
    import types

    module = types.ModuleType("transformer_engine.pytorch.cpp_extensions.gemm")
    module.get_cublas_workspace_size_bytes = lambda: mib * 1024 * 1024

    @functools.lru_cache(maxsize=None)
    def get_cublas_workspace():
        return module.get_cublas_workspace_size_bytes()

    module.get_cublas_workspace = get_cublas_workspace
    package = types.ModuleType("transformer_engine.pytorch.cpp_extensions")
    package.gemm = module
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.cpp_extensions", package)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.cpp_extensions.gemm", module)
    from primus.backends.megatron.patches.te_patches import (
        hipblaslt_workspace_patches as base,
    )

    def only_the_stub(name):  # the base patch finds the stub first and never the image's TE
        if name == "transformer_engine.pytorch.cpp_extensions.gemm":
            return module
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(base, "_import_module", only_the_stub)
    return module


def test_te_gemm_workspace_enlarges_without_the_environment(monkeypatch):
    """Experts on TE GEMMs: the workspace is enlarged to 512 MiB in process (before_train, the
    base patch's code); PRIMUS_TE_GEMM_WORKSPACE_MIB is never written, so nothing leaks into a
    later run or a child process."""
    import os

    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_layout as layout,
    )
    from primus.backends.megatron.patches.te_patches import (
        hipblaslt_workspace_patches as base,
    )
    from primus.core.patches.patch_registry import PatchRegistry

    m = mistral_large4_args_patches
    env = m.ENV_VAR
    assert env is base.ENV_VAR
    patch = PatchRegistry.get("megatron.mistral_large4.te_gemm_workspace")
    assert patch.phase == "before_train"
    # not on ROCm (a CUDA build): the hipBLASLt floor is not applied
    monkeypatch.setattr(m, "_on_rocm", lambda: False)
    assert patch.condition(_ctx("before_train", params=_ws_params(moe_grouped_gemm=False))) is False
    monkeypatch.setattr(m, "_on_rocm", lambda: True)
    monkeypatch.setattr(layout.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(base, "log_rank_0", lambda *a, **k: None)

    # Primus-Turbo grouped GEMM or another model: not applied
    assert patch.condition(_ctx("before_train", params=_ws_params())) is False
    other = _ws_params(model_type="glm5_next", use_turbo_grouped_gemm=False)
    assert patch.condition(_ctx("before_train", params=other)) is False
    for params in (_ws_params(moe_grouped_gemm=False), _ws_params(use_megatron_fsdp=True)):
        assert patch.condition(_ctx("before_train", params=params)) is True
    # no routed experts (a dense-only cut): no expert GEMMs, nothing to enlarge
    for n in (None, 0, "0", "", " 0 "):
        params = _ws_params(moe_grouped_gemm=False, num_experts=n)
        assert patch.condition(_ctx("before_train", params=params)) is False
    # a dense-only depth cut: experts set but moe_layer_freq builds no MoE layer
    params = _ws_params(moe_grouped_gemm=False, moe_layer_freq=[0, 0])
    assert patch.condition(_ctx("before_train", params=params)) is False
    params = _ws_params(moe_grouped_gemm=False, moe_layer_freq=[0, 1])
    assert patch.condition(_ctx("before_train", params=params)) is True

    monkeypatch.delenv(env, raising=False)
    gemm = _stub_te_gemm(monkeypatch)
    m.patch_mistral_large4_te_gemm_workspace(_ctx("before_train", params=_ws_params(moe_grouped_gemm=False)))
    assert gemm.get_cublas_workspace_size_bytes() == 512 * 1024 * 1024
    assert env not in os.environ  # not written


@pytest.mark.parametrize(
    "value,applied,valid",
    [
        ("128", 128, True),  # below the model's default: honoured as asked, with a warning
        ("1024", 1024, True),
        ("512", 512, True),
        ("512MiB", 512, False),  # not a whole number: this model's 512 MiB default
        ("abc", 512, False),
    ],
)
def test_te_gemm_workspace_user_value(value, applied, valid, monkeypatch):
    """This model's patch applies PRIMUS_TE_GEMM_WORKSPACE_MIB when the user sets a valid value,
    else its 512 MiB default, itself, so it does not depend on the base patch (which can be
    disabled). A value below 512 is honoured and warned about. The base patch, when it runs after
    it, changes nothing more (resizes only grow). The environment is left as the user set it."""
    import os

    from primus.backends.megatron.patches.te_patches import (
        hipblaslt_workspace_patches as base,
    )

    m = mistral_large4_args_patches
    env = m.ENV_VAR
    logged, base_logged = [], []
    monkeypatch.setattr(m, "warning_rank_0", lambda msg, *a, **k: logged.append(msg))
    monkeypatch.setattr(m, "log_rank_0", lambda msg, *a, **k: logged.append(msg))
    monkeypatch.setattr(base, "warning_rank_0", lambda *a, **k: None)
    monkeypatch.setattr(base, "log_rank_0", lambda msg, *a, **k: base_logged.append(msg))
    monkeypatch.setenv(env, value)
    gemm = _stub_te_gemm(monkeypatch)
    assert (base.requested_workspace_mib(warn=False) is not None) is valid
    m.patch_mistral_large4_te_gemm_workspace(_ctx("before_train", params=_ws_params(moe_grouped_gemm=False)))
    # applied by this model's patch alone (the base patch disabled or not yet run)
    assert gemm.get_cublas_workspace_size_bytes() == applied * 1024 * 1024
    assert base_logged and base_logged[-1].startswith("[Patch:megatron.mistral_large4.te_gemm_workspace]")
    assert any("below the 512 MiB" in x for x in logged) is (value == "128")
    if valid:  # the base patch afterwards: grow-only, nothing more for a value <= applied
        base.patch_te_gemm_workspace_size(None)
        assert gemm.get_cublas_workspace_size_bytes() == applied * 1024 * 1024
    assert os.environ[env] == value


def test_te_gemm_workspace_te_without_workspace_cache_warns(monkeypatch):
    """A TE with the size getter but no get_cublas_workspace warns
    and skips (no exception) in this model's patch."""
    from primus.backends.megatron.patches.te_patches import (
        hipblaslt_workspace_patches as base,
    )

    m = mistral_large4_args_patches
    warned = []
    monkeypatch.setattr(base, "warning_rank_0", lambda msg, *a, **k: warned.append(msg))
    monkeypatch.setattr(m, "warning_rank_0", lambda *a, **k: None)
    monkeypatch.delenv(m.ENV_VAR, raising=False)
    gemm = _stub_te_gemm(monkeypatch)
    del gemm.get_cublas_workspace
    m.patch_mistral_large4_te_gemm_workspace(_ctx("before_train", params=_ws_params(moe_grouped_gemm=False)))
    assert gemm.get_cublas_workspace_size_bytes() == 64 * 1024 * 1024
    assert len(warned) == 1 and re.search(r"get_cublas_workspace(?!_size_bytes)", warned[0])


def test_te_gemm_workspace_without_te_warns(monkeypatch):
    """No TE GEMM module: a warning, no exception."""
    from primus.backends.megatron.patches.te_patches import (
        hipblaslt_workspace_patches as base,
    )

    m = mistral_large4_args_patches
    warned = []
    monkeypatch.setattr(base, "warning_rank_0", lambda msg, *a, **k: warned.append(msg))
    monkeypatch.delenv(m.ENV_VAR, raising=False)

    def no_te(name):  # every TE module the base patch searches is absent
        raise ModuleNotFoundError("No module named 'transformer_engine'", name="transformer_engine")

    monkeypatch.setattr(base, "_import_module", no_te)
    m.patch_mistral_large4_te_gemm_workspace(_ctx("before_train", params=_ws_params(moe_grouped_gemm=False)))
    assert len(warned) == 1 and "megatron.mistral_large4.te_gemm_workspace" in warned[0]


def test_te_gemm_workspace_without_te_and_a_set_value_warns_once(monkeypatch):
    """Variable set and no TE: the base patch's condition reports it once, and this model's patch
    (which applies its own size, independent of the base patch) reports its own request once."""
    from primus.backends.megatron.patches.te_patches import (
        hipblaslt_workspace_patches as base,
    )
    from primus.core.patches.patch_registry import PatchRegistry

    m = mistral_large4_args_patches
    warned = []
    monkeypatch.setattr(base, "warning_rank_0", lambda msg, *a, **k: warned.append(msg))
    monkeypatch.setattr(m, "warning_rank_0", lambda msg, *a, **k: warned.append(msg))
    monkeypatch.setenv(m.ENV_VAR, "1024")

    def no_te(name):  # every TE module the base patch searches is absent
        raise ModuleNotFoundError("No module named 'transformer_engine'", name="transformer_engine")

    monkeypatch.setattr(base, "_import_module", no_te)
    monkeypatch.setattr(base, "_LOGGED_FAILURES", set())  # each warning is printed once per process
    assert PatchRegistry.get(base.BASE_PATCH_ID).condition(None) is False
    m.patch_mistral_large4_te_gemm_workspace(_ctx("before_train", params=_ws_params(moe_grouped_gemm=False)))
    assert len(warned) == 2
    assert base.ENV_VAR in warned[0] and "megatron.mistral_large4.te_gemm_workspace" in warned[1]


@pytest.mark.parametrize("cp,seq,raises", [(1, 4096, False), (2, 2048, False), (2, 4096, True)])
def test_sparse_context_parallel_refused_at_build(cp, seq, raises):
    """CP > 1 with seq_length > index_topk (the sparse DSA path) is refused when the model is built,
    before a checkpoint load, not at the first forward."""
    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    args = SimpleNamespace(context_parallel_size=cp, seq_length=seq)
    cfg = SimpleNamespace(index_topk=2048)
    if raises:
        with pytest.raises(NotImplementedError, match="context_parallel_size 2"):
            b.check_sparse_context_parallel(args, cfg)
    else:
        b.check_sparse_context_parallel(args, cfg)


def test_consolidated_store_reads_without_memory_map(tmp_path, monkeypatch):
    """ConsolidatedStore reads each tensor with pread into memory of its own (no safetensors memory
    map, whose page faults on the 1 TB release end in SIGBUS under memory pressure): every dtype the
    release stores (F8_E4M3, BF16, F32) and an empty tensor read back exactly as safetensors writes
    them, from several threads at once, and the result does not alias the file."""
    from concurrent.futures import ThreadPoolExecutor

    from safetensors.torch import save_file

    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    g = torch.Generator().manual_seed(0)
    tensors = {
        "a.weight": torch.randn(256, 128, generator=g).to(torch.float8_e4m3fn),
        "a.qscale_weight": torch.rand(2, 1, generator=g) + 0.5,
        "b.weight": torch.randn(3, 5, generator=g).to(torch.bfloat16),
        "c": torch.zeros(0, 4),
    }
    save_file(tensors, str(tmp_path / "consolidated-00001-of-00001.safetensors"))
    (tmp_path / "consolidated.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in tensors}})
    )
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral_large4"}))
    store = conv.ConsolidatedStore(str(tmp_path))

    def no_memory_map(*a, **k):
        raise AssertionError("read_raw went through safetensors.safe_open (a memory map)")

    import safetensors

    monkeypatch.setattr(safetensors, "safe_open", no_memory_map)
    monkeypatch.setattr("safetensors.torch.safe_open", no_memory_map, raising=False)
    assert store.stored_dtype("a.weight") == "F8_E4M3" and conv._stored_is_fp8(store, "a.weight")
    assert not conv._stored_is_fp8(store, "b.weight")
    with ThreadPoolExecutor(4) as pool:
        got = dict(zip(tensors, pool.map(store.read_raw, tensors)))
    for k, want in tensors.items():
        assert got[k].dtype == want.dtype and got[k].shape == want.shape, k
        assert torch.equal(got[k].view(torch.uint8), want.view(torch.uint8)), k
    got["b.weight"].zero_()  # its own memory: writing it changes neither the file nor a later read
    assert torch.equal(store.get("b.weight", torch.float32), tensors["b.weight"].float())
    want = tensors["a.weight"].float() * tensors["a.qscale_weight"].repeat_interleave(128, 0)
    assert torch.equal(conv.read_weight(store, "a.weight", torch.float32, set()), want)
    with pytest.raises(KeyError):
        store.get("missing", torch.float32)


def test_parallel_torch_dist_writes_sets_thread_count_and_restores():
    """Inside parallel_torch_dist_writes, the strategy save_checkpoint builds writes several files at
    once (thread_count SAVE_WRITER_THREADS unless the caller sets it); the class is restored after."""
    # a Megatron import error fails, as in this file's fixtures
    from megatron.training import checkpointing

    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    original = checkpointing.TorchDistSaveShardedStrategy
    with conv.parallel_torch_dist_writes():
        assert checkpointing.TorchDistSaveShardedStrategy().thread_count == conv.SAVE_WRITER_THREADS
        assert checkpointing.TorchDistSaveShardedStrategy(thread_count=2).thread_count == 2
        # Megatron's later `save_strategy.thread_count = 1` (sync save) does not lower the count
        strategy = checkpointing.TorchDistSaveShardedStrategy()
        strategy.thread_count = 1
        assert strategy.thread_count == conv.SAVE_WRITER_THREADS
    assert checkpointing.TorchDistSaveShardedStrategy is original
    with pytest.raises(RuntimeError, match="save failed"):
        with conv.parallel_torch_dist_writes(3):
            raise RuntimeError("save failed")
    assert checkpointing.TorchDistSaveShardedStrategy is original


def test_normalize_layer_list_warns_when_it_cuts(caplog, monkeypatch):
    """A per-layer list longer than num_layers is cut (a depth-reduced run) with one warning per
    list, length and depth in a process; a list of the right length is silent."""
    import logging

    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_layout as layout,
    )

    normalize_layer_list = layout.normalize_layer_list
    monkeypatch.setattr(layout, "_CUT_WARNED", set())
    with caplog.at_level(logging.WARNING):
        assert normalize_layer_list([1, 0, 1, 0, 1], 4, "x_cut") == [1, 0, 1, 0]
    assert any("x_cut has 5 entries" in r.getMessage() and "last 1" in r.getMessage() for r in caplog.records)
    caplog.clear()
    with caplog.at_level(logging.WARNING):  # the same cut again (another stage): not repeated
        assert normalize_layer_list([1, 0, 1, 0, 1], 4, "x_cut") == [1, 0, 1, 0]
    assert not caplog.records
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert normalize_layer_list([1, 0], 2, "x") == [1, 0]
    assert not caplog.records


@pytest.mark.parametrize(
    "method,num,ok",
    [
        ("uniform", 2, True),
        ("block", 1, True),
        ("uniform", 0, False),
        ("uniform", -1, False),
        ("block", -1, False),
        ("block", None, False),
        ("block", True, False),
        ("block", 1.5, False),
        ("none", 2, False),
    ],
)
def test_check_recompute_refuses_counts_that_run_nothing(method, num, ok):
    """recompute_num_layers must be an int >= 1: a negative count would make uniform chunks an
    empty range (no layer runs) and turn block recompute off."""
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_block import (
        check_recompute,
    )

    cfg = SimpleNamespace(recompute_granularity="full", recompute_method=method, recompute_num_layers=num)
    if ok:
        check_recompute(cfg)
    else:
        with pytest.raises(ValueError, match="recompute"):
            check_recompute(cfg)
    check_recompute(
        SimpleNamespace(recompute_granularity=None, recompute_method=None, recompute_num_layers=-1)
    )


def test_te_gemm_workspace_warns_for_te_grouped_gemm_and_still_enlarges(monkeypatch):
    """moe_grouped_gemm without Primus-Turbo's grouped GEMM (TE's grouped GEMM, untested on ROCm
    for this model): a warning, and the workspace is still enlarged to 512 MiB."""
    from primus.backends.megatron.patches.te_patches import (
        hipblaslt_workspace_patches as base,
    )

    m = mistral_large4_args_patches
    warned = []
    monkeypatch.setattr(m, "warning_rank_0", lambda msg, *a, **k: warned.append(msg))
    monkeypatch.setattr(base, "log_rank_0", lambda *a, **k: None)
    monkeypatch.delenv(m.ENV_VAR, raising=False)
    gemm = _stub_te_gemm(monkeypatch)
    params = _ws_params(moe_grouped_gemm=True, use_turbo_grouped_gemm=False)
    from primus.core.patches.patch_registry import PatchRegistry

    patch = PatchRegistry.get("megatron.mistral_large4.te_gemm_workspace")
    assert patch.condition(_ctx("before_train", params=params))
    m.patch_mistral_large4_te_gemm_workspace(_ctx("before_train", params=params))
    assert any("TE grouped GEMM experts" in w for w in warned)
    assert gemm.get_cublas_workspace_size_bytes() == 512 * 1024 * 1024


@pytest.mark.parametrize(
    "stage,warned", [("sft", False), ("posttrain", False), ("pretrain", False), (None, False), ("dpo", True)]
)
def test_unknown_stage_warns(monkeypatch, stage, warned):
    """A stage that is neither post-training nor pretraining keeps the preset's lists, with a warning."""
    from primus.core.patches.patch_registry import PatchRegistry

    patch = PatchRegistry.get("megatron.mistral_large4.warn_unknown_stage")
    params = SimpleNamespace(model_type="mistral_large4", stage=stage, hf_path=None)
    ctx = _ctx("build_args", SimpleNamespace(), params)
    assert bool(patch.condition(ctx)) is warned
    if warned:
        seen = []
        monkeypatch.setattr(mistral_large4_args_patches, "warning_rank_0", seen.append)
        patch.handler(ctx)
        assert seen and "'dpo'" in seen[0]


@pytest.mark.parametrize("key", ["factor", "original_max_position_embeddings"])
def test_converter_refuses_a_null_yarn_parameter(key):
    """An explicit null YaRN factor / original length is refused with the converter's ValueError."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    cfg = _release_text_config()
    cfg["text_config"]["rope_parameters"][key] = None
    with pytest.raises(ValueError, match="YaRN rope parameters lack"):
        conv.derive_megatron_fields(cfg)


def test_converter_layer_of_and_yarn_truncate():
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    assert conv._layer_of("layers.12.attention.wq.weight") == 12
    assert conv._layer_of("layers.mtp.x") == -1 and conv._layer_of("norm.weight") == -1
    cfg = _release_text_config()
    cfg["text_config"]["rope_parameters"]["truncate"] = False
    with pytest.raises(ValueError, match="truncate false"):
        conv.derive_megatron_fields(cfg)


def test_save_retry_stops_on_unexpected_pos_with_a_full_disk(tmp_path, monkeypatch):
    """Torch reports a disk that filled during the write only as "unexpected pos": with the
    partial write removed, a volume without room for another full checkpoint (plus margin) stops
    the retries at once, naming the full disk; with room the write is retried."""
    import shutil
    from collections import namedtuple

    from torch.distributed.checkpoint.api import CheckpointException

    from primus.backends.megatron.checkpoint import native_convert_common as common
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as conv,
    )

    margs = SimpleNamespace(iteration=1, ckpt_format="torch_dist")
    release = tmp_path / "release"
    need = 1000
    monkeypatch.setattr(common, "checkpoint_bytes", lambda model: need)
    usage = namedtuple("usage", "total used free")
    free = {"bytes": 0}
    monkeypatch.setattr(conv.shutil, "disk_usage", lambda p: usage(0, 0, free["bytes"]))
    calls = []

    def fills_the_disk(*a, **kw):
        calls.append(1)
        release.mkdir(exist_ok=True)
        raise CheckpointException("write", {0: (RuntimeError("unexpected pos 128 vs 64"), None)})

    monkeypatch.setattr(common, "load_validate_save", fills_the_disk)
    save = lambda: conv._save_with_retry(object(), {}, set(), None, margs, str(tmp_path), lambda *a: None)

    free["bytes"] = need  # below need x RETRY_SPACE_MARGIN: the disk filled up
    with pytest.raises(RuntimeError, match="most likely the disk filled up"):
        save()
    assert len(calls) == 1 and not release.exists()

    calls.clear()
    free["bytes"] = int(need * conv.RETRY_SPACE_MARGIN) + 1  # room: an intermittent failure, retried
    with pytest.raises(CheckpointException):
        save()
    assert len(calls) == conv.SAVE_ATTEMPTS
    shutil.rmtree(release, ignore_errors=True)


@pytest.mark.parametrize("value", [True, 1, 2.0, "np_int", [1], {"a": 1}, "true", "1", " Yes ", "on"])
def test_precision_format_set_refuses_a_bool_or_number(value):
    """``fp8: true`` (or a number, or env-substituted true-like text) names no format: refused instead
    of switching to FP8 by truthiness; False / 0 are unset."""
    import numpy as np

    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        precision_format_set,
    )

    if value == "np_int":
        value = np.int64(1)
    with pytest.raises(ValueError, match="names no precision format"):
        precision_format_set(value)
    assert precision_format_set(np.float32(0.0)) is False
    # a numpy bool is read as a bool (as bool_flag reads it): False is unset, True names no format
    assert precision_format_set(np.False_, "fp8") is False
    with pytest.raises(ValueError, match="names no precision format"):
        precision_format_set(np.True_, "fp8")
    assert precision_format_set(False) is False and precision_format_set(0) is False
    assert precision_format_set("e4m3") is True and precision_format_set("false") is False
    assert precision_format_set(" Hybrid ") is True and precision_format_set("null") is False


@pytest.mark.parametrize("text", ["false", "none", "null", " Off ", "0", ""])
def test_precision_format_patch_sets_unset_like_text_to_none(text, monkeypatch):
    """Text the model's patches read as not set becomes None in the Megatron args and the params,
    so Megatron's ``if args.fp8:`` reads the run as BF16 too."""
    P = mistral_large4_args_patches
    monkeypatch.setattr(P, "log_rank_0", lambda *a, **k: None)
    args = SimpleNamespace(fp8=text, fp4=None)
    params = SimpleNamespace(model_type="mistral_large4", fp8=text, fp4="false")
    P.patch_mistral_large4_precision_format(_ctx("build_args", args, params))
    assert args.fp8 is None and params.fp8 is None and params.fp4 is None and args.fp4 is None


@pytest.mark.parametrize("value", ["e4m3x", "fp8", "true", "yes"])
def test_precision_format_patch_refuses_an_unknown_format(value):
    """A misspelled format name or true-like text is refused at build_args, before Megatron reads it."""
    P = mistral_large4_args_patches
    args = SimpleNamespace(fp8=value, fp4=None)
    with pytest.raises(ValueError, match="precision format"):
        P.patch_mistral_large4_precision_format(
            _ctx("build_args", args, SimpleNamespace(model_type="mistral_large4"))
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("fp8", "nvfp4"),
        ("fp8", "e2m1"),
        ("fp8", "mxfp4"),
        ("fp4", "e4m3"),
        ("fp4", "hybrid"),
        ("fp4", "nvfp4"),  # a recipe name (fp4_recipe), not an fp4 format
        ("fp4", "mxfp4"),
    ],
)
def test_precision_format_patch_refuses_another_precisions_format(key, value):
    """Each precision arg takes only its own format names: fp8: nvfp4 or fp4: e4m3 is refused."""
    P = mistral_large4_args_patches
    args = SimpleNamespace(fp8=None, fp4=None)
    setattr(args, key, value)
    with pytest.raises(ValueError, match=f"not a known {key} precision format"):
        P.patch_mistral_large4_precision_format(
            _ctx("build_args", args, SimpleNamespace(model_type="mistral_large4"))
        )


def test_precision_format_patch_keeps_a_format(monkeypatch):
    P = mistral_large4_args_patches
    monkeypatch.setattr(P, "log_rank_0", lambda *a, **k: None)
    # a known name in other case or with spaces is written back as Megatron compares it
    args = SimpleNamespace(fp8=" E4M3 ", fp4=None)
    params = SimpleNamespace(model_type="mistral_large4", fp8=" E4M3 ")
    P.patch_mistral_large4_precision_format(_ctx("build_args", args, params))
    assert args.fp8 == "e4m3" and params.fp8 == "e4m3"
    args = SimpleNamespace(fp8="hybrid", fp4=None)
    P.patch_mistral_large4_precision_format(
        _ctx("build_args", args, SimpleNamespace(model_type="mistral_large4"))
    )
    assert args.fp8 == "hybrid"


@pytest.mark.parametrize(
    "arg,param,want", [("  ", None, None), ("", "e4m3", "e4m3"), (None, " E4M3", "e4m3")]
)
def test_precision_format_patch_normalizes_each_holder(arg, param, want, monkeypatch):
    """Each holder's own value is normalized: a blank arg beside an unset param becomes None (not a
    garbage truthy format for Megatron), a blank arg beside a set param takes the param's format, so
    the Megatron args and the module params agree."""
    P = mistral_large4_args_patches
    monkeypatch.setattr(P, "log_rank_0", lambda *a, **k: None)
    args = SimpleNamespace(fp8=arg, fp4=None)
    params = SimpleNamespace(model_type="mistral_large4", fp8=param)
    P.patch_mistral_large4_precision_format(_ctx("build_args", args, params))
    assert args.fp8 == want and params.fp8 == want


def test_moe_layer_freq_warns_when_num_experts_is_unset(monkeypatch):
    """An unset num_experts builds every layer dense: one warning, not a silent dense model."""
    P = mistral_large4_args_patches
    warned = []
    monkeypatch.setattr(P, "warning_rank_0", lambda m, *a, **k: warned.append(m))
    args = SimpleNamespace(num_layers=4, num_experts=None, moe_layer_freq=None)
    params = SimpleNamespace(model_type="mistral_large4", first_k_dense_replace=1, moe_layer_freq=None)
    P.patch_mistral_large4_moe_layer_freq(_ctx("build_args", args, params))
    assert args.moe_layer_freq == [0, 0, 0, 0]
    assert len(warned) == 1 and "num_experts is unset" in warned[0]
    warned.clear()
    args = SimpleNamespace(num_layers=4, num_experts=8, moe_layer_freq=None)
    params = SimpleNamespace(model_type="mistral_large4", first_k_dense_replace=1, moe_layer_freq=None)
    P.patch_mistral_large4_moe_layer_freq(_ctx("build_args", args, params))
    assert args.moe_layer_freq == [0, 1, 1, 1] and warned == []
    # 0 and an env-substituted "0" are no experts: the same warning, not the dense-prefix one
    for zero in (0, "0"):
        warned.clear()
        args = SimpleNamespace(num_layers=4, num_experts=zero, moe_layer_freq=None)
        params = SimpleNamespace(model_type="mistral_large4", first_k_dense_replace=1, moe_layer_freq=None)
        P.patch_mistral_large4_moe_layer_freq(_ctx("build_args", args, params))
        assert args.moe_layer_freq == [0, 0, 0, 0]
        assert len(warned) == 1 and "num_experts is 0" in warned[0], warned


def test_save_layout_patch_condition(monkeypatch):
    """Selected only for this model, with a recorded layout and a save directory."""
    P = mistral_large4_args_patches
    from primus.core.patches.patch_registry import PatchRegistry

    patch = PatchRegistry.get("megatron.mistral_large4.save_layout_config")
    assert patch.phase == "before_train"
    monkeypatch.setattr(P, "_RUN_LAYOUT", {"cfg_file": "/x/config.json", "num_layers": 4})
    ctx = lambda **kw: _ctx("before_train", params=SimpleNamespace(**kw))  # noqa: E731
    assert patch.condition(ctx(model_type="mistral_large4", save="/s"))
    assert not patch.condition(ctx(model_type="mistral_large4", save=None))
    assert not patch.condition(ctx(model_type="deepseek_v3", save="/s"))
    monkeypatch.setattr(P, "_RUN_LAYOUT", {"cfg_file": None, "num_layers": None})
    assert not patch.condition(ctx(model_type="mistral_large4", save="/s"))


def test_cut_layout_config_refuses_zero_and_cuts_literals_and_top_level_depth():
    """A cut to 0 layers is refused (no reader accepts it); a list literal string is cut like a
    list; a top-level num_hidden_layers beside text_config follows the cut."""
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        cut_layout_config,
        num_hidden_layers,
    )

    cfg = {"num_hidden_layers": 4, "no_rope_layers": "[1,0,1,0]", "indexer_types": ["full"] * 4}
    for bad in (0, -1, "x", 2.5):
        # one message, which never suggests 0 is accepted
        with pytest.raises(ValueError, match="must be a whole number > 0"):
            cut_layout_config(cfg, bad)
    with pytest.raises(ValueError, match="^no_rope_layers: expected a per-layer list"):
        cut_layout_config(dict(cfg, no_rope_layers="5"), 2)
    for key, bad in (("kv_source_layers", "[0,1,1,"), ("layer_types", "abc")):
        # a malformed or non-literal string: a ValueError naming the key, as normalize_layer_list's
        with pytest.raises(ValueError, match=f"^{key}: .* is not a list literal"):
            cut_layout_config(dict(cfg, **{key: bad}), 2)
    out = cut_layout_config(cfg, 2)
    assert out["no_rope_layers"] == [1, 0] and out["indexer_types"] == ["full", "full"]
    assert num_hidden_layers(out) == 2
    nested = {"num_hidden_layers": 4, "text_config": {"num_hidden_layers": 4, "no_rope_layers": [1, 1, 1, 0]}}
    out = cut_layout_config(nested, 3)
    assert out["num_hidden_layers"] == 3 and out["text_config"]["num_hidden_layers"] == 3
    assert out["text_config"]["no_rope_layers"] == [1, 1, 1]
    assert nested["text_config"]["num_hidden_layers"] == 4  # a copy
    # a cut below the dense prefix with routed experts: refused (no reader takes that copy)
    moe = {"num_hidden_layers": 4, "first_k_dense_replace": 3, "n_routed_experts": 8}
    with pytest.raises(ValueError, match="first_k_dense_replace 3 > num_layers 2"):
        cut_layout_config(moe, 2)
    assert num_hidden_layers(cut_layout_config(moe, 3)) == 3


def test_fp4_refusal_hint_does_not_suggest_the_refused_value():
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        precision_format_set,
    )

    with pytest.raises(ValueError) as e:
        precision_format_set("e4m3", "fp4")
    assert "leave fp4 unset" in str(e.value) and "such as 'e4m3'" not in str(e.value)
    with pytest.raises(ValueError, match="such as 'e4m3'"):
        precision_format_set("e4m3x", "fp8")


def test_whole_number_takes_ascii_digits_only():
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        whole_number,
    )

    assert whole_number("3") == 3 and whole_number(" 3.0 ") == 3
    assert whole_number("\u0663") is None  # ARABIC-INDIC DIGIT THREE


def test_whole_number_takes_numpy_floats_of_any_width():
    import numpy as np

    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        whole_number,
    )

    for t in (np.float16, np.float32, np.float64):
        assert whole_number(t(3.0)) == 3 and whole_number(t(2.5)) is None
    assert whole_number(np.int64(3)) == 3 and whole_number(np.True_) is None


def test_moe_layer_freq_list_warns_when_every_layer_is_dense(caplog):
    import logging

    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_layout as layout,
    )

    layout._ALL_DENSE_WARNED.discard((3, 3))
    with caplog.at_level(logging.WARNING, logger=layout.__name__):
        assert layout.moe_layer_freq_list(3, 3, 8) == [0, 0, 0]
        assert layout.moe_layer_freq_list(3, 3, 8) == [0, 0, 0]
    assert sum("every layer is dense" in r.getMessage() for r in caplog.records) == 1


def test_is_mistral_large4_run_is_the_one_predicate_of_both_patches():
    """The model_type string or the builder's RUN_MARK (model_type is an enum after get_model);
    the save-layout and the PP wire-shape patches use this one predicate."""
    assert is_mistral_large4_run(SimpleNamespace(model_type="mistral_large4"))
    assert is_mistral_large4_run(SimpleNamespace(model_type=object(), **{RUN_MARK: True}))
    assert not is_mistral_large4_run(SimpleNamespace(model_type="gpt"))
    assert not is_mistral_large4_run(SimpleNamespace())
    assert mistral_large4_args_patches.is_mistral_large4_run is is_mistral_large4_run
    assert mistral_large4_pp_shape_patches.is_mistral_large4_run is is_mistral_large4_run


def test_saves_checkpoint_never_raises_in_a_condition(monkeypatch):
    """_saves_checkpoint is read in patch conditions: a malformed save_interval counts as saving
    (with a warning), it does not raise."""
    m = mistral_large4_args_patches
    warned = []
    monkeypatch.setattr(m, "warning_rank_0", warned.append)
    monkeypatch.setattr(m, "_SAVE_INTERVAL_WARNED", set())
    args = SimpleNamespace(save="/ckpt", save_interval="x", disable_last_saving=True)
    assert m._saves_checkpoint(args) is True
    assert m._saves_checkpoint(args) is True  # read again by another condition: no second warning
    assert len(warned) == 1 and "save_interval" in warned[0]
    for unhashable in ([1], {"a": 1}):  # a YAML list / mapping: a warning, never a TypeError
        assert m._saves_checkpoint(SimpleNamespace(save="/ckpt", save_interval=unhashable)) is True
    assert len(warned) == 3
    assert (
        m._saves_checkpoint(SimpleNamespace(save="/ckpt", save_interval="0", disable_last_saving=True))
        is False
    )


def test_builder_names_passed_config_fields_it_does_not_keep():
    """A passed generic config whose fields differ from the args-built config: the differing
    fields (apart from the ones this model sets itself) are named, not dropped silently."""
    import dataclasses as dc

    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    @dc.dataclass
    class Generic:
        hidden_size: int = 64
        rope_type: str = "rope"
        multi_latent_attention: bool = False
        seq_length: int = 8

    rebuilt = SimpleNamespace(hidden_size=64, rope_type="yarn", multi_latent_attention=True, seq_length=8)
    assert b._config_field_differences(Generic(), rebuilt) == []
    assert b._config_field_differences(Generic(hidden_size=32), rebuilt) == ["hidden_size"]
    assert b._config_field_differences(object(), rebuilt) == []


def test_softcap_refuses_a_cap_that_is_not_positive():
    """softcap bounds the logits by |cap|: 0, a negative cap, inf and nan are refused."""
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_model import (
        softcap,
    )

    x = torch.tensor([1.0, 100.0])
    assert torch.allclose(softcap(x, 30.0), 30.0 * torch.tanh(x / 30.0))
    assert softcap(x, None) is x
    for bad in (0.0, -30.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="finite number > 0"):
            softcap(x, bad)


def test_builder_refuses_meta_device_init(monkeypatch):
    """init_model_with_meta_device would leave the non-persistent YaRN table uninitialised after
    to_empty(): refused before anything is built."""
    import sys
    import types

    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    training = types.ModuleType("megatron.training")
    training.print_rank_0 = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "megatron.training", training)
    monkeypatch.setattr(b, "check_position_layout", lambda args: None)
    args = SimpleNamespace(spec=None, init_model_with_meta_device=True)
    with pytest.raises(NotImplementedError, match="init_model_with_meta_device"):
        b.mistral_large4_builder(args, True, True)


@pytest.mark.parametrize("passed", ["none", "generic"])
def test_builder_rebuilds_the_config_from_args_and_names_dropped_fields(monkeypatch, passed):
    """The rebuild branch: without a config (the training loop's path) or with a generic one, the
    builder builds this model's config from args. A passed generic config's differing fields are
    named in one warning; fresh init-method callables are not a difference."""
    import dataclasses as dc
    import sys
    import types

    from primus.backends.megatron.core.models.mistral_large4 import (
        mistral_large4_builders as b,
    )

    printed = []
    training = types.ModuleType("megatron.training")
    training.print_rank_0 = lambda m, *a, **k: printed.append(m)
    monkeypatch.setitem(sys.modules, "megatron.training", training)
    built = b.MistralLarge4TransformerConfig.__new__(b.MistralLarge4TransformerConfig)
    built.no_rope_layers, built.indexer_types, built.kv_source_layers = [1], ["full"], [0]
    built.hidden_size, built.init_method = 64, (lambda w: None)
    from_args = []
    monkeypatch.setattr(b, "mistral_large4_config_from_args", lambda args: from_args.append(args) or built)
    seen = []
    model = torch.nn.Module()
    monkeypatch.setattr(b, "build_mistral_large4_model", lambda config, **k: seen.append(config) or model)
    for name in ("check_sparse_context_parallel", "check_indexer_source", "check_stage_starts"):
        monkeypatch.setattr(b, name, lambda args, config, sparse=None: None)
    args = SimpleNamespace(
        padded_vocab_size=8,
        max_position_embeddings=8,
        untie_embeddings_and_output_weights=True,
        spec=None,
        seq_length=8,
    )

    @dc.dataclass
    class Generic:
        hidden_size: int = 32  # differs: named
        init_method: object = dc.field(default_factory=lambda: (lambda w: None))  # a fresh callable

    config = None if passed == "none" else Generic()
    assert b.mistral_large4_builder(args, True, True, config=config) is model
    assert from_args == [args] and seen == [built]
    warnings_ = [m for m in printed if "WARNING" in m]
    if passed == "none":
        assert warnings_ == [] and not any("rebuilding" in m for m in printed)
    else:
        assert any("rebuilding Generic as MistralLarge4TransformerConfig" in m for m in printed)
        assert len(warnings_) == 1 and "hidden_size" in warnings_[0] and "init_method" not in warnings_[0]


# ---- publish-stage review fixes ---------------------------------------------------------------


def test_moe_layer_freq_list_refuses_dense_prefix_over_zero_layers():
    """pub-bd6e468f7d: num_layers 0 with first_k_dense_replace 1 and experts is refused, as for any
    first_k > num_layers; first_k 0 with no layers builds nothing."""
    with pytest.raises(ValueError, match="first_k_dense_replace 1 > num_layers 0"):
        moe_layer_freq_list(1, 0, 128)
    assert moe_layer_freq_list(0, 0, 128) == []


def test_precision_format_set_defaults_to_fp8_formats():
    """pub-f640123eb9: without kind, an FP4 name is not an fp8 format."""
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        precision_format_set,
    )

    with pytest.raises(ValueError):
        precision_format_set("e2m1")
    assert precision_format_set("e2m1", "fp4") is True
    assert precision_format_set("e2m1", None) is True


def test_cut_layout_config_checks_the_lists_it_writes():
    """pub-abf8ef9938: a list shorter than num_layers is refused by the readers' check."""
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
        cut_layout_config,
    )

    with pytest.raises(ValueError):
        cut_layout_config({"num_hidden_layers": 4, "no_rope_layers": [1, 0], "n_routed_experts": 8}, 4)


@pytest.mark.parametrize("cap", [True, "30", float("nan"), 0, -1.0])
def test_softcap_refuses_a_cap_that_is_not_a_positive_real(cap):
    """pub-4a4c1d4a3e / pub-8a6c82a14c: a bool or a string cap raises ValueError too."""
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_model import (
        softcap,
    )

    with pytest.raises(ValueError, match="cap must be"):
        softcap(torch.ones(2), cap)
    assert torch.allclose(softcap(torch.ones(2), 30), 30 * torch.tanh(torch.ones(2) / 30))


@pytest.mark.parametrize(
    "key,value",
    [
        ("overlap_moe_expert_parallel_comm", True),
        ("cuda_graph_impl", "local"),
        ("fine_grained_activation_offloading", True),
    ],
)
def test_block_refuses_features_its_layer_loop_bypasses(key, value):
    """pub-fd4d563b81: EP A2A overlap, CUDA graphs and fine-grained offloading are refused at build."""
    from primus.backends.megatron.core.models.mistral_large4.mistral_large4_block import (
        check_unsupported_features,
    )

    check_unsupported_features(SimpleNamespace(cuda_graph_impl="none"))  # defaults: accepted
    with pytest.raises(NotImplementedError, match=key):
        check_unsupported_features(SimpleNamespace(**{key: value}))


def test_converter_reads_hf_booleans_strictly():
    """pub-01b3d3952f: the converter parses config.json booleans with bool_flag, so the text
    'false' means false for every key, and a typo is refused."""
    from primus.backends.megatron.checkpoint import (
        native_loader_mistral_large4_text as loader,
    )

    loader._check_routing({"norm_topk_prob": "true", "use_expert_bias": "false"})
    with pytest.raises(ValueError, match="norm_topk_prob"):
        loader._check_routing({"norm_topk_prob": "false"})
    with pytest.raises(ValueError, match="use_expert_bias"):
        loader._check_routing({"use_expert_bias": "true"})
    with pytest.raises(ValueError, match="not a boolean"):
        loader._check_routing({"norm_topk_prob": "ture"})


def test_pp_kv_lora_rank_comes_from_the_config_and_a_disagreement_is_refused():
    """The receiver's carrier rows use the config's kv_lora_rank, the one the decoder block packs
    from (review on #1440: args first could size the P2P buffer from Megatron's default 32 while
    the sender packs 512); a config and args that disagree raise instead of hanging the stages."""
    from primus.backends.megatron.patches import mistral_large4_pp_shape_patches as m

    assert m._live_kv_lora_rank(7, config=SimpleNamespace(kv_lora_rank=512), args=SimpleNamespace()) == 512
    assert m._live_kv_lora_rank(7, config=None, args=SimpleNamespace(kv_lora_rank=256)) == 256
    assert m._live_kv_lora_rank(7, config=None, args=None) == 7
    assert (
        m._live_kv_lora_rank(
            7, config=SimpleNamespace(kv_lora_rank=512), args=SimpleNamespace(kv_lora_rank=512)
        )
        == 512
    )
    with pytest.raises(ValueError, match="kv_lora_rank is 512 in the model config but 32"):
        m._live_kv_lora_rank(
            7, config=SimpleNamespace(kv_lora_rank=512), args=SimpleNamespace(kv_lora_rank=32)
        )


@pytest.mark.parametrize("value", ["0", "-1"])
def test_te_gemm_workspace_a_value_at_or_below_zero_turns_the_resize_off(value, monkeypatch):
    """PRIMUS_TE_GEMM_WORKSPACE_MIB <= 0 turns this model's resize off as well (review on #1440: it re-applied
    512 MiB even with the base patch left out), so a user can always keep TE's workspace as it is."""
    m = mistral_large4_args_patches
    monkeypatch.setattr(m, "warning_rank_0", lambda *a, **k: None)
    monkeypatch.setattr(m, "log_rank_0", lambda *a, **k: None)
    monkeypatch.setenv(m.ENV_VAR, value)
    gemm = _stub_te_gemm(monkeypatch)
    m.patch_mistral_large4_te_gemm_workspace(_ctx("before_train", params=_ws_params(moe_grouped_gemm=False)))
    assert gemm.get_cublas_workspace_size_bytes() == 64 * 1024 * 1024


def test_layout_copy_is_kept_per_iteration_and_the_loaded_iteration_reads_its_own(tmp_path, monkeypatch):
    """Review on #1440: the copy was written once per save directory, so a later save with another layout
    replaced it and an older iteration (a rollback, ckpt_step) read a layout that did not match its weights.
    Each save now also writes the copy inside the iteration it saved, and a run reads the copy of the
    iteration it loads (ckpt_step, else the tracker's) before the directory's."""
    import json

    from primus.backends.megatron.patches import mistral_large4_args_patches as P

    save = tmp_path / "save"
    monkeypatch.setattr(P, "log_rank_0", lambda *a, **k: None)
    monkeypatch.setattr(P, "warning_rank_0", lambda *a, **k: None)
    layouts = {
        5: {"text_config": {"num_hidden_layers": 2, "tag": "A"}},
        10: {"text_config": {"num_hidden_layers": 4, "tag": "B"}},
    }
    for it, cfg in layouts.items():
        (save / f"iter_{it:07d}").mkdir(parents=True)
        (save / "latest_checkpointed_iteration.txt").write_text(str(it))
        monkeypatch.setitem(P._RUN_LAYOUT, "cfg_file", str(tmp_path / f"cfg{it}.json"))
        monkeypatch.setitem(P._RUN_LAYOUT, "num_layers", cfg["text_config"]["num_hidden_layers"])
        monkeypatch.setitem(P._RUN_LAYOUT, "cfg", cfg)
        P._write_layout_beside_save(str(save))
    read = lambda d: json.loads((d / "mistral_large4_config.json").read_text())["text_config"]["tag"]
    assert read(save) == "B" and read(save / "iter_0000010") == "B" and read(save / "iter_0000005") == "A"
    params = SimpleNamespace(model_type="mistral_large4", stage="sft", hf_path="org/hub-id", load=str(save))
    ctx = _ctx("build_args", SimpleNamespace(num_layers=4), params)
    assert P._layout_config_file(ctx) == str(save / "iter_0000010" / "mistral_large4_config.json")
    params.ckpt_step = 5
    ctx = _ctx("build_args", SimpleNamespace(num_layers=2), params)
    assert P._layout_config_file(ctx) == str(save / "iter_0000005" / "mistral_large4_config.json")
    (save / "mistral_large4_config.json").unlink()  # the directory's copy gone: the iteration's still counts
    assert P._loaded_checkpoint_without_copy(ctx) is None
