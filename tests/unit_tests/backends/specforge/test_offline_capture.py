# Copyright (c) 2026, Advanced Micro Devices, Inc.
# See LICENSE for license information.

"""Plugin offline capture contracts without a running server or accelerator."""

import io
import signal
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import pytest

from primus.backends.specforge import capture_plugin, offline_capture
from primus.backends.specforge.argument_builder import build_capture_argv


def test_default_entrypoint_and_explicit_script_override():
    params = SimpleNamespace(specforge_capture={})
    argv = build_capture_argv(params)
    assert argv[4:6] == ["--module", "primus.backends.specforge.offline_capture"]
    params.specforge_capture["script"] = "custom_prepare.py"
    argv = build_capture_argv(params)
    assert argv[4] == "custom_prepare.py"
    assert "--module" not in argv


@pytest.mark.parametrize("rank, expected", [(0, "1,3"), (1, "5,7")])
def test_tp_groups_preserve_visible_device_mapping(rank, expected):
    env = dict(
        LOCAL_WORLD_SIZE="2",
        LOCAL_RANK=str(rank),
        CUDA_VISIBLE_DEVICES="1,3,5,7",
        ROCR_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
    )
    assert offline_capture.server_devices(env, 2) == expected


@pytest.mark.parametrize("world,tp", [(1, 2), (3, 2), (2, 0)])
def test_cross_node_or_incomplete_tp_groups_are_rejected(world, tp):
    with pytest.raises(ValueError, match="TP stays within a node"):
        build_capture_argv(SimpleNamespace(specforge_capture={"nproc_per_node": world, "tp_size": tp}))


def test_rocr_mask_is_not_reindexed_twice():
    env = dict(LOCAL_WORLD_SIZE="2", LOCAL_RANK="1", ROCR_VISIBLE_DEVICES="4,5")
    assert offline_capture.server_devices(env, 1) == "1"


def test_capture_server_flags(monkeypatch):
    config = ModuleType("specforge.config")
    config.SGLANG_CAPTURE_CONTEXT_HEADROOM = 7
    monkeypatch.setitem(sys.modules, "specforge.config", config)
    args = SimpleNamespace(
        target_model_path="model",
        tp_size=2,
        max_length=512,
        sglang_context_length=None,
        sglang_attention_backend="aiter",
        sglang_mem_fraction_static=0.6,
        sglang_ep_size=1,
        trust_remote_code=True,
        sglang_disable_radix_cache=True,
    )
    argv = offline_capture.capture_server_argv(args, [1, 8, 15], "dflash", 32100)
    assert argv[argv.index("--speculative-algorithm") + 1] == "DFLASH"
    start = argv.index("--return-aux-hidden-state-layer-ids") + 1
    assert argv[start : start + 3] == ["1", "8", "15"]
    assert argv[argv.index("--context-length") + 1] == "519"
    assert "--disable-radix-cache" in argv
    assert "--disable-decode-cuda-graph" in argv and "--disable-prefill-cuda-graph" in argv
    assert "--disable-cuda-graph" not in argv
    assert not any(arg.startswith("--spec-capture") for arg in argv)


def test_one_cpu_client_per_server():
    argv = build_capture_argv(SimpleNamespace(specforge_capture={"nproc_per_node": 8, "tp_size": 2}))
    assert argv[argv.index("--nproc_per_node") + 1] == "4"


@pytest.mark.parametrize("termination", [False, True])
def test_native_client_and_cleanup(monkeypatch, tmp_path, termination):
    preset = tmp_path / "draft.yaml"
    monkeypatch.setenv("SPECFORGE_ROOT", str(tmp_path))
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/prepare_hidden_states.py").touch()
    preset.write_text(
        "architectures: [Eagle3DraftModel]\nspec_config: {target_features: {hidden_size: 2560, target_layer_ids: [1, 8]}}"
    )
    args = [
        "capture",
        "--draft",
        preset.name,
        "--target-model-path",
        "model",
        "--data-path",
        "data",
        "--output-path",
        "out",
        "--tp-size",
        "2",
        "--sglang-disable-radix-cache",
        "--trust-remote-code",
    ]
    monkeypatch.setattr(sys, "argv", args)
    events = []

    @contextmanager
    def runtime(options, width, layers):
        assert (width, layers) == (2560, (1, 8))
        assert options.capture_method == "eagle3"
        assert options.tp_size == 2 and options.sglang_disable_radix_cache
        try:
            yield "http://localhost:1234", {"MOONCAKE_PROTOCOL": "tcp"}
        finally:
            events.append("close")

    def prepare(command, env, check):
        assert command[command.index("--draft") + 1] == str(preset.resolve())
        assert command[1].endswith("prepare_hidden_states.py") and check
        assert command[-2:] == ["--server-urls", "http://localhost:1234"]
        assert "--tp-size" not in command and "--sglang-disable-radix-cache" not in command
        assert "--data-path" in command and "--trust-remote-code" in command
        assert env["MOONCAKE_PROTOCOL"] == "tcp"
        if termination:
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        raise ValueError("writer failed")

    monkeypatch.setattr(offline_capture.subprocess, "run", prepare)
    monkeypatch.setattr(offline_capture, "local_capture_server", runtime)
    previous = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit if termination else ValueError):
        offline_capture.main()
    assert events == ["close"]
    assert signal.getsignal(signal.SIGTERM) == previous


@pytest.mark.parametrize("failure", ["startup", "plugin_advertisement", "client"])
def test_started_sidecars_are_stopped_on_initialization_failure(monkeypatch, tmp_path, failure):
    from primus.backends.specforge import online_supervisor

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("TORCHELASTIC_USE_AGENT_STORE", "True")
    monkeypatch.setenv("TORCHELASTIC_RUN_ID", "parent-agent")
    started, stopped = [], []

    def popen(*args):
        child_env = args[1]
        assert not any(key.startswith("TORCHELASTIC_") for key in child_env)
        assert "LOCAL_WORLD_SIZE" not in child_env
        proc = object()
        started.append(proc)
        return proc

    def wait_server(*args):
        if failure == "startup":
            raise TimeoutError("server failed")

    monkeypatch.setattr(online_supervisor, "_popen", popen)
    monkeypatch.setattr(online_supervisor, "_kill_group", stopped.append)
    monkeypatch.setattr(online_supervisor, "_wait_mooncake", lambda *args: None)
    monkeypatch.setattr(online_supervisor, "_wait_sglang", wait_server)
    monkeypatch.setattr(offline_capture, "capture_server_argv", lambda *args: ["python"])
    body = b'{"internal_states":[{"spec_capture_backend":"plugin"}]}' if failure == "client" else b"{}"
    monkeypatch.setattr(capture_plugin.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(body))
    args = SimpleNamespace(
        capture_method="dflash", output_path=str(tmp_path), tp_size=1, batch_size=1, max_length=8
    )
    error, message = {
        "startup": (TimeoutError, "server failed"),
        "plugin_advertisement": (RuntimeError, "did not enable"),
        "client": (ValueError, "client failed"),
    }[failure]
    with pytest.raises(error, match=message):
        with offline_capture.local_capture_server(args, 2, [1]):
            assert failure == "client"
            raise ValueError("client failed")
    assert len(started) == 2
    assert stopped == started[::-1]


@pytest.mark.parametrize("tp,rank,world", [(0, 0, 1), (-1, 0, 1), (1, -1, 1), (1, 2, 2), (1, 0, 0)])
def test_invalid_direct_topology(tp, rank, world):
    with pytest.raises(ValueError, match="LOCAL_RANK"):
        offline_capture.server_devices({"LOCAL_RANK": str(rank), "LOCAL_WORLD_SIZE": str(world)}, tp)


@pytest.mark.parametrize("workers", ["auto", "gpu", 4])
@pytest.mark.parametrize("tp", [None, "null"])
def test_null_tp_preserves_torchrun_count(workers, tp):
    argv = build_capture_argv(SimpleNamespace(specforge_capture={"nproc_per_node": workers, "tp_size": tp}))
    assert argv[argv.index("--nproc_per_node") + 1] == str(workers)
    assert "--tp-size" not in argv


@pytest.mark.parametrize("count,tp", [("auto", 2), ("bad", 1), (4, "bad")])
def test_invalid_count_diagnostics(count, tp):
    with pytest.raises(ValueError, match="nproc_per_node=.*tp_size="):
        build_capture_argv(SimpleNamespace(specforge_capture={"nproc_per_node": count, "tp_size": tp}))


@pytest.mark.parametrize("key", ["strategy", "draft_model_config", "sglang_page_size"])
def test_native_rejects_unknown_options_but_custom_script_owns_flags(key):
    params = SimpleNamespace(specforge_capture={key: "old"})
    with pytest.raises(ValueError, match="draft: specforge/config|Unsupported SGLang"):
        build_capture_argv(params)
    params.specforge_capture["script"] = "custom.py"
    assert "--" + key.replace("_", "-") in build_capture_argv(params)


@pytest.mark.parametrize(
    "flag",
    [
        "--server-urls=x",
        "--server-url=x",
        "--capture-backend=vllm",
        "--capture-b=vllm",
        "--sglang-page-size=16",
        "--strategy=dflash",
        "--draft-model-config=old.json",
    ],
)
def test_invalid_direct_flags_fail_before_startup(monkeypatch, flag):
    monkeypatch.setattr(
        sys, "argv", ["capture", "--draft", "x", "--target-model-path", "model", "--output-path", "out", flag]
    )
    with pytest.raises(SystemExit) as exc:
        offline_capture.main()
    assert exc.value.code == 2


def test_script_lookup(monkeypatch, tmp_path):
    monkeypatch.delenv("SPECFORGE_ROOT", raising=False)
    monkeypatch.setitem(
        sys.modules, "specforge", SimpleNamespace(__file__=str(tmp_path / "specforge/__init__.py"))
    )
    with pytest.raises(FileNotFoundError, match="SPECFORGE_ROOT"):
        offline_capture.preparation_script()
    script = tmp_path / "scripts/prepare_hidden_states.py"
    script.parent.mkdir()
    script.touch()
    assert offline_capture.preparation_script() == script.resolve()
