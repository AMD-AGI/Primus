# Copyright (c) 2026, Advanced Micro Devices, Inc.
# See LICENSE for license information.

"""Launch one local SGLang and Mooncake pair per upstream offline client."""

from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Mapping

from primus.backends.specforge.capture_plugin import (
    capture_server_env,
    require_capture_plugin,
)

LOCAL_BUFFER_BYTES = 256 << 20
MIN_SEGMENT_BYTES = 1 << 30


def server_devices(env: Mapping[str, str], tp_size: int) -> str:
    """Select this local TP group's devices within the allocation's ROCr mask."""
    local_world = int(env.get("LOCAL_WORLD_SIZE", "1"))
    local_rank = int(env.get("LOCAL_RANK", "0"))
    device_count = local_world * tp_size
    visible = env.get("CUDA_VISIBLE_DEVICES") or env.get("HIP_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else [str(i) for i in range(device_count)]
    if len(devices) < device_count:
        raise ValueError("not enough visible devices for offline capture workers")
    start = local_rank * tp_size
    return ",".join(devices[start : start + tp_size])


def capture_server_argv(args, layers, method: str, port: int) -> list[str]:
    """Translate the existing preparation flags to a standalone plugin server."""
    from specforge.config import SGLANG_CAPTURE_CONTEXT_HEADROOM

    argv = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model-path",
        args.target_model_path,
        "--tp-size",
        str(args.tp_size),
        "--skip-tokenizer-init",
        "--chunked-prefill-size",
        "-1",
        "--speculative-algorithm",
        method.upper(),
        "--enable-return-aux-hidden-states",
        "--return-aux-hidden-state-layer-ids",
        *map(str, layers),
        "--return-hidden-states-mode",
        "full",
        "--disable-decode-cuda-graph",
        "--disable-prefill-cuda-graph",
        "--attention-backend",
        args.sglang_attention_backend,
        "--mem-fraction-static",
        str(args.sglang_mem_fraction_static),
        "--context-length",
        str(args.sglang_context_length or args.max_length + SGLANG_CAPTURE_CONTEXT_HEADROOM),
        "--ep-size",
        str(args.sglang_ep_size),
    ]
    for name in (
        "trust_remote_code",
        "sglang_disable_radix_cache",
        "sglang_enable_nccl_nvls",
        "sglang_enable_symm_mem",
        "sglang_enable_torch_compile",
        "sglang_enable_dp_attention",
        "sglang_enable_dp_lm_head",
    ):
        if getattr(args, name, False):
            argv.append("--" + name.removeprefix("sglang_").replace("_", "-"))
    return argv


@contextmanager
def local_capture_server(args, hidden_size, layers):
    from primus.backends.specforge.online_launch import (
        mooncake_env,
        mooncake_master_argv,
    )
    from primus.backends.specforge.online_supervisor import (
        _kill_group,
        _popen,
        _specforge_child_env,
        _wait_mooncake,
        _wait_sglang,
    )

    devices = server_devices(os.environ, args.tp_size)
    run_id = uuid.uuid4().hex
    log_root = Path(args.output_path) / ".primus-plugin" / run_id
    log_root.mkdir(parents=True)
    # All rows of a request batch must fit before its deferred response returns.
    # Use four bytes per element as an upper bound for the model's float dtype.
    batch_bytes = args.batch_size * args.max_length * hidden_size * (len(layers) + 1) * 4
    segment_bytes = max(MIN_SEGMENT_BYTES, batch_bytes + LOCAL_BUFFER_BYTES)
    with ExitStack() as stack:
        # Allocate distinct ports; release just before starting each service.
        # A competing bind in that short interval surfaces as a startup failure.
        sockets = []
        for _ in range(4):
            sock = stack.enter_context(socket.socket())
            sock.bind(("127.0.0.1", 0))
            sockets.append(sock)
        ports = [sock.getsockname()[1] for sock in sockets]
        settings = dict(
            mooncake_rpc_port=ports[0],
            mooncake_http_port=ports[1],
            mooncake_metrics_port=ports[2],
            mooncake_lease_ttl_ms=500,
            mooncake_protocol="tcp",
            server_port=ports[3],
            start_timeout_s=900,
        )
        env = _specforge_child_env(mooncake_env("127.0.0.1", settings, "127.0.0.1"), devices)
        # The server owns its rendezvous. Inheriting torchrun's agent-store
        # flag makes Torch wait for an agent at the server's fresh TCP port.
        for key in tuple(env):
            if key.startswith("TORCHELASTIC_") or key in {
                "LOCAL_WORLD_SIZE",
                "ROLE_WORLD_SIZE",
                "GROUP_WORLD_SIZE",
            }:
                env.pop(key)
        env.update(
            MOONCAKE_GLOBAL_SEGMENT_SIZE=str(segment_bytes),
            MOONCAKE_LOCAL_BUFFER_SIZE=str(LOCAL_BUFFER_BYTES),
        )
        for sock in sockets[:3]:
            sock.close()
        master_log = log_root / "mooncake.log"
        master = _popen(mooncake_master_argv(settings), env, master_log)
        stack.callback(_kill_group, master)
        _wait_mooncake("127.0.0.1", settings, master, master_log)
        sockets[3].close()
        server_log = log_root / "sglang.log"
        server_env = capture_server_env(env)
        # Offline readers consume CPU tensors over loopback TCP; use host puts.
        server_env["SGLANG_SPEC_CAPTURE_GPU_PUT"] = "0"
        server = _popen(capture_server_argv(args, layers, "dflash", ports[3]), server_env, server_log)
        stack.callback(_kill_group, server)
        _wait_sglang("127.0.0.1", 0, settings, server, server_log)
        url = f"http://127.0.0.1:{ports[3]}"
        require_capture_plugin(url, server_log)
        yield url, mooncake_env("127.0.0.1", settings, "127.0.0.1")


def main():
    from primus.backends.specforge.online_launch import canonical_capture_features

    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument("--draft", required=True)
    parser.add_argument("--target-model-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--sglang-ep-size", type=int, default=1)
    parser.add_argument("--sglang-attention-backend", default="aiter")
    parser.add_argument("--sglang-context-length", type=int)
    parser.add_argument("--sglang-mem-fraction-static", type=float, default=0.8)
    for name in (
        "disable-radix-cache",
        "enable-nccl-nvls",
        "enable-symm-mem",
        "enable-torch-compile",
        "enable-dp-attention",
        "enable-dp-lm-head",
    ):
        parser.add_argument("--sglang-" + name, action="store_true")
    args, client_args = parser.parse_known_args()
    if any(arg.split("=")[0] in {"--server-urls", "--capture-backend"} for arg in client_args):
        parser.error("Primus owns the SGLang capture endpoint")
    layers, width = canonical_capture_features(Path(args.draft))
    script = Path(os.environ.get("SPECFORGE_ROOT") or ".") / "scripts/prepare_hidden_states.py"
    argv = [
        str(script),
        "--draft",
        args.draft,
        "--target-model-path",
        args.target_model_path,
        "--output-path",
        args.output_path,
        "--max-length",
        str(args.max_length),
        "--batch-size",
        str(args.batch_size),
        *client_args,
    ]
    if args.trust_remote_code:
        argv.append("--trust-remote-code")

    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        with local_capture_server(args, width, layers) as (url, env):
            # Let the native client finish its Mooncake teardown while the
            # server and master are still alive. Propagate any worker failure.
            subprocess.run(
                [sys.executable, *argv, "--server-urls", url],
                env={**os.environ, **env},
                check=True,
            )
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    main()
