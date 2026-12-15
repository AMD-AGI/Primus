#!/bin/bash
# Build-time and post-build smoke checks (no GPU required).
set -euo pipefail

python - <<'PY'
from primus.backends.specforge.capture_plugin import capture_plugin_issues

issues = capture_plugin_issues()
if issues:
    raise SystemExit("Capture plugin checks failed:\n" + "\n".join(issues))
PY
(
cd "${SPECFORGE_ROOT:-/workspace/SpecForge}"
command -v mooncake_master >/dev/null
python scripts/prepare_hidden_states.py --help >/dev/null
python - <<'PY'
from pathlib import Path
from types import SimpleNamespace

import yaml
from specforge.config import load_config

from primus.backends.specforge.argument_builder import build_specforge_argv
from primus.backends.specforge.online_launch import build_online_overrides, build_role_argv, online_settings

def recipe(mode):
    path = Path("/opt/primus/examples/specforge/configs") / f"qwen3.5-4b-dflash-{mode}.yaml"
    return yaml.safe_load(path.read_text())["modules"]["pre_trainer"]["overrides"]

capture = recipe("offline-capture")["specforge_capture"]
for mode in ("offline", "online"):
    config = recipe(mode)
    path = config["specforge_config"].split(":", 1)[1].rstrip("}")
    assert yaml.safe_load(Path(path).read_text())["draft"] == capture["draft"]
    overrides = config["specforge_overrides"]
    for key, value in overrides.items():
        if isinstance(value, str) and value.startswith("${"):
            overrides[key] = value[2:-1].partition(":")[2] or "/tmp/smoke"
    params = SimpleNamespace(
        specforge_root=str(Path.cwd()), specforge_config=path, specforge_overrides=overrides,
        specforge_online=dict(run_id="smoke", run_root="/tmp/run", consumer_state_dir="/tmp/state"),
    )
    if mode == "online":
        settings = online_settings(params, env={})
        assert settings["capture_layer_ids"] == (1, 8, 15, 22, 29)
        extra = build_online_overrides("127.0.0.1", settings)
        commands = [build_role_argv(params, role, extra) for role in ("producer", "consumer")]
    else:
        commands = [build_specforge_argv(params)]
    for command in commands:
        cfg = load_config(path, [arg for arg in command if "=" in arg])
        assert cfg.training.runtime == "fsdp" and not cfg.model.use_liger_kernel
        print("Validated", mode, command[4:6])
PY
)
python - <<'PY'
import tempfile
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

with tempfile.TemporaryDirectory() as tmp:
    writer = SummaryWriter(log_dir=tmp)
    writer.add_scalar("smoke/ok", 1.0, 0)
    writer.flush()
    writer.close()
    events = list(Path(tmp).rglob("events.out.tfevents.*"))
    if not events:
        raise SystemExit("SummaryWriter did not write an event file")
PY

primus-cli --help >/dev/null
specforge --help >/dev/null
python -m primus.backends.specforge.offline_capture --help >/dev/null

python - <<'PY'
import pathlib

import primus
import sglang
import torch

print("torch", torch.__version__)
print("sglang", sglang.__version__)
print("primus", getattr(primus, "__version__", "?"), pathlib.Path(primus.__file__).parent)

version = torch.__version__.lower()
hip = getattr(torch.version, "hip", None)
if hip:
    print("hip", hip)
elif "git" in version or "+rocm" in version:
    # Editable ROCm builds in the SGLang image may omit +rocm in __version__.
    print("torch appears to be the SGLang ROCm build")
elif "+cu" in version:
    raise SystemExit(
        "Detected a CUDA torch wheel; the base ROCm stack may have been clobbered"
    )
else:
    raise SystemExit(
        "Unexpected torch build; expected HIP metadata or the SGLang ROCm git build"
    )
PY

echo "Smoke checks passed."
