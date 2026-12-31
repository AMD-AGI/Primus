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
import os
from pathlib import Path
from types import SimpleNamespace

import yaml
from specforge.config import load_config

from primus.backends.specforge.argument_builder import build_capture_argv, build_specforge_argv
from primus.backends.specforge.online_launch import build_online_overrides, build_role_argv, online_settings

from primus.core.config.yaml_loader import parse_yaml

os.environ.update(
    CAPTURE_DATA_PATH="/tmp/smoke.jsonl", TRAIN_DATA_PATH="/tmp/smoke.jsonl",
    HIDDEN_STATES_PATH="/tmp/hidden", OUTPUT_DIR="/tmp/output", RUN_ID="smoke",
    RUN_ROOT="/tmp/run", CONSUMER_STATE_DIR="/tmp/state",
)
os.environ.pop("SPECFORGE_CONFIG", None)

def recipe(mode):
    path = Path("/opt/primus/examples/specforge/configs") / f"qwen3.5-4b-dflash-{mode}.yaml"
    return parse_yaml(str(path))["modules"]["pre_trainer"]["overrides"]

capture = recipe("offline-capture")["specforge_capture"]
argv = build_capture_argv(SimpleNamespace(specforge_capture=capture))
assert argv[argv.index("--draft") + 1] == capture["draft"]
assert "--strategy" not in argv and "--draft-model-config" not in argv
for mode in ("offline", "online"):
    config = recipe(mode)
    path = config["specforge_config"]
    assert yaml.safe_load(Path(path).read_text())["draft"] == capture["draft"]
    overrides = config["specforge_overrides"]
    params = SimpleNamespace(
        specforge_root=str(Path.cwd()), specforge_config=path, specforge_overrides=overrides,
        specforge_online=dict(run_id="smoke", run_root="/tmp/run", consumer_state_dir="/tmp/state"),
    )
    if mode == "online":
        settings = online_settings(params, env={})
        assert settings["capture_method"] == "dflash" and settings["capture_layer_ids"]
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
