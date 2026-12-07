"""CPU-only behavioral tests; run on Linux: python3 FILE --repo CHECKOUT.

Copies only launcher inputs to a private LF temporary tree. No framework,
Docker daemon, dataset contents, GPU, Slurm, or repository writes are needed.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

IMAGE = "rocm/primus:v26.10@sha256:74f3095af3b6c6f0268c16e2d939a692499b00c136cd7dd94eb7847a7427cdcf"
REPO = Path(__file__).resolve().parents[2]
EXAMPLE = Path("examples/mlperf/dlrm_v4")


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="primus-launch-test-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.root = self.base / "Primus checkout"
        self.example = self.root / EXAMPLE
        self.example.mkdir(parents=True)
        (self.root / "primus").mkdir()
        (self.root / "primus-cli").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
        for src in (REPO / EXAMPLE).glob("*.sh"):
            (self.example / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        self.bin = self.base / "bin"
        self.bin.mkdir()
        self.capture = self.base / "calls.jsonl"
        self.env = {k: v for k, v in os.environ.items() if k in ("HOME", "PATH", "LANG", "LC_ALL", "TMPDIR")}
        self.env.update(PATH=str(self.bin) + os.pathsep + os.environ["PATH"], CAPTURE=str(self.capture))

    def run_bash(self, args, **extra):
        return subprocess.run(
            ["/bin/bash", *map(str, args)],
            cwd=self.root,
            env={**self.env, **extra},
            capture_output=True,
            text=True,
            timeout=20,
        )

    def install_fake(self, name, body):
        path = self.bin / name
        path.write_text("#!" + sys.executable + "\n" + body, encoding="utf-8")
        path.chmod(0o755)
        return path

    def calls(self):
        return [json.loads(line) for line in self.capture.read_text().splitlines()]

    def source_config(self, nodes, **extra):
        config = self.example / ("config_MI355X_%dx8x1.sh" % nodes)
        result = self.run_bash(["-c", 'source "$1"; env -0', "source-test", config], **extra)
        self.assertEqual(result.returncode, 0, result.stderr)
        return dict(item.split("=", 1) for item in result.stdout.split("\0") if "=" in item)

    def test_eight_node_recipe_preserves_rendezvous(self):
        env = self.source_config(8, NODE_RANK="6", MASTER_ADDR="node-zero", MASTER_PORT="32119")
        expected = dict(
            NNODES="8",
            GPUS_PER_NODE="8",
            NODE_RANK="6",
            MASTER_ADDR="node-zero",
            MASTER_PORT="32119",
            BATCH_SIZE="256",
            DENSE_LR="2e-6",
            SPARSE_LR="2e-6",
            LR_WARMUP_STEPS="24000",
            NUM_TRAIN_TS="299",
            CLEAR_CACHES="1",
            WARM_CACHE_AFTER_RUN_START="1",
            TORCH_NCCL_HIGH_PRIORITY="0",
            SEED="701",
        )
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertEqual(env.get(key), value)
        self.assertEqual(self.source_config(8, SEED="902")["SEED"], "902")

    def test_existing_system_recipe_behavior(self):
        for nodes, lr in ((1, "1e-6"), (2, "2e-6"), (4, "4e-6")):
            with self.subTest(nodes=nodes):
                env = self.source_config(nodes, NODE_RANK="1", MASTER_ADDR="node-zero")
                self.assertEqual(env["NNODES"], str(nodes))
                self.assertEqual(env["GPUS_PER_NODE"], "8")
                self.assertEqual(env["BATCH_SIZE"], "1024")
                self.assertEqual(env["DENSE_LR"], lr)
                self.assertEqual(env["SPARSE_LR"], lr)
                self.assertEqual(env["MASTER_ADDR"], "localhost" if nodes == 1 else "node-zero")
                self.assertEqual(env["NODE_RANK"], "0" if nodes == 1 else "1")
                if nodes > 1:
                    self.assertEqual(env["TORCH_NCCL_HIGH_PRIORITY"], "0")

    def docker_run(self, **extra):
        self.install_fake(
            "docker",
            """import json, os, sys
with open(os.environ["CAPTURE"], "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")
if sys.argv[1] == "exec" and "run_and_time.sh" in sys.argv[-1]:
    sys.exit(int(os.environ.get("FAKE_TRAIN_RC", "0")))
""",
        )
        data = self.base / "dataset"
        (data / "processed_5b").mkdir(exist_ok=True, parents=True)
        logs = self.base / "results"
        return self.run_bash(
            [self.example / "run_with_docker.sh"],
            **{"DATADIR": str(data), "LOGDIR": str(logs), "NEXP": "1", "DATESTAMP": "fixed", **extra},
        )

    def training_call(self):
        return next(c for c in self.calls() if c[0] == "exec" and "run_and_time.sh" in c[-1])

    @staticmethod
    def docker_env(call):
        return dict(token[len("--env=") :].split("=", 1) for token in call if token.startswith("--env="))

    def test_docker_default_branch_mount_and_image(self):
        result = self.docker_run()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        run = next(c for c in self.calls() if c[0] == "run")
        self.assertIn("--volume=" + str(self.root) + ":/workspace/Primus", run)
        self.assertIn(IMAGE, run)
        self.assertEqual(
            self.training_call()[-1], "bash /workspace/Primus/examples/mlperf/dlrm_v4/run_and_time.sh"
        )

    def test_docker_per_node_env_survives_clean_source(self):
        result = self.docker_run(
            DGXSYSTEM="MI355X_8x8x1", NODE_RANK="6", MASTER_ADDR="node-zero", MASTER_PORT="32119"
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        env = self.docker_env(self.training_call())
        for key, value in dict(
            NODE_RANK="6", MASTER_ADDR="node-zero", MASTER_PORT="32119", NNODES="8"
        ).items():
            self.assertEqual(env.get(key), value)
        self.assertEqual(env.get("SEED"), "701")

    def test_docker_multinode_requires_final_rendezvous(self):
        result = self.docker_run(DGXSYSTEM="MI355X_8x8x1")
        self.assertNotEqual(result.returncode, 0)
        if self.capture.exists():
            self.assertFalse(any(c[0] == "run" for c in self.calls()))

    def test_docker_multinode_accepts_extra_env_rendezvous(self):
        result = self.docker_run(
            DGXSYSTEM="MI355X_8x8x1",
            SEED="902",
            EXTRA_ENV="NODE_RANK=6 MASTER_ADDR=node-zero MASTER_PORT=32119",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        env = self.docker_env(self.training_call())
        self.assertEqual(
            (env["NODE_RANK"], env["MASTER_ADDR"], env["MASTER_PORT"], env["SEED"]),
            ("6", "node-zero", "32119", "902"),
        )

    def test_docker_explicit_env_and_image_override_then_failure(self):
        result = self.docker_run(
            DGXSYSTEM="MI355X_8x8x1",
            NODE_RANK="6",
            MASTER_ADDR="node-zero",
            MASTER_PORT="32119",
            CONT="test/custom:pin",
            FAKE_TRAIN_RC="23",
            EXTRA_ENV="NODE_RANK=7 MASTER_ADDR=override MASTER_PORT=32120",
        )
        self.assertEqual(result.returncode, 23, result.stdout + result.stderr)
        self.assertIn("test/custom:pin", next(c for c in self.calls() if c[0] == "run"))
        env = self.docker_env(self.training_call())
        self.assertEqual(
            (env["NODE_RANK"], env["MASTER_ADDR"], env["MASTER_PORT"]), ("7", "override", "32120")
        )

    def timed_run(self, **extra):
        fake = self.install_fake(
            "primus-cli",
            """import json, os, sys
with open(os.environ["CAPTURE"], "a") as f:
    f.write(json.dumps({"argv": sys.argv[1:], "env": {k: os.environ.get(k) for k in ("NNODES", "NODE_RANK", "MASTER_ADDR", "MASTER_PORT", "GPUS_PER_NODE")}}) + "\\n")
sys.exit(int(os.environ.get("FAKE_TRAIN_RC", "0")))
""",
        )
        shutil.copy2(fake, self.root / "primus-cli")
        defaults = dict(
            PRIMUS_PATH=str(self.root),
            TRAIN_LOG_FILE=str(self.base / "train.log"),
            EXP="/configs/selected.yaml",
            DLRM_DATA_PATH="/dataset",
            NNODES="2",
            NODE_RANK="1",
            GPUS_PER_NODE="8",
            MASTER_ADDR="node-zero",
            MASTER_PORT="32119",
            SEED="123",
        )
        return self.run_bash([self.example / "run_and_time.sh"], **{**defaults, **extra})

    def test_timed_entry_exact_cli_and_scheduler_precedence(self):
        result = self.timed_run(SLURM_NNODES="8", SLURM_NODEID="6")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        call = self.calls()[0]
        self.assertEqual(
            call["argv"], ["direct", "--", "train", "pretrain", "--config", "/configs/selected.yaml"]
        )
        self.assertEqual(
            call["env"],
            dict(NNODES="8", NODE_RANK="6", GPUS_PER_NODE="8", MASTER_ADDR="node-zero", MASTER_PORT="32119"),
        )
        self.assertIn("RESULT,DLRM_V4,123,", result.stdout)

    def test_timed_entry_unscheduled_layout_and_failure(self):
        result = self.timed_run(FAKE_TRAIN_RC="23")
        self.assertEqual(result.returncode, 23, result.stdout + result.stderr)
        self.assertEqual(self.calls()[0]["env"]["NNODES"], "2")
        self.assertEqual(self.calls()[0]["env"]["NODE_RANK"], "1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default=REPO, type=Path)
    opts, unittest_args = parser.parse_known_args()
    REPO = opts.repo.resolve()
    unittest.main(argv=[sys.argv[0], *unittest_args])
