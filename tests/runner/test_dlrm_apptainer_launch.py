"""Read-only CPU boundary tests for public Slurm/Apptainer DLRM launcher."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
REL = Path("examples/mlperf/dlrm_v4/run_with_apptainer_slurm.sh")


class ApptainerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="dlrm-apptainer-test-")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "Primus"
        self.script = self.root / REL
        self.script.parent.mkdir(parents=True)
        self.script.write_text((REPO / REL).read_text(), encoding="utf-8")
        (self.root / "primus-cli").touch()
        table = (
            self.root
            / "primus/backends/recommendation/dlrm_v4/src/generative_recommenders/dlrm_v4/train/blas_replay_table_primus_v26.10.jsonl"
        )
        table.parent.mkdir(parents=True)
        table.touch()
        self.bin = self.base / "bin"
        self.bin.mkdir()
        self.capture = self.base / "calls.jsonl"
        self.image = self.base / "image.sif"
        self.image.touch()
        self.env = {k: v for k, v in os.environ.items() if k in ("HOME", "PATH", "LANG")}
        self.env.update(
            PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
            CAPTURE=str(self.capture),
            SIF=str(self.image),
            DATADIR=str(self.base / "data"),
            LOGDIR=str(self.base / "logs"),
            PRIMUS_HOST=str(self.root),
            SLURM_JOB_ID="123",
            SLURM_NNODES="8",
            SLURM_JOB_NODELIST="node[0-7]",
            SLURM_NODEID="6",
            SLURM_PROCID="49",
            MASTER_ADDR="node0",
            MASTER_PORT="32119",
            SEED="902",
            DLRM_RUN_ID="test",
            DLRM_CACHE_ROOT=str(self.base / "cache"),
            DLRM_PREPARE_ONLY="0",
        )
        self.fake("git", 'print("source-pin")\n')
        self.fake(
            "scontrol",
            'import os\nprint("\\n".join(["node0"] * 8 if os.environ.get("DUPLICATE") else ["node"+str(i) for i in range(8)]))\n',
        )
        self.fake(
            "srun",
            """import json, os, sys
with open(os.environ["CAPTURE"], "a") as f: f.write(json.dumps({"tool":"srun","argv":sys.argv[1:],"master":os.environ.get("MASTER_ADDR"),"port":os.environ.get("MASTER_PORT")})+"\\n")
sys.exit(int(os.environ.get("FAKE_RC", "0")))
""",
        )
        self.fake(
            "apptainer",
            """import json, os, sys
if "-c" in sys.argv:
    print(json.dumps({"root":"/image/sdk", "entries":["bin","lib","include","llvm"]}))
else:
    with open(os.environ["CAPTURE"], "a") as f: f.write(json.dumps({"tool":"apptainer","argv":sys.argv[1:],"env":{k:v for k,v in os.environ.items() if k.startswith("APPTAINERENV_")}})+"\\n")
    sys.exit(int(os.environ.get("FAKE_RC", "0")))
""",
        )

    def fake(self, name, text):
        path = self.bin / name
        path.write_text("#!" + sys.executable + "\n" + text)
        path.chmod(0o755)

    def run_script(self, mode=None, **extra):
        return subprocess.run(
            ["/bin/bash", str(self.script), *([mode] if mode else [])],
            cwd=self.root,
            env={**self.env, **extra},
            capture_output=True,
            text=True,
            timeout=20,
        )

    def calls(self):
        return [json.loads(line) for line in self.capture.read_text().splitlines()]

    def test_outer_one_task_per_node_and_master(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        call = self.calls()[0]
        self.assertEqual(call["tool"], "srun")
        for flag in (
            "--nodes=8",
            "--ntasks=8",
            "--ntasks-per-node=1",
            "--gpus-per-task=8",
            "--kill-on-bad-exit=1",
        ):
            self.assertIn(flag, call["argv"])
        self.assertEqual(call["argv"][-1], "--node")
        self.assertEqual((call["master"], call["port"]), ("node0", "32119"))

    def test_outer_rejects_duplicate_nodes(self):
        result = self.run_script(DUPLICATE="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Repeated Slurm node names", result.stderr)
        self.assertFalse(self.capture.exists())

    def test_outer_propagates_scheduler_failure(self):
        result = self.run_script(FAKE_RC="23")
        self.assertEqual(result.returncode, 23, result.stdout + result.stderr)

    def test_node_cleanenv_rank_sdk_alias_and_binds(self):
        result = self.run_script("--node")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        call = self.calls()[0]
        args, env = call["argv"], call["env"]
        self.assertIn("--cleanenv", args)
        self.assertNotIn("--fakeroot", args)
        self.assertEqual(env["APPTAINERENV_DLRM_NODE_RANK"], "6")  # NODEID, never PROCID=49
        self.assertEqual(env["APPTAINERENV_DLRM_MASTER_ADDR"], "node0")
        self.assertEqual(env["APPTAINERENV_DLRM_MASTER_PORT"], "32119")
        self.assertEqual(env["APPTAINERENV_SEED"], "902")
        alias = self.base / "cache/node6/test/rocm"
        for name in ("bin", "lib", "include", "llvm"):
            self.assertTrue((alias / name).is_symlink())
            self.assertEqual(os.readlink(alias / name), "/image/sdk/" + name)
        self.assertIn(str(alias) + ":/opt/rocm:ro", args)
        self.assertIn(str(self.root) + ":/workspace/Primus:ro", args)
        self.assertIn(str(self.base / "logs/test/node6") + ":/results", args)
        self.assertEqual(args[-1], "--container")

    def test_node_propagates_container_failure_through_tee(self):
        result = self.run_script("--node", FAKE_RC="23")
        self.assertEqual(result.returncode, 23, result.stdout + result.stderr)

    def test_node_generic_hca_binding_preserves_operator_network_settings(self):
        result = self.run_script(
            "--node",
            DLRM_LOCAL_RANK_HCA_PREFIX="adapter_",
            DLRM_LOCAL_RANK_HCA_PORT="2",
            HIP_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
            APPTAINERENV_NCCL_NET="operator-selected-transport",
            APPTAINERENV_DL_PIN_PREWARM_HEADROOM_GIB="384",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        env = self.calls()[0]["env"]
        self.assertEqual(env["APPTAINERENV_DLRM_LOCAL_RANK_HCA_PREFIX"], "adapter_")
        self.assertEqual(env["APPTAINERENV_DLRM_LOCAL_RANK_HCA_PORT"], "2")
        self.assertEqual(env["APPTAINERENV_NCCL_NET"], "operator-selected-transport")
        self.assertEqual(env["APPTAINERENV_DL_PIN_PREWARM_HEADROOM_GIB"], "384")

    def test_node_generic_hca_binding_rejects_host_gpu_reordering(self):
        result = self.run_script(
            "--node", DLRM_LOCAL_RANK_HCA_PREFIX="adapter_", HIP_VISIBLE_DEVICES="1,0,2,3,4,5,6,7"
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("rejects GPU masking/reordering", result.stderr)
        self.assertFalse(self.capture.exists())

    def test_node_offline_wheelhouse_is_bound_and_selected(self):
        wheels = self.base / "wheels"
        wheels.mkdir()
        (wheels / "mlperf_logging-4.1.67-py3-none-any.whl").touch()
        result = self.run_script("--node", DLRM_WHEELHOUSE=str(wheels))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        call = self.calls()[0]
        self.assertIn(str(wheels) + ":/dlrm-wheelhouse:ro", call["argv"])
        self.assertEqual(call["env"]["APPTAINERENV_PIP_NO_INDEX"], "1")
        self.assertEqual(
            call["env"]["APPTAINERENV_MLPERF_LOGGING_WHEEL"],
            "/dlrm-wheelhouse/mlperf_logging-4.1.67-py3-none-any.whl",
        )

    def test_node_offline_wheelhouse_rejects_missing_logging_wheel(self):
        wheels = self.base / "wheels"
        wheels.mkdir()
        result = self.run_script("--node", DLRM_WHEELHOUSE=str(wheels))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("exactly one mlperf_logging wheel", result.stderr)
        self.assertFalse(self.capture.exists())

    def test_node_rejects_invalid_scheduler_rank_before_runtime(self):
        result = self.run_script("--node", SLURM_NODEID="8")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.capture.exists())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    opts, rest = parser.parse_known_args()
    REPO = opts.repo.resolve()
    unittest.main(argv=[sys.argv[0], *rest])
