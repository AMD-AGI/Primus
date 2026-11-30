# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.

"""CPU-only tests for the opt-in binding used by spawned DLRMv4 workers."""

import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "primus/backends/recommendation/dlrm_v4/src/generative_recommenders/dlrm_v4/train/rank_hca.py"
SPEC = importlib.util.spec_from_file_location("dlrm_rank_hca", SOURCE)
HCA = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HCA)


class RankHcaTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_default_does_not_change_parent_selection(self):
        os.environ["NCCL_IB_HCA"] = "site-selection"
        HCA.bind_local_rank_hca(0, 8, 8)
        self.assertEqual(os.environ["NCCL_IB_HCA"], "site-selection")

    def test_every_local_rank_gets_its_own_exact_hca(self):
        os.environ.update(DLRM_LOCAL_RANK_HCA_PREFIX="adapter_", HIP_VISIBLE_DEVICES="0,1,2,3,4,5,6,7")
        with patch.object(HCA.os.path, "isdir", return_value=True) as exists:
            for rank in range(8):
                HCA.bind_local_rank_hca(rank, 8, 8)
                self.assertEqual(os.environ["NCCL_IB_HCA"], f"=adapter_{rank}:1")
                exists.assert_called_with(f"/sys/class/infiniband/adapter_{rank}/ports/1")

    def test_other_prefix_and_port_are_explicit(self):
        os.environ.update(DLRM_LOCAL_RANK_HCA_PREFIX="mlx5_", DLRM_LOCAL_RANK_HCA_PORT="2")
        with patch.object(HCA.os.path, "isdir", return_value=True):
            HCA.bind_local_rank_hca(3, 4, 4)
        self.assertEqual(os.environ["NCCL_IB_HCA"], "=mlx5_3:2")

    def test_masking_reordering_and_missing_gpus_fail_before_binding(self):
        os.environ.update(DLRM_LOCAL_RANK_HCA_PREFIX="adapter_", NCCL_IB_HCA="original")
        for key in (
            "ROCR_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "CUDA_VISIBLE_DEVICES",
            "GPU_DEVICE_ORDINAL",
        ):
            with self.subTest(key=key), patch.dict(os.environ, {key: "1,0,2,3,4,5,6,7"}):
                with self.assertRaisesRegex(ValueError, "masking/reordering"):
                    HCA.bind_local_rank_hca(0, 8, 8)
        with self.assertRaisesRegex(ValueError, "all local GPUs"):
            HCA.bind_local_rank_hca(0, 8, 1)
        self.assertEqual(os.environ["NCCL_IB_HCA"], "original")

    def test_invalid_or_unavailable_mapping_fails_closed(self):
        os.environ["DLRM_LOCAL_RANK_HCA_PREFIX"] = "adapter_"
        with self.assertRaises(ValueError):
            HCA.bind_local_rank_hca(8, 8, 8)
        with patch.object(HCA.os.path, "isdir", return_value=False):
            with self.assertRaisesRegex(ValueError, "not available"):
                HCA.bind_local_rank_hca(0, 8, 8)
        os.environ["DLRM_LOCAL_RANK_HCA_PORT"] = "0"
        with self.assertRaisesRegex(ValueError, "port number"):
            HCA.bind_local_rank_hca(0, 8, 8)


if __name__ == "__main__":
    unittest.main()
