# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
# See LICENSE for license information.

"""Optional local-GPU-index to RDMA-device binding, before communicator setup."""

import logging
import os
import re


def bind_local_rank_hca(local_rank: int, gpus_per_node: int, visible_devices: int) -> None:
    """Opt in only on systems whose GPU i is paired with HCA prefix+i.

    No topology is inferred on other systems. GPU visibility must preserve the
    physical local index; reject masks/reordering rather than silently misbind.
    """
    prefix = os.environ.get("DLRM_LOCAL_RANK_HCA_PREFIX", "")
    if not prefix:
        return
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", prefix):
        raise ValueError("DLRM_LOCAL_RANK_HCA_PREFIX must be an RDMA device prefix")
    if type(local_rank) is not int or not 0 <= local_rank < gpus_per_node or visible_devices != gpus_per_node:
        raise ValueError("Per-rank HCA binding requires all local GPUs with their original indices")
    expected = ",".join(str(i) for i in range(gpus_per_node))
    for key in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
        value = os.environ.get(key)
        if value is not None and value.replace(" ", "") != expected:
            raise ValueError(f"Per-rank HCA binding rejects GPU masking/reordering in {key}")
    port = os.environ.get("DLRM_LOCAL_RANK_HCA_PORT", "1")
    if not port.isdigit() or not 1 <= int(port) <= 255:
        raise ValueError("DLRM_LOCAL_RANK_HCA_PORT must be a port number")
    hca = f"{prefix}{local_rank}"
    if not os.path.isdir(f"/sys/class/infiniband/{hca}/ports/{port}"):
        raise ValueError(f"RDMA device/port not available: {hca}:{port}")
    selected = f"={hca}:{port}"
    os.environ["NCCL_IB_HCA"] = selected
    logging.getLogger(__name__).info("local_rank=%s NCCL_IB_HCA=%s", local_rank, selected)
