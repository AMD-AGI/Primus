###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""One rank of ``check_attached`` over several CPU ranks (gloo), started by ``test_scheduler.py``:

  python check_attached_worker.py <store file> <rank> <world size> <this rank's MoE modules>

The MoE modules are ``none`` (a pipeline stage without MoE layers), ``attached`` (a MoE layer with its scheduler
attached) or ``unattached`` (a MoE module whose dispatcher has no scheduler, as DeepSeek-V4's with alltoall).
Prints ``ok`` or the ValueError.
"""

import sys
from types import SimpleNamespace

import torch
import torch.distributed as dist

from primus.backends.megatron.core.transformer.moe.replica.scheduler import (
    check_attached,
)


class DeepseekV4LikeMoE(torch.nn.Module):
    def __init__(self, replica):
        super().__init__()
        self.token_dispatcher = SimpleNamespace(replica=replica)


def main(store_file, rank, world_size, kind):
    dist.init_process_group(
        "gloo", store=dist.FileStore(store_file, world_size), rank=rank, world_size=world_size
    )
    chunk = torch.nn.Sequential(torch.nn.Linear(1, 1))
    if kind != "none":
        chunk.append(DeepseekV4LikeMoE(SimpleNamespace(experts=object()) if kind == "attached" else None))
    try:
        check_attached([chunk])
        print("ok")
    except ValueError as e:
        print(e)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
