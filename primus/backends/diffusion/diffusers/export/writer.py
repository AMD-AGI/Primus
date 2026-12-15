###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""End-of-training export written by the trainer, as the ``primus_diffusion_export`` options describe it.

``write_export(engine, directory)`` streams ``engine.get_per_tensor_param()`` (so ``dtype`` and ``lora_only`` apply)
into one safetensors file written atomically on rank 0: ``diffusion_pytorch_model.safetensors`` (full weights) or
``pytorch_lora_weights.safetensors`` (the adapter, diffusers LoRA naming). It is a collective: **every rank calls
it**. The trainer's own ``final/`` directory (diffusers-loadable, with config) is written regardless; this is the
cast/adapter-only artefact for a consumer such as an inference or RL job.

The writer always gathers to host memory on rank 0 only: ``to_cpu: false`` and ``rank0_only: false`` describe a
streaming consumer (the engine API) and are overridden here because a file writer needs both.
"""

from __future__ import annotations

import os
from typing import Optional

LORA_FILE = "pytorch_lora_weights.safetensors"
FULL_FILE = "diffusion_pytorch_model.safetensors"


def _write_atomic(state, path: str) -> None:
    """``path`` appears complete or not at all: write ``path.tmp``, fsync it, rename over ``path``."""
    from safetensors.torch import save_file

    tmp = path + ".tmp"
    try:
        save_file(state, tmp)
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def write_export(engine, directory: str) -> Optional[str]:
    """Write the export; returns the file path on rank 0 and ``None`` on the other ranks.

    Every rank returns only after rank 0 finished (a barrier, as in ``engine.save_pretrained``), and a write error on
    rank 0 is raised after the barrier so the other ranks are not left waiting. The file is written atomically, so a
    failed or interrupted write leaves no file under the final name.

    Host memory on rank 0: the whole exported state at once (``dtype`` applies): the fp32 master weights are about
    4 bytes per parameter, e.g. Wan 14B ~56 GB and Qwen-Image 20B ~80 GB, half with ``dtype: bfloat16``; a LoRA
    export is the adapter only (small). Writing shard by shard from every rank is a follow-up."""
    import torch

    tensors, peft_cfg = engine.get_per_tensor_param(to_cpu=True, rank0_only=True)
    state = {name: t.detach().contiguous() for name, t in tensors}  # every rank iterates (collective)
    dist = torch.distributed
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    path, error = None, None
    if rank == 0:
        try:
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, LORA_FILE if peft_cfg is not None else FULL_FILE)
            # a model whose export stock loading would silently change (token-choice Nucleus-Image) gets its marker FIRST: weights that
            # landed always have their marker next to them (a failed weight write leaves a marker without weights, which loads nothing)
            marker = getattr(engine._base_model(), "write_token_choice_marker", None)
            if marker is not None:
                marker(directory)
            _write_atomic(state, path)
        except BaseException as exc:  # noqa: BLE001 - re-raised after the barrier
            error = exc
    del state
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    if error is not None:
        raise error
    return path
