#!/bin/bash
# Replacement for HPE's BINDCMD="bindpcie --cpu=node": bindpcie fails on this GB300 tray (lscpu reports
# "Socket(s): -" and no "Core(s) per socket", so the script exits 1 before launching python).
# Policy of bindpcie --cpu=node (its --mem=node part is dropped, see below): bind each rank to the NUMA node nearest its GPU.
# nvidia-smi topo -m on this tray: GPU0,GPU1 -> NUMA node 0 (CPUs 0-71); GPU2,GPU3 -> NUMA node 1 (CPUs 72-143).
# srun plumbing that HPE's utils.py relies on: it calls torch.cuda.set_device(SLURM_LOCALID) at import and uses
# SLURM_PROCID as the rank. Without these every rank opened a CUDA context on GPU 0 (3 x 650 MiB extra on GPU 0 -> OOM).
export SLURM_LOCALID=$LOCAL_RANK SLURM_PROCID=$RANK SLURM_NTASKS=$WORLD_SIZE SLURM_LOCALID_SOURCE=e5_bind_node
N=$(( LOCAL_RANK / 2 ))
exec numactl --cpunodebind=$N "$@"   # --membind needs CAP_SYS_NICE (set_mempolicy EPERM without --privileged): CPU binding only
