# Testing MoE expert replication on 8 nodes (EP64)

This guide tests [MoE expert replication](moe-expert-replication.md) on 8 nodes of 8 MI355X with a 4-layer Muse Spark proxy at EP64. It compares Turbo DeepEP without replication with replication whose replicas go anywhere in the EP group, and with replication whose replicas stay inside each node. It covers the versions, the Primus-Turbo build with rocSHMEM, the data, the launch, how to compare the arms, the acceptance gates and the numbers to expect.

None of it has run yet, at any node count. The install commands, the `primus-cli slurm ... container` launch and the env-file path below have not been executed. The two-node measurements that this guide cites used a different launcher: `primus-cli direct`, started on each node by a wrapper script. Only the two configs were checked, by loading them with Primus's config loader on CPU. Every reference number comes from two nodes.

## Setup

| | |
| --- | --- |
| Hardware | 8 nodes x 8 MI355X (gfx950), RDMA NICs with the `ionic` or `mlx5` driver |
| Model | Muse Spark, first 4 layers, all 256 experts, top-8, BF16 |
| Parallelism | TP1, PP1, EP64 (4 experts per GPU), DP64 |
| Batch | Sequence 4096, MBS 1, GBS 256 (4 micro-batches per step) |
| Learning rate | 3e-4, cosine decay to 3e-5, 50 warmup steps, seed 1234 |
| Dispatcher | Turbo DeepEP across nodes, 32 CUs |

| Arm | Config | Extra arguments |
| --- | --- | --- |
| A: DeepEP, no replication | [`muse_Spark_Open_816B_A42B-BF16-4layer-8nodes-deepep-pretrain.yaml`](../../examples/megatron/configs/MI355X/muse_Spark_Open_816B_A42B-BF16-4layer-8nodes-deepep-pretrain.yaml) | |
| B: replication, scope `ep` | [`muse_Spark_Open_816B_A42B-BF16-4layer-8nodes-replica-pretrain.yaml`](../../examples/megatron/configs/MI355X/muse_Spark_Open_816B_A42B-BF16-4layer-8nodes-replica-pretrain.yaml) | |
| C: replication, scope `node` | Same as B | `--moe_replica_scope node` |

Arms B and C use `ultraep` with 4 slots per GPU, `per_step`, `moe_replica_min_rows` 1024, `moe_replica_min_gain` 0.1, `moe_replica_cost` 0 and asynchronous transfers. Rank 0 logs one plan line per MoE layer every 10 plans. Every command below passes the number of steps with `--train_iters`.

## Versions

| Component | Version |
| --- | --- |
| Primus | This checkout (the commit that contains this document), with its Megatron-LM submodule |
| Primus-Turbo | [AMD-AGI/Primus-Turbo#675](https://github.com/AMD-AGI/Primus-Turbo/pull/675) at `ab4e8e3d8b0f978bb73e48dfa136862e8432520d` (`git fetch origin pull/675/head`). This pin is updated when #675 merges. |
| rocSHMEM | `ROCm/rocSHMEM` at `e856fbb0ebe519f8743e483a0c7a39548ab74e93` (`develop`, the commit that Primus-Turbo's install guide recommends) |
| Image | `rocm/primus:v26.9`, with Open MPI in `/opt/openmpi` |

The Primus-Turbo in the image is built without rocSHMEM, so its DeepEP works only inside one node. Build the pinned commit as described next.

## Install

Build once, on one node, inside the image. Put everything under a directory that every node mounts at the same path, this Primus checkout included (`primus-cli` mounts the checkout into the container at its own path), and set `WORK` to it in every shell that runs the commands below: `export WORK=<shared directory>`.

1. Megatron's dataset helper, in this checkout. Every training start runs `make` in the helper's directory, so building it once here saves eight nodes from compiling it on the shared storage at the same time:

   ```bash
   git submodule update --init third_party/Megatron-LM
   make -C third_party/Megatron-LM/megatron/core/datasets
   ```

2. rocSHMEM with IBGDA, following [Primus-Turbo's install guide](https://github.com/AMD-AGI/Primus-Turbo/blob/ab4e8e3d8b0f978bb73e48dfa136862e8432520d/docs/install_dependencies.md). Use the build script for your NIC driver, `gda_ionic` or `gda_mlx5`; for `bnxt`, see [Limitations](#limitations). `ROCM_PATH` must point at the ROCm install that has `bin/hipcc`:

   ```bash
   git clone https://github.com/ROCm/rocSHMEM "$WORK/rocSHMEM" && cd "$WORK/rocSHMEM"
   git checkout e856fbb0ebe519f8743e483a0c7a39548ab74e93
   mkdir build && cd build
   INSTALL_PREFIX="$WORK/rocshmem" MPI_ROOT=/opt/openmpi CMAKE_PREFIX_PATH="$ROCM_PATH" \
     bash ../scripts/build_configs/gda_ionic -DROCM_PATH="$ROCM_PATH" -DCMAKE_CXX_COMPILER="$ROCM_PATH/bin/hipcc" \
     -DGPU_TARGETS=gfx950 -DBUILD_FUNCTIONAL_TESTS=OFF -DBUILD_UNIT_TESTS=OFF
   ```

3. Primus-Turbo, installed into a directory of its own so the image's package stays untouched. `setup.py` looks for rocSHMEM in `ROCSHMEM_HOME`, then `ROCSHMEM_PATH`, then `ROCSHMEM_DIR`, and for MPI in `MPI_HOME`, `MPI_PATH`, then `MPI_DIR` (`find_rocshmem_home` and `find_mpi_home` in `tools/build_utils.py`), so set the `*_HOME` variables as well. The check before the build stops if another rocSHMEM would win:

   ```bash
   git clone https://github.com/AMD-AGI/Primus-Turbo "$WORK/Primus-Turbo" && cd "$WORK/Primus-Turbo"
   git fetch origin pull/675/head && git checkout ab4e8e3d8b0f978bb73e48dfa136862e8432520d
   git submodule update --init --recursive
   pip install -r requirements.txt
   export GPU_ARCHS=gfx950 PRIMUS_TURBO_FRAMEWORK=PYTORCH
   export ROCSHMEM_DIR="$WORK/rocshmem" ROCSHMEM_HOME="$WORK/rocshmem" MPI_DIR=/opt/openmpi MPI_HOME=/opt/openmpi
   python3 -c 'import os
   from tools.build_utils import find_rocshmem_library as f
   lib = f()
   assert lib is not None, "rocSHMEM not found"
   assert lib.library_dirs[0] == os.path.join(os.path.realpath(os.environ["ROCSHMEM_DIR"]), "lib"), "another rocSHMEM wins"
   print("rocSHMEM for the build:", lib.include_dirs, lib.library_dirs)'
   pip wheel --no-build-isolation --no-deps -v . -w wheel 2>&1 | tee build.log
   pip install --no-deps --target "$WORK/turbo-pylib" wheel/primus_turbo-*.whl
   ```

   `build.log` must contain neither `-DDISABLE_ROCSHMEM` nor `internode of DeepEP will be disabled`. Either one means `setup.py` did not find rocSHMEM.

   `requirements.txt` at the pinned commit lists build, test and lint tools only, so it is needed for this build and not at training time. The wheel's runtime dependencies (`scipy`, `flydsl` and `triton`, `install_requires` in `setup.py`) are not installed by `--no-deps`: training uses the image's, as the two-node runs did with the same install on this image. The check in step 5 imports them.

4. The env file that every run sources inside the container. `primus-cli` sources it after `runner/helpers/envs/base_env.sh`, which puts the image's site-packages first on `PYTHONPATH`, so this prepend makes training import the new build. `primus-cli` does not forward `ROCSHMEM_` variables (see [Launch](#launch)), so they go into this file:

   ```bash
   cat > "$WORK/turbo.env" <<EOF
   export PYTHONPATH=$WORK/turbo-pylib:\$PYTHONPATH
   export LD_LIBRARY_PATH=/opt/openmpi/lib:\$LD_LIBRARY_PATH
   export ROCSHMEM_HEAP_SIZE=8589934592
   export ROCSHMEM_DIR=$WORK/rocshmem ROCSHMEM_HOME=$WORK/rocshmem MPI_DIR=/opt/openmpi MPI_HOME=/opt/openmpi
   if [ -n "\${NCCL_SOCKET_IFNAME:-}" ] && [ -z "\${ROCSHMEM_BOOTSTRAP_SOCKET_IFNAME:-}" ]; then
     export ROCSHMEM_BOOTSTRAP_SOCKET_IFNAME=\$NCCL_SOCKET_IFNAME
   fi
   EOF
   ```

   - `ROCSHMEM_HEAP_SIZE` is the rocSHMEM symmetric heap per GPU (8 GiB), as in the two-node runs.
   - The install paths are the same as at build time. Primus-Turbo's PyTorch code at the pinned commit does not read them at run time; they only keep the run environment the same as the build's.
   - `ROCSHMEM_BOOTSTRAP_SOCKET_IFNAME` is the socket interface of rocSHMEM's bootstrap. When auto-detection picks the wrong interface, set it, `NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` to the node's interface on its route to `MASTER_ADDR`. The file copies `NCCL_SOCKET_IFNAME` when you set that and not this.

   Put any other variable that `primus-cli` does not forward into this file as well.

5. Check on every node, inside the image, with the env file sourced. The check prints a path under `$WORK/turbo-pylib` and the pinned commit:

   ```bash
   source "$WORK/turbo.env"
   python3 -c 'import scipy, flydsl, triton, primus_turbo, primus_turbo.pytorch._C as C; from primus_turbo import _build_info
   print(primus_turbo.__file__, _build_info.__git_commit__); assert hasattr(C, "odc_rocshmem_host")'
   ```

## Data

The real-data group trains on the first shard (by file name) of the Hugging Face dataset `HuggingFaceFW/fineweb-edu` under `sample/10BT/`. Each document is tokenized with the DeepSeek-V3 tokenizer of the configs, followed by one EOD token. Run this on one node inside the image, from this checkout. `HF_HOME` is set first, so the tokenizer downloaded here is the one that training finds:

```bash
export HF_HOME=$WORK/hf
mkdir -p "$WORK/data"
python3 - <<'EOF'
import json
import os

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files

data = os.path.join(os.environ["WORK"], "data")
files = sorted(f for f in list_repo_files("HuggingFaceFW/fineweb-edu", repo_type="dataset") if f.startswith("sample/10BT/"))
print(len(files), "shards; taking", files[0])
path = hf_hub_download("HuggingFaceFW/fineweb-edu", files[0], repo_type="dataset", local_dir=os.path.join(data, "fineweb-edu"))
with open(os.path.join(data, "shard0.jsonl"), "w") as f:
    for text in pq.read_table(path, columns=["text"]).column("text").to_pylist():
        f.write(json.dumps({"text": text}) + "\n")
EOF
PYTHONPATH=.:third_party/Megatron-LM python3 examples/megatron/preprocess_data.py --input "$WORK/data/shard0.jsonl" \
  --json-keys text --tokenizer-type DeepSeekV3Tokenizer --tokenizer-model deepseek-ai/DeepSeek-V3 --append-eod \
  --output-prefix "$WORK/data/fwe_dsv3" --workers 16
ls -l "$WORK"/data/fwe_dsv3_text_document.{bin,idx} && sha256sum "$WORK"/data/fwe_dsv3_text_document.{bin,idx}
```

`preprocess_data.py` appends `_text_document` to the prefix ([Data preparation](data-preparation.md)). If its worker pool hangs at start, use `--workers 1`.

The two-node reference copy was written by a single-process script that uses the same tokenizer builder and the same Megatron dataset writer. `preprocess_data.py` is expected to produce the same token ids; this was not checked.

| | |
| --- | --- |
| Shard | `sample/10BT/000_00000.parquet` (`sample/10BT` had 14 shards then) |
| Documents | 726000 |
| Tokens (EOD included) | 727,059,846 |
| `.bin` | 2,908,239,384 bytes, sha256 starting `e2e2cb3b` |
| `.idx` | 14,520,042 bytes, sha256 starting `f1639861` |

The dataset on Hugging Face changes over time: an earlier download of the same shard had 602112 documents. Your copy may therefore differ from the reference copy. That does not affect the gates, because every arm of a group reads the same files and every comparison stays inside a group. Report the shard name, the counts and both sums with your results. A 600-step run reads 600 x 256 x 4096 = 629,145,600 tokens, less than one pass over the reference copy.

## Launch

Run from this checkout on a Slurm login node, or inside an allocation of the 8 nodes. The command starts one container per node (`rocm/primus:v26.9`) and 8 training processes in each:

```bash
export NNODES=8
export STEP_TIME=HH:MM:SS  # the Slurm time limit of each run; it must fit in the allocation
export NCCL_IB_QPS_PER_CONNECTION=1 NCCL_MAX_P2P_NCHANNELS=16
export HF_HOME=$WORK/hf
export PRIMUS_WORKSPACE=$WORK/runs
PRIMUS_EXP_NAME=smoke-deepep PRIMUS_MOCK_DATA=true ./primus-cli slurm srun -N "$NNODES" --time "$STEP_TIME" -- container \
  --image rocm/primus:v26.9 --volume "$WORK:$WORK" --env HF_HOME --env "$WORK/turbo.env" \
  -- train pretrain --config examples/megatron/configs/MI355X/muse_Spark_Open_816B_A42B-BF16-4layer-8nodes-deepep-pretrain.yaml \
  --train_iters 20 --lr_warmup_iters 2
```

- `primus-cli slurm` sets `NNODES`, `NODE_RANK`, `MASTER_ADDR` (the first node of the allocation) and `MASTER_PORT`, and the container mounts the Primus checkout. Into the container it forwards the variables that start with `PRIMUS_`, `NCCL_`, `RCCL_`, `GLOO_`, `IONIC_` or `HIPBLASLT_`, plus the list in `runner/.primus.yaml` (which includes `NCCL_IB_HCA`, `NCCL_IB_GID_INDEX` and the socket interfaces). `--env HF_HOME` adds one more variable; put anything else into the env file.
- `primus-cli slurm` adds the `slurm.time` of `runner/.primus.yaml` (`4:00:00`) to every `srun` unless the command passes its own `--time`. Pass a `--time` that fits in the allocation, as `STEP_TIME` does here.
- Set `NCCL_IB_QPS_PER_CONNECTION=1 NCCL_MAX_P2P_NCHANNELS=16` for the whole job on `ionic` NICs. Without it, multi-node replication with Turbo DeepEP fails within the first steps with `ibv_reg_mr` EINVAL ([#1666](https://github.com/AMD-AGI/Primus/issues/1666); its cost is in the Limitations of [MoE expert replication](moe-expert-replication.md#limitations)). The two-node references used it in every arm.
- RDMA devices, GID index and socket interfaces: see [Multi-node networking](multi-node-networking.md). Set them explicitly when auto-detection picks the wrong devices.
- `torchrun` starts the 8 processes of a node, so `LOCAL_WORLD_SIZE` is 8, which scope `node` needs. Do not launch one process per GPU (see [Limitations](#limitations)).
- Set `PRIMUS_EXP_NAME` and the data variables on each command, not in the shell: every run gets its own `PRIMUS_EXP_NAME` (its logs go under `$PRIMUS_WORKSPACE`), and a mock-data run cannot pick up real-data settings left over from an earlier command.

## Runs

Do the steps in order, and start a step only after the previous one passed.

1. **Install.** The check of [Install](#install) step 5 passes on every node.
2. **Optional: Primus-Turbo's internode DeepEP test.** Primus-Turbo has a cross-node DeepEP test, `benchmark/ops/training/deep_ep/test_internode.py`. Running it at the pinned commit needs a small wrapper, so this guide only describes it; without it, step 3 is the first cross-node check. To run it:
   - Start it inside the image, with the env file sourced, on every node at the same time: one process per node, which spawns 8 local processes, with `WORLD_SIZE` = number of nodes, `RANK` = node rank, `MASTER_ADDR` and a free `MASTER_PORT`.
   - Arguments: `--hidden 4096 --num-topk 8 --num-experts 512`, that is 256 experts plus 4 replica slots on each of the 64 GPUs.
   - The script reads `args.backend`, which its own argument parser does not define. The wrapper copies `__init__.py`, `utils.py` and `test_internode.py` from that directory into a package, patches `argparse` so that the parsed arguments get `backend="turbo"` (the default of `test_intranode.py`), and runs the module with `runpy`.
   - The test passes when it exits with 0 on every node and prints `[tuning] Best combine`.
3. **Smoke.** Arm A trains 20 steps with mock data: the command of [Launch](#launch). The last node prints the iteration line of step 20 with `number of nan iterations: 0`.
4. **Replication starts.** Arm B, 20 steps, mock data, forced skew. Real-data routing is nearly even for about the first 150 steps, so 20 steps of it would usually place no replica; forced skew places replicas from the first plan and exercises the cross-node weight push:

   ```bash
   PRIMUS_EXP_NAME=smoke-replica PRIMUS_MOCK_DATA=true ./primus-cli slurm srun -N "$NNODES" --time "$STEP_TIME" -- container \
     --image rocm/primus:v26.9 --volume "$WORK:$WORK" --env HF_HOME --env "$WORK/turbo.env" \
     -- train pretrain --config examples/megatron/configs/MI355X/muse_Spark_Open_816B_A42B-BF16-4layer-8nodes-replica-pretrain.yaml \
     --train_iters 20 --lr_warmup_iters 2 --moe_router_enable_expert_bias false --moe_router_force_biased=-1.0
   ```

   The run passes when there is no `ibv_reg_mr` failure, the last node prints the iteration line of step 20 with `number of nan iterations: 0`, and rank 0 prints `[moe_replica] layer <n> plan <k>: ...` lines (plans 1 and 11 of each layer) of which some report `replicas` above 0.
5. **The two groups.** Each group is six runs in one allocation, in the order A B C C B A. Run them one after another inside an allocation of the 8 nodes (for example from `salloc -N 8`), with the variables of [Launch](#launch) set:

   ```bash
   D=examples/megatron/configs/MI355X
   A=$D/muse_Spark_Open_816B_A42B-BF16-4layer-8nodes-deepep-pretrain.yaml
   R=$D/muse_Spark_Open_816B_A42B-BF16-4layer-8nodes-replica-pretrain.yaml
   run() {  # <run name> <mock|real> <config> [training arguments]
     local name=$1 data=$2 cfg=$3
     shift 3
     local denv=(PRIMUS_MOCK_DATA=true)
     if [[ $data == real ]]; then
       denv=(PRIMUS_MOCK_DATA=false PRIMUS_TOKENIZED_DATA_PATH="$WORK/data/fwe_dsv3_text_document")
     fi
     env PRIMUS_EXP_NAME="$name" "${denv[@]}" ./primus-cli slurm srun -N "$NNODES" --time "$STEP_TIME" -- container \
       --image rocm/primus:v26.9 --volume "$WORK:$WORK" --env HF_HOME --env "$WORK/turbo.env" \
       -- train pretrain --config "$cfg" "$@"
   }

   # Skew group: mock data, forced skew with the expert bias off, 300 steps
   S=(--train_iters 300 --moe_router_enable_expert_bias false --moe_router_force_biased=-1.0)
   run skew-A1 mock "$A" "${S[@]}"
   run skew-B1 mock "$R" "${S[@]}"
   run skew-C1 mock "$R" "${S[@]}" --moe_replica_scope node
   run skew-C2 mock "$R" "${S[@]}" --moe_replica_scope node
   run skew-B2 mock "$R" "${S[@]}"
   run skew-A2 mock "$A" "${S[@]}"

   # Real-data group: the recipe's routing (expert bias on), 600 steps
   G=(--train_iters 600)
   run real-A1 real "$A" "${G[@]}"
   run real-B1 real "$R" "${G[@]}"
   run real-C1 real "$R" "${G[@]}" --moe_replica_scope node
   run real-C2 real "$R" "${G[@]}" --moe_replica_scope node
   run real-B2 real "$R" "${G[@]}"
   run real-A2 real "$A" "${G[@]}"
   ```

   A group counts only when all six runs passed in the same allocation. After a failure, run the whole group again.

## Comparing the arms

The log lines to read:

- **Step time and loss.** The last rank, on the last node, prints one line per step: `iteration <n>/<total> | ... elapsed time per iteration (ms): <t>/<average> | ... lm loss: <loss> | ... number of nan iterations: <k> |` (the step numbers are padded with spaces). `<t>` is that step's time and `<average>` a running average; take the mean of `<t>` over a window.
- **Plans.** Rank 0, on node 0, prints for each MoE layer, every 10 plans: `[moe_replica] layer <n> plan <k>: rank load max/mean <before> -> <after>, replicas <r> (<c> cross-node), kept ...`. Report the medians of `<before>`, `<after>`, `<r>` and `<c>` over the plans in a window. The line format is described under [Configuration](moe-expert-replication.md#configuration).

Windows (steps 1-50 hold the warmup and are left out):

| Group | Data | Steps | Windows |
| --- | --- | ---: | --- |
| Skew | Mock, `--moe_router_force_biased=-1.0`, expert bias off | 300 | 51-150, 201-300 |
| Real data | FineWeb-Edu, the recipe's routing | 600 | 51-150, 201-400, 401-600 |

For each window, take the mean of the two runs of each arm, and take the spread of those two runs as the noise of that arm. A change of B or C against A is a result only when it is larger than the noise of both arms. Compare only runs of one allocation: on two nodes, DeepEP on real data differed by about 22% between two jobs (see [Node scope on two nodes](moe-expert-replication.md#node-scope-on-two-nodes)).

## Acceptance

In addition to steps 1, 3 and 4 of [Runs](#runs), check each run of arms B and C in the real-data group against both A runs:

- The loss at step 1 is within 0.001 of both A runs (same seed, same data).
- Over steps 1-50, the largest per-step loss difference against either A run is at most max(2 x the largest per-step difference between the two A runs over the same steps, 0.005). DeepEP itself is not bitwise deterministic: two DeepEP runs on two nodes had the same loss to 3 decimals at steps 1 and 50 and differed by 0.003 at step 100. The 0.005 floor keeps the limit above zero.
- The loss at step 600 is within 0.01 of both A runs. On two nodes, with this learning-rate schedule, every real-data run ended at 4.966-4.972, a spread of 0.006.
- No NaN loss, `number of nan iterations: 0`, and no `ibv_reg_mr` failure in any run.

For performance, apply the method of [Comparing the arms](#comparing-the-arms) to both groups.

## Expected numbers

### 8 nodes

To be measured with this guide: means of the two runs of each arm in one group, in ms per step, with the change against arm A.

| Group | Arm | Steps 51-150 | Steps 201-300 or 201-400 | Steps 401-600 | vs A | Busiest / mean GPU load before -> after planning | Loss at step 600 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Skew | A | to be measured | to be measured | | | | |
| Skew | B | to be measured | to be measured | | to be measured | to be measured | |
| Skew | C | to be measured | to be measured | | to be measured | to be measured | |
| Real data | A | to be measured | to be measured | to be measured | | | to be measured |
| Real data | B | to be measured | to be measured | to be measured | to be measured | to be measured | to be measured |
| Real data | C | to be measured | to be measured | to be measured | to be measured | to be measured | to be measured |

### Two nodes, this code

Setup: 2 x 8 MI355X, EP16 (16 experts per GPU), GBS 64, the same 4-layer proxy, `NCCL_IB_QPS_PER_CONNECTION=1 NCCL_MAX_P2P_NCHANNELS=16`, `ultraep` with 4 slots, `per_step`, and Primus-Turbo [#675](https://github.com/AMD-AGI/Primus-Turbo/pull/675) at `8b5a93e1`, its head before the rebase onto `main` that [Versions](#versions) pins. Primus was the code of this PR plus the test-only router change of the next paragraph (inert unless the emulation is switched on). Both groups ran in one job, each in the order A B C C B A; all 12 runs completed with no NaN iteration. Means of the two runs of each arm; negative is faster.

The emulation rows need a test-only router change that is not in this PR, and are for orientation only. The change reproduces the per-GPU loads of a 64-GPU run whose busiest GPU has 5.8 times the mean load.

| Group | Arm | Steps 51-150, ms | Steps 201-300, ms | Steps 301-400, ms | vs A (51-150 / 201-300 / 301-400) |
| --- | --- | --- | --- | --- | --- |
| Real data (400 steps, A B C C B A) | A | 986.0 | 1081.6 | 1030.8 | |
| | B | 997.4 | 993.0 | 992.4 | +1.1% / -8.2% / -3.7% |
| | C | 988.0 | 996.5 | 990.0 | +0.2% / -7.9% / -4.0% |
| EP64 load emulation (mock data, 150 steps, A B C C B A) | A | 1758.0 | | | |
| | B | 1124.0 | | | -36.1% |
| | C | 1071.8 | | | -39.0% |

Read the real-data gain with the noise of arm A in mind. The two DeepEP runs differed by 19 ms on steps 51-150 (976.7 and 995.4), 94 ms on steps 201-300 (1034.8 and 1128.4) and 52 ms on steps 301-400 (1004.7 and 1056.9). The two runs of each replication arm differed by at most 2.3 ms on steps 51-300 and 7.0 ms on steps 301-400. Against the faster DeepEP run alone, scope `ep` is 4.0% faster on steps 201-300 and 1.2% faster on steps 301-400; against the mean of the two DeepEP runs it is 8.2% and 3.7% faster. So on steps 201-400 replication is about 1-4% faster than the faster DeepEP run and about 4-8% faster than the mean of the two. On steps 51-150 the arms are about equal, while the routing is less uneven (busiest GPU 1.19-1.22 times the mean before planning on steps 51-150 and 1.35-1.70 times on steps 201-300, median over the plans of each replication run).

- **Loss**: at step 400 every real-data run is at 5.249-5.254. The two DeepEP runs differ by up to 6.85e-4 per step over steps 1-50 (1.08e-3 in an earlier two-node job).
- **Peak memory**: 125.6 GB with DeepEP, 131.9 GB with replication (both scopes).
- **Emulation plans** (steps 51-150, median and maximum over the plan lines): the busiest GPU has 4.948 (at most 5.858) times the mean load before planning, and 1.034 (at most 1.139) with scope `ep` or 1.146 (at most 1.180) with scope `node` after. Scope `ep` places a median of 39 replicas per plan, 19 of them on the other node; scope `node` places 35, none on the other node.

This run has 400 steps, so compare it with the earlier code below on steps 201-400, the mean of the 201-300 and 301-400 windows: DeepEP 1056.2 ms, scope `ep` 992.7 ms (-6.0%) and scope `node` 993.3 ms (-6.0%). Against the faster DeepEP run alone (1019.8 ms on steps 201-400) they are 2.7% and 2.6% faster.

### Two nodes, earlier code

Same setup, with an earlier revision of this PR and Primus-Turbo [#675](https://github.com/AMD-AGI/Primus-Turbo/pull/675) at `891624c1`. Each change is replication against DeepEP in the same job.

- **Forced skew -1.0**, the skew group's setting (mock data, a still earlier revision of this PR, steps 51-150, one run per arm): scope `ep` was 9.4% faster than DeepEP in one job (1265.4 against 1396.5 ms) and 17.6% faster in another (993.8 against 1206.1 ms). DeepEP itself was 15.8% slower in the first job than in the second, so take the range, not either value, as the reference for the skew group.
- **Forced skew -1.4**: scope `node` was 2.3% slower than scope `ep` (1024.6 against 1001.7 ms). It left the busiest GPU at 1.19 times the mean after planning, against 1.003.
- **Real data, 600 steps**, two jobs, order A B C C B A in each: -6.6% to -9.5% on steps 201-400 and +0.1% to -4.4% on steps 401-600, with scopes `ep` and `node`. On steps 51-150 the arms were about equal: the routing became uneven only after about 150-200 steps. The tables are in [Node scope on two nodes](moe-expert-replication.md#node-scope-on-two-nodes).
- **EP64 load emulation** (busiest GPU at 2.6, 5.8 and 7.8 times the mean on layer 0): scope `ep` was 11.4%, 37.7% and 46.3% faster (steps 51-150, one run per arm). These runs need the test-only router change that is not in this PR, and are for orientation only.

What changes on 8 nodes: each GPU holds 4 experts instead of 16, replicas can go to 63 GPUs instead of 15, and inter-node traffic spreads over 8 nodes. The two-node emulation did not model the last two.

### Two nodes, EP communication overlap

Setup: the 2 x 8 MI355X, EP16, GBS 64 setup and the code of [Two nodes, this code](#two-nodes-this-code), mock data, forced skew (`--moe_router_force_biased=-1.0`, expert bias off), 150 steps; step time is the mean of steps 51-150. Each arm runs with `--overlap_moe_expert_parallel_comm true` (OV) and without it. All 11 runs completed with no NaN iteration.

The job was requeued during the round, so its runs landed on two different node pairs. The same arm took 17-39% longer on node pair 1 than on node pair 2, so compare runs only within a pair. One run per cell, except DeepEP without OV on node pair 1, which is the mean of two runs (1415.2 and 1414.4 ms, within 1 ms).

| Arm | Node pair 1, ms | vs DeepEP without OV, pair 1 | Node pair 2, ms | vs DeepEP without OV, pair 2 |
| --- | --- | --- | --- | --- |
| DeepEP | 1414.8 | | 1206.0 | |
| DeepEP, OV | 1415.6 | +0.1% | 1105.5 | -8.3% |
| Replication, scope `ep` | 1373.7 | -2.9% | 1016.9 | -15.7% |
| Replication, scope `ep`, OV | 1331.4 | -5.9% | 982.3 | -18.5% |
| Replication, scope `ep`, `moe_replica_async_comm: false` | 1449.0 | +2.4% | 1042.1 | -13.6% |

- **OV with replication** works and shortens the replication step by 3.1% on node pair 1 (1373.7 -> 1331.4 ms) and 3.4% on node pair 2 (1016.9 -> 982.3 ms); the two pairs agree.
- **OV with DeepEP** is not conclusive: +0.1% on node pair 1 and -8.3% on node pair 2, one OV run each. Do not read either as the gain of the overlap.
- **Asynchronous replica transfers**: `moe_replica_async_comm: false` adds 75.3 ms per step (5.5%) on node pair 1 and 25.2 ms (2.5%) on node pair 2.
- **Peak memory** (the same on both pairs): DeepEP 118.3 GB, DeepEP with OV 126.0 GB, replication 130.7 GB, replication with OV 136.4 GB.
- **Loss** is identical to the printed digits in all 11 runs at steps 1, 50, 100 and 150; the mock data is memorised, so this is no quality signal.
- **Plans**: every replication run has the same plan statistics (same seed and skew): the busiest GPU at 2.348 (at most 2.951) times the mean before planning and 1.003 (at most 1.012) after, with a median of 15 replicas per plan, 10 of them on the other node.

## Optional: EP communication overlap

`--overlap_moe_expert_parallel_comm true` with replication is allowed with Turbo DeepEP (see [Prerequisites](moe-expert-replication.md#prerequisites)). Besides a single-node DeepSeek-V3 proxy ([Results](moe-expert-replication.md#results)) and two nodes ([Two nodes, EP communication overlap](#two-nodes-ep-communication-overlap)), it was measured on a single node with the 4-layer Muse Spark proxy at EP8, this PR's code and the same Primus-Turbo #675 changes (forced skew -1.0, GBS 32, 150 steps, steps 51-150). All runs completed, with the same loss at step 1 in all six and step-150 losses within 9.1e-4.

With the overlap on in both arms, replication was 1.2% faster than DeepEP (955.1 against 966.6 ms, two runs each). The overlap made DeepEP 3.6% faster (1003.2 -> 966.6 ms) and replication 1.1% slower (945.1 -> 955.1 ms; one run without the overlap), and added 5-9 GB of peak memory (DeepEP 179.5 -> 184.8 GB, replication 184.0 -> 192.6 GB). It has not run on more than two nodes, and the configs leave it off. To try it, run an extra group A B B A with the flag added to both arms, and compare against the same group without it.

## Limitations

- NICs: the `ibv_reg_mr` failure and the two-node references are from `ionic` NICs; replication across nodes on `mlx5` has not been run. `bnxt` is not supported: Primus-Turbo at the pinned commit links only `-libverbs -lmlx5` and `libionic` (`tools/build_utils.py`), so its internode DeepEP cannot use a `bnxt` rocSHMEM build.
- Scope `node` takes the ranks per node from `LOCAL_WORLD_SIZE`. A launcher that starts one process per GPU (for example `srun` with GPU binding) makes every rank its own node, and scope `node` then places no replica.
- Scope `node` cannot move load between nodes. Under forced skew on two nodes it left the busiest GPU at 1.19 times the mean, against 1.003 with scope `ep`.
- Forced skew is a test setting: replication brings the busiest GPU to about the mean, which overstates the gain on real routing.
- Replication costs time even when it moves little. On two nodes, at bias -0.2 (busiest GPU at 1.255 times the mean before planning, steps 51-150), it was 7.3% slower than DeepEP in one job (84.8 ms per step: 1245.3 against 1160.5 ms) and 1.7% slower in another (15.9 ms: 973.8 against 957.9 ms). On real data at lr 3e-5, where routing stayed nearly even and no replica was placed, it was 1.6-2.1% slower (steps 51-150, 201-400 and 401-600).
- 4-layer proxy only. Slot memory grows with the number of MoE layers ([Memory](moe-expert-replication.md#memory)); the recipe's default layout for the full model is 16 nodes with PP2 and EP64.
- A real EP64 run is not measured on two nodes: there each GPU holds 16 experts instead of 4, and replicas can go to 15 GPUs instead of 63.
