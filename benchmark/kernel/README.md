# Large Model Training Operator Benchmark

This benchmark focuses on evaluating the performance of key operators in large model training scenarios, including GEMM, Attention, and communication-related operators.


## How to run

### GEMM
GEMM benchmarks are now provided via the **Primus CLI benchmark suites** (see `docs/benchmark.md`):

```bash
# Single-shape GEMM
primus-cli direct -- benchmark gemm --M 4096 --N 4096 --K 4096 --dtype bf16 --duration 10

# Model-shape GEMM (dense / DeepSeek)
primus-cli direct -- benchmark gemm-dense --model Llama3.1_8B --dtype bf16
primus-cli direct -- benchmark gemm-deepseek --model Deepseek_V3 --dtype bf16
```

### Attention
Attention benchmarks are now provided via the **Primus CLI benchmark suite**:

```bash
primus-cli direct -- benchmark attention --backend flash --dtype bf16 --report-csv-path ./attention_benchmark.csv
```


### Fused AdamW
Compares `torch.optim.AdamW(fused=True)`, TE `FusedAdam` and Primus `TritonFusedAdamW` (swept over grid sizes) on Llama 3.1 8B parameter shapes. Peak memory is ~4 x 4 B x params (~130 GB for the full 8B); use `--layers` to shrink it and `--split` to emulate many small tensors.

```bash
python3 benchmark/kernel/optimizer/bench_fused_adamw.py --peak-bw-tbs 20
python3 benchmark/kernel/optimizer/bench_fused_adamw.py --layers 8 --split 64 --grids 0
```


### Turbo FP8 grouped GEMM tiles on gfx942
Checks `turbo_gg_fp8_gfx942_tuned_configs` on one MI300X/MI325X at the GPT-OSS-20B expert shapes: the forward kernel's time with Turbo's tiles, the patch's tiles and a few others (interleaved rounds), bitwise equality of the outputs, and forward/backward bitwise equality through Turbo's `grouped_gemm_fp8`. Writes a JSON to `--out`.

```bash
python3 benchmark/kernel/grouped_gemm/bench_gg_fp8_gfx942_tiles.py --out gg_fp8_gfx942_tiles.json
```

### Turbo FP8 expert wgrad on hipBLASLt
Checks `turbo_gg_fp8_wgrad_backend: hipblaslt` on one GPU at the GPT-OSS-20B expert shapes (fc1 N 5760, fc2 N 2880, K 2880, four experts of about 32768 or 40960 rows, HYBRID and E4M3). It times Turbo's Triton variable-K wgrad at beta=0, the hipBLASLt path and its parts, and Turbo's own hipBLASLt variable-K kernel. It sweeps the row chunk and the transpose tile. It checks the outputs against Triton and FP32. It then runs forward and backward through Turbo's `grouped_gemm_fp8` with and without the patch, and reports the extra memory. Writes a JSON to `--out`.

```bash
python3 benchmark/kernel/grouped_gemm/bench_gg_fp8_wgrad_hipblaslt.py --out gg_fp8_wgrad_hipblaslt.json
```

### Turbo FP8 expert forward and dgrad on hipBLASLt
Checks `turbo_gg_fp8_dgrad_backend: hipblaslt` on one GPU at the GPT-OSS-20B expert shapes (fc1 N 5760, fc2 N 2880 padded to 2944, K 2880 padded to 2944, four ragged experts of about 32768 or 40960 rows). It times all four calls (forward and dgrad of fc1 and fc2) on Turbo's Triton kernel (forward at the gfx942 tiles of `turbo_gg_fp8_gfx942_tuned_configs`) and on per-expert `torch._scaled_mm`. It sweeps the row chunk, times the dgrad with the weight copy made per call and cached, and with `--tunableop` the forward under PyTorch TunableOp. It checks the outputs against Triton. It then runs forward and backward through Turbo's `grouped_gemm_fp8` with the patch installed, over 5 micro-batches of one FP8 weight. Writes a JSON to `--out`.

```bash
python3 benchmark/kernel/grouped_gemm/bench_gg_fp8_dgrad_hipblaslt.py --tunableop --out gg_fp8_dgrad_hipblaslt.json
```

### RCCL
This benchmark evaluates the performance of commonly used communication primitives in large model training, including AllReduce, AllGather, ReduceScatter, Point-to-Point (P2P), and All2All operations.

To run it, simply configure the IP and PORT, then execute the script. Benchmark results will be automatically generated as multiple CSV files.
```
bash run_script.sh
```

#### FSDP
To run the fsdp profiling, you can use the following commands:
```
torchrun --master_addr "0.0.0.0"   \
        --master_port "1245"    \
        --nnodes=1                      \
        --node_rank=0                   \
        --nproc_per_node=8              \
    ./benchmark_fsdp.py            \
        --allgather-report-csv-path ./allgather_benchmark.csv \
        --reducescatter-report-csv-path ./reducescatter_benchmark.csv
```
To generate the rccl-test command without doing the real pytorch profile, for example
```
WORLD_SIZE=4 LOCAL_RANK=0 RANK=0 python ./benchmark_fsdp.py  -dry
```
The above python script will generate command for rccl test.

To launch single node rccl test, do the following:
```
# build and install rccl tests
git clone https://github.com/ROCm/rccl-tests.git
cd rccl-tests
make -j

# For multinode rccl-test, MPI is needed, please adjust the commands based on your env.
apt install -y openmpi-bin openmpi-common libopenmpi-dev
# We unset MPI HOME for building, as some docker env made the default env wrong
make clean && unset MPI_HOME &&  make MPI=1 -j

# example commands
HSA_NO_SCRATCH_RECLAIM=1 ./build/all_gather_perf -b  213909504  -e  213909504  -g 8 -d half
HSA_NO_SCRATCH_RECLAIM=1 ./build/reduce_scatter_perf -b  213909504  -e  213909504  -g 8 -d half
HSA_NO_SCRATCH_RECLAIM=1 ./build/reduce_scatter_perf -b  213909504  -e  213909504  -g 4 -d half

HSA_NO_SCRATCH_RECLAIM=1 mpirun --allow-run-as-root -np 4 --bind-to numa ./build/reduce_scatter_perf -b  213909504  -e  213909504  -g 1 -d half
```
To profile RCCL comm op in real workload, you can use the following setting:
```
export NCCL_DEBUG=TRACE
export NCCL_DEBUG_SUBSYS=COLL
```
Example output processing
```
$cat output/log_torchrun_pretrain_llama3_70B-pretrain.txt | grep opCount | grep att

```

Example trace for llama3 70B
```
cv350-zts-gtu-f15-18:86092:86620 [4] NCCL INFO ReduceScatter: opCount ce3 sendbuff 0x7f7a78400000 recvbuff 0x7f8429000000 acc (nil) count 106956800 datatype 9 op 4 root 0 c

cv350-zts-gtu-f15-18:86088:86640 [0] NCCL INFO AllGather: opCount c97 sendbuff 0x7ebe75600000 recvbuff 0x7ebe75600000 acc (nil) count 106956800 datatype 9 op 0 root 0 comm
```
##### Approximate model
The benchmark_fsdp.py is meant to be an approximate model, instead of an accurate model. For example, the real trace for llama3 70B shows element counts of 106956800 and the script shows 106954752, as 213909504/2. The difference is 0.002%.
