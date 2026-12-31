###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Convert the released Muse Spark Open checkpoint, with its vision tower, into the Megatron
torch_dist checkpoint the recipe trains from (PRIMUS_PRETRAINED_CHECKPOINT). Run it once, before
the timed runs: the full model takes about 30 minutes on one node and writes 1.5 TB.
`run_with_slurm.sh --convert` runs it in the container on the first node. An existing output is
refused.

    python3 convert_checkpoint.py /data/Muse-Spark-Open-816B-A42B \\
        /data/megatron_checkpoints/Muse-Spark-Open-816B-A42B_native_torch_dist_vision
"""

import argparse
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("hf_dir", help="the released checkpoint (Hugging Face layout)")
    ap.add_argument("out_dir", help="the Megatron conversion (must not exist)")
    a = ap.parse_args()
    from primus.backends.megatron.checkpoint.native_loader_muse_spark import convert

    t = time.time()
    out = convert(a.hf_dir, a.out_dir, vision=True)
    print(f"converted {a.hf_dir} -> {out} in {time.time() - t:.0f} s", flush=True)


# Megatron's checkpoint writer spawns processes that re-import __main__
if __name__ == "__main__":
    main()
