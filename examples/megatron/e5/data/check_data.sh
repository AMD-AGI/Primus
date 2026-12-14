#!/bin/bash
# Run on each platform after fetch_c4.py, and again after the first training steps (the Megatron index cache exists then).
# Compare the printed md5 lists between GB300 and MI455X: they must be identical, so both platforms train on the
# same tokens in the same order for a given seed.
# usage: check_data.sh <data dir, e.g. WORK/data/c4_e4_3b> [<Megatron data cache dir, e.g. WORK/cache>]
set -euo pipefail
D=$1; C=${2:-}
python3 - "$D" <<'PY'
import sys, numpy as np
d = sys.argv[1]
t = np.memmap(f"{d}/data/c4-train.en_6_sub_text_document.bin", dtype=np.int32, mode="r")
print(f"train tokens {t.size:,}  first {t[:8].tolist()}")
assert t.size >= 9984 * 32 * 8193, "need >= 2.62B tokens (one epoch)"
PY
(cd $D && md5sum data/*.bin data/*.idx tokenizer/*)
if [ -n "$C" ]; then (cd $C && find . -name '*.npy' | sort | xargs md5sum); fi
