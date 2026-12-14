#!/usr/bin/env python3
"""[E4 copy of fetch_subset.py: + retry on failed range reads]
Fetch a small real-token slice of the MLPerf Llama 3.1 8B C4 dataset (Megatron MMIDIDX format).

Writes into OUT:
  data/c4-train.en_6_sub_text_document.{bin,idx}   first sequences of the train shard, <= TRAIN_BYTES of tokens
  data/c4-validation-91205-samples.en_text_document.{bin,idx}   full validation set (167 MB)
  tokenizer/{tokenizer.json, tokenizer_config.json, special_tokens_map.json, config.json, generation_config.json}
Only HTTP range reads of the 84 GB train .bin / 912 MB train .idx; nothing over ~0.5 GB is written.
"""
import os
import struct
import sys
import urllib.request

import numpy as np

OUT = sys.argv[1]
TRAIN_BYTES = int(sys.argv[2]) if len(sys.argv) > 2 else 512 << 20
DATA = "https://training.mlcommons-storage.org/llama3_1/datasets/c4/llama3_1_8b"
TOK = "https://training.mlcommons-storage.org/llama3_1/tokenizers/llama3_1_8b"
UA = {"User-Agent": "Wget/1.21.2"}


def get(url, start=None, end=None, tries=10):
    # E4: retry wrapper only (the CDN sometimes answers a range read with HTTP 200 / short body); data path unchanged.
    import time
    for i in range(tries):
        try:
            return _get(url, start, end)
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            print(f"retry {i + 1} {start}-{end}: {e}", flush=True)
            time.sleep(5 * (i + 1))


def _get(url, start=None, end=None):
    h = dict(UA)
    if start is not None:
        h["Range"] = f"bytes={start}-{end - 1}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
        if start is not None and r.status != 206:
            raise RuntimeError(f"{url}: HTTP {r.status}, range ignored")
        b = r.read(end - start) if start is not None else r.read()
    if start is not None and len(b) != end - start:
        raise RuntimeError(f"{url}: got {len(b)} bytes, wanted {end - start}")
    return b


def download(url, path, chunk=64 << 20):
    if os.path.exists(path):
        print("have", path)
        return
    tmp = path + ".part"
    h = dict(UA)
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(chunk)
            if not b:
                break
            f.write(b)
    os.rename(tmp, path)
    print("got", path, os.path.getsize(path))


os.makedirs(f"{OUT}/data", exist_ok=True)
os.makedirs(f"{OUT}/tokenizer", exist_ok=True)

for f in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "config.json", "generation_config.json"]:
    download(f"{TOK}/{f}", f"{OUT}/tokenizer/{f}")

v = "c4-validation-91205-samples.en_text_document"
download(f"{DATA}/{v}.idx", f"{OUT}/data/{v}.idx")
download(f"{DATA}/{v}.bin", f"{OUT}/data/{v}.bin")

# Train subset: parse the MMIDIDX header, take the first K sequences that fit in TRAIN_BYTES.
t = "c4-train.en_6_text_document"
hdr = get(f"{DATA}/{t}.idx", 0, 34)
magic, (version,), (dcode,), (nseq,), (ndoc,) = (
    hdr[:9], struct.unpack("<Q", hdr[9:17]), struct.unpack("<B", hdr[17:18]),
    struct.unpack("<Q", hdr[18:26]), struct.unpack("<Q", hdr[26:34]))
assert magic == b"MMIDIDX\x00\x00", magic
itemsize = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 8, 7: 4, 8: 2}[dcode]
print(f"train idx: version {version} dtype code {dcode} (itemsize {itemsize}) seqs {nseq} docs {ndoc}")
kmax = min(nseq, TRAIN_BYTES // (itemsize * 64) + 1)  # C4 averages ~470 tokens per sequence
lens = np.frombuffer(get(f"{DATA}/{t}.idx", 34, 34 + 4 * kmax), dtype=np.int32)
ptrs = np.frombuffer(get(f"{DATA}/{t}.idx", 34 + 4 * nseq, 34 + 4 * nseq + 8 * kmax), dtype=np.int64)
ends = ptrs + lens.astype(np.int64) * itemsize
assert ptrs[0] == 0 and np.all(ptrs[1:] == ends[:-1]), "pointers not contiguous"
k = int(np.searchsorted(ends, TRAIN_BYTES, side="right"))
docs_off = 34 + 12 * nseq
dprefix = np.frombuffer(get(f"{DATA}/{t}.idx", docs_off, docs_off + 8 * min(ndoc, k + 1)), dtype=np.int64)
# Keep whole documents only: cut K back to the last document boundary <= K.
k = int(dprefix[dprefix <= k][-1])
dsub = dprefix[dprefix <= k]
nbytes = int(ends[k - 1])
print(f"subset: {k} seqs, {len(dsub) - 1} docs, {nbytes} bytes, {nbytes // itemsize} tokens")
sub = "c4-train.en_6_sub_text_document"
with open(f"{OUT}/data/{sub}.idx.part", "wb") as f:
    f.write(magic + struct.pack("<Q", version) + struct.pack("<B", dcode))
    f.write(struct.pack("<Q", k) + struct.pack("<Q", len(dsub)))
    f.write(lens[:k].tobytes())
    f.write(ptrs[:k].tobytes())
    f.write(dsub.astype(np.int64).tobytes())
os.rename(f"{OUT}/data/{sub}.idx.part", f"{OUT}/data/{sub}.idx")
binp = f"{OUT}/data/{sub}.bin"
with open(binp + ".part", "wb") as f:
    step = 64 << 20
    for s in range(0, nbytes, step):
        f.write(get(f"{DATA}/{t}.bin", s, min(nbytes, s + step)))
os.rename(binp + ".part", binp)
tok = np.memmap(binp, dtype={1: np.uint8, 4: np.int32, 8: np.uint16}.get(dcode, np.int32), mode="r")
print("train bin", os.path.getsize(binp), "first tokens", tok[:8].tolist(), "max", int(tok.max()))
