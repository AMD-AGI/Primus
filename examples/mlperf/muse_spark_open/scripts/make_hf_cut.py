###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Build a depth cut of Muse Spark Open from the Hub for single-node development runs.

Keeps the first ``--layers`` decoder layers and every other tensor (embedding, head, final norm,
the whole vision tower and projector, the audio tower), and downloads only those tensors: each
shard's safetensors header is read with an HTTP range request, then the kept tensors' byte
ranges (about 116 GB of 1.6 TB for 4 layers). The config's ``text_config.num_hidden_layers``
becomes ``--layers`` and every per-layer list (``layer_types``, ``mlp_layer_types``,
``layer_rope_theta``, ...) keeps its first entries. This is the same model the Primus converter
builds from the full checkpoint with ``--num_layers <layers>``.

Output: an HF directory (config, tokenizer, processor, chat template, safetensors + index).

    HF_TOKEN=... python make_hf_cut.py --out /data/Muse-Spark-Open-816B-A42B-cut4 [--layers 4]
"""

import argparse
import concurrent.futures as cf
import json
import os
import re
import struct
import time
from pathlib import Path

REPO = "meta-models/Muse-Spark-Open-816B-A42B"
REVISION = "0fb02478b02565b2ce7fc57e6051c91172774ac9"
LAYER = re.compile(r"^(.*language_model\.layers)\.(\d+)\.")


def cut_config(cfg: dict, k: int) -> dict:
    """``cfg`` with ``k`` decoder layers: ``num_hidden_layers`` and every per-layer list cut."""
    cfg = json.loads(json.dumps(cfg))
    tc = cfg["text_config"]
    n = int(tc["num_hidden_layers"])
    if not 0 < k <= n:
        raise SystemExit(f"--layers {k}: the checkpoint has {n} decoder layers")
    for key, value in list(tc.items()):
        if isinstance(value, list) and len(value) == n:
            tc[key] = value[:k]
    tc["num_hidden_layers"] = k
    return cfg


def kept(name: str, k: int) -> bool:
    m = LAYER.match(name)
    return m is None or int(m.group(2)) < k


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    import requests
    from huggingface_hub import hf_hub_download, hf_hub_url, list_repo_files

    token = os.environ.get("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in list_repo_files(a.repo, revision=a.revision, token=token):
        if not f.endswith(".safetensors") and "/" not in f and not f.startswith("."):
            hf_hub_download(a.repo, f, revision=a.revision, local_dir=out, token=token)
    cfg = json.loads((out / "config.json").read_text())
    if int(cfg["text_config"]["num_hidden_layers"]) != a.layers or not (out / "cut.json").exists():
        (out / "config.json").write_text(json.dumps(cut_config(cfg, a.layers), indent=2))
    index = json.loads((out / "model.safetensors.index.json").read_text())
    by_shard = {}
    for name, shard in index["weight_map"].items():
        if kept(name, a.layers):
            by_shard.setdefault(shard, []).append(name)

    def get(url, start, end):
        for attempt in range(6):
            try:
                r = requests.get(url, headers={**headers, "Range": f"bytes={start}-{end}"}, timeout=600)
                r.raise_for_status()
                if len(r.content) == end - start + 1:
                    return r.content
            except requests.RequestException:
                pass
            time.sleep(2**attempt)
        raise SystemExit(f"range {start}-{end} of {url} failed")

    def copy_shard(shard):
        target = out / shard
        if target.exists():
            return shard, 0
        url = hf_hub_url(a.repo, shard, revision=a.revision)
        n = struct.unpack("<Q", get(url, 0, 7))[0]
        header = json.loads(get(url, 8, 8 + n - 1))
        base = 8 + n
        names = sorted(by_shard[shard], key=lambda t: header[t]["data_offsets"][0])
        new_header, blobs, offset = {}, [], 0
        for t in names:
            s, e = header[t]["data_offsets"]
            blobs.append(get(url, base + s, base + e - 1) if e > s else b"")
            new_header[t] = {
                "dtype": header[t]["dtype"],
                "shape": header[t]["shape"],
                "data_offsets": [offset, offset + (e - s)],
            }
            offset += e - s
        raw = json.dumps(new_header, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        tmp = target.with_suffix(".part")
        with open(tmp, "wb") as f:
            f.write(struct.pack("<Q", len(raw)))
            f.write(raw)
            for b in blobs:
                f.write(b)
        os.replace(tmp, target)
        return shard, offset

    total = 0
    with cf.ThreadPoolExecutor(a.workers) as pool:
        for shard, size in pool.map(copy_shard, sorted(by_shard)):
            total += size
            print(f"{shard}: {size / 2**30:.2f} GiB", flush=True)
    index["weight_map"] = {n: s for n, s in index["weight_map"].items() if kept(n, a.layers)}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    (out / "cut.json").write_text(json.dumps({"repo": a.repo, "revision": a.revision, "layers": a.layers}))
    print(
        f"cut of {a.layers} layers: {len(index['weight_map'])} tensors, {total / 2**30:.1f} GiB new -> {out}"
    )


if __name__ == "__main__":
    main()
