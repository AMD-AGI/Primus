###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""Prepare TextVQA (facebook/textvqa, CC BY 4.0) for the Muse Spark Open image-QA SFT.

Downloads the pinned parquet shards of the Hub's parquet conversion, checks each file's sha256,
writes every image once (``images/<image_id>.jpg``, the original bytes) and one JSONL row per
question:

    {"question_id", "image", "question", "answer", "answers"}

``answer`` is the training target (``vqa_metric.training_answer``: the most frequent normalized
human answer, ties to the earliest, as its first raw occurrence); ``answers`` keeps the 10 human
answers for the accuracy. ``manifest.json`` records the revision, the shard checksums, the row
counts and the sha256 of each JSONL file, so a prepared directory can be checked against another.

    python prepare_textvqa.py --out /data/textvqa [--splits train validation] [--limit N]
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = "facebook/textvqa"
# refs/convert/parquet of facebook/textvqa (main: 30a47cfa557c996f64903f01250799d453be6215)
REVISION = "adeddaaa993f9f09c7ba460762c03628f37aa298"
SHARDS = {
    "train": {
        f"textvqa/train/{i:04d}.parquet": oid
        for i, oid in enumerate(
            [
                "f875ce0efa318d76",
                "877aa21c80c78b16",
                "976deaccfddeae06",
                "06204b150c95fec8",
                "96bee7466e0b0042",
                "fb71c97379631541",
                "a5bedfe49fd770c9",
                "7b8977280f84a6f9",
                "160ff83678f76495",
                "7c27bf8cb48fef3e",
                "245dd10e548c2f3c",
                "7fd0942a470d128c",
                "3a2c5678b100c16b",
                "5774fda5f9b21837",
                "dd2a554d43802bc4",
                "3c06f55b207c5e22",
                "0742acf7ad116971",
                "2ada60f07d2dec1c",
                "c98936064ba9a0a8",
            ]
        )
    },
    "validation": {
        f"textvqa/validation/{i:04d}.parquet": oid
        for i, oid in enumerate(["3f75f0e35b170329", "6e9ad72f7a3bad22", "e5c3156cbcb47fb6"])
    },
}
ROWS = {"train": 34602, "validation": 5000}  # the dataset card's split sizes


def sha256_of(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name, expected_prefix, cache):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION, cache_dir=cache)
    digest = sha256_of(path)
    if not digest.startswith(expected_prefix):
        raise SystemExit(f"{name}: sha256 {digest} does not start with the pinned {expected_prefix}")
    return path, digest


def prepare_split(split, out, cache, limit=None):
    import pyarrow.parquet as pq

    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from primus.backends.megatron.sft.vqa_metric import training_answer

    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows, shards = [], {}
    for name, oid in SHARDS[split].items():
        path, digest = fetch(name, oid, cache)
        shards[name] = digest
        for r in pq.read_table(path).to_pylist():
            img = r["image"]
            raw = img["bytes"] if isinstance(img, dict) else img
            target = img_dir / f"{r['image_id']}.jpg"
            if not target.exists():
                tmp = target.with_suffix(".tmp")
                tmp.write_bytes(raw)
                os.replace(tmp, target)
            answers = [str(a) for a in (r.get("answers") or [])]
            rows.append(
                {
                    "question_id": int(r["question_id"]),
                    "image": f"images/{r['image_id']}.jpg",
                    "question": r["question"],
                    "answer": training_answer(answers),
                    "answers": answers,
                }
            )
            if limit and len(rows) >= limit:
                break
        if limit and len(rows) >= limit:
            break
    rows.sort(key=lambda x: x["question_id"])
    if not limit and len(rows) != ROWS[split]:
        raise SystemExit(f"{split}: {len(rows)} rows, the dataset card says {ROWS[split]}")
    jsonl = out / f"{split}.jsonl"
    with open(jsonl, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{split}: {len(rows)} rows, {len(set(r['image'] for r in rows))} images -> {jsonl}", flush=True)
    return {"rows": len(rows), "jsonl_sha256": sha256_of(jsonl), "shards": shards}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output directory (images/, train.jsonl, validation.jsonl)")
    ap.add_argument("--splits", nargs="+", default=["train", "validation"], choices=sorted(SHARDS))
    ap.add_argument("--cache", default=None, help="Hugging Face cache for the parquet shards")
    ap.add_argument("--limit", type=int, default=None, help="first N rows per split (smoke tests only)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": REPO,
        "revision": REVISION,
        "license": "CC BY 4.0",
        "answer_rule": "most frequent normalized answer (TextVQA EvalAI processing), ties to the earliest, "
        "written as its first raw occurrence",
        "limit": a.limit,
        "splits": {},
    }
    old = out / "manifest.json"
    if old.exists():
        manifest["splits"] = json.loads(old.read_text()).get("splits", {})
    for split in a.splits:
        manifest["splits"][split] = prepare_split(split, out, a.cache, a.limit)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: v["rows"] for k, v in manifest["splits"].items()}), flush=True)


if __name__ == "__main__":
    main()
