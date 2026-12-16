###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""A depth cut of Muse Spark Open with random weights, for runs that measure speed, not accuracy.

The same HF directory as ``make_hf_cut.py`` (config cut to ``--layers`` decoder layers, every other
module: embedding, head, final norm, vision tower and projector, audio tower), with the weights
drawn by ``transformers``' own initialization (seeded) instead of downloaded, and saved by
``save_pretrained`` (the released checkpoint's tensor names and dtypes). The recipe then runs
unchanged: the posttrain hook converts it (with the vision tower and its size record) and trains.

The config: ``--processor-from``'s ``config.json`` (a directory holding the model's non-weight files:
config, tokenizer, processor, chat template; all of them are copied), else ``transformers``'
``MuseSparkConfig()`` defaults, the released model's sizes. The TextVQA data path needs the
tokenizer, processor and chat template, so a training run needs ``--processor-from`` (or the
repo's non-weight files, fetched with ``--repo`` and ``HF_TOKEN``).

    python make_random_hf_cut.py --out /data/Muse-Spark-Open-816B-A42B-random1 --layers 1 \\
        --processor-from /data/Muse-Spark-Open-816B-A42B-files
    HF_TOKEN=... python make_random_hf_cut.py --out ... --layers 1 --repo meta-models/Muse-Spark-Open-816B-A42B
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_hf_cut import REVISION, cut_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--processor-from", default=None, help="directory with the model's non-weight files")
    ap.add_argument("--repo", default=None, help="fetch the non-weight files from this Hub repo (HF_TOKEN)")
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-shard-size", default="5GB")
    a = ap.parse_args()

    import torch
    import transformers

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.repo:
        from huggingface_hub import hf_hub_download, list_repo_files

        token = os.environ.get("HF_TOKEN")
        for f in list_repo_files(a.repo, revision=a.revision, token=token):
            if not f.endswith(".safetensors") and f != "model.safetensors.index.json" and "/" not in f:
                if not f.startswith("."):
                    hf_hub_download(a.repo, f, revision=a.revision, local_dir=out, token=token)
    elif a.processor_from:
        for f in Path(a.processor_from).iterdir():
            if (
                f.is_file()
                and not f.name.endswith(".safetensors")
                and f.name != "model.safetensors.index.json"
            ):
                shutil.copy2(f, out / f.name)

    if (out / "config.json").exists():
        cfg = json.loads((out / "config.json").read_text())
    else:
        print("no config.json: transformers' MuseSparkConfig() defaults (no tokenizer or processor files)")
        cfg = transformers.AutoConfig.for_model("muse_spark").to_dict()
    cfg = cut_config(cfg, a.layers)
    config = transformers.AutoConfig.for_model(cfg.pop("model_type"), **cfg)

    torch.manual_seed(a.seed)
    model = transformers.AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
    # the released checkpoint's fp32 tensors (residual gates, router weight, its correction bias):
    # from_pretrained keeps them fp32, from_config does not
    fp32 = getattr(model, "_keep_in_fp32_modules_strict", None) or []
    for name, t in [*model.named_parameters(), *model.named_buffers()]:
        if any(m in name for m in fp32):
            t.data = t.data.float()
    n = sum(p.numel() for p in model.parameters())
    model.save_pretrained(out, max_shard_size=a.max_shard_size)
    (out / "cut.json").write_text(json.dumps({"random": True, "seed": a.seed, "layers": a.layers}))
    print(f"random cut of {a.layers} layers: {n / 1e9:.2f} B parameters -> {out}")


if __name__ == "__main__":
    main()
