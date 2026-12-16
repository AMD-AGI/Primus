###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################
"""Platform-independent initial weights and diffusion noise for the FLUX MXFP8 study (MI455X vs GB300).

The default FLUX init (dit.init_weights on the GPU) and the training / eval noise (torch.randn_like on the GPU) come
from the device RNG, whose values differ between CUDA and HIP (different Philox launch geometry and transcendental
implementations). With these switches both platforms draw the same values:

FLUX_PORTABLE_INIT=1 (registrations/flux.py, after dit.init_weights())
    every parameter that init_weights left random is overwritten with values from numpy.random.RandomState (legacy
    MT19937 stream, frozen by numpy's compatibility policy), float64 -> float32 on the CPU, then copied to the device:
      xavier_uniform_ weights (img_in, txt_in, block qkv / proj / mlp / linear1 / linear2): U(-a, a),
          a = sqrt(6 / (fan_in + fan_out))
      normal_(std=0.02) weights (time_in, vector_in, guidance_in MLPEmbedders): N(0, 0.02)
    parameters init_weights set to a constant (biases 0, modulation / final layer 0, RMSNorm 1) are left as they are
    (checked: all elements equal; hashed as shape + value). One RandomState per parameter, seeded with the first 16 bytes of
    sha256("flux-portable-init-v1|<seed>|<parameter name>"). A sha256 over all parameters (name + float32 bytes, in
    named_parameters order) is the cross-platform fingerprint; it is logged and written to $NUMBUG_OUT/portable_init.json.

FLUX_PORTABLE_NOISE=1 (models/flux/train_pipeline.py + utils.py)
    the latent sample eps (mean + exp(logvar / 2) * eps), the flow-matching noise and the training timesteps are drawn
    on the CPU from RandomState(sha256("flux-portable-noise-v1|<seed>|<key>|<tag>")), key set by the trainer:
      train: ("train", optimizer step, rank, micro-batch index)   eval: ("eval", eval batch index, rank)
    so an eval batch gets the same noise at every evaluation and on every platform / arm. eps and noise are float64
    standard normals -> float32 -> the compute dtype; timesteps = randint(0, 2^24) * 2^-24 (the float32 grid of
    torch.rand). Prompt dropout already uses Python's random module (portable) and is unchanged.
Both are off by default; with them off nothing here runs.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time

import numpy as np
import torch

INIT_VERSION = "flux-portable-init-v1"
NOISE_VERSION = "flux-portable-noise-v1"
CHUNK = 1 << 24

_KEY = [None]
LAST = {}  # tag -> md5 of the last draw (noiseids.jsonl in numbug_flux)


def init_on() -> bool:
    return os.environ.get("FLUX_PORTABLE_INIT", "0") == "1"


def noise_on() -> bool:
    return os.environ.get("FLUX_PORTABLE_NOISE", "0") == "1"


def _seed() -> int:
    return int(os.environ.get("FLUX_PORTABLE_SEED", os.environ.get("NUMBUG_SEED", os.environ.get("SEED", "10007"))))


def _noise_seed(kind) -> int:
    """Seed of the training noise draws: FLUX_PORTABLE_NOISE_SEED if set (a noise-only replicate: same init, same eval
    noise, different training eps / flow noise / timesteps), else _seed(). Eval keys always use _seed()."""
    v = os.environ.get("FLUX_PORTABLE_NOISE_SEED", "")
    return int(v) if v and kind == "train" else _seed()


def _rs(text: str) -> np.random.RandomState:
    d = hashlib.sha256(text.encode()).digest()[:16]
    return np.random.RandomState(np.frombuffer(d, dtype="<u4").astype(np.uint32))


# ------------------------------------------------------------------------------------------------------------- init
_XAVIER = [
    r"^(img_in|txt_in)\.weight$",
    r"^double_blocks\.\d+\.(img|txt)_attn\.(qkv|proj)\.weight$",
    r"^double_blocks\.\d+\.(img|txt)_mlp\.(0|2)\.weight$",
    r"^single_blocks\.\d+\.linear(1|2)\.weight$",
]
_NORMAL = [r"^(time_in|vector_in|guidance_in)\.(in_layer|out_layer)\.weight$"]


def _kind(name: str) -> str | None:
    if any(re.match(r, name) for r in _XAVIER):
        return "xavier"
    if any(re.match(r, name) for r in _NORMAL):
        return "normal"
    return None


@torch.no_grad()
def portable_init_(dit: torch.nn.Module) -> dict:
    """Overwrite the random parameters of a freshly initialized FLUX DiT (see module doc). Returns the fingerprint."""
    seed = _seed()
    t0 = time.time()
    fp = hashlib.sha256()
    n_rand = n_const = 0
    hash_on = int(os.environ.get("RANK", "0")) == 0  # fingerprint on rank 0 only (every rank draws the same values)
    for name, p in dit.named_parameters():
        kind = _kind(name)
        if kind is None:
            flat = p.detach().reshape(-1)
            if flat.numel() and not bool((flat == flat[0]).all()):
                raise RuntimeError(f"portable init: {name} is neither a known random parameter nor constant")
            v = None
            c = float(flat[0]) if flat.numel() else 0.0
            n_const += 1
        else:
            if p.dim() != 2:
                raise RuntimeError(f"portable init: {name} expected 2-D, got {tuple(p.shape)}")
            fan_out, fan_in = p.shape
            rs = _rs(f"{INIT_VERSION}|{seed}|{name}")
            n = p.numel()
            v = np.empty(n, dtype=np.float32)
            a = math.sqrt(6.0 / (fan_in + fan_out))
            for s in range(0, n, CHUNK):
                e = min(n, s + CHUNK)
                if kind == "xavier":
                    v[s:e] = rs.uniform(-a, a, e - s)
                else:
                    v[s:e] = rs.standard_normal(e - s) * 0.02
            v = v.reshape(p.shape)
            p.copy_(torch.from_numpy(v).to(device=p.device, dtype=p.dtype))
            n_rand += 1
        if hash_on:
            fp.update(name.encode())
            if v is None:  # constant parameter: hash shape + value, not the bytes
                fp.update(f"const{tuple(p.shape)}={c!r}".encode())
            else:
                fp.update(np.ascontiguousarray(v, dtype=np.float32).tobytes())
    rec = dict(version=INIT_VERSION, seed=seed, sha256=fp.hexdigest() if hash_on else None, random_params=n_rand, const_params=n_const,
               seconds=round(time.time() - t0, 1))
    out = os.environ.get("NUMBUG_OUT", "")
    if out and hash_on:
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "portable_init.json"), "w") as f:
            json.dump(rec, f)
    return rec


# ------------------------------------------------------------------------------------------------------------ noise
_PIN = os.environ.get("FLUX_PERF_PIN_H2D", "0") == "1"


def set_key(*key) -> None:
    _KEY[0] = key


def _key_text(tag: str) -> str:
    if _KEY[0] is None:
        raise RuntimeError("FLUX_PORTABLE_NOISE=1 but no noise key is set for this loss call (trainer path not wired)")
    return f"{NOISE_VERSION}|{_noise_seed(_KEY[0][0])}|{'|'.join(str(k) for k in _KEY[0])}|{tag}"


def _md5(a: np.ndarray) -> str:
    return hashlib.md5(a.tobytes()).hexdigest()


def randn_like(ref: torch.Tensor, tag: str) -> torch.Tensor:
    v = _rs(_key_text(tag)).standard_normal(ref.numel()).astype(np.float32)
    LAST[tag] = _md5(v)
    t = torch.from_numpy(v.reshape(ref.shape))
    if _PIN and ref.is_cuda:
        return t.pin_memory().to(device=ref.device, non_blocking=True).to(ref.dtype)
    return t.to(device=ref.device, dtype=ref.dtype)


def rand_timesteps(bsz: int) -> torch.Tensor:
    """float32 CPU tensor in [0, 1) on the 2^-24 grid (torch.rand's float32 grid)."""
    v = (_rs(_key_text("t")).randint(0, 1 << 24, bsz).astype(np.float64) * 2.0**-24).astype(np.float32)
    LAST["t"] = _md5(v)
    return torch.from_numpy(v)
