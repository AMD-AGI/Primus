###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``online`` source: raw samples encoded on the fly by frozen encoders.

Scope: the mechanism (frozen roles, a dedicated stream, a dedicated generator, exact resume) with duck-typed
contracts, tested with fake encoders; the real-model routes (Wan 2.1, FLUX.1) are in :mod:`.encoders`.

Contracts:

* reader: ``reader.shapes`` is a list of ``(height, width, frames)``; ``reader.read(i)`` returns
  ``{"pixels": [C, T, H, W] float in [-1, 1], "prompt": str}`` (optionally ``"video_path"``); optional
  ``reader.fingerprint`` (a string identifying the dataset; default: a hash of the shapes, which sees neither names,
  captions nor pixels: a reader whose data can change between a save and a resume should give one that covers them).
* vae: ``vae.encode(pixels [B, C, T, H, W], generator=...) -> latents``. If ``encode`` takes ``generator`` it gets a
  dedicated ``torch.Generator`` seeded from ``(seed, the batch's sample indices)``: the noise draw of a stochastic
  latent sample is then reproducible after a resume and the global RNG is never touched. The latents are bit-equal
  when the encoder itself is bitwise repeatable (CPU); a GPU encoder's convolutions can round differently between
  calls, by a few ulp of its dtype. An encoder without the argument is called without it (its values are then not
  the same draw after a resume; the order still is).
* text encoder: ``encode(list[str]) -> (embeds [B, L, D], mask [B, L])`` where ``mask`` is the tokenizer attention
  mask. A bare tensor is refused: "non-zero rows" is not a mask for an encoder that pads with non-zero values.

The in-tree routes (:mod:`.encoders`, ``primus_diffusion_data.online.route: wan | flux``) implement these contracts
for the released Wan 2.1 / FLUX.1 pipelines; ``reader`` / ``vae`` / ``text_encoder`` callables still override any role.
The Wan route encodes the posterior mean unless ``online.sample: true`` asks for the seeded sample described above.
Every route logs one INFO line when its encoders are loaded (model, dtype, device) and the source logs one on its
first encode call, so a run log shows whether encoders were in the loop.

The encoders are frozen roles (:func:`freeze`: eval, no gradients, on their device, ``no_grad`` around every call); a
caller holding the engine can register them with ``engine.add_frozen_role(name, module)``, which does the same.

Threading. Encoding runs in the prefetch thread, which binds the current CUDA device and does the encoder work on its
own CUDA stream, host-synchronised on an event before the batch is queued; the consuming thread then calls
``record_stream`` on every tensor so the allocator does not recycle a block the training stream still reads. The
encoder work is decoupled from the training thread (host work, reads and launches overlap the step), but both streams
share the device's compute: with GPU-saturating kernels on both sides there is no speedup (see ``test_data_gpu.py``). Adapters get **GPU tensors** from this source (on the encoders' device).

GPU memory: the VAE and the text encoder stay resident for the whole run (a T5/UMT5-XXL in bf16 is about 10 GB).
``text_encoder_device: cpu`` keeps the text encoder on the host (slower; its embeddings are moved to the VAE's device).
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import logging
from typing import Any, List, Mapping, Optional

import numpy as np
import torch

from primus.backends.diffusion.diffusers.data.config import DataConfig
from primus.backends.diffusion.diffusers.data.latents import finish_batch
from primus.backends.diffusion.diffusers.data.sampler import compact_shapes
from primus.backends.diffusion.diffusers.data.source import BatchSource, fingerprint_of

_LOG = logging.getLogger(__name__)


def announce(msg: str) -> None:
    """One INFO line in the run log (rank 0, as the other ``[Primus:Diffusion]`` notices); plain logging as a fallback."""
    try:
        from primus.core.utils.module_utils import log_rank_0

        log_rank_0(msg)
    except Exception:  # noqa: BLE001  # logging must never fail a data thread
        _LOG.info(msg)


def describe(obj: Any) -> str:
    """``Type(dtype, device)`` of an encoder: its own ``describe()`` when it has one, else the first parameter."""
    own = getattr(obj, "describe", None)
    if callable(own):
        return own()
    p = next(iter(obj.parameters()), None) if isinstance(obj, torch.nn.Module) else None
    return type(obj).__name__ + (f"(dtype={p.dtype}, device={p.device})" if p is not None else "")


def freeze(module: Any, device: Optional[str] = None) -> Any:
    """Frozen-role treatment of an encoder: eval mode, no gradients, moved to ``device``. Plain objects pass through."""
    if isinstance(module, torch.nn.Module):
        module.requires_grad_(False)
        module = module.eval()
        if device is not None:
            module = module.to(device)
    return module


def load_callable(spec: str):
    mod, _, attr = spec.partition(":")
    if not mod or not attr:
        raise ValueError(f"{spec!r} must look like 'pkg.module:callable'")
    return getattr(importlib.import_module(mod), attr)


def _accepts_generator(fn: Any) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "generator" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def _tensors(obj: Any):
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, Mapping):
        for v in obj.values():
            yield from _tensors(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _tensors(v)


def _flat(batch: Mapping[str, Any], prefix: str = ""):
    for k, v in batch.items():
        if torch.is_tensor(v):
            yield prefix + k, v
        elif isinstance(v, Mapping):
            yield from _flat(v, prefix + k + ".")


class OnlineEncodingSource(BatchSource):
    def __init__(
        self,
        reader: Any,
        vae: Any,
        text_encoder: Any,
        cfg: Optional[DataConfig] = None,
        dp_rank: int = 0,
        dp_size: int = 1,
        adapter: Any = None,
        device: Optional[str] = None,
    ):
        cfg = cfg or DataConfig()
        self.reader, self.adapter, self.device = reader, adapter, device
        text_device = "cpu" if cfg.text_encoder_device == "cpu" else device
        self.vae, self.text_encoder = freeze(vae, device), freeze(text_encoder, text_device)
        self._vae_takes_generator = _accepts_generator(getattr(self.vae, "encode", None))
        self._cuda_stream = None
        self._announced = False
        ids, table = compact_shapes(reader.shapes)
        fp = getattr(reader, "fingerprint", None) or fingerprint_of(ids, extra=repr(table))
        super().__init__(ids, table, cfg, dp_rank, dp_size, str(fp))

    @property
    def _cuda(self) -> bool:
        return self.device is not None and torch.device(self.device).type == "cuda"

    @property
    def device_batches(self) -> bool:
        return self._cuda  # encoded on the GPU: the batch is born there

    def _thread_init(self) -> None:
        if self._cuda:
            torch.cuda.set_device(torch.device(self.device))
            self._cuda_stream = torch.cuda.Stream(torch.device(self.device))

    def _received(self, batch: Mapping[str, Any]) -> None:
        if self._cuda_stream is not None:
            current = torch.cuda.current_stream(torch.device(self.device))
            for t in _tensors(batch):
                if t.is_cuda:
                    t.record_stream(current)

    def _generator(self, indices: List[int]) -> torch.Generator:
        seed = np.random.SeedSequence([self.cfg.seed & ((1 << 63) - 1), *indices]).generate_state(
            1, dtype=np.uint64
        )
        dev = torch.device(self.device) if self.device is not None else torch.device("cpu")
        return torch.Generator(device=dev).manual_seed(int(seed[0] % (1 << 63)))

    def _build(self, indices: List[int]) -> Mapping[str, Any]:
        samples = self._read_all(self.reader.read, indices)
        try:
            pixels = torch.stack([s["pixels"] for s in samples])
        except RuntimeError as exc:
            raise ValueError("the samples of a batch differ in shape: use bucketing 'shape'") from exc
        prompts = [s.get("prompt", "") for s in samples]
        for i, prompt in enumerate(prompts):
            if not isinstance(prompt, str):  # str() would turn None into the prompt "None"
                raise ValueError(
                    f"the reader's sample {indices[i]} ({samples[i].get('video_path', '')}) has a prompt that is not a "
                    f"string: {type(prompt).__name__} ({prompt!r})"
                )
        stream = (
            torch.cuda.stream(self._cuda_stream)
            if self._cuda_stream is not None
            else contextlib.nullcontext()
        )
        with stream, torch.no_grad():
            if self.device is not None:
                pixels = pixels.to(self.device)
            batch = self._encode(pixels, prompts, indices, samples)
        if self._cuda_stream is not None:
            ev = torch.cuda.Event()
            ev.record(self._cuda_stream)
            ev.synchronize()
        if not self._announced:
            self._announced = True
            announce(
                f"[Primus:Diffusion] online source first encode call: vae={describe(self.vae)}, "
                f"text_encoder={describe(self.text_encoder)}, pixels={tuple(pixels.shape)} {pixels.dtype}, "
                f"batch={ {k: tuple(v.shape) for k, v in _flat(batch)} }"
            )
        return batch

    def _encode(
        self, pixels: torch.Tensor, prompts: List[str], indices: List[int], samples: list
    ) -> Mapping[str, Any]:
        """Encoders and adapter on the (already device-side) pixels, inside the source's stream and ``no_grad``. A
        subclass with another batch contract (Flux: posterior ``mean`` / ``logvar``) overrides this."""
        kw = {"generator": self._generator(indices)} if self._vae_takes_generator else {}
        latents = self.vae.encode(pixels, **kw)
        out = self.text_encoder.encode(prompts)
        if not (isinstance(out, (tuple, list)) and len(out) == 2):
            raise ValueError(
                "the text encoder must return (embeds, attention_mask): the non-zero rows of a bare tensor "
                "are not a mask for an encoder that pads with non-zero values"
            )
        text, mask = out
        if self.device is not None:
            text, mask = text.to(self.device), mask.to(self.device).bool()
        raw = {
            "latents": latents, "text_embeds": text, "text_mask": mask, "prompts": prompts,
            "video_paths": [str(s.get("video_path", "")) for s in samples],
            "bucket": tuple(self.reader.shapes[indices[0]]),
        }  # fmt: skip
        return finish_batch(raw, self.adapter)  # the adapter runs on the same stream
