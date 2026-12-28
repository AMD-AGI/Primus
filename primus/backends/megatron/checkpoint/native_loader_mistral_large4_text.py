###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Native, bridge-free converter: Mistral Large 4 (``mistral_large4_text``) consolidated
block-FP8 checkpoint -> Megatron-Core (Primus's ``MistralLarge4Model``).

Same three entry points as ``native_loader_llama.py`` / ``native_loader_deepseek.py``
(``derive_megatron_fields``, ``build_margs``, ``build_mcore_state_dict``) plus
``build_model`` (the model is Primus's own ``MistralLarge4Model``, not ``GPTModel``; ``convert``
and the parity tests build it with this function) and ``convert`` (the posttrain
hook's in-process entry, through ``native_convert_common.load_validate_save``).

Checkpoint specifics:

* Mistral native names in ``consolidated-*.safetensors`` (``config.json`` names the index in
  ``transformers_weights``), not HF names; ``ConsolidatedStore`` reads that index.
* Most linears are FP8 e4m3 with 128x128 block scales in ``<name>.qscale_weight``:
  ``W = fp8 * scale`` per block (``dequant_block_fp8``); the scales are consumed with their
  weight. ``kv_a`` / ``kv_b`` / indexer ``wk`` / ``weights_proj`` / norms / router / head are
  bf16.
* Layer kinds follow the config's per-layer lists: NoPE layers (``kv_a`` 512 rows,
  ``kv_b`` 64*(128+128) rows), KV-sharing consumers (no ``kv_a`` / ``kv_a_norm``), shared
  indexer layers (no indexer).
* Experts: ``fc1 = cat[w1 (gate), w3 (up)]``, ``fc2 = w2``, one ``SequentialMLP`` expert each
  (the converter builds without grouped GEMM; torch_dist keys are the same, so training loads
  them into Primus-Turbo grouped GEMM).
* Vocab: padded at conversion to a multiple of ``make_vocab_size_divisible_by`` x the
  fine-tune's TP (``tensor_parallel_size``), as training pads it.
* The vision tower, projector and DSpark MTP head (``vision_encoder.*``, ``patch_merger.*``,
  ``pre_mm_projector_norm.*``, ``vision_language_adapter.*``, ``mtp_dspark.*``) are not
  part of this text model: they are recognised and skipped explicitly.

Memory: tensors are read in fp32 and copied into the model's own tensors (no second copy of the
weights), and the torch_dist save writes the model's tensors without cloning them
(``save_without_copies``). The routed experts of a layer are read by EXPERT_WORKERS threads at once,
so up to that many experts' fp32 temporaries (w1, w3, w2 and the fc1 concatenation) are alive beside
the model. ``ConsolidatedStore`` reads each tensor with ``os.preadv`` (no memory map of the 1 TB
release) and drops the pages it read from the page cache, so page-cache pressure cannot fault a
mapped page (SIGBUS) while the model fills host memory. The conversion runs in one process
(TP = PP = EP = 1) and saves a ``torch_dist`` checkpoint, written by SAVE_WRITER_THREADS threads,
which Megatron reshards to the training layout when it loads. The model is held on the host in
params_dtype: the 16-layer cut needs ~420 GiB in bf16, the full 1T-parameter text model ~2 TiB, so
convert it on a host with at least that much RAM.

"""

import argparse
import contextlib
import errno
import faulthandler
import functools
import json
import logging
import math
import os
import pickle
import shutil
import socket
import struct
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from types import SimpleNamespace

import torch
from torch.distributed.checkpoint.api import CheckpointException

from primus.backends.megatron.checkpoint import native_convert_common as common
from primus.backends.megatron.checkpoint.native_registry import dtype_name

# the Megatron-free layout module: this loader imports before Megatron is on sys.path
from primus.backends.megatron.core.models.mistral_large4.mistral_large4_layout import (
    MODEL_TYPE,
    first_k_dense_count,
    hf_layer_lists,
    moe_layer_freq_list,
    num_hidden_layers,
    text_config,
    write_layout_config,
)
from primus.core.utils.flag_utils import bool_flag, is_unset

# ---------------------------------------------------------------------------
# Save with retry of a failed write (used by convert())
# ---------------------------------------------------------------------------
SAVE_ATTEMPTS = 3


# Deterministic write failures: another full write would fail the same way, so they are never
# retried. A full disk or quota, a permission or read-only volume, an object torch cannot
# serialise. (torch also reports a full disk as "unexpected pos": that text alone is retried,
# but only while the volume still holds the whole checkpoint, see _no_room_for_retry.)
_DETERMINISTIC_TEXT = (
    "No space left on device",
    "Disk quota exceeded",
    "Permission denied",
    "Read-only file system",
    "PicklingError",
    "can't pickle",
    "cannot pickle",
)
# torch's DCP writer text for a failed write position (a full disk or an intermittent writer error)
_UNEXPECTED_POS = "unexpected pos"
# the intermittent writer failures a retry can fix: torch's "[enforce fail at
# inline_container.cc] unexpected pos" and Megatron's async writer RuntimeError('Worker failure')
_RETRYABLE_TEXT = (_UNEXPECTED_POS, "Worker failure")
# OSError by errno: a transient network-filesystem error (NFS / Lustre) is retried;
# any other OSError (ENOSPC, EDQUOT, EROFS, EACCES, EPERM, unknown) is deterministic
_TRANSIENT_ERRNOS = frozenset(
    getattr(errno, name)
    for name in ("EIO", "ESTALE", "ETIMEDOUT", "ECONNRESET", "ECONNABORTED", "EAGAIN", "EINTR", "EBUSY")
    if hasattr(errno, name)
)


def _failure_chain(e):
    """``e``, the exceptions it was raised from, and the per-rank errors a DCP
    ``CheckpointException`` holds (``failures``), each once."""
    seen, todo, out = set(), [e], []
    while todo:
        x = todo.pop()
        if x is None or id(x) in seen:
            continue
        seen.add(id(x))
        out.append(x)
        todo.extend((x.__cause__, x.__context__))
        if isinstance(x, CheckpointException):
            for wrapped in (getattr(x, "failures", None) or {}).values():
                todo.append(wrapped[0] if isinstance(wrapped, tuple) else wrapped)
    return out


def _retryable_write_failure(e) -> bool:
    """True only for an intermittent writer failure (``_RETRYABLE_TEXT``, or an ``OSError`` with a
    transient errno, ``_TRANSIENT_ERRNOS``) with nothing deterministic anywhere in ``e``'s chain: no
    other ``OSError`` (ENOSPC, EDQUOT, EACCES, EROFS, ...), no pickling error, no
    ``_DETERMINISTIC_TEXT``. A bare ``CheckpointException`` whose rank errors name neither is not
    retried: a rewrite of the whole checkpoint would fail again."""

    chain = _failure_chain(e)
    messages = [str(x) for x in chain]
    transient = False
    for x, message in zip(chain, messages):
        if any(t in message for t in _DETERMINISTIC_TEXT) or isinstance(x, pickle.PicklingError):
            return False
        if isinstance(x, OSError):
            if x.errno not in _TRANSIENT_ERRNOS:
                return False
            transient = True
    return transient or any(t in message for message in messages for t in _RETRYABLE_TEXT)


# a retry of an "unexpected pos" write failure needs this much more free space than the
# checkpoint's size (another writer may share the volume; the estimate is per tensor)
RETRY_SPACE_MARGIN = 1.10


def _no_room_for_retry(model, save_dir, e) -> bool:
    """For a write failure that names torch's "unexpected pos" (a full disk or an intermittent
    writer error: torch reports both alike): True when ``save_dir`` now has less free space than
    ``RETRY_SPACE_MARGIN`` times the checkpoint (``common.checkpoint_bytes``), i.e. the disk most
    likely filled up during the write. Other failures, and a model that cannot be sized, give False."""
    if not _names_unexpected_pos(e):
        return False
    try:
        need = common.checkpoint_bytes(model)
        free = shutil.disk_usage(save_dir).free
    except Exception:  # noqa: BLE001 - no estimate: keep the retry decision as it is
        return False
    return free < need * RETRY_SPACE_MARGIN


def _names_unexpected_pos(e) -> bool:
    """``e``, an exception in its cause chain, or a per-rank error of a DCP ``CheckpointException``
    (``_failure_chain``, the same set ``_retryable_write_failure`` reads) names torch's
    "unexpected pos"."""
    return any(_UNEXPECTED_POS in str(x) for x in _failure_chain(e))


def _is_torch_dist(margs) -> bool:
    """The conversion writes Megatron's distributed checkpoint (``torch_dist``), not the legacy
    per-rank one (``torch``)."""
    return margs.ckpt_format == "torch_dist"


def _save_with_retry(model, sd, consumed, store, margs, save_dir, log):
    """``load_validate_save`` with up to SAVE_ATTEMPTS tries of the write only.

    ``load_validate_save`` writes a ``torch_dist`` checkpoint straight into ``release/`` (a
    ``torch`` one into ``iter_<n>``). A failure before the write starts (the mapping check, a
    refused target) is raised at once. A failure after it started (the directory the save writes
    was created by this attempt) is retried, after removing only what that save wrote (that
    directory and the tracker file), only when ``_retryable_write_failure`` holds: a transient
    network-filesystem errno, or an intermittent writer text (torch's "unexpected pos", Megatron's
    async ``Worker failure``) with no deterministic text beside it. An "unexpected pos" is not
    retried when the volume has no room for another full write (``_no_room_for_retry``: a full
    disk gives the same text). After the last attempt the partial directory is removed too, so
    the next conversion starts clean. Any other error after the write started (no space left on
    device, a validation error, a bare ``CheckpointException`` naming neither) is raised at once,
    after removing that directory, as another full write would fail the same way. Nothing else in ``save_dir``
    is touched. An earlier, complete conversion (a tracker file) is refused; an interrupted
    ``release/`` without a tracker file is set aside first (``set_aside_interrupted_release``,
    as ``load_validate_save`` would), so every ``release/`` the attempts see is their own.
    """
    dist = _is_torch_dist(margs)
    if dist:
        written = os.path.join(save_dir, "release")
    else:
        written = os.path.join(save_dir, f"iter_{int(margs.iteration):07d}")
    tracker = os.path.join(save_dir, common.TRACKER_FILENAME)
    earlier = common.tracked_ckpt_dir(save_dir)
    if earlier is not None or (not dist and os.path.exists(written)):
        raise RuntimeError(f"{earlier or written} exists: refusing to overwrite an earlier conversion")
    if dist:
        # a leftover tracker-less release/ is moved aside before the first attempt: a failure of
        # the first write is then retried and its partial release/ removed like any other's
        common.set_aside_interrupted_release(save_dir, log)
    for attempt in range(1, SAVE_ATTEMPTS + 1):
        existed = os.path.exists(written)
        try:
            common.load_validate_save(model, sd, consumed, store, margs, save_dir, log)
            return
        # CheckpointException derives from BaseException, not Exception: caught by name
        except (Exception, CheckpointException) as e:  # noqa: BLE001 - only a started write is retried
            if existed or not os.path.exists(written):
                raise  # the write never started (mapping error or refused target): nothing of ours
            # the write started: what it wrote is removed in every case
            shutil.rmtree(written, ignore_errors=True)
            if os.path.exists(written):
                # partial removal (EBUSY, NFS silly-rename): a retry would see it as pre-existing and
                # report the write as never started; stop here, naming what is left
                raise RuntimeError(
                    f"Mistral Large 4: the failed checkpoint write left {written} that could not be removed; "
                    "remove it and convert again"
                ) from e
            if os.path.isfile(tracker):
                os.remove(tracker)
            if not _retryable_write_failure(e):
                raise  # a deterministic error (no space, validation): another full write would fail too
            if _no_room_for_retry(model, save_dir, e):
                # torch reports a disk that filled during the write only as "unexpected pos": with
                # the partial write removed, the volume must still hold the whole checkpoint with
                # margin, or the failure is taken as a full disk (no further multi-TiB rewrite)
                raise RuntimeError(
                    f"{margs.ckpt_format} write to {save_dir} failed ({e!r}) and the volume has no room "
                    f"for another full write ({common._free_space_text(save_dir)}); most likely the disk "
                    "filled up. Set native_ckpt_out (or DATA_PATH) to a volume with room."
                ) from e
            log(
                f"{margs.ckpt_format} write failed (attempt {attempt} of {SAVE_ATTEMPTS}): {e!r}; "
                f"{save_dir}: {common._free_space_text(save_dir)}"
            )
            if attempt == SAVE_ATTEMPTS:
                raise


# release components that are not part of the text decoder (not converted)
NOT_TEXT_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "mtp_dspark.",
)
FP8_BLOCK = 128
# threads that read and dequantise one MoE layer's experts at once (build_mcore_state_dict)
EXPERT_WORKERS = 16
# progress log cadence of build_mcore_state_dict (layers)
LOG_EVERY_LAYERS = 8


# ---------------------------------------------------------------------------
# Consolidated (Mistral-format) safetensors store with block-FP8 dequantisation
# ---------------------------------------------------------------------------
def dequant_block_fp8(w: torch.Tensor, scale: torch.Tensor, block: int = FP8_BLOCK) -> torch.Tensor:
    """``W = fp8 * scale`` per ``block x block`` tile (fp32 result); ``scale`` [ceil(r/b), ceil(c/b)].

    When both dims are multiples of ``block`` (every quantised weight of the release) the scale is
    broadcast over a ``[r/b, b, c/b, b]`` view: one pass, no expanded copy of the scale. The input
    is never modified."""
    rows, cols = w.shape
    expected = (-(-rows // block), -(-cols // block))
    if tuple(scale.shape) != expected:
        # a scale on another block grid would dequantise to wrong weights without an error
        raise ValueError(
            f"block-FP8 scale shape {tuple(scale.shape)} does not match weight {(rows, cols)} with "
            f"{block}x{block} blocks (expected {expected})"
        )
    if rows % block == 0 and cols % block == 0:
        # out of place: the input may be a store's cached tensor (w.float() is w for fp32)
        out = w.float().view(rows // block, block, cols // block, block) * scale.float()[:, None, :, None]
        return out.view(rows, cols)
    s = scale.float().repeat_interleave(block, dim=0)[:rows].repeat_interleave(block, dim=1)[:, :cols]
    return w.float() * s


# the release's weight index when config.json names none (transformers_weights)
DEFAULT_INDEX = "consolidated.safetensors.index.json"


# safetensors header dtype names -> torch dtypes (the release uses F8_E4M3, BF16 and F32)
_ST_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
    "F8_E4M3": getattr(torch, "float8_e4m3fn", None),
    "F8_E5M2": getattr(torch, "float8_e5m2", None),
}
# bytes per preadv call: large enough to stream at disk speed, small enough to retry a short read
_READ_CHUNK = 1 << 30


def read_safetensors_header(path: str):
    """``(header, data_start)`` of a safetensors file: its JSON header (tensor name -> dtype, shape,
    data_offsets; ``__metadata__`` dropped) and the file offset its tensor data starts at."""
    with open(path, "rb") as f:
        head = f.read(8)
        if len(head) != 8:
            raise ValueError(f"{path}: not a safetensors file (no header length)")
        n = struct.unpack("<Q", head)[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


class ConsolidatedStore(common.SafetensorsStore):
    """``SafetensorsStore`` over the index config.json names in ``transformers_weights``
    (``consolidated.safetensors.index.json``; the base store reads only
    ``model.safetensors.index.json``, so the constructor sets the weight map itself).

    Tensors are read with ``os.preadv`` (in ``_READ_CHUNK`` pieces) into memory of their own, not through ``safe_open``'s
    memory map: the full release is ~1 TB, and a fault on a mapped page of a network file system
    that cannot be served under host-memory pressure kills the process with SIGBUS, where a read error
    is an exception. After each read the file's pages
    are dropped from the page cache (``POSIX_FADV_DONTNEED``), so the converter's memory is the
    model plus the tensors in flight, not the model plus the checkpoint's cached pages.
    ``read_weight`` (the converter's one read path, for this store and the base one) dequantises
    FP8 weights with their ``qscale_weight``. Reads are thread-safe (one descriptor per file,
    positional reads)."""

    def __init__(self, hf_dir: str):
        cfg = common.read_hf_config(hf_dir)
        configured = cfg.get("transformers_weights")
        name = configured or DEFAULT_INDEX
        index = os.path.join(hf_dir, name)
        if not os.path.isfile(index):
            # the converter maps Mistral-native names (layers.N.attention.wq.weight, ...); an
            # HF-layout copy (model.layers.N.self_attn...) has none of them, so it is refused here
            # instead of failing on the first missing key
            how = "config.json's transformers_weights" if configured else "the default"
            raise FileNotFoundError(
                f"Mistral Large 4 converter: {index} ({how}) is missing. It reads the release's Mistral "
                "consolidated layout (consolidated-*.safetensors and their index); an HF-layout copy "
                "(model.safetensors.index.json, HF tensor names) is not supported."
            )
        self.hf_dir = hf_dir
        self._lock = threading.Lock()
        self._headers = {}  # file -> (header, data_start)
        self._fds = {}  # file -> read-only descriptor
        self._single = None
        self._bin_cache = None
        with open(index) as f:
            self._name_to_file = {k: os.path.join(hf_dir, v) for k, v in json.load(f)["weight_map"].items()}

    def close(self):
        """Close every cached descriptor. Idempotent; a later read opens the file again."""
        lock = getattr(self, "_lock", None)
        if lock is None:  # __init__ refused the snapshot before the store was set up
            return
        with lock:
            fds, self._fds = self._fds, {}
            self._headers = {}
        for fd in fds.values():
            with contextlib.suppress(OSError):
                os.close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __del__(self):
        with contextlib.suppress(Exception):
            self.close()

    def _file(self, path: str):
        """``(fd, header, data_start)`` of ``path``, opened and parsed once."""
        with self._lock:
            if path not in self._fds:
                self._headers[path] = read_safetensors_header(path)
                self._fds[path] = os.open(path, os.O_RDONLY)
            header, data_start = self._headers[path]
            return self._fds[path], header, data_start

    def _entry(self, name: str):
        path = self._name_to_file[name]
        fd, header, data_start = self._file(path)
        if name not in header:
            raise KeyError(f"{name} is in the weight index but not in {path}")
        return path, fd, header[name], data_start

    def stored_dtype(self, name: str) -> str:
        """The safetensors dtype name ``name`` is stored in (``F8_E4M3``, ``BF16``, ...)."""
        return self._entry(name)[2]["dtype"]

    def read_raw(self, name: str) -> torch.Tensor:
        """``name`` as stored (its own memory, no file mapping)."""
        path, fd, entry, data_start = self._entry(name)
        dtype = _ST_DTYPES.get(entry["dtype"])
        if dtype is None:
            raise ValueError(f"{name} in {path}: unsupported safetensors dtype {entry['dtype']!r}")
        begin, end = entry["data_offsets"]
        nbytes = end - begin
        buf = torch.empty(nbytes, dtype=torch.uint8)
        view = memoryview(buf.numpy())
        done, offset = 0, data_start + begin
        while done < nbytes:
            got = os.preadv(fd, [view[done : min(nbytes, done + _READ_CHUNK)]], offset + done)
            if got <= 0:
                raise OSError(f"{path}: short read of {name} ({done} of {nbytes} bytes)")
            done += got
        if nbytes and hasattr(os, "posix_fadvise"):
            with contextlib.suppress(OSError):  # advice only: a file system may not take it
                os.posix_fadvise(fd, offset, nbytes, os.POSIX_FADV_DONTNEED)
        return buf.view(dtype).reshape(entry["shape"])

    def has(self, name: str) -> bool:
        return name in self._name_to_file

    def get(self, name: str, dtype) -> torch.Tensor:
        return self.read_raw(name).to(dtype)


def _stored_is_fp8(store, name: str) -> bool:
    """Whether ``name`` is stored as a float8 tensor (read from the safetensors header, no data).
    A store that is not a ``SafetensorsStore`` (a test's dict store) says it with ``is_fp8``."""
    if not isinstance(store, common.SafetensorsStore):
        return bool(getattr(store, "is_fp8", lambda n: False)(name))
    if isinstance(store, ConsolidatedStore):
        return store.stored_dtype(name).upper().startswith("F8")
    if store._bin_cache is not None:
        return "float8" in str(store._bin_cache[name].dtype)
    path = store._single if store._single is not None else store._name_to_file[name]
    return str(store._handle(path).get_slice(name).get_dtype()).upper().startswith("F8")


def read_weight(store, name: str, dtype, consumed: set) -> torch.Tensor:
    """``name`` in ``dtype``, dequantised (in fp32) with its ``<name minus .weight>.qscale_weight``
    block scales. An FP8 tensor without that scale is refused (a missing shard or a renamed key would
    otherwise be cast without scaling: wrong weights, no error), and so is a scale beside a tensor that
    is not FP8 (it would be scaled a second time)."""
    consumed.add(name)
    scale_name = name[: -len(".weight")] + ".qscale_weight" if name.endswith(".weight") else None
    has = getattr(store, "has", None) or (lambda n: n in store.all_keys())
    has_scale = scale_name is not None and has(scale_name)
    is_fp8 = _stored_is_fp8(store, name)
    if not has_scale and is_fp8:
        raise RuntimeError(f"{name} is stored in FP8 but has no block scale {scale_name!r} in the checkpoint")
    if has_scale and not is_fp8:
        # a weight already dequantised (bf16 / fp32) that kept its scale would be scaled twice
        raise RuntimeError(
            f"{name} has a block scale {scale_name!r} but is not stored in FP8: the scale would be applied "
            "to an already dequantised weight"
        )
    t = store.get(name, torch.float32)
    if has_scale:
        consumed.add(scale_name)
        t = dequant_block_fp8(t, store.get(scale_name, torch.float32))
    return t.to(dtype)


# ---------------------------------------------------------------------------
# config.json -> Megatron fields
# ---------------------------------------------------------------------------
def _rope_theta(t: dict, rope: dict) -> float:
    """RoPE base: ``rope_theta`` in the rope dict (``rope_parameters``, transformers 5) or at the top
    of the text config (the older layout beside ``rope_scaling``). If both are set they must agree;
    if neither is set it is an error (never a silent default)."""
    in_rope, top = rope.get("rope_theta"), t.get("rope_theta")
    if in_rope is None and top is None:
        raise ValueError(
            "Mistral Large 4 config has no rope_theta (neither in rope_parameters nor top level)"
        )
    if in_rope is not None and top is not None and float(in_rope) != float(top):
        raise ValueError(f"Mistral Large 4 config: rope_theta {in_rope} in the rope dict != top-level {top}")
    return float(in_rope if in_rope is not None else top)


def _routed_scaling_factor(t: dict) -> float:
    """``routed_scaling_factor``: the config's, or the HF config class default 1.0 when the key is
    absent. An explicit null is refused (the reference would multiply the weights by None)."""
    if "routed_scaling_factor" not in t:
        return 1.0
    v = t["routed_scaling_factor"]
    if v is None or isinstance(v, bool):
        raise ValueError(f"Mistral Large 4 config: routed_scaling_factor {v!r} is not a number")
    return float(v)


def yarn_attention_factor(rope: dict) -> float:
    """The cos / sin scale transformers' YaRN applies (``_compute_yarn_parameters``):
    ``attention_factor`` when the config gives it, else ``get_mscale(factor, mscale) /
    get_mscale(factor, mscale_all_dim)`` when both mscales are given, else ``get_mscale(factor)``
    (``0.1 * ln(factor) + 1`` for ``factor > 1``)."""

    if rope.get("attention_factor") is not None:
        return float(rope["attention_factor"])

    def get_mscale(scale: float, mscale: float = 1.0) -> float:
        # YaRN's mscale, the formula Megatron's YaRN rotary embedding applies (_yarn_get_mscale)
        return 1.0 if scale <= 1 else 0.1 * mscale * math.log(scale) + 1.0

    factor = float(rope["factor"])
    if rope.get("mscale") and rope.get("mscale_all_dim"):
        return get_mscale(factor, float(rope["mscale"])) / get_mscale(factor, float(rope["mscale_all_dim"]))
    return get_mscale(factor)


# how far the resolved YaRN attention_factor may be from 1.0: float rounding only (the release
# writes 1.0; any real scale differs by far more)
_YARN_FACTOR_TOL = 1e-12


def _check_yarn_scaling(rope: dict) -> None:
    """The model applies YaRN frequencies with no cos / sin scale and a softmax scale of
    ``(qk_nope_head_dim + qk_rope_head_dim) ** -0.5`` (HF's ``qk_head_dim``, 128; the converter's
    ``qk_head_dim`` field is the nope part only) (the release: ``attention_factor`` 1.0, no ``mscale_all_dim``). A config
    whose YaRN scale resolves to anything else (a missing ``attention_factor`` included: transformers
    then uses ``0.1 ln(factor) + 1``, ~1.76 for 2048) is refused instead of converting to a model
    with different attention logits."""
    factor = yarn_attention_factor(rope)
    if abs(factor - 1.0) > _YARN_FACTOR_TOL or rope.get("mscale_all_dim"):
        raise ValueError(
            f"Mistral Large 4 converter expects YaRN attention_factor 1.0 and no mscale_all_dim; this config "
            f"gives attention_factor {factor:.6g} (rope parameters {dict(rope)}), which the model does not apply"
        )


def _check_routing(t: dict) -> None:
    """The converter and model implement the release's routing: softmax over all experts, top-k,
    renormalised, one expert group, and no expert bias or score correction. Refuse a config that
    asks for other routing instead of loading it with different semantics (an expert bias in the
    weights is refused by the weight mapping too: a tensor it does not map is an error)."""
    want = {"n_group": 1, "topk_group": 1}
    for key, value in want.items():
        if t.get(key) is not None and int(t[key]) != value:
            raise ValueError(
                f"Mistral Large 4 converter: {key}={t[key]} (group-limited routing) is not supported"
            )
    scoring = t.get("scoring_func", "softmax")
    if scoring != "softmax":
        raise ValueError(
            f"Mistral Large 4 converter: router scoring_func {scoring!r} is not supported (softmax)"
        )
    if not bool_flag(t.get("norm_topk_prob"), "norm_topk_prob", True):
        raise ValueError(
            "Mistral Large 4 converter: norm_topk_prob false is not supported (renormalised top-k)"
        )
    if t.get("topk_method") not in (None, "greedy"):
        raise ValueError(f"Mistral Large 4 converter: topk_method {t.get('topk_method')!r} is not supported")
    for key in ("moe_router_enable_expert_bias", "use_expert_bias"):
        if bool_flag(t.get(key), key, False):
            raise ValueError(
                f"Mistral Large 4 converter: {key}={t[key]!r} (expert bias / score correction) is not supported"
            )
    # a bias tensor / value, not a flag: any non-empty value is refused
    for key in ("e_score_correction_bias",):
        if t.get(key):
            raise ValueError(
                f"Mistral Large 4 converter: {key}={t[key]!r} (expert bias / score correction) is not supported"
            )


def derive_megatron_fields(hf_config):
    t = text_config(hf_config)
    n = num_hidden_layers(t)
    rope = t.get("rope_parameters") or t.get("rope_scaling")
    if not rope:
        raise ValueError(
            "Mistral Large 4 converter expects YaRN rope parameters (rope_parameters / rope_scaling)"
        )
    # legacy rope_scaling dicts use "type"; a null rope_type falls back to it too
    rope_type = rope.get("rope_type") if rope.get("rope_type") is not None else rope.get("type")
    if rope_type != "yarn":
        raise ValueError(f"Mistral Large 4 converter expects YaRN rope, got {rope_type!r}")
    # absent or an explicit null: both lack the value
    missing = [k for k in ("factor", "original_max_position_embeddings") if rope.get(k) is None]
    if missing:
        raise ValueError(f"Mistral Large 4 converter: YaRN rope parameters lack {missing}")
    _check_routing(t)
    tied = t.get("tie_word_embeddings")
    if is_unset(tied):
        tied = hf_config.get("tie_word_embeddings")
    if bool_flag(tied, "tie_word_embeddings", False):
        raise ValueError(
            "Mistral Large 4 converter: tied embeddings are not supported (the release has output.weight)"
        )
    if t.get("q_lora_rank") is not None:
        raise ValueError(
            f"Mistral Large 4 converter: q_lora_rank {t['q_lora_rank']!r} is not supported (the release has no "
            "Q-LoRA: q_proj maps the hidden size to the heads directly)"
        )
    _check_yarn_scaling(rope)
    if not bool_flag(rope.get("truncate"), "truncate", True):
        # transformers' YaRN rounds the correction range to whole dims unless truncate is false;
        # the model's table (rotary.yarn_inv_freq) always rounds, as the release (truncate absent)
        raise ValueError(
            "Mistral Large 4 converter: YaRN truncate false (an unrounded correction range) is not supported"
        )
    first_k = first_k_dense_count(t.get("first_k_dense_replace"))
    # omitted per-layer lists take the HF default (as the training-side patch does)
    lists, defaulted = hf_layer_lists(t)
    if defaulted:
        logging.getLogger(__name__).warning(
            "Mistral Large 4 converter: config.json has no %s; using the HF default (no NoPE layers, no sharing)",
            defaulted,
        )
    n_shared = int(t.get("n_shared_experts", 0) or 0)
    num_experts = int(t["n_routed_experts"])
    # config.json's head_dim is the rope slice: transformers' MistralLarge4 config sets
    # head_dim = qk_rope_head_dim, and the release has both 64. kv_channels takes it; the MLA head
    # sizes and the softmax scale come from qk_head_dim / qk_pos_emb_head_dim / v_head_dim, not from
    # kv_channels. A config without head_dim gets that same value, explicitly; one whose head_dim is
    # another size is not this layout and is refused
    rope_dim = int(t["qk_rope_head_dim"])
    head_dim = rope_dim if t.get("head_dim") is None else int(t["head_dim"])
    if head_dim != rope_dim:
        raise ValueError(
            f"Mistral Large 4 converter: head_dim {head_dim} differs from qk_rope_head_dim {rope_dim}; "
            "this model's config.json sets head_dim to the rope slice"
        )
    moe_ffn = int(t["moe_intermediate_size"])
    return dict(
        num_layers=n,
        hidden_size=int(t["hidden_size"]),
        ffn_hidden_size=int(t["intermediate_size"]),
        num_attention_heads=int(t["num_attention_heads"]),
        kv_channels=head_dim,
        norm_epsilon=float(t["rms_norm_eps"]),
        vocab_size=int(t["vocab_size"]),
        untie_embeddings_and_output_weights=True,  # tied configs are refused above
        multi_latent_attention=True,
        q_lora_rank=None,
        kv_lora_rank=int(t["kv_lora_rank"]),
        qk_head_dim=int(t["qk_nope_head_dim"]),
        qk_pos_emb_head_dim=int(t["qk_rope_head_dim"]),
        v_head_dim=int(t["v_head_dim"]),
        qk_layernorm=False,
        rope_type="yarn",
        rotary_base=_rope_theta(t, rope),
        rotary_scaling_factor=float(rope["factor"]),
        original_max_position_embeddings=int(rope["original_max_position_embeddings"]),
        # transformers' _compute_yarn_parameters defaults (``get("beta_fast") or 32``, ``or 1``)
        beta_fast=float(rope.get("beta_fast") or 32),
        beta_slow=float(rope.get("beta_slow") or 1),
        # neutral: Megatron's YaRN scale get_mscale(f, mscale) / get_mscale(f, mscale_all_dim) is
        # 1 / 1 with both 0, matching attention_factor 1.0 (_check_yarn_scaling); the model builds its
        # own YaRN + LeRoPE table and reads neither
        mscale=0.0,
        mscale_all_dim=0.0,
        num_experts=num_experts,
        moe_ffn_hidden_size=moe_ffn,
        moe_shared_expert_intermediate_size=moe_ffn * n_shared if n_shared else None,
        moe_router_topk=int(t["num_experts_per_tok"]),
        moe_layer_freq=moe_layer_freq_list(first_k, n, num_experts),
        moe_router_topk_scaling_factor=_routed_scaling_factor(t),
        first_k_dense_replace=first_k,
        **lists,
        index_n_heads=int(t["index_n_heads"]),
        index_head_dim=int(t["index_head_dim"]),
        index_topk=int(t["index_topk"]),
        final_logit_softcapping=t.get("final_logit_softcapping"),
        _num_shared_experts=n_shared,
    )


# extra (non-Megatron-argparse) fields the model config reads off margs
MODEL_FIELDS = (
    "first_k_dense_replace",
    "no_rope_layers",
    "indexer_types",
    "kv_source_layers",
    "index_n_heads",
    "index_head_dim",
    "index_topk",
    "final_logit_softcapping",
    "beta_fast",
    "beta_slow",
)
ARG_FIELDS = (
    "num_layers",
    "hidden_size",
    "ffn_hidden_size",
    "num_attention_heads",
    "kv_channels",
    "norm_epsilon",
    "untie_embeddings_and_output_weights",
    "multi_latent_attention",
    "q_lora_rank",
    "kv_lora_rank",
    "qk_head_dim",
    "qk_pos_emb_head_dim",
    "v_head_dim",
    "qk_layernorm",
    "rope_type",
    "rotary_base",
    "rotary_scaling_factor",
    "original_max_position_embeddings",
    "mscale",
    "mscale_all_dim",
    "num_experts",
    "moe_ffn_hidden_size",
    "moe_shared_expert_intermediate_size",
    "moe_router_topk",
    "moe_layer_freq",
    "moe_router_topk_scaling_factor",
)


def _check_layout(args):
    """The converter maps full (unsharded) tensors with global layer and expert indices in one
    process (TP = PP = EP = 1) whatever layout the fine-tune uses: a ``torch_dist`` checkpoint is
    resharded by Megatron to the training layout when it loads (AMD-AGI/Primus#1400), so the
    requested TP / PP / EP are accepted (TP sets only the vocab padding, see ``build_margs``). The legacy ``torch`` format loads only at
    TP = PP = EP = 1 (the posttrain hook refuses it earlier for other layouts)."""
    sizes = {
        "tensor_parallel_size": int(getattr(args, "tensor_parallel_size", 1) or 1),
        "pipeline_parallel_size": int(getattr(args, "pipeline_parallel_size", 1) or 1),
        "expert_parallel_size": int(getattr(args, "expert_parallel_size", 1) or 1),
    }
    fmt = getattr(args, "ckpt_format", common.DEFAULT_CKPT_FORMAT)
    if fmt == "torch" and any(v != 1 for v in sizes.values()):
        raise ValueError(
            f"a legacy torch checkpoint loads only at TP = PP = EP = 1, got {sizes}; use "
            "ckpt_format torch_dist, which Megatron reshards to the training layout when it loads"
        )


def hf_dtype(cfg: dict):
    """The release's dtype string (registry ``dtype_from_config`` hook): its ``config.json`` has a
    top-level ``dtype`` (or one in ``text_config``), not ``torch_dtype``."""
    return cfg.get("dtype") or text_config(cfg).get("dtype")


def vocab_divisor(args) -> int:
    """``make_vocab_size_divisible_by`` x the fine-tune's TP: Megatron pads the vocab to a multiple
    of that product, so the conversion (at TP 1) pads it as training will."""
    return int(args.make_vocab_size_divisible_by) * int(getattr(args, "tensor_parallel_size", 1) or 1)


def conversion_dtype(raw) -> str:
    """``"bf16"`` / ``"fp16"`` / ``"fp32"`` for the dtype to convert in: those names, or a torch / HF
    name (``bfloat16``, ``torch.float16``, ...) as ``native_registry.dtype_name`` reads it. Raises
    ``ValueError`` for anything else (a typo must not build the 1T model in fp32 silently)."""
    text = str(raw or "").strip().lower()
    if text in ("bf16", "fp16", "fp32"):
        return text
    name = dtype_name(text)
    if name is None:
        raise ValueError(f"Mistral Large 4 converter: unknown dtype {raw!r}; expected bf16, fp16 or fp32")
    return name


def build_margs(fields, args):
    from megatron.training.arguments import add_megatron_arguments, validate_args

    p = argparse.ArgumentParser(allow_abbrev=False)
    p = add_megatron_arguments(p)
    m = p.parse_args([])
    # MODEL_FIELDS: per-layer lists cut to num_layers by the config
    for k in ARG_FIELDS + MODEL_FIELDS:
        setattr(m, k, fields[k])
    m.model_type = MODEL_TYPE

    m.vocab_size = None  # padded from the tokenizer, as Primus SFT does
    # Megatron pads the vocab to a multiple of make_vocab_size_divisible_by x TP; the conversion
    # runs at TP 1, so the training TP goes into the divisor: the embedding / head rows match a
    # fine-tune at that TP. Another training TP pads to the same rows only when the vocab is
    # already a multiple of both divisors (the release's 204800 is a multiple of 128 x 8); otherwise
    # convert again for that TP (the torch_dist load fails on the row count, it does not pad)
    m.make_vocab_size_divisible_by = vocab_divisor(args)
    m.tokenizer_type = "HuggingFaceTokenizer"
    m.tokenizer_model = args.hf_dir
    m.trust_remote_code = False
    m.normalization = "RMSNorm"
    m.swiglu = True
    m.add_bias_linear = False
    m.add_qkv_bias = False
    m.position_embedding_type = "rope"
    m.apply_rope_fusion = False
    m.attention_softmax_in_fp32 = True
    m.moe_router_score_function = "softmax"
    m.moe_router_pre_softmax = False
    m.moe_router_enable_expert_bias = False
    m.moe_router_dtype = "fp32"
    m.moe_router_load_balancing_type = "none"
    m.moe_aux_loss_coeff = 0.0
    # SequentialMLP experts (one linear per expert): the same weights and checkpoint keys as the
    # grouped GEMM training uses (torch_dist reshards between them); TE's grouped GEMM keeps
    # per-device stream handles and fails ("invalid resource handle") when a check spreads the
    # model's layers over several GPUs in one process
    m.moe_grouped_gemm = False
    # allgather: the conversion runs at EP 1, where the dispatcher changes neither the weights nor the
    # checkpoint keys. Megatron's alltoall dispatcher copies its token counts to the host on one
    # class-level side stream (made on the first device), which races when a check spreads the
    # layers over several GPUs in one process ("split_with_sizes expects split_sizes to sum ... got
    # [0, 0, ...]"); allgather reads them with a blocking copy on each layer's own device
    m.moe_token_dispatcher_type = "allgather"
    m.moe_shared_expert_overlap = False
    m.moe_permute_fusion = False

    m.seq_length = args.seq_length
    m.max_position_embeddings = args.seq_length
    m.micro_batch_size = 1
    m.global_batch_size = 1
    m.train_iters = 1
    _check_layout(args)  # converted at TP = PP = EP = 1; torch_dist reshards on load
    m.tensor_model_parallel_size = 1
    m.pipeline_model_parallel_size = 1
    m.expert_model_parallel_size = 1
    m.expert_tensor_parallel_size = 1
    m.context_parallel_size = 1
    m.sequence_parallel = False
    m.world_size = 1
    m.rank = 0
    dtype = conversion_dtype(args.dtype)
    if dtype == "bf16":
        m.bf16 = True
        m.params_dtype = torch.bfloat16
    elif dtype == "fp16":
        m.fp16 = True
        m.params_dtype = torch.float16
    else:
        m.params_dtype = torch.float32
    m.use_cpu_initialization = True
    m.perform_initialization = False
    m.transformer_impl = "transformer_engine"
    m.gradient_accumulation_fusion = False
    m.async_tensor_model_parallel_allreduce = False
    m.bias_gelu_fusion = False
    m.bias_swiglu_fusion = False
    m.masked_softmax_fusion = False
    m.bias_dropout_fusion = False
    m.apply_query_key_layer_scaling = False

    m.save = args.save_dir
    # torch_dist (default): Megatron reshards it on load, so the one-process conversion
    # (TP = PP = EP = 1) loads into any training layout; legacy torch loads only at TP = PP = EP = 1
    m.ckpt_format = getattr(args, "ckpt_format", common.DEFAULT_CKPT_FORMAT)
    m.ckpt_fully_parallel_save = False
    m.no_save_optim = True
    m.no_save_rng = True
    m.no_load_optim = True
    m.no_load_rng = True
    m.save_interval = 1
    m.async_save = False
    m.ckpt_assume_constant_structure = False
    m.iteration = 1

    m = validate_args(m)
    m.iteration = 1
    return m


def build_model(margs):
    """The Primus ``MistralLarge4Model``, built as training builds it (the family's model_type through
    ``native_convert_common.build_mcore_gpt_model``). ``convert()`` uses it, and so can any caller
    that loads the released weights into the model for a parity check.

    The build and the weight mapping of the full model hold ~2 TiB on the host and run native code
    (safetensors reads, TE / HIP); ``faulthandler`` is enabled first, so that a crash in native code
    (a fatal signal such as SIGSEGV) prints the Python stack of every thread on stderr instead of
    leaving only an exit code."""
    if not faulthandler.is_enabled():
        faulthandler.enable(all_threads=True)
    return common.build_mcore_gpt_model(margs, family=MODEL_TYPE)


# ---------------------------------------------------------------------------
# Mistral consolidated -> mcore mapping
# ---------------------------------------------------------------------------
def build_mcore_state_dict(model, store, margs, fields, log):
    """``(sd, consumed)``: the model's state dict filled from the release.

    Every tensor is read as fp32 (FP8 weights dequantised with their block scales) and copied
    straight into the model's own tensor of that name (``own[k].copy_``), so the cast happens once,
    to the dtype the model keeps that tensor in: params_dtype for most, fp32 for the fp32-kept
    LeRoPE ``alpha`` and indexer ``weights_proj`` / SSMax (their values are never rounded through
    bf16; the attention SSMax ``s`` / ``b`` are trainable and stored in params_dtype). The returned
    ``sd`` holds the model's own tensors (no second copy of the weights); host memory is the model
    plus the fp32 temporaries in flight: the embedding / head read and its vocab-padded copy (two
    ``[vocab, hidden]`` tensors); a dense or shared-expert MLP's ``w1``, ``w3`` and their ``fc1``
    concatenation (three); or, in a MoE layer, up to EXPERT_WORKERS experts at once, each with its
    ``w1``, ``w3``, ``fc1`` concatenation and ``w2`` (four). Each FP8 read also holds, briefly, the
    raw fp8 buffer, its fp32 copy and the dequantised fp32 result (``read_weight`` /
    ``dequant_block_fp8``), so the transient peak per expert in flight is about twice those four.
    """
    own = model.state_dict()
    padded_vocab = own["embedding.word_embeddings.weight"].shape[0]
    n = int(margs.num_layers)
    cfg = model.config
    consumed = set()

    class _Into(dict):
        """``sd[k] = t`` copies ``t`` into the model's tensor ``k``. A key the model does not have,
        or a shape that differs, is raised at once (before the remaining layers are read)."""

        def __setitem__(self, k, t):
            if k not in own or not torch.is_tensor(own[k]):
                raise RuntimeError(f"{k}: the model has no such tensor (mapping error)")
            if own[k].shape != t.shape:
                raise RuntimeError(
                    f"{k}: shape {tuple(t.shape)} does not match the model's {tuple(own[k].shape)}"
                )
            with torch.no_grad():
                own[k].copy_(t)
            dict.__setitem__(self, k, own[k])

    sd = _Into()

    def get(name):
        """The release tensor ``name`` in fp32 (dequantised when it is FP8)."""
        return read_weight(store, name, torch.float32, consumed)

    sd["embedding.word_embeddings.weight"] = common.pad_vocab(get("tok_embeddings.weight"), padded_vocab)
    sd["decoder.final_layernorm.weight"] = get("norm.weight")
    sd["output_layer.weight"] = common.pad_vocab(get("output.weight"), padded_vocab)
    sd["decoder.rotary.alpha"] = get("lerope.alpha")

    def expert(p, h, e):
        """Routed expert ``e`` of the layer with Megatron prefix ``p`` and release prefix ``h``."""
        he = h + f"experts.{e}."
        fc1 = torch.cat([get(he + "w1.weight"), get(he + "w3.weight")], dim=0)
        fc2 = get(he + "w2.weight")
        sd[p + f"mlp.experts.local_experts.{e}.linear_fc1.weight"] = fc1  # SequentialMLP
        sd[p + f"mlp.experts.local_experts.{e}.linear_fc2.weight"] = fc2

    # one pool reads every MoE layer's experts (created once, not per layer)
    expert_ids = range(int(margs.num_experts))
    has_shared = bool(fields.get("_num_shared_experts"))
    with ThreadPoolExecutor(max_workers=EXPERT_WORKERS) as pool:
        for L in range(n):
            p, h = f"decoder.layers.{L}.", f"layers.{L}."
            kv_src, idx_src, is_moe = (
                cfg.kv_source_layer(L),
                cfg.index_source_layer(L),
                bool(margs.moe_layer_freq[L]),
            )
            a, ha = p + "self_attention.", h + "attention."
            sd[p + "input_layernorm.weight"] = get(h + "attention_norm.weight")
            sd[p + "pre_mlp_layernorm.weight"] = get(h + "ffn_norm.weight")
            sd[a + "linear_q_proj.weight"] = get(ha + "wq.weight")
            if kv_src == L:
                sd[a + "linear_kv_down_proj.weight"] = get(ha + "wkv_a_with_mqa.weight")
                sd[a + "kv_layernorm.weight"] = get(ha + "kv_a_norm.weight")
            sd[a + "linear_kv_up_proj.weight"] = get(ha + "wkv_b.weight")
            sd[a + "linear_proj.weight"] = get(ha + "wo.weight")
            sd[a + "ssmax_s"] = get(ha + "ssmax_scaling.s")
            sd[a + "ssmax_b"] = get(ha + "ssmax_scaling.b")
            if idx_src == L:
                i, hi = a + "indexer.", ha + "indexer."
                for mine, theirs in (
                    ("q_norm_weight", "q_input_norm.weight"),
                    ("q_norm_bias", "q_input_norm.bias"),
                    ("wq_b", "wq_b.weight"),
                    ("wk", "wk.weight"),
                    ("k_norm_weight", "k_norm.weight"),
                    ("k_norm_bias", "k_norm.bias"),
                    ("weights_proj", "weights_proj.weight"),
                    ("ssmax_s", "ssmax_scaling.s"),
                    ("ssmax_b", "ssmax_scaling.b"),
                ):
                    sd[i + mine] = get(hi + theirs)
            if not is_moe:
                sd[p + "mlp.linear_fc1.weight"] = torch.cat(
                    [get(h + "feed_forward.w1.weight"), get(h + "feed_forward.w3.weight")], dim=0
                )
                sd[p + "mlp.linear_fc2.weight"] = get(h + "feed_forward.w2.weight")
            else:
                sd[p + "mlp.router.weight"] = get(h + "gate.weight")
                # the experts are ~97% of the bytes: read and dequantised in parallel (each writes its
                # own model tensors; torch's CPU ops and the file reads release the GIL)
                _run_all_or_cancel(pool, functools.partial(expert, p, h), expert_ids)
                if has_shared:
                    sd[p + "mlp.shared_experts.linear_fc1.weight"] = torch.cat(
                        [get(h + "shared_experts.w1.weight"), get(h + "shared_experts.w3.weight")], dim=0
                    )
                    sd[p + "mlp.shared_experts.linear_fc2.weight"] = get(h + "shared_experts.w2.weight")
            if L % LOG_EVERY_LAYERS == 0 or L == n - 1:
                log(
                    f"  mapped layer {L:2d} (rope={cfg.uses_rope(L)} kv_src={kv_src} "
                    f"index_src={idx_src} {'MoE' if is_moe else 'dense'})"
                )

    # release tensors outside the text decoder, and layers past a depth-reduced model's num_layers
    skipped = [k for k in store.all_keys() if k.startswith(NOT_TEXT_PREFIXES) or _layer_of(k) >= n]
    consumed.update(skipped)
    if skipped:
        log(
            f"  not part of this text model (vision / projector / DSpark MTP, or layers >= {n}): {len(skipped)} tensors"
        )
    return dict(sd), consumed


def _run_all_or_cancel(pool, fn, items) -> None:
    """``fn(item)`` for every item on ``pool``; the first exception cancels the reads not started
    yet and is raised at once (``pool.map`` would raise it only after every queued read, many GB of
    I/O for this model's experts)."""
    futures = [pool.submit(fn, item) for item in items]
    done, pending = wait(futures, return_when=FIRST_EXCEPTION)
    failed = next((f for f in futures if f in done and f.exception() is not None), None)
    if failed is not None:
        for f in pending:
            f.cancel()
        wait(pending)  # the reads already running finish (they cannot be interrupted)
        raise failed.exception()


def _layer_of(name: str) -> int:
    """The decoder layer of a release tensor name ``layers.<i>.*``; -1 for any other name (also
    ``layers.<not a number>.*``, which the unconsumed-key check then reports)."""
    if not name.startswith("layers."):
        return -1
    index = name.split(".", 2)[1]
    return int(index) if index.isdigit() else -1


# ---------------------------------------------------------------------------
# Save without a second copy of the weights
# ---------------------------------------------------------------------------
def storage_exact_alias(t: torch.Tensor) -> torch.Tensor:
    """``t`` itself, or, for a contiguous CPU view into a larger storage, a tensor over a storage that
    is exactly its bytes and shares their memory (no copy).

    Megatron's torch_dist writer (``FileSystemWriterAsync.prepare_write_data``) clones every CPU
    tensor whose storage is larger than the tensor before it writes anything. The gated ``linear_fc1``
    weights are saved as two such views (``apply_swiglu_sharded_factory`` chunks gate | up), so a
    save of this model would hold ~2/3 of every expert's bytes twice in host memory. A slice of an ``UntypedStorage`` shares the
    memory of the storage it is sliced from, so the alias costs nothing and the writer writes it
    as it is."""
    if t.device.type != "cpu" or not t.is_contiguous() or t.numel() == 0:
        return t
    storage = t.untyped_storage()
    nbytes = t.numel() * t.element_size()
    if storage.nbytes() == nbytes:
        return t
    start = t.storage_offset() * t.element_size()
    alias = torch.empty(0, dtype=t.dtype)
    alias.set_(storage[start : start + nbytes], 0, t.shape, t.stride())
    return alias


# parallel torch_dist writer threads (one file each, balanced by size): with one thread, saving a
# multi-hundred-GB checkpoint is bound by a single write stream. The file count also shapes the
# load: every training rank reads its shards from these files at once, and on a parallel file
# system (Lustre) a few files of hundreds of GB sit on few storage targets. 64 files (~32 GB each
# for the full model, ~7 GB for the 16-layer cut) spread the full-scale load. At the pinned
# Megatron-LM the writers are threads of the saving process (FileSystemWriterAsync.
# write_preloaded_data_multithread: threading.Thread, no forked worker processes), writing from the
# model's own tensors (save_without_copies), so more of them add no copy of the weights
SAVE_WRITER_THREADS = 64


@contextlib.contextmanager
def parallel_torch_dist_writes(threads: int = SAVE_WRITER_THREADS):
    """Inside the block, Megatron's synchronous torch_dist save writes ``threads`` files in parallel.

    ``megatron.training.checkpointing.save_checkpoint`` builds its ``TorchDistSaveShardedStrategy``
    with the default ``thread_count=1`` for a synchronous save (a parallel write is only wired for
    async saves). The conversion's one process saves the whole model, so the block substitutes, in
    that module only, a subclass whose default is ``threads``; the block is entered only around the
    conversion's one save (no other save runs in that process), and a warning at exit says when the
    save took its strategy another way (the subclass was never built). The checkpoint holds the same tensors
    in more ``.distcp`` files; its loading does not depend on the file count. The original class is
    restored when the block exits."""
    from megatron.core.dist_checkpointing.strategies.torch import (
        TorchDistSaveShardedStrategy,
    )
    from megatron.training import checkpointing

    built = []

    floor = max(1, int(threads))

    class _ParallelWrites(TorchDistSaveShardedStrategy):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("thread_count", floor)
            super().__init__(*args, **kwargs)
            self._floor = min(floor, self.thread_count)  # an explicit smaller count is kept
            built.append(self)

        def __setattr__(self, name, value):
            # Megatron's save_checkpoint sets thread_count = 1 after building the strategy for a
            # synchronous save with ckpt_assume_constant_structure (build_margs turns that off; this
            # keeps the conversion's writers if it is turned on): the count is never lowered here
            keep = self.__dict__.get("_floor")
            if name == "thread_count" and keep is not None and isinstance(value, int) and value < keep:
                value = keep
            super().__setattr__(name, value)

    original = checkpointing.TorchDistSaveShardedStrategy
    checkpointing.TorchDistSaveShardedStrategy = _ParallelWrites
    try:
        yield
    finally:
        checkpointing.TorchDistSaveShardedStrategy = original
        if not built:
            # Megatron took its save strategy another way (e.g. get_default_save_sharded_strategy):
            # the save ran, with its default single writer thread
            logging.getLogger(__name__).warning(
                "parallel_torch_dist_writes: the save did not build TorchDistSaveShardedStrategy through "
                "megatron.training.checkpointing; it ran with Megatron's default writer threads"
            )


@contextlib.contextmanager
def save_without_copies(model):
    """Inside the block, ``model.sharded_state_dict`` (this instance only: the conversion's save)
    returns ShardedTensors whose data the torch_dist writer does not clone (``storage_exact_alias``).
    Factories (the SwiGLU split) are built here, as ``dist_checkpointing.save`` would build them;
    the model's own parameters are untouched, so a retried save sees the same weights. The
    instance's own ``sharded_state_dict`` is restored when the block exits."""
    from megatron.core.dist_checkpointing.dict_utils import dict_list_map_inplace
    from megatron.core.dist_checkpointing.mapping import ShardedTensor, apply_factories

    original = model.sharded_state_dict

    def sharded_state_dict(*args, **kwargs):
        sharded = original(*args, **kwargs)
        apply_factories(sharded)

        def alias(x):
            if isinstance(x, ShardedTensor) and x.data is not None:
                x.data = storage_exact_alias(x.data)
            return x

        dict_list_map_inplace(alias, sharded)
        return sharded

    model.sharded_state_dict = sharded_state_dict
    try:
        yield model
    finally:
        del model.sharded_state_dict  # the class's method again


# ---------------------------------------------------------------------------
# In-process entry point (the posttrain checkpoint hook)
# ---------------------------------------------------------------------------
def check_vocab(padded_vocab_size, fields, hf_dir):
    """The tokenizer-padded vocabulary must hold every row of the release's embedding and head."""
    if int(padded_vocab_size) < int(fields["vocab_size"]):
        raise ValueError(
            f"tokenizer at {hf_dir} gives padded vocab {padded_vocab_size}, fewer rows than the "
            f"checkpoint's vocab_size {fields['vocab_size']}"
        )


def write_checkpoint_config(hf_dir, save_dir) -> str:
    """Copy the release's ``config.json`` beside the converted checkpoint (``CHECKPOINT_CONFIG_NAME``),
    so a fine-tune started from it without ``hf_path`` takes the per-layer layout of the checkpoint
    it loads (the layer-lists patch reads it). Written by the layout module's one writer
    (``write_layout_config``: atomic). ``convert`` writes it before the checkpoint and its tracker
    file: a tracked checkpoint always has its layout config. Returns the path written."""
    return write_layout_config(common.read_hf_config(hf_dir), save_dir)


def _save_with_layout_config(model, sd, consumed, store, margs, hf_dir, save_dir, log):
    """The layout config first, then the checkpoint (``_save_with_retry``). The config is written
    after the refusal of an earlier conversion and before the tracker file, so a failure of the copy
    stops the conversion before any weight is written, and a tracked checkpoint always has its
    config. When the save fails, the config written here is removed (no config without a
    checkpoint)."""
    earlier = common.tracked_ckpt_dir(save_dir)
    if earlier is not None:
        raise RuntimeError(f"{earlier} exists: refusing to overwrite an earlier conversion")
    cfg = write_checkpoint_config(hf_dir, save_dir)
    log(f"layout config written: {cfg}")
    try:
        _save_with_retry(model, sd, consumed, store, margs, save_dir, log)
    except BaseException:
        if common.tracked_ckpt_dir(save_dir) is None and os.path.exists(cfg):
            os.remove(cfg)
        raise
    return cfg


def _free_port() -> int:
    """A TCP port free on this host now (bound to port 0 and released)."""
    with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def convert(
    hf_dir,
    save_dir,
    *,
    dtype="bf16",
    tensor_parallel_size=1,
    pipeline_parallel_size=1,
    expert_parallel_size=1,
    ckpt_format=common.DEFAULT_CKPT_FORMAT,
    seq_length=4096,
    make_vocab_size_divisible_by=128,
    master_port=None,
    log=None,
):
    """Convert the Mistral Large 4 release to a Megatron checkpoint in one process (TP = PP = EP = 1).

    ``tensor_parallel_size`` / ``pipeline_parallel_size`` / ``expert_parallel_size`` are the
    fine-tune's layout: any layout is accepted for ``torch_dist`` (the checkpoint is written
    unsharded and Megatron reshards it when it loads); legacy ``torch`` needs all three at 1.
    ``ckpt_format`` is ``"torch_dist"`` (default; Megatron reshards it to the training layout when
    it loads it) or ``"torch"`` (legacy, loads only at TP = PP = EP = 1); see
    ``native_convert_common.CKPT_FORMATS``. ``master_port`` is the port of the single-process
    ``torch.distributed`` init; None (default) takes a free port, so two conversions on one host do
    not collide.
    """
    if log is None:

        def log(*a):
            print("[ml4-convert]", *a, flush=True)

    dtype = conversion_dtype(dtype)  # refuse an unknown dtype before any work
    common.ensure_megatron_on_path()
    common.assert_bridge_free("entry")
    args = SimpleNamespace(
        hf_dir=hf_dir,
        save_dir=save_dir,
        dtype=dtype,
        tensor_parallel_size=tensor_parallel_size,
        pipeline_parallel_size=pipeline_parallel_size,
        expert_parallel_size=expert_parallel_size,
        ckpt_format=common.check_ckpt_format(ckpt_format),
        seq_length=seq_length,
        make_vocab_size_divisible_by=make_vocab_size_divisible_by,
    )
    fields = derive_megatron_fields(common.read_hf_config(hf_dir))
    # refuses a snapshot without the consolidated index before the build; closes its descriptors on exit
    with ConsolidatedStore(hf_dir) as store:
        log(
            f"arch: L={fields['num_layers']} h={fields['hidden_size']} experts={fields['num_experts']} "
            f"topk={fields['moe_router_topk']} kv_lora={fields['kv_lora_rank']}"
        )
        margs = build_margs(fields, args)
        port = _free_port() if master_port is None else int(master_port)
        margs = common.init_megatron_single_process(margs, port, log=log)
        check_vocab(margs.padded_vocab_size, fields, hf_dir)
        common.assert_bridge_free("post-init")
        # the training builder (model_type mistral_large4) through Primus's model provider
        t0 = time.monotonic()
        model = build_model(margs)
        log(f"model built in {time.monotonic() - t0:.0f} s")
        t0 = time.monotonic()
        sd, consumed = build_mcore_state_dict(model, store, margs, fields, log)
        log(f"weights mapped in {time.monotonic() - t0:.0f} s")
        t0 = time.monotonic()
        # torch_dist: one copy of the weights on the host, also while saving
        torch_dist = _is_torch_dist(margs)
        with contextlib.ExitStack() as stack:
            if torch_dist:
                stack.enter_context(save_without_copies(model))
                stack.enter_context(parallel_torch_dist_writes())
            _save_with_layout_config(model, sd, consumed, store, margs, hf_dir, save_dir, log)
    log(f"checkpoint saved in {time.monotonic() - t0:.0f} s")
    common.assert_bridge_free("post-save")
    return save_dir
