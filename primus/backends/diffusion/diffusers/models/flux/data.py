###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``flux_precomputed`` / ``flux_precomputed_eval``: the MLPerf Flux data (precomputed T5 / CLIP encodings and VAE
posterior) as a resumable, prefetching source of the diffusers path.

Dataset (read only): a Hugging Face ``datasets`` directory (``load_from_disk``) with the columns ``t5_encodings``
``[256, 4096]``, ``clip_encodings`` ``[768]``, ``mean`` and ``logvar`` ``[16, 32, 32]`` (bfloat16, stored as ``uint16`` or
as ``np.save`` bytes) and, for the validation set, an integer ``timestep`` in ``[0, 7]`` (required there).

Batch (train): ``{"latents", "conditioning", "mean", "logvar"}`` (plus ``"timestep"`` when the column exists). With the
model's conditioning adapter (``flux``: ``models/flux/conditioning.py``) ``latents`` is the packed, normalized posterior
mean and ``conditioning`` holds ``encoder_hidden_states`` / ``pooled_projections``; ``mean`` / ``logvar`` stay in the
batch so an objective can draw the posterior sample itself (native does ``mean + exp(0.5 * logvar) * eps`` each step).

Sharding (``primus_diffusion_data.sharding``):

* ``default``: the shape-bucket plan of the other sources (seeded shuffle, round-robin over data-parallel ranks).
* ``contiguous``: native MLPerf order. Rank ``r`` of ``D`` reads samples ``[r * N/D, (r + 1) * N/D)`` in dataset order
  (no shuffle, the same every epoch), ``N`` must be divisible by ``D`` (checked, nothing is padded). Same order as
  native's ``ContiguousDistributedSampler``; the cursor is the number of batches received, so a resume continues at the
  exact sample (a different ``dp_size`` is refused: the slices would differ). The evaluation source always uses it.

Prompt dropout (``prompt_dropout`` > 0, train only): a sample's T5 and CLIP encodings are replaced by the empty-prompt
encodings (``empty_encodings_path``: ``t5_empty.npy``, ``clip_empty.npy``) with that probability. Intended difference
from native: native draws from Python's global ``random`` (rank-distinct, not resumable); here the draws of a batch come
from a ``torch.Generator`` seeded by ``(seed, dp_rank, epoch, step)``, so a resumed or restarted run drops exactly the
same samples and no global RNG (including the CUDA stream the objective draws noise from) is consumed.

Host side: the stacked tensors are allocated pinned (``pin_memory``; native pins the T5 stack) so the H2D copy can be
asynchronous. ``prefetch_to_device`` additionally copies the batch, and runs the adapter, in the prefetch thread on its
own CUDA stream (the pattern of the ``online`` source: event-synchronised in that thread, ``record_stream`` on receipt),
so the training thread receives device tensors and the copy overlaps the previous step.
"""

from __future__ import annotations

import contextlib
import io
import os
from dataclasses import dataclass, replace
from typing import Any, List, Mapping, Optional, Tuple

import numpy as np
import torch

from primus.backends.diffusion.diffusers import options
from primus.backends.diffusion.diffusers.data.config import DataConfig
from primus.backends.diffusion.diffusers.data.latents import resolve_adapter
from primus.backends.diffusion.diffusers.data.source import BatchSource, fingerprint_of
from primus.backends.diffusion.diffusers.trainer.data_source import (
    dp_slice,
    register_data_source,
)

SECTION = "primus_diffusion_data"

# Additive to the keys declared by ``data/config.py`` (the owning module of a source declares its own keys).
OPTION_KEYS = (
    "eval_path",  # flux_precomputed_eval: the validation set (arrow directory with a timestep column)
    "empty_encodings_path",  # directory with t5_empty.npy and clip_empty.npy (needed by prompt_dropout > 0)
    "prompt_dropout",  # probability of replacing a sample's T5/CLIP encodings by the empty prompt (train only)
    "sharding",  # "default" (shape-bucket plan) | "contiguous" (native MLPerf order, see the module docstring)
    "pin_memory",  # allocate the stacked batch tensors pinned (no effect without CUDA)
    "prefetch_to_device",  # copy the batch to the GPU (and run the adapter) in the prefetch thread
    "mlperf_counts",  # assert the MLPerf sample counts: 1,099,776 train / 29,696 validation
)
options.declare(SECTION, *OPTION_KEYS)

REQUIRED = ("t5_encodings", "clip_encodings", "mean", "logvar")
MLPERF_TRAIN_SAMPLES = 1_099_776
MLPERF_EVAL_SAMPLES = 29_696
TIMESTEP_LEVELS = 8  # eval timestep ids are 0..7
_SHARDING = ("default", "contiguous")
_MASK = (1 << 63) - 1


@dataclass(frozen=True)
class FluxDataConfig:
    eval_path: Optional[str] = None
    empty_encodings_path: Optional[str] = None
    prompt_dropout: float = 0.0
    sharding: str = "default"
    pin_memory: bool = True
    prefetch_to_device: bool = False
    mlperf_counts: bool = False
    train_samples: Optional[int] = (
        None  #: expected train count under ``mlperf_counts`` (default: the MLPerf one)
    )
    eval_samples: Optional[int] = None  #: expected validation count (default: the MLPerf one)

    def __post_init__(self) -> None:
        if not 0.0 <= self.prompt_dropout < 1.0:
            raise ValueError(f"{SECTION}.prompt_dropout must be in [0, 1), got {self.prompt_dropout}")
        if self.prompt_dropout > 0 and not self.empty_encodings_path:
            raise ValueError(f"{SECTION}.prompt_dropout > 0 needs {SECTION}.empty_encodings_path")
        if self.sharding not in _SHARDING:
            raise ValueError(f"{SECTION}.sharding must be one of {_SHARDING}, got {self.sharding!r}")

    @classmethod
    def from_options(cls) -> "FluxDataConfig":
        """The options of this section. In MLPerf mode (``primus_diffusion_mlperf.enable``) the sample counts are
        always asserted (``mlperf_counts`` cannot be turned off) against ``primus_diffusion_mlperf.train_samples`` /
        ``eval_total_samples`` (default 1,099,776 / 29,696), and the sharding must be ``contiguous``."""
        d, p = cls(), SECTION + "."
        mlperf = options.flag("primus_diffusion_mlperf.enable", False)
        counts = options.flag(p + "mlperf_counts", d.mlperf_counts)
        sharding = options.string(p + "sharding", d.sharding)
        if mlperf:
            if options.get(p + "mlperf_counts") is not None and not counts:
                raise ValueError(f"{p}mlperf_counts: false contradicts primus_diffusion_mlperf.enable: true")
            if sharding != "contiguous":
                raise ValueError(
                    f"primus_diffusion_mlperf.enable: true needs {p}sharding: contiguous (the MLPerf order), "
                    f"got {sharding!r}"
                )
            counts = True
        return cls(
            eval_path=options.get(p + "eval_path"),
            empty_encodings_path=options.get(p + "empty_encodings_path"),
            prompt_dropout=options.number(p + "prompt_dropout", d.prompt_dropout),
            sharding=sharding,
            pin_memory=options.flag(p + "pin_memory", d.pin_memory),
            prefetch_to_device=options.flag(p + "prefetch_to_device", d.prefetch_to_device),
            mlperf_counts=counts,
            train_samples=options.integer("primus_diffusion_mlperf.train_samples", None) if mlperf else None,
            eval_samples=(
                options.integer("primus_diffusion_mlperf.eval_total_samples", None) if mlperf else None
            ),
        )


# ------------------------------------------------------------------------------------------------ reading
def npy_array(buf: Any) -> np.ndarray:
    """A ``np.save`` blob (any buffer) as a read-only array that aliases ``buf`` (no copy). Only plain C-ordered
    non-object arrays are viewed this way; anything else goes through ``np.load`` (pickles stay refused)."""
    mv = memoryview(buf)
    head = io.BytesIO(bytes(mv[:1024]))
    try:
        version = np.lib.format.read_magic(head)
        read_header = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }
        shape, fortran, dtype = read_header[version](head)
        if fortran or dtype.hasobject:
            raise KeyError(version)
        count = int(np.prod(shape, dtype=np.int64))
        return np.frombuffer(mv, dtype=dtype, count=count, offset=head.tell()).reshape(shape)
    except (KeyError, ValueError):
        return np.load(io.BytesIO(bytes(mv)), allow_pickle=False)


def cell_array(cell: Any) -> Any:
    """One arrow cell as a numpy array (binary ``np.save`` blobs and list / array columns; nested lists must be
    regular, the shape is recovered from the offsets) or, for a scalar column, a Python scalar. The array may alias
    arrow memory (read-only)."""
    import pyarrow as pa

    if hasattr(cell, "value") and isinstance(cell.type, pa.ExtensionType):  # datasets' ArrayND storage
        cell = cell.value

    def is_list(t):
        return pa.types.is_list(t) or pa.types.is_large_list(t) or pa.types.is_fixed_size_list(t)

    if pa.types.is_binary(cell.type) or pa.types.is_large_binary(cell.type):
        return npy_array(cell.as_buffer())
    if not is_list(cell.type):
        return cell.as_py()
    arr = cell.values
    shape = [len(arr)]
    while is_list(arr.type):
        inner = arr.flatten()
        shape.append(len(inner) // max(len(arr), 1))
        arr = inner
    return arr.to_numpy(zero_copy_only=False).reshape(shape)


def to_tensor(value: Any) -> torch.Tensor:
    """An array as a tensor (``uint16`` is read as bfloat16 bits)."""
    arr = np.ascontiguousarray(value)
    if not arr.flags.writeable:  # arrow buffers are read-only; torch wants a writable array
        arr = arr.copy()
    t = torch.from_numpy(arr)
    return t.view(torch.bfloat16) if t.dtype == torch.uint16 else t


def copy_into(dst: torch.Tensor, arr: np.ndarray) -> None:
    """``dst[...] = arr`` for a bfloat16 destination. ``uint16`` sources are bfloat16 bits and are copied as bits with
    one numpy copy (releases the GIL, no intermediate tensor); other dtypes convert through torch."""
    if tuple(arr.shape) != tuple(dst.shape):
        raise ValueError(f"sample shape {tuple(arr.shape)} does not match the batch slot {tuple(dst.shape)}")
    if arr.dtype == np.uint16:
        np.copyto(dst.view(torch.int16).numpy(), arr.view(np.int16))
    else:
        dst.copy_(to_tensor(arr))


class _BlobPiece:
    """One arrow chunk of a binary column whose ``np.save`` blobs all have the same header, payload size and a 2-byte
    dtype: the chunk is one strided ``[rows, payload]`` byte view of the arrow buffer (no copy)."""

    def __init__(self, payload: np.ndarray, shape: tuple):
        self.payload, self.shape = payload, shape

    @classmethod
    def of(cls, arr: Any) -> Optional["_BlobPiece"]:
        import pyarrow as pa

        if not (pa.types.is_binary(arr.type) or pa.types.is_large_binary(arr.type)) or arr.null_count:
            return None
        n = len(arr)
        offsets = np.frombuffer(
            arr.buffers()[1], dtype=np.int32 if pa.types.is_binary(arr.type) else np.int64
        )[arr.offset : arr.offset + n + 1]
        size = int(offsets[1] - offsets[0])
        if (np.diff(offsets) != size).any():
            return None
        data = np.frombuffer(arr.buffers()[2], dtype=np.uint8)
        rows = data[int(offsets[0]) : int(offsets[0]) + n * size].reshape(n, size)
        head = io.BytesIO(bytes(rows[0, :1024]))
        try:
            version = np.lib.format.read_magic(head)
            read_header = {
                (1, 0): np.lib.format.read_array_header_1_0,
                (2, 0): np.lib.format.read_array_header_2_0,
            }
            shape, fortran, dtype = read_header[version](head)
        except (KeyError, ValueError):
            return None
        hdr = head.tell()
        if fortran or dtype != np.dtype(np.uint16) or size != hdr + 2 * int(np.prod(shape, dtype=np.int64)):
            return None
        if (
            n > 1 and (rows[1:, :hdr] != rows[0, :hdr]).any()
        ):  # every blob has the same header: same shape and dtype
            return None
        return cls(rows[:, hdr:], tuple(shape))


class _BlobColumn:
    """A binary column read in bulk: one :class:`_BlobPiece` per arrow chunk (no concatenation, so no extra copy of the
    batch), each copied with one numpy call per row range (no per-row Python work, the GIL is released)."""

    def __init__(self, pieces: list, shape: tuple):
        self.pieces, self.shape = pieces, shape
        self.starts = np.cumsum([0] + [len(p.payload) for p in pieces])

    @classmethod
    def of(cls, column: Any) -> Optional["_BlobColumn"]:
        import pyarrow as pa

        chunks = column.chunks if isinstance(column, pa.ChunkedArray) else [column]
        chunks = [c for c in chunks if len(c)]
        if not chunks:
            return None
        pieces = [_BlobPiece.of(c) for c in chunks]
        if any(p is None for p in pieces) or len({p.shape for p in pieces}) != 1:
            return None
        return cls(pieces, pieces[0].shape)

    def fill(self, dst: torch.Tensor, lo: int, hi: int) -> None:
        for piece, start in zip(self.pieces, self.starts):
            a, b = max(lo, int(start)), min(hi, int(start) + len(piece.payload))
            if a < b:
                out = dst[a:b].view(torch.uint8).numpy().reshape(b - a, -1)
                np.copyto(out, piece.payload[a - int(start) : b - int(start)])


class _RowColumn:
    """Any other column layout: decoded row by row (:func:`cell_array`)."""

    def __init__(self, column: Any):
        self.column = column
        self.shape = tuple(np.shape(cell_array(column[0])))

    def fill(self, dst: torch.Tensor, lo: int, hi: int) -> None:
        for k in range(lo, hi):
            copy_into(dst[k], cell_array(self.column[k]))


def column_source(column: Any):
    return _BlobColumn.of(column) or _RowColumn(column)


class FluxArrowReader:
    """Rows of a ``load_from_disk`` dataset as dicts of CPU tensors (see the module docstring for the schema)."""

    def __init__(self, path: str, require_timestep: bool = False):
        if not path or not os.path.isdir(path):
            raise FileNotFoundError(f"Flux precomputed dataset directory not found: {path!r}")
        from datasets import load_from_disk

        ds = load_from_disk(path)
        if not hasattr(ds, "column_names") or isinstance(ds.column_names, dict):
            raise ValueError(
                f"{path} must be a single dataset split (load_from_disk returned {type(ds).__name__})"
            )
        missing = [c for c in REQUIRED if c not in ds.column_names]
        if missing:
            raise KeyError(f"Flux precomputed dataset {path} is missing the columns {missing}")
        self.has_timestep = "timestep" in ds.column_names
        if require_timestep and not self.has_timestep:
            raise ValueError(
                f"{path}: the MLPerf Flux evaluation dataset needs an integer `timestep` column with values in [0, 7]"
            )
        self.path = path
        self.columns = list(REQUIRED) + (["timestep"] if self.has_timestep else [])
        # Rows are read in the "arrow" format: the numpy formatter of ``datasets`` widens integer arrays (uint16
        # bfloat16 bits would become int64) and strips trailing zero bytes of binary cells.
        self.ds = ds.select_columns(self.columns).with_format("arrow")
        self._len = len(ds)

    def __len__(self) -> int:
        return self._len

    def rows(self, indices: List[int]) -> Any:
        """The rows ``indices`` (in that order) as one arrow table: a zero-copy slice when they are consecutive,
        else an arrow ``take`` (one copy of the batch)."""
        lo, n = int(indices[0]), len(indices)
        if list(indices) == list(range(lo, lo + n)):
            return self.ds[lo : lo + n]
        return self.ds[[int(i) for i in indices]]

    def read_row(self, i: int) -> Mapping[str, Any]:
        """Column -> numpy array (``timestep``: int, range-checked); arrays may alias arrow memory (read-only)."""
        table = self.ds[int(i)]
        out = {c: cell_array(table.column(c)[0]) for c in self.columns}
        if self.has_timestep:
            ts = out["timestep"]
            if not isinstance(ts, (int, np.integer)) or not 0 <= int(ts) < TIMESTEP_LEVELS:
                raise ValueError(f"{self.path}: sample {i}: timestep must be a scalar in [0, 7], got {ts!r}")
        return out

    def read(self, i: int) -> Mapping[str, torch.Tensor]:
        """Row ``i`` as CPU tensors (copies; the batch path uses :meth:`read_row` and fills the batch in place)."""
        row = self.read_row(i)
        out = {c: to_tensor(row[c]) for c in REQUIRED}
        if self.has_timestep:
            out["timestep"] = torch.tensor(int(row["timestep"]), dtype=torch.int64)
        return out


def load_empty_encodings(directory: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(t5_empty, clip_empty)`` without the leading batch dimension of the ``.npy`` files, as bfloat16."""
    t5, clip = (os.path.join(directory, f"{n}_empty.npy") for n in ("t5", "clip"))
    if not (os.path.isfile(t5) and os.path.isfile(clip)):
        raise FileNotFoundError(f"empty encodings need t5_empty.npy and clip_empty.npy under {directory}")

    def one(p):
        t = torch.from_numpy(np.load(p))
        return (t[0] if t.ndim >= 1 and t.shape[0] == 1 else t).to(torch.bfloat16)

    return one(t5), one(clip)


# ------------------------------------------------------------------------------------------------ plans
def dropout_mask(seed: int, dp_rank: int, epoch: int, step: int, n: int, rate: float) -> torch.Tensor:
    """Which of the ``n`` samples of a batch lose their prompt (bool ``[n]``, CPU): drawn from a generator seeded by
    ``(seed, dp_rank, epoch, step)``, so a resumed or restarted run drops the same samples. Shared by
    ``flux_precomputed`` and ``flux_online``."""
    words = np.random.SeedSequence([seed & _MASK, dp_rank, epoch, step]).generate_state(1, dtype=np.uint64)
    gen = torch.Generator().manual_seed(int(words[0] % (1 << 63)))
    return torch.rand(n, generator=gen) < rate


class _Rows(list):
    """Sample indices of one batch, tagged with the ``(epoch, step)`` it is built for (seeds the dropout draws)."""

    epoch: int = 0
    step: int = 0


class ContiguousPlan:
    """Native MLPerf order: rank ``r`` owns samples ``[r * N/D, (r + 1) * N/D)``, in order, every epoch.

    Same interface as ``BucketPlan`` (what ``BatchSource`` drives): the batches of an epoch are step-major, entry
    ``k * D + r`` is rank ``r``'s batch ``k``. ``drop_last: false`` (native's DataLoader default) keeps a short last
    batch; all ranks have the same count, so collectives stay in step."""

    def __init__(self, num_samples: int, batch_size: int, drop_last: bool):
        self.num_samples, self.batch_size, self.drop_last = int(num_samples), int(batch_size), bool(drop_last)
        self.seed, self.shuffle, self.sync_shapes = 0, False, True  # state-dict identity (the order is fixed)

    def epoch(self, epoch: int, dp_size: int = 1) -> "_ContiguousEpoch":
        if self.num_samples % dp_size:
            raise ValueError(
                f"Dataset size {self.num_samples} must be divisible by DP world size {dp_size} "
                "for exact contiguous MLPerf sharding."
            )
        return _ContiguousEpoch(self.num_samples // dp_size, self.batch_size, self.drop_last, dp_size)


class _ContiguousEpoch:
    def __init__(self, per_rank: int, batch_size: int, drop_last: bool, dp_size: int):
        self.per, self.bs, self.dp = per_rank, batch_size, dp_size
        self.nb = per_rank // batch_size if drop_last else -(-per_rank // batch_size)
        used = self.nb * batch_size if drop_last else per_rank
        n = per_rank * dp_size
        self.stats = [
            {
                "shape": (0, 0, 0),
                "samples": n,
                "used": used * dp_size,
                "carried": 0,
                "dropped": n - used * dp_size,
            }
        ]

    def __len__(self) -> int:
        return self.nb * self.dp

    @property
    def dropped(self) -> int:
        return self.stats[0]["dropped"]

    @property
    def excluded(self) -> list:
        return []

    def batch(self, g: int) -> List[int]:
        step, rank = divmod(g, self.dp)
        lo = rank * self.per + step * self.bs
        return list(range(lo, min(lo + self.bs, (rank + 1) * self.per)))


class _TaggingPlan:
    """Wraps a plan so every batch it returns is a :class:`_Rows` carrying its ``(epoch, step)``."""

    def __init__(self, inner: Any):
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def epoch(self, epoch: int, dp_size: int = 1) -> Any:
        return _TaggedEpoch(self._inner.epoch(epoch, dp_size), epoch, dp_size)


class _TaggedEpoch:
    def __init__(self, plan: Any, epoch: int, dp_size: int):
        self._plan, self._epoch, self._dp = plan, epoch, dp_size

    def __getattr__(self, name: str) -> Any:
        return getattr(self._plan, name)

    def __len__(self) -> int:
        return len(self._plan)

    def batch(self, g: int) -> _Rows:
        rows = _Rows(self._plan.batch(g))
        rows.epoch, rows.step = self._epoch, g // self._dp
        return rows


# ------------------------------------------------------------------------------------------------ source
def _tensors(obj: Any):
    if torch.is_tensor(obj):
        yield obj
    elif isinstance(obj, Mapping):
        for v in obj.values():
            yield from _tensors(v)


class FluxPrecomputedSource(BatchSource):
    """``split``: ``"train"`` (dropout, optional ``timestep``) or ``"val"`` (``timestep`` required, no dropout)."""

    def __init__(
        self,
        path: str,
        cfg: Optional[DataConfig] = None,
        flux: Optional[FluxDataConfig] = None,
        dp_rank: int = 0,
        dp_size: int = 1,
        adapter: Any = None,
        split: str = "train",
        device: Optional[str] = None,
        dropout_seed: int = 0,
    ):
        """``dropout_seed``: the run seed (``training.seed``); with ``(dp_rank, epoch, step)`` it seeds the prompt
        dropout draws, so runs that differ only in the training seed drop different prompts."""
        cfg, flux = cfg or DataConfig(), flux or FluxDataConfig()
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        self.split, self.flux, self.adapter = split, flux, adapter
        self.reader = FluxArrowReader(path, require_timestep=split == "val")
        n = len(self.reader)
        if flux.mlperf_counts:
            if split == "train":
                want = flux.train_samples or MLPERF_TRAIN_SAMPLES
            else:
                want = flux.eval_samples or MLPERF_EVAL_SAMPLES
            if n != want:
                raise ValueError(f"MLPerf {split} set must have {want:,} samples, {path} has {n:,}")
        contiguous = split == "val" or flux.sharding == "contiguous"
        if contiguous:
            if n % dp_size:
                raise ValueError(
                    f"Dataset size {n} must be divisible by DP world size {dp_size} "
                    "for exact contiguous MLPerf sharding."
                )
            if split == "train" and options.flag(SECTION + ".shuffle", False):
                raise ValueError(
                    f"{SECTION}.sharding: contiguous is unshuffled; set {SECTION}.shuffle: false"
                )
            cfg = replace(cfg, shuffle=False, sync_shapes=True, carry_leftovers=False)
        if split == "val":
            cfg = replace(cfg, epochs=1, drop_last=False)
        self.contiguous = contiguous
        self.dropout = flux.prompt_dropout if split == "train" else 0.0
        self.dropout_seed = int(dropout_seed)
        self.empty = load_empty_encodings(flux.empty_encodings_path) if self.dropout > 0 else None
        self.device = device
        self._cuda_stream = None
        self._pin = bool(flux.pin_memory and torch.cuda.is_available())
        fp = fingerprint_of(
            np.zeros(0), extra=repr(
                (
                    "flux_precomputed", split, n, tuple(self.reader.columns), contiguous,
                    self.dropout, self.dropout_seed if self.dropout else None,
                )
            )  # fmt: skip
        )
        # the base class builds a shape-bucket plan and checks it yields a batch; for contiguous sharding the check
        # must run on the contiguous plan (the bucket plan would refuse e.g. batch_size > N / dp_size)
        self._contiguous_plan = ContiguousPlan(n, cfg.batch_size, cfg.drop_last) if contiguous else None
        super().__init__(np.zeros(n, dtype=np.int32), [(32, 32, 1)], cfg, dp_rank, dp_size, fp)
        self.plan = _TaggingPlan(self._contiguous_plan or self.plan)

    def _rank_len(self, epoch: int) -> int:
        plan = self._contiguous_plan or self.plan
        return len(plan.epoch(epoch, self.dp_size)) // self.dp_size

    # ---- device staging (prefetch thread) -------------------------------------------------------
    @property
    def _cuda(self) -> bool:
        return self.device is not None and torch.device(self.device).type == "cuda"

    @property
    def device_batches(self) -> bool:
        return self._cuda  # prefetch_to_device: the prefetch thread already copied the batch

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

    def rewind(self) -> None:
        """Back to the start of epoch 0 (stops the current iterator). The validation source reads exactly one epoch, so
        every evaluation after the first needs this; the position of an evaluation is never part of a checkpoint.
        """
        self.close()
        self.epoch, self.position = 0, 0

    def tail_batch_size(self) -> int:
        """Samples in this rank's last batch of an epoch (``batch_size`` when it is full)."""
        if not self.contiguous:
            raise ValueError("tail_batch_size needs contiguous sharding")
        return (len(self.reader) // self.dp_size) % self.cfg.batch_size or self.cfg.batch_size

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if self.contiguous and int(state.get("dp_size", self.dp_size)) != self.dp_size:
            raise ValueError(
                "contiguous sharding: the data position cannot move to another data-parallel size"
            )
        super().load_state_dict(state)

    # ---- batches --------------------------------------------------------------------------------
    def _dropout_mask(self, rows: _Rows) -> torch.Tensor:
        return dropout_mask(self.dropout_seed, self.dp_rank, rows.epoch, rows.step, len(rows), self.dropout)

    def _read_batch(self, indices: List[int]) -> Mapping[str, torch.Tensor]:
        """The batch's rows decoded straight into stacked (pinned) tensors. The rows come from one arrow slice (or
        take); equal-size ``np.save`` blobs are copied in bulk, ``read_threads`` threads each taking a range of rows.
        """
        n = len(indices)
        table = self.retrying(self.reader.rows, indices)
        sources = {k: column_source(table.column(k)) for k in REQUIRED}
        raw = {
            k: torch.empty((n,) + tuple(sources[k].shape), dtype=torch.bfloat16, pin_memory=self._pin)
            for k in REQUIRED
        }
        threads = self.cfg.read_threads
        step = max(1, -(-n // threads)) if getattr(self._tls, "pool", None) is not None else n
        ranges = [(lo, min(lo + step, n)) for lo in range(0, n, step)]

        def put(r: int) -> None:
            lo, hi = ranges[r]
            for key in REQUIRED:
                sources[key].fill(raw[key], lo, hi)

        self._read_all(put, range(len(ranges)))
        if self.reader.has_timestep:
            stamps = table.column("timestep").to_pylist()
            if any(not 0 <= int(t) < TIMESTEP_LEVELS for t in stamps):
                raise ValueError(f"{self.reader.path}: timestep must be in [0, 7], got {sorted(set(stamps))}")
            raw["timestep"] = torch.tensor(stamps, dtype=torch.int64)
        return raw

    def _build(self, indices: List[int]) -> Mapping[str, Any]:
        raw = self._read_batch(indices)
        if self.empty is not None:
            t5_empty, clip_empty = self.empty
            for key, empty in (("t5_encodings", t5_empty), ("clip_encodings", clip_empty)):
                if empty.shape != raw[key].shape[1:]:
                    raise ValueError(
                        f"prompt dropout: the empty encoding for {key} is {tuple(empty.shape)}, the samples are "
                        f"{tuple(raw[key].shape[1:])}: regenerate the empty encodings to match"
                    )
            drop = self._dropout_mask(indices if isinstance(indices, _Rows) else _Rows(indices))
            if drop.any():
                raw["t5_encodings"][drop] = t5_empty
                raw["clip_encodings"][drop] = clip_empty
        stream = (
            torch.cuda.stream(self._cuda_stream)
            if self._cuda_stream is not None
            else contextlib.nullcontext()
        )
        with stream, torch.no_grad():
            if self._cuda:
                raw = {k: v.to(self.device, non_blocking=True) for k, v in raw.items()}
            if self.adapter is not None:
                latents, conditioning = self.adapter.adapt(raw)
            else:
                latents = raw["mean"]
                conditioning = {
                    "encoder_hidden_states": raw["t5_encodings"],
                    "pooled_projections": raw["clip_encodings"],
                }
            batch = {
                # ``latents`` is the posterior MEAN: an objective must sample ``mean + exp(0.5 * logvar) * eps``
                # itself; the stock flow_matching objective refuses batches with this marker
                "requires_posterior_sampling": True,
                "latents": latents,
                "conditioning": conditioning,
                "mean": raw["mean"],
                "logvar": raw["logvar"],
            }
            if "timestep" in raw:
                batch["timestep"] = raw["timestep"]
        if self._cuda_stream is not None:
            ev = torch.cuda.Event()
            ev.record(self._cuda_stream)
            ev.synchronize()
        return batch


# ------------------------------------------------------------------------------------------------ factories
def _device(flux: FluxDataConfig, config: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    """The device the prefetch thread stages batches on (``None``: no staging). The trainer's choice
    (``config["device"]``) wins over ``torch.cuda``: a gloo run on a GPU node is on the CPU, and staging there would
    put a CUDA stream and pinned memory on ``cuda:0`` of every rank."""
    if not flux.prefetch_to_device:
        return None
    given = (config or {}).get("device")
    if given is not None:
        if torch.device(given).type != "cuda":
            raise ValueError(
                f"{SECTION}.prefetch_to_device needs a CUDA device, but this run is on {str(given)!r}: "
                "set prefetch_to_device: false"
            )
        return str(given)
    if not torch.cuda.is_available():
        raise ValueError(f"{SECTION}.prefetch_to_device needs a CUDA device")
    return f"cuda:{torch.cuda.current_device()}"


def _source(model: Any, path: Optional[str], split: str, cfg: DataConfig, config: Mapping[str, Any]):
    flux = FluxDataConfig.from_options()
    if not path:
        raise ValueError(
            "data.path is required by flux_precomputed"
            if split == "train"
            else f"{SECTION}.eval_path is required by flux_precomputed_eval"
        )
    dp_rank, dp_size = dp_slice(config)
    adapter = resolve_adapter(model, cfg.adapter, cfg.normalize_latents)
    seed = int(config.get("training_seed", 0))  # the trainer passes training.seed next to dp_rank / dp_size
    return FluxPrecomputedSource(
        path, cfg, flux, dp_rank, dp_size, adapter, split, _device(flux, config), seed
    )


def build_flux_precomputed(
    model: Any = None, config: Optional[Mapping[str, Any]] = None
) -> FluxPrecomputedSource:
    config = config or {}
    return _source(model, config.get("path"), "train", DataConfig.from_options(), config)


def build_flux_precomputed_eval(
    model: Any = None, config: Optional[Mapping[str, Any]] = None
) -> FluxPrecomputedSource:
    """The validation set: one pass, contiguous slices, every sample exactly once, ``timestep`` required. Batch size:
    ``primus_diffusion_mlperf.eval_batch_size`` when set, else ``primus_diffusion_data.batch_size``."""
    cfg = DataConfig.from_options()
    eval_bs = options.integer("primus_diffusion_mlperf.eval_batch_size", None)
    if eval_bs:
        cfg = replace(cfg, batch_size=eval_bs)
    return _source(model, options.get(SECTION + ".eval_path"), "val", cfg, config or {})


register_data_source("flux_precomputed", build_flux_precomputed)
register_data_source("flux_precomputed_eval", build_flux_precomputed_eval)
