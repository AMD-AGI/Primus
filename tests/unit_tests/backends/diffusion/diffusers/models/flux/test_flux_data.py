###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""``flux_precomputed`` data source on a tiny arrow dataset written in the MLPerf schema: batches, contiguous sharding
(golden order and resume against native's ``ContiguousDistributedSampler``), validation set, prompt dropout, MLPerf
sample counts, adapter, options and registration (CPU)."""

import io
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("datasets")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

from datasets import Array2D, Array3D, Dataset, Features, Sequence, Value  # noqa: E402

from primus.backends.diffusion.diffusers import models, options  # noqa: E402
from primus.backends.diffusion.diffusers.data.config import DataConfig  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux import data as fd  # noqa: E402
from primus.backends.diffusion.diffusers.models.flux.model import (  # noqa: E402
    PrimusFluxTransformer,
)
from primus.backends.diffusion.diffusers.trainer.data_source import (  # noqa: E402
    build_data_source,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

L, D, CLIP, C, H = 6, 32, 16, 4, 8  # tiny T5 rows / width, CLIP width, latent channels / side
N = 64


def _bf16_bits(x: torch.Tensor) -> np.ndarray:
    return x.to(torch.bfloat16).view(torch.uint16).numpy()


def expected(i):
    """Sample i as bfloat16 tensors: a distinct random value per element (seeded by i), except that ``mean[0, 0, 0]``
    is exactly ``i`` (the tests read the sample id from it). A wrong element order or layout changes the values.
    """
    g = torch.Generator().manual_seed(1000 + i)
    t5 = torch.randn(L, D, generator=g).to(torch.bfloat16)
    clip = torch.randn(CLIP, generator=g).to(torch.bfloat16)
    mean = torch.randn(C, H, H, generator=g).to(torch.bfloat16)
    mean[0, 0, 0] = float(i)
    logvar = torch.randn(C, H, H, generator=g).to(torch.bfloat16)
    return dict(zip(fd.REQUIRED, (t5, clip, mean, logvar)))


def sample(i):
    e = expected(i)
    return tuple(_bf16_bits(e[k]) for k in fd.REQUIRED)


def _npy(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    np.save(b, a)
    return b.getvalue()


def write_arrow(root, n=N, timestep=False, layout="bytes", max_shard_size=None):
    """``layout``: "bytes" (np.save blobs, the MLPerf files) or "array" (nested uint16 lists), "array_nd" (Array2D / Array3D features)."""
    cols = {k: [] for k in fd.REQUIRED}
    for i in range(n):
        for k, a in zip(fd.REQUIRED, sample(i)):
            cols[k].append(_npy(a) if layout == "bytes" else a.tolist())
    if timestep:
        cols["timestep"] = [i % 8 for i in range(n)]
    if layout == "bytes":
        feats = {k: Value("binary") for k in fd.REQUIRED}
    elif layout == "array_nd":
        feats = {
            "t5_encodings": Array2D((L, D), "uint16"),
            "clip_encodings": Sequence(Value("uint16")),
            "mean": Array3D((C, H, H), "uint16"),
            "logvar": Array3D((C, H, H), "uint16"),
        }
    else:
        feats = {
            "t5_encodings": Sequence(Sequence(Value("uint16"))),
            "clip_encodings": Sequence(Value("uint16")),
            "mean": Sequence(Sequence(Sequence(Value("uint16")))),
            "logvar": Sequence(Sequence(Sequence(Value("uint16")))),
        }
    if timestep:
        feats["timestep"] = Value("int64")
    kw = {"max_shard_size": max_shard_size} if max_shard_size else {}
    Dataset.from_dict(cols, features=Features(feats)).save_to_disk(str(root), **kw)
    return str(root)


@pytest.fixture(scope="module")
def train_ds(tmp_path_factory):
    return write_arrow(tmp_path_factory.mktemp("train"))


@pytest.fixture(scope="module")
def val_ds(tmp_path_factory):
    return write_arrow(tmp_path_factory.mktemp("val"), timestep=True)


def cfg(**kw):
    kw.setdefault("batch_size", 4)
    kw.setdefault("prefetch", 0)
    kw.setdefault("read_threads", 1)
    kw.setdefault("shuffle", False)
    kw.setdefault("drop_last", False)
    kw.setdefault("read_retries", 0)
    return DataConfig(**kw)


def make(path, dp_rank=0, dp_size=1, split="train", adapter=None, **flux):
    flux.setdefault("sharding", "contiguous")
    c = {
        k: flux.pop(k)
        for k in ("batch_size", "prefetch", "read_threads", "seed", "shuffle", "drop_last", "epochs")
        if k in flux
    }
    dropout_seed = flux.pop("dropout_seed", 0)
    return fd.FluxPrecomputedSource(
        path, cfg(**c), fd.FluxDataConfig(**flux), dp_rank, dp_size, adapter, split, dropout_seed=dropout_seed
    )


def ids_of(batch):
    return [int(v) for v in batch["mean"][:, 0, 0, 0]]


def take(src, n):
    it = iter(src)
    return [next(it) for _ in range(n)]


def epoch_ids(src):
    return [i for b in take(src, len(src)) for i in ids_of(b)]


# ---------------------------------------------------------------------------------------------- batches
@pytest.mark.parametrize("layout", ["bytes", "array", "array_nd"])
def test_batch_contents_and_dtypes(tmp_path, layout):
    path = write_arrow(tmp_path, n=8, timestep=True, layout=layout)
    b = take(make(path), 1)[0]
    assert set(b) == {"latents", "conditioning", "mean", "logvar", "timestep", "requires_posterior_sampling"}
    assert (
        b["latents"].shape == (4, C, H, H) and b["latents"].dtype == torch.bfloat16
    )  # no adapter: the raw mean
    assert ids_of(b) == [0, 1, 2, 3]
    cond = b["conditioning"]
    assert cond["encoder_hidden_states"].shape == (4, L, D) and cond["pooled_projections"].shape == (4, CLIP)
    for j in range(4):
        e = expected(j)
        assert torch.equal(cond["encoder_hidden_states"][j], e["t5_encodings"])
        assert torch.equal(cond["pooled_projections"][j], e["clip_encodings"])
        assert torch.equal(b["mean"][j], e["mean"]) and torch.equal(b["logvar"][j], e["logvar"])
    assert b["timestep"].dtype == torch.int64 and b["timestep"].tolist() == [0, 1, 2, 3]
    assert cond["encoder_hidden_states"].dtype == b["mean"].dtype == torch.bfloat16


def test_missing_columns_and_paths(tmp_path):
    with pytest.raises(FileNotFoundError):
        fd.FluxArrowReader(str(tmp_path / "nope"))
    Dataset.from_dict({"mean": [_npy(sample(0)[2])]}).save_to_disk(str(tmp_path / "bad"))
    with pytest.raises(KeyError, match="t5_encodings"):
        fd.FluxArrowReader(str(tmp_path / "bad"))


def test_prefetch_and_threads_give_the_same_batches(train_ds):
    plain = [ids_of(b) for b in take(make(train_ds), 16)]
    threaded = make(train_ds, prefetch=2, read_threads=3)
    try:
        assert [ids_of(b) for b in take(threaded, 16)] == plain
    finally:
        threaded.close()


# ---------------------------------------------------------------------------------------------- sharding
def native_sampler():
    base = pytest.importorskip(
        "primus.backends.diffusion.trainers.base", reason="native trainer not importable"
    )
    return base.ContiguousDistributedSampler


@pytest.mark.parametrize("dp", [1, 2, 4, 8])
@pytest.mark.parametrize("bs", [1, 3, 4, 16])
def test_contiguous_order_matches_native_sampler(train_ds, dp, bs):
    Sampler = native_sampler()
    dataset = list(range(N))
    for rank in range(dp):
        want = list(Sampler(dataset, num_replicas=dp, rank=rank))
        got = epoch_ids(make(train_ds, rank, dp, batch_size=bs))
        assert got == want


@pytest.mark.parametrize("dp,bs,k", [(1, 4, 5), (2, 3, 4), (4, 4, 2), (8, 1, 5)])
def test_resume_by_position_matches_native_offset(train_ds, dp, bs, k):
    Sampler = native_sampler()
    rank = dp - 1
    s = make(train_ds, rank, dp, batch_size=bs)
    take(s, k)
    state = s.state_dict()
    assert (state["epoch"], state["position"]) == (0, k)
    native = Sampler(list(range(N)), num_replicas=dp, rank=rank)
    native.set_offset(k * bs)
    r = make(train_ds, rank, dp, batch_size=bs)
    r.load_state_dict(state)
    rest = [i for b in take(r, len(r) - k) for i in ids_of(b)]
    assert rest == list(native)


def test_epoch_repeats_the_same_order_and_crosses_epochs(train_ds):
    s = make(train_ds, 1, 4, batch_size=4)  # 16 samples per rank = 4 batches
    first = [ids_of(b) for b in take(s, 4)]
    assert [ids_of(b) for b in take(s, 4)] == first == [list(range(16 + 4 * k, 20 + 4 * k)) for k in range(4)]
    assert s.state_dict()["epoch"] == 2 and s.state_dict()["position"] == 0


def test_contiguous_checks(train_ds):
    with pytest.raises(ValueError, match="must be divisible by DP world size 3"):
        make(train_ds, 0, 3)
    s = make(train_ds, 0, 2)
    st = s.state_dict()
    other = make(train_ds, 0, 4)
    with pytest.raises(ValueError):
        other.load_state_dict(st)  # a different dp_size: the slices differ
    assert (
        make(train_ds).state_dict()["fingerprint"]
        != make(train_ds, sharding="default").state_dict()["fingerprint"]
    )
    with pytest.raises(ValueError, match="state does not match"):
        make(train_ds, sharding="default").load_state_dict(make(train_ds).state_dict())


def test_contiguous_drop_last_and_short_batch(train_ds):
    short = make(train_ds, 0, 2, batch_size=5)  # 32 per rank: 6 full + one of 2
    assert len(short) == 7 and [len(ids_of(b)) for b in take(short, 7)] == [5] * 6 + [2]
    dropped = make(train_ds, 0, 2, batch_size=5, drop_last=True)
    assert len(dropped) == 6 and dropped.stats()["dropped"] == 4


def test_contiguous_rejects_shuffle_option(train_ds, clean_options):
    clean_options.declare(fd.SECTION, "shuffle")
    clean_options.load({fd.SECTION: {"shuffle": True}})
    with pytest.raises(ValueError, match="unshuffled"):
        make(train_ds)


def test_default_sharding_is_a_seeded_disjoint_cover_and_resumes(train_ds):
    def run(rank, seed=1):
        return epoch_ids(make(train_ds, rank, 2, sharding="default", shuffle=True, seed=seed, batch_size=4))

    a, b = run(0), run(1)
    assert sorted(a + b) == list(range(N)) and not set(a) & set(b) and a != sorted(a)
    assert run(0) == a and run(0, seed=2) != a
    s = make(train_ds, 0, 2, sharding="default", shuffle=True, seed=1, batch_size=4)
    take(s, 3)
    r = make(train_ds, 0, 2, sharding="default", shuffle=True, seed=1, batch_size=4)
    r.load_state_dict(s.state_dict())
    assert [i for b in take(r, len(r) - 3) for i in ids_of(b)] == a[12:]


# ---------------------------------------------------------------------------------------------- validation set
def test_validation_requires_timestep_and_covers_every_sample_once(train_ds, val_ds):
    with pytest.raises(ValueError, match="timestep"):
        make(train_ds, split="val")
    seen, steps = [], set()
    for rank in range(4):
        s = make(val_ds, rank, 4, split="val", batch_size=5, epochs=7)  # epochs and sharding are overridden
        batches = list(s)  # exactly one pass
        steps.add(len(batches))
        for b in batches:
            seen += ids_of(b)
            assert b["timestep"].tolist() == [i % 8 for i in ids_of(b)]
    assert sorted(seen) == list(range(N)) and steps == {4}  # 16 per rank, batches of 5/5/5/1


def test_validation_timestep_range_is_checked(tmp_path):
    cols = {k: [_npy(a)] for k, a in zip(fd.REQUIRED, sample(0))}
    Dataset.from_dict({**cols, "timestep": [8]}).save_to_disk(str(tmp_path))
    with pytest.raises(ValueError, match=r"\[0, 7\]"):
        next(iter(make(str(tmp_path), split="val", batch_size=1)))


def test_mlperf_sample_counts(train_ds, val_ds, monkeypatch):
    assert (fd.MLPERF_TRAIN_SAMPLES, fd.MLPERF_EVAL_SAMPLES) == (1_099_776, 29_696)
    with pytest.raises(ValueError, match=r"1,099,776 samples, .* has 64"):
        make(train_ds, mlperf_counts=True)
    with pytest.raises(ValueError, match=r"29,696 samples, .* has 64"):
        make(val_ds, split="val", mlperf_counts=True)
    monkeypatch.setattr(fd, "MLPERF_TRAIN_SAMPLES", N)
    monkeypatch.setattr(fd, "MLPERF_EVAL_SAMPLES", N)
    make(train_ds, mlperf_counts=True)
    make(val_ds, split="val", mlperf_counts=True)


# ---------------------------------------------------------------------------------------------- prompt dropout
@pytest.fixture(scope="module")
def empty_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("empty")
    np.save(d / "t5_empty.npy", np.full((1, L, D), -7.0, dtype=np.float16))  # fp16, leading 1: as shipped
    np.save(d / "clip_empty.npy", np.full((1, CLIP), -3.0, dtype=np.float16))
    return str(d)


def dropped_flags(src, n):
    out = []
    for b in take(src, n):
        t5 = b["conditioning"]["encoder_hidden_states"]
        clip = b["conditioning"]["pooled_projections"]
        for j, i in enumerate(
            ids_of(b)
        ):  # kept rows are untouched, dropped rows are the empty encodings (T5 and CLIP)
            dropped = bool((t5[j] == -7).all())
            e = expected(i)
            assert torch.equal(t5[j], torch.full_like(t5[j], -7) if dropped else e["t5_encodings"])
            assert torch.equal(clip[j], torch.full_like(clip[j], -3) if dropped else e["clip_encodings"])
            out.append(dropped)
    return out


def test_prompt_dropout_rate_determinism_and_isolation(train_ds, empty_dir):
    def src(rank=0, seed=0, p=0.25):
        return make(
            train_ds,
            rank,
            2,
            batch_size=8,
            prompt_dropout=p,
            empty_encodings_path=empty_dir,
            dropout_seed=seed,
            epochs=40,
        )

    flags = []
    s = src()
    for _ in range(4):  # many epochs of 4 batches, each with its own (epoch, step) stream
        flags += dropped_flags(s, 4)
    rate = sum(flags) / len(flags)
    assert abs(rate - 0.25) < 0.06  # 1024 draws
    assert dropped_flags(src(), 4) == flags[:32]  # same (seed, rank, epoch, step): the same draws
    assert dropped_flags(src(rank=1), 4) != flags[:32] and dropped_flags(src(seed=1), 4) != flags[:32]
    assert dropped_flags(src(p=0.0 + 1e-9), 4) == [False] * 32
    assert flags[:32] != flags[32:64]  # a later epoch draws anew
    assert flags[0:8] != flags[8:16] != flags[16:24]  # and so does every step of one epoch


def test_prompt_dropout_resumes_exactly_and_leaves_global_rngs_alone(train_ds, empty_dir):
    kw = dict(batch_size=8, prompt_dropout=0.5, empty_encodings_path=empty_dir, dropout_seed=3)
    s = make(train_ds, 0, 2, **kw)
    first = [b["conditioning"]["encoder_hidden_states"].clone() for b in take(s, 3)]
    state = s.state_dict()
    py, tc = random.getstate(), torch.get_rng_state()
    rest = [b["conditioning"]["encoder_hidden_states"].clone() for b in take(s, 1)]
    assert random.getstate() == py and torch.equal(
        torch.get_rng_state(), tc
    )  # dropout used its own generator
    r = make(train_ds, 0, 2, **kw)
    r.load_state_dict(state)
    again = take(r, 1)[0]["conditioning"]["encoder_hidden_states"]
    assert torch.equal(again, rest[0]) and len(first) == 3


def test_prompt_dropout_not_applied_to_validation_and_checked(val_ds, train_ds, empty_dir, tmp_path):
    s = make(val_ds, split="val", prompt_dropout=0.9, empty_encodings_path=empty_dir)
    assert s.dropout == 0.0 and not any(dropped_flags(s, 4))
    with pytest.raises(ValueError, match="empty_encodings_path"):
        fd.FluxDataConfig(prompt_dropout=0.1)
    with pytest.raises(ValueError):
        fd.FluxDataConfig(prompt_dropout=1.0)
    np.save(tmp_path / "t5_empty.npy", np.zeros((1, L + 1, D), dtype=np.float16))
    np.save(tmp_path / "clip_empty.npy", np.zeros((1, CLIP), dtype=np.float16))
    bad = make(train_ds, prompt_dropout=0.5, empty_encodings_path=str(tmp_path))
    with pytest.raises(ValueError, match="regenerate the empty encodings"):
        next(iter(bad))
    with pytest.raises(FileNotFoundError):
        make(train_ds, prompt_dropout=0.5, empty_encodings_path=str(tmp_path / "x"))


# ---------------------------------------------------------------------------------------------- adapter
def test_model_adapter_packs_the_posterior_mean_and_keeps_mean_logvar(train_ds):
    model = PrimusFluxTransformer(
        **{**tm.FLUX_CONFIG, "in_channels": 16, "joint_attention_dim": D, "pooled_projection_dim": CLIP}
    )
    adapter = model.conditioning_adapter()
    b = take(make(train_ds, adapter=adapter), 1)[0]
    mean = b["mean"]
    assert mean.shape == (4, C, H, H) and b["logvar"].shape == (4, C, H, H)  # raw posterior stays
    want = model.pack_latents(model.normalize_latents(mean))
    assert b["latents"].shape == (4, (H // 2) ** 2, C * 4) and torch.equal(b["latents"], want)
    assert set(b["conditioning"]) == {"encoder_hidden_states", "pooled_projections"}
    with pytest.raises(ValueError, match="t5_encodings"):
        adapter.adapt(
            {"t5_encodings": torch.zeros(1, 2, 3), "clip_encodings": torch.zeros(1, CLIP), "mean": mean[:1]}
        )


# ---------------------------------------------------------------------------------------------- options / registration
def test_sources_are_registered_by_model_discovery():
    assert "flux" in models.load_all(strict=True)
    from primus.backends.diffusion.diffusers.trainer import data_source

    assert {"flux_precomputed", "flux_precomputed_eval"} <= set(data_source._SOURCES)
    # train_samples / eval_samples are not keys of this section: they come from primus_diffusion_mlperf in MLPerf mode
    fields = set(fd.FluxDataConfig.__dataclass_fields__) - {"train_samples", "eval_samples"}
    assert set(fd.OPTION_KEYS) == fields <= options.snapshot_declarations()[fd.SECTION]


def test_factories_read_the_declared_options(train_ds, val_ds, empty_dir, clean_options):
    clean_options.declare(
        fd.SECTION, *fd.OPTION_KEYS, *DataConfig.__dataclass_fields__
    )  # emptied by clean_options
    clean_options.load(
        {
            fd.SECTION: {
                "batch_size": 4,
                "prefetch": 0,
                "read_threads": 1,
                "shuffle": False,
                "drop_last": False,
                "sharding": "contiguous",
                "prompt_dropout": 0.5,
                "empty_encodings_path": empty_dir,
                "eval_path": val_ds,
                "mlperf_counts": False,
            },
            "primus_diffusion_mlperf": {"eval_batch_size": 8},
        }
    )
    clean_options.declare("primus_diffusion_mlperf", "eval_batch_size")
    clean_options.validate()
    model = PrimusFluxTransformer(
        **{**tm.FLUX_CONFIG, "joint_attention_dim": D, "pooled_projection_dim": CLIP}
    )
    tr = build_data_source(
        "flux_precomputed", model=model, config={"path": train_ds, "dp_rank": 1, "dp_size": 2}
    )
    assert (tr.dp_rank, tr.dp_size, tr.split, tr.contiguous, tr.dropout) == (1, 2, "train", True, 0.5)
    assert next(iter(tr))["latents"].shape == (4, (H // 2) ** 2, C * 4)
    ev = build_data_source("flux_precomputed_eval", model=model, config={"dp_rank": 0, "dp_size": 2})
    assert ev.split == "val" and ev.cfg.batch_size == 8 and ev.cfg.epochs == 1 and ev.dropout == 0.0
    with pytest.raises(ValueError, match="data.path"):
        build_data_source("flux_precomputed", model=model, config={})


def test_unknown_data_option_is_still_rejected_and_values_are_validated(clean_options):
    clean_options.declare(fd.SECTION, *fd.OPTION_KEYS)
    clean_options.load({fd.SECTION: {"prompt_dropuot": 0.1}})
    with pytest.raises(ValueError, match="prompt_dropuot"):
        clean_options.validate()
    for bad in ({"sharding": "random"}, {"prompt_dropout": -0.1}, {"prompt_dropout": 0.2}):
        clean_options.load({fd.SECTION: bad})
        with pytest.raises(ValueError):
            fd.FluxDataConfig.from_options()
    clean_options.load({fd.SECTION: {"prefetch_to_device": True}})
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA"):
            fd._device(fd.FluxDataConfig.from_options())


def test_prefetch_to_device_follows_the_trainers_device(train_ds, clean_options):
    """A gloo run on a GPU node is on the CPU: staging batches on cuda:0 anyway would cost a GPU round trip per
    rank, so the trainer's device (``config["device"]``) wins over ``torch.cuda``; a CPU run refuses it."""
    clean_options.declare(fd.SECTION, *fd.OPTION_KEYS, *DataConfig.__dataclass_fields__)
    clean_options.load({fd.SECTION: {"prefetch_to_device": True, "sharding": "contiguous"}})
    flux = fd.FluxDataConfig.from_options()
    with pytest.raises(ValueError, match="needs a CUDA device"):
        fd._device(flux, {"device": "cpu"})
    with pytest.raises(ValueError, match="needs a CUDA device"):
        fd.build_flux_precomputed(config={"path": train_ds, "device": "cpu"})
    # the trainer's device, not torch.cuda's current one
    assert fd._device(flux, {"device": "cuda:1"}) == "cuda:1"
    clean_options.load({fd.SECTION: {"sharding": "contiguous"}})
    assert fd._device(fd.FluxDataConfig.from_options(), {"device": "cpu"}) is None  # no staging asked for


# ---------------------------------------------------------------------------------------------- decoding
def test_npy_array_views_the_blob_and_falls_back_for_other_layouts():
    a = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    blob = _npy(a)
    v = fd.npy_array(blob)
    assert v.dtype == np.uint16 and np.array_equal(v, a) and not v.flags.writeable  # an alias of the blob
    f = np.asfortranarray(a)
    assert np.array_equal(fd.npy_array(_npy(f)), a)  # Fortran order: np.load path
    b = io.BytesIO()
    np.save(b, np.array([{"x": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError):
        fd.npy_array(b.getvalue())  # pickles are refused


def test_copy_into_copies_bfloat16_bits_and_converts_other_dtypes():
    dst = torch.zeros(2, 3, dtype=torch.bfloat16)
    bits = _bf16_bits(torch.tensor([[1.0, -2.0, 0.5], [3.0, 0.25, -7.0]]))
    fd.copy_into(dst, bits)
    assert dst.tolist() == [[1.0, -2.0, 0.5], [3.0, 0.25, -7.0]]
    fd.copy_into(dst, np.full((2, 3), 2.0, dtype=np.float16))
    assert (dst == 2.0).all()
    with pytest.raises(ValueError, match="does not match"):
        fd.copy_into(dst, np.zeros((3, 2), dtype=np.uint16))


def test_bulk_blob_path_is_used_for_np_save_columns_and_refused_for_ragged_ones(tmp_path):
    import pyarrow as pa

    path = write_arrow(tmp_path / "b", n=8)
    reader = fd.FluxArrowReader(path)
    for rows in (list(range(2, 6)), [7, 0, 3]):  # a slice, and a take
        table = reader.rows(rows)
        for k in fd.REQUIRED:
            col = fd.column_source(table.column(k))
            assert isinstance(col, fd._BlobColumn)
        dst = torch.empty(len(rows), C, H, H, dtype=torch.bfloat16)
        fd.column_source(table.column("mean")).fill(dst, 0, len(rows))
        assert dst[:, 0, 0, 0].tolist() == [float(i) for i in rows]
    ragged = pa.array([_npy(np.zeros(4, np.uint16)), _npy(np.zeros(5, np.uint16))], pa.binary())
    assert fd._BlobColumn.of(ragged) is None
    other = pa.array([_npy(np.zeros(4, np.float32))] * 2, pa.binary())  # not a 2-byte dtype
    assert fd._BlobColumn.of(other) is None


# ---------------------------------------------------------------------------------------------- native parity, chunks
@pytest.fixture(scope="module")
def chunked_ds(tmp_path_factory):
    path = write_arrow(tmp_path_factory.mktemp("chunked"), timestep=True, max_shard_size="3KB")
    return path


def native_dataset(path, require_timestep):
    mod = pytest.importorskip(
        "primus.backends.diffusion.data.flux_precomputed", reason="native Flux data not importable"
    )
    return mod.FluxPrecomputedDataset(path, require_timestep=require_timestep)


@pytest.mark.parametrize("bulk", [True, False], ids=["bulk", "rows"])
@pytest.mark.parametrize("split", ["train", "val"])
def test_batches_are_bit_equal_to_the_native_dataset_across_chunk_boundaries(
    chunked_ds, split, bulk, monkeypatch
):
    from torch.utils.data import default_collate

    reader = fd.FluxArrowReader(chunked_ds)
    assert reader.rows(list(range(N))).column("mean").num_chunks > 2  # the fixture really is chunked
    if not bulk:
        monkeypatch.setattr(fd._BlobColumn, "of", classmethod(lambda cls, column: None))
    native = native_dataset(chunked_ds, split == "val")
    for bs in (5, 16):  # batches that straddle chunk boundaries
        src = make(chunked_ds, split=split, batch_size=bs, drop_last=False)
        for k, b in enumerate(take(src, len(src))):
            rows = list(range(k * bs, min((k + 1) * bs, N)))
            nb = default_collate([native[i] for i in rows])
            assert torch.equal(b["mean"], nb["mean"]) and torch.equal(b["logvar"], nb["logvar"])
            assert torch.equal(b["conditioning"]["encoder_hidden_states"], nb["t5_encodings"])
            assert torch.equal(b["conditioning"]["pooled_projections"], nb["clip_encodings"])
            assert torch.equal(b["timestep"], nb["timestep"])


def test_take_path_across_chunks_matches_the_samples(chunked_ds):
    rows = [63, 0, 17, 40, 3]  # arbitrary order: an arrow take
    table = fd.FluxArrowReader(chunked_ds).rows(rows)
    src = fd.column_source(table.column("t5_encodings"))
    dst = torch.empty(len(rows), L, D, dtype=torch.bfloat16)
    src.fill(dst, 0, len(rows))
    for k, i in enumerate(rows):
        assert torch.equal(dst[k], expected(i)["t5_encodings"])


# ---------------------------------------------------------------------------------------------- seed, fingerprint, guard
def test_dropout_follows_the_run_seed_and_a_changed_seed_or_rate_is_refused_on_resume(train_ds, empty_dir):
    kw = dict(batch_size=8, prompt_dropout=0.5, empty_encodings_path=empty_dir)
    a, b = make(train_ds, dropout_seed=1, **kw), make(train_ds, dropout_seed=2, **kw)
    assert dropped_flags(a, 4) != dropped_flags(b, 4)
    state = make(train_ds, dropout_seed=1, **kw).state_dict()
    make(train_ds, dropout_seed=1, **kw).load_state_dict(state)
    with pytest.raises(ValueError, match="fingerprint"):
        make(train_ds, dropout_seed=2, **kw).load_state_dict(state)
    with pytest.raises(ValueError, match="fingerprint"):
        make(train_ds, dropout_seed=1, **{**kw, "prompt_dropout": 0.4}).load_state_dict(state)
    with pytest.raises(ValueError, match="fingerprint"):
        make(train_ds, batch_size=8).load_state_dict(state)  # dropout off


def test_factory_passes_the_training_seed(train_ds, empty_dir, clean_options):
    clean_options.declare(fd.SECTION, *fd.OPTION_KEYS, *DataConfig.__dataclass_fields__)
    clean_options.load(
        {
            fd.SECTION: {
                "batch_size": 8, "prefetch": 0, "read_threads": 1, "shuffle": False, "drop_last": False,
                "sharding": "contiguous", "prompt_dropout": 0.5, "empty_encodings_path": empty_dir,
            }
        }
    )  # fmt: skip
    model = PrimusFluxTransformer(
        **{**tm.FLUX_CONFIG, "joint_attention_dim": D, "pooled_projection_dim": CLIP}
    )
    flags = []
    for seed in (7, 7, 8):
        cfg_ = {"path": train_ds, "dp_rank": 0, "dp_size": 1, "training_seed": seed}
        flags.append(dropped_flags(build_data_source("flux_precomputed", model=model, config=cfg_), 4))
    assert flags[0] == flags[1] != flags[2]


def test_stock_flow_matching_refuses_posterior_mean_batches(train_ds):
    from primus.backends.diffusion.diffusers.objectives.flow_matching import (
        FlowMatchingObjective,
    )

    b = take(make(train_ds), 1)[0]
    assert b["requires_posterior_sampling"] is True
    with pytest.raises(ValueError, match="posterior"):
        FlowMatchingObjective().noise_batch(b)
    b2 = {**b, "requires_posterior_sampling": False}
    FlowMatchingObjective().noise_batch(b2)  # an ordinary batch is untouched by the guard


def test_rewind_restarts_the_single_validation_pass_and_tail_size(val_ds, train_ds):
    src = make(val_ds, split="val", batch_size=6)
    first = [ids_of(b) for b in src]
    assert (
        sum(len(i) for i in first) == N and list(iter(src)) == []
    )  # one pass: empty afterwards (needs a rewind)
    src.rewind()
    assert [ids_of(b) for b in src] == first  # same samples, same order
    src.rewind()
    next(iter(src))
    src.rewind()  # a half-read pass restarts from the first sample, not where it stopped
    assert ids_of(next(iter(src))) == first[0] and src.state_dict()["position"] == 1
    assert src.tail_batch_size() == N % 6 and make(val_ds, split="val", batch_size=8).tail_batch_size() == 8
    assert make(val_ds, split="val", batch_size=16, dp_size=2, dp_rank=1).tail_batch_size() == 16
    with pytest.raises(ValueError, match="contiguous"):
        make(train_ds, sharding="default").tail_batch_size()
