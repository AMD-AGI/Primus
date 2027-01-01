###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The synthetic preference task on CPU: the block shuffle, the pair builder, the three recipes, the held-out scorer, and
a tiny Wan that learns the task with DPO + LoRA (held-out implicit-reward accuracy from 0.5 to above 0.8).

The learning test is a mechanics check on a random tiny model and a random smooth-field cache, not a claim about real
latents or alignment quality."""

import json
import math

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")
pytest.importorskip("yaml")

from diffusion_parity import dpo_heldout as dh  # noqa: E402
from diffusion_parity import dpo_pairs as dp  # noqa: E402

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.data.config import DataConfig  # noqa: E402
from primus.backends.diffusion.diffusers.data.latents import (  # noqa: E402
    LatentIndex,
    LatentsSource,
)
from primus.backends.diffusion.diffusers.data.pairs import (  # noqa: E402
    PreferencePairSource,
    check_aligned,
)
from primus.backends.diffusion.diffusers.engine import (  # noqa: E402
    DiffusersEngine,
    EngineConfig,
    LoraConfig,
    objective_loss,
)
from primus.backends.diffusion.diffusers.objectives.dpo import (  # noqa: E402
    DPOObjective,
)
from primus.backends.diffusion.diffusers.objectives.timesteps import (  # noqa: E402
    TimestepSampler,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)


@pytest.fixture(autouse=True, scope="module")
def _few_cpu_threads():
    """The tiny models train under torch's default intra-op pool; on a many-core, busy host the CPU attention kernel
    segfaulted intermittently with hundreds of OpenMP threads (observed on a 256-core node), so cap the pool here.
    """
    prev = torch.get_num_threads()
    torch.set_num_threads(min(8, prev))
    yield
    torch.set_num_threads(prev)


LAT = (4, 2, 16, 16)  # channels, frames, height, width of the tiny latents (16 = 4 x 4 blocks of 4)


# ----------------------------------------------------------------------------- the corruption
def _blocks(x, p=4):
    """The set of ``p x p`` blocks of the last two dims, as a list of tensors (one per block position)."""
    h, w = x.shape[-2:]
    return [x[..., i : i + p, j : j + p] for i in range(0, h, p) for j in range(0, w, p)]


def test_patch_shuffle_moves_whole_blocks_and_nothing_else():
    x = torch.randn(1, 4, 2, 16, 16)
    y = dp.patch_shuffle(x, 4, torch.Generator().manual_seed(0))
    assert y.shape == x.shape and not torch.equal(x, y)
    assert torch.equal(x.flatten().sort().values, y.flatten().sort().values)  # a permutation of the values
    src = _blocks(x)
    for blk in _blocks(y):  # every output block is, intact, one of the input blocks
        assert any(torch.equal(blk, s) for s in src)
    assert len({tuple(b.flatten().tolist()) for b in _blocks(y)}) == 16  # and each is used exactly once


def test_patch_shuffle_uses_one_permutation_for_all_channels_and_frames():
    x = torch.arange(4 * 2 * 8 * 8, dtype=torch.float32).reshape(4, 2, 8, 8)
    y = dp.patch_shuffle(x, 4, torch.Generator().manual_seed(3))
    # undo the layout of channel 0 / frame 0 by block identity and check every other (channel, frame) moved alike
    src0, out0 = _blocks(x[0, 0]), _blocks(y[0, 0])
    perm = [next(k for k, s in enumerate(src0) if torch.equal(s, b)) for b in out0]
    for c in range(4):
        for t in range(2):
            for pos, k in enumerate(perm):
                assert torch.equal(_blocks(y[c, t])[pos], _blocks(x[c, t])[k])


def test_patch_shuffle_is_seeded_never_identity_and_checks_the_grid():
    x = torch.randn(4, 2, 8, 8)  # 2 x 2 blocks: only 4! permutations, 1 identity
    ys = [dp.patch_shuffle(x, 4, torch.Generator().manual_seed(s)) for s in range(30)]
    assert all(not torch.equal(x, y) for y in ys)
    assert torch.equal(ys[3], dp.patch_shuffle(x, 4, torch.Generator().manual_seed(3)))
    assert not torch.equal(ys[0], ys[1]) or not torch.equal(ys[1], ys[2])
    with pytest.raises(ValueError, match="multiple of the patch"):
        dp.patch_shuffle(torch.randn(1, 6, 8), 4)
    with pytest.raises(ValueError, match="at least 2"):
        dp.patch_shuffle(torch.randn(1, 4, 4), 4)


# ----------------------------------------------------------------------------- the builder
@pytest.fixture(scope="module")
def pairs(tmp_path_factory):
    root = tmp_path_factory.mktemp("pairs")
    src = dp.write_synthetic_cache(str(root / "src"), 320, latent_shape=LAT, text_dim=24, seed=1)
    manifest = dp.build_pairs(src, str(root / "pairs"), n_train=256, n_heldout=64, patch=4, seed=0)
    return {"root": str(root / "pairs"), "src": src, "manifest": manifest}


def test_builder_writes_256_train_and_64_heldout_pairs_from_disjoint_samples(pairs):
    m = pairs["manifest"]
    assert m["splits"]["train"]["pairs"] == 256 and m["splits"]["heldout"]["pairs"] == 64
    train, held = set(m["splits"]["train"]["names"]), set(m["splits"]["heldout"]["names"])
    assert len(train) == 256 and len(held) == 64 and not train & held  # no held-out chosen latent in training
    for split, n in (("train", 256), ("heldout", 64)):
        assert len(LatentIndex(f"{pairs['root']}/{split}/chosen")) == n
        assert len(LatentIndex(f"{pairs['root']}/{split}/rejected")) == n


def test_rejected_is_the_chosen_latent_with_shuffled_4x4_patches_and_the_pair_source_accepts_it(pairs):
    cfg = DataConfig(batch_size=4, shuffle=False, prefetch=0, epochs=1, read_threads=1)
    chosen = LatentsSource(f"{pairs['root']}/heldout/chosen", cfg)
    rejected = LatentsSource(f"{pairs['root']}/heldout/rejected", cfg)
    check_aligned(chosen, rejected)  # same files, same order, same shapes
    batch = next(iter(PreferencePairSource(chosen, rejected)))
    x, y = batch["latents"], batch["rejected_latents"]
    assert x.shape == y.shape == (4, *LAT) and not torch.equal(x, y)
    for i in range(4):
        assert torch.equal(x[i].flatten().sort().values, y[i].flatten().sort().values)
        src = _blocks(x[i])
        assert all(any(torch.equal(b, s) for s in src) for b in _blocks(y[i]))
    assert "rejected_conditioning" not in batch  # the text of a pair is shared


def test_builder_is_deterministic_and_rejects_a_source_that_is_too_small(pairs, tmp_path):
    again = dp.build_pairs(pairs["src"], str(tmp_path / "p"), n_train=256, n_heldout=64, patch=4, seed=0)
    assert again["splits"]["train"]["names"] == pairs["manifest"]["splits"]["train"]["names"]
    a = torch.load(
        f"{tmp_path}/p/train/rejected/128x128/{again['splits']['train']['names'][0]}", weights_only=True
    )
    b = torch.load(
        f"{pairs['root']}/train/rejected/128x128/{again['splits']['train']['names'][0]}", weights_only=True
    )
    assert torch.equal(a["video_latents"], b["video_latents"])
    with pytest.raises(ValueError, match="samples; 256 train"):
        dp.build_pairs(pairs["src"], str(tmp_path / "q"), n_train=256, n_heldout=100, seed=0)


def test_several_shuffles_per_sample_keep_the_split_by_source_sample(pairs, tmp_path):
    m = dp.build_pairs(
        pairs["src"], str(tmp_path / "p"), n_train=256, n_heldout=64, seed=0, shuffles_per_sample=2
    )
    assert m["splits"]["train"]["pairs"] == 256 and m["splits"]["train"]["source_samples"] == 128
    base = lambda names: {n.rsplit("_v", 1)[0] for n in names}  # noqa: E731
    assert not base(m["splits"]["train"]["names"]) & base(m["splits"]["heldout"]["names"])
    names = m["splits"]["train"]["names"]
    cfg = DataConfig(batch_size=1, shuffle=False, prefetch=0, epochs=1, read_threads=1)
    it = iter(LatentsSource(f"{tmp_path}/p/train/rejected", cfg))
    first = [next(it)["latents"], next(it)["latents"]]
    assert names[0].endswith("_v0.meta") and names[1].endswith("_v1.meta")
    assert not torch.equal(first[0], first[1])  # two different shuffles of one chosen latent


# ----------------------------------------------------------------------------- the recipes
def _recipe_params(path):
    from primus.core.config.primus_config import get_module_config, load_primus_config

    return get_module_config(load_primus_config(path), "post_trainer").params


def test_three_recipes_load_through_the_real_config_stack_and_validate(pairs, tmp_path, fresh_options):
    from primus.backends.diffusion.diffusers import components
    from primus.backends.diffusion.diffusers.args import (
        DiffusersArgBuilder,
        validate_public_keys,
    )

    paths = dp.write_recipes(
        str(tmp_path / "cfg"), pairs["root"], "/models/wan", run_root=str(tmp_path / "runs")
    )
    assert len(paths) == 3
    components.load_all()
    seen = []
    for path, beta in zip(paths, (500.0, 2000.0, 5000.0)):
        params = _recipe_params(path)
        b = DiffusersArgBuilder()
        b.update(params)
        args = b.finalize()
        validate_public_keys(args.sections)
        s = args.sections
        assert args.stage == "posttrain" and args.model["name"] == "wan" and args.model["impl"] == "diffusers"
        assert args.model["config"]["load_from_pretrained_path"] == "/models/wan"
        assert s["training"]["steps"] == 200 and s["data"]["source"] == "preference_pairs"
        assert s["data"]["path"].endswith("train/chosen") and s["data"]["rejected_path"].endswith(
            "train/rejected"
        )
        assert options.string("primus_diffusion_objective.name", "") == "dpo"
        assert options.number("primus_diffusion_dpo.beta", None) == beta
        assert options.string("primus_diffusion_dpo.reference", "") == "lora_off"
        assert options.integer("primus_diffusion_lora.rank", 0) == 16
        assert options.string("primus_diffusion_attention.backend", "") == "sdpa"
        seen.append(beta)
    assert seen == [500.0, 2000.0, 5000.0]
    outs = {_recipe_params(p).training.output_dir for p in paths}
    assert len(outs) == 3  # one output directory per beta


def test_recipe_data_paths_exist_in_the_built_pairs(pairs, tmp_path):
    (path,) = dp.write_recipes(str(tmp_path / "cfg"), pairs["root"], "/m", betas=[700.0], steps=7, lr=1e-4)
    p = _recipe_params(path)
    assert LatentIndex(p.data.path) and LatentIndex(p.data.rejected_path)
    assert p.training.steps == 7 and p.optimizer.lr == 1e-4 and p.primus_diffusion_dpo.beta == 700.0


# ----------------------------------------------------------------------------- the held-out scorer
def _engine(seed=0, lr=1e-3, rank=8):
    torch.manual_seed(seed)
    eng = DiffusersEngine(tm.tiny_wan(0), EngineConfig(lr=lr, lora=LoraConfig(rank=rank)))
    eng.initialize()
    return eng


def _reference(eng):
    def predict(x, t, c):
        with eng.disable_adapter():
            return eng.module.predict(x, t, c)

    return predict


def _score(eng, heldout, beta, sampler, draws=4):
    return dh.evaluate(
        dh.pair_batches(eng.module, heldout),
        eng.module.predict,
        _reference(eng),
        beta=beta,
        sampler=sampler,
        draws=draws,
    )


def test_untrained_policy_scores_one_half_and_log2(pairs):
    eng = _engine()
    res = _score(eng, f"{pairs['root']}/heldout", 2000.0, TimestepSampler(scheme="uniform"))
    assert res["pairs"] == 64
    assert res["heldout_acc"] == 0.5 and res["heldout_loss"] == pytest.approx(math.log(2), abs=1e-6)
    assert res["fm_chosen_ratio"] == pytest.approx(1.0, abs=1e-6)


def test_scorer_margin_equals_the_dpo_objective_on_the_same_draw(pairs):
    """The analysis is a second implementation of the objective's margin; on one pair and one draw it must agree."""
    eng = _engine()
    for p in eng.module.parameters():  # a policy that differs from the reference
        if p.requires_grad:
            p.data += 0.05 * torch.randn_like(p)
    sampler = TimestepSampler(scheme="uniform")
    batch = next(dh.pair_batches(eng.module, f"{pairs['root']}/heldout"))
    batch = dh._to_device(batch, "cpu", torch.float32)
    beta = 3000.0
    obj = DPOObjective.from_engine(eng, beta=beta, sampler=sampler)
    want = obj.compute_loss(eng.module, batch, generator=torch.Generator().manual_seed(5)).metrics
    res = dh.evaluate(
        iter([batch]), eng.module.predict, _reference(eng), beta=beta, sampler=sampler, draws=1, seed=0
    )
    # evaluate seeds its own generator; replay the objective's draw order (noise, then sigma) by hand instead
    gen = torch.Generator().manual_seed(5)
    noise = torch.randn(batch["latents"].shape, generator=gen)
    sigma = sampler.sample(1, gen)
    e = dh.pair_errors(eng.module.predict, _reference(eng), batch, noise, sigma)
    z = -beta * ((e["policy_w"] - e["policy_l"]) - (e["reference_w"] - e["reference_l"]))
    assert float(z) == pytest.approx(want["reward_margin"], rel=1e-5, abs=1e-6)
    assert res["pairs"] == 1


def test_saved_adapter_loads_back_to_the_same_policy(pairs, tmp_path):
    """The GPU analysis path: base model from disk + the adapter a run saved (``final/``) reproduce the live policy."""
    sampler = TimestepSampler(scheme="uniform")
    eng = _engine()
    obj = DPOObjective.from_engine(eng, beta=2000.0, sampler=sampler)
    cfg = DataConfig(batch_size=8, shuffle=True, prefetch=0, epochs=0, read_threads=1, seed=3)
    ad = eng.module.conditioning_adapter()
    src = PreferencePairSource(
        LatentsSource(f"{pairs['root']}/train/chosen", cfg, adapter=ad),
        LatentsSource(f"{pairs['root']}/train/rejected", cfg, adapter=ad),
    )
    it, gen = iter(src), torch.Generator().manual_seed(0)
    for _ in range(40):
        eng.train_batch(next(it), objective_loss(obj, gen))
    live = _score(eng, f"{pairs['root']}/heldout", 2000.0, sampler)
    tm.tiny_wan(0).save_pretrained(tmp_path / "base")
    eng.save_pretrained(str(tmp_path / "final"))
    pol, ref, model = dh.load_policy(str(tmp_path / "base"), str(tmp_path / "final"), "cpu", torch.float32)
    loaded = dh.evaluate(
        dh.pair_batches(model, f"{pairs['root']}/heldout"), pol, ref, beta=2000.0, sampler=sampler, draws=4
    )
    assert loaded["heldout_acc"] == live["heldout_acc"] and live["heldout_acc"] > 0.5
    assert loaded["reward_margin"] == pytest.approx(live["reward_margin"], rel=1e-4)
    base_only = dh.load_policy(str(tmp_path / "base"), None, "cpu", torch.float32)
    assert base_only[0] == base_only[1]  # no adapter: policy and reference are the same function


def test_summary_applies_the_rp3_gates():
    good = dict(beta=500.0, heldout_acc=0.9, heldout_loss=0.3, fm_chosen_ratio=1.0)
    out = dh.summarize(
        [good, dict(good, beta=2000.0, heldout_acc=0.6), dict(good, beta=5000.0, fm_chosen_ratio=2.0)]
    )
    assert out["pass"] and [r["ok"] for r in out["rows"]] == [True, False, False]
    assert not dh.summarize([dict(good, heldout_loss=0.7)])["pass"]
    assert not dh.summarize([dict(good, heldout_acc=0.79)])["pass"]


def test_cli_eval_and_summary_round_trip(pairs, tmp_path):
    tm.tiny_wan(0).save_pretrained(tmp_path / "base")
    out = tmp_path / "base.json"
    rc = dh.main(["eval", "--model", str(tmp_path / "base"), "--heldout", f"{pairs['root']}/heldout", "--beta", "500",
                  "--timestep-scheme", "uniform", "--shift", "1", "--draws", "1", "--device", "cpu", "--out", str(out)])  # fmt: skip
    assert rc == 0 and json.loads(out.read_text())["heldout_acc"] == 0.5
    assert dh.main(["summary", str(out)]) == 1  # the untrained baseline does not pass the gates


# ----------------------------------------------------------------------------- DPO learns the task (d)
def _train(pairs, beta, steps=200, lr=1e-3, swap=False):
    sampler = TimestepSampler(scheme="uniform")
    eng = _engine(lr=lr)
    obj = DPOObjective.from_engine(eng, beta=beta, sampler=sampler)
    cfg = DataConfig(batch_size=8, shuffle=True, prefetch=0, epochs=0, read_threads=1, seed=3)
    ad = eng.module.conditioning_adapter()
    good, bad = ("rejected", "chosen") if swap else ("chosen", "rejected")
    src = PreferencePairSource(
        LatentsSource(f"{pairs['root']}/train/{good}", cfg, adapter=ad),
        LatentsSource(f"{pairs['root']}/train/{bad}", cfg, adapter=ad),
    )
    it, gen = iter(src), torch.Generator().manual_seed(0)
    first = last = None
    for _ in range(steps):
        out = eng.train_batch(next(it), objective_loss(obj, gen))
        first = out["loss"] if first is None else first
        last = out["loss"]
    return eng, sampler, first, last


@pytest.mark.parametrize("beta", [500.0, 2000.0, 5000.0])
def test_dpo_lora_learns_the_patch_shuffle_task_on_the_tiny_wan(pairs, beta):
    eng, sampler, first, last = _train(pairs, beta)
    held = f"{pairs['root']}/heldout"
    res = _score(eng, held, beta, sampler)
    assert first == pytest.approx(math.log(2), abs=1e-4)  # LoRA B starts at zero: policy == reference
    assert res["heldout_acc"] >= 0.8, res  # from 0.5 (the untrained policy scores exactly 1/2)
    assert res["heldout_loss"] < math.log(2), res
    assert res["fm_chosen_ratio"] < 1.5, res  # the flow-matching error on the chosen latents did not blow up


def test_control_swapped_labels_do_not_pass_the_gate(pairs):
    """Training on the swapped task must push the held-out accuracy below 1/2: the score measures the learned
    preference, not an artefact of the evaluation."""
    eng, sampler, _, _ = _train(pairs, 2000.0, swap=True)
    res = _score(eng, f"{pairs['root']}/heldout", 2000.0, sampler)
    assert res["heldout_acc"] < 0.3, res
