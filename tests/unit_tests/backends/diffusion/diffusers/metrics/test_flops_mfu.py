###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""FLOPs counting, peak table, MFU against a hand calculation, and the MLflow callback."""

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)

import torch.nn as nn  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from primus.backends.diffusion.diffusers import options  # noqa: E402
from primus.backends.diffusion.diffusers.interface import (  # noqa: E402
    PrimusDiffusionModel,
)
from primus.backends.diffusion.diffusers.metrics import flops as F  # noqa: E402
from primus.backends.diffusion.diffusers.metrics.config import SECTION  # noqa: E402
from primus.backends.diffusion.diffusers.metrics.mlflow_logger import (  # noqa: E402
    MLflowCallback,
)
from primus.backends.diffusion.diffusers.metrics.summary import (  # noqa: E402
    RunSummaryCallback,
)
from primus.backends.diffusion.diffusers.metrics.throughput import (  # noqa: E402
    ThroughputCallback,
)
from primus.backends.diffusion.diffusers.metrics.timing import (  # noqa: E402
    StepTimingCallback,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

# Hand calculation for TinyWan on one sample: inner dim 32 (2 heads x 16), ffn 48, 2 layers, text dim 24, freq dim 16,
# latents [4, 2, 4, 4] with patch (1, 2, 2) -> 2*2*2 = 8 image tokens; 5 text tokens. A linear is 2*in*out per token.
WAN_FWD = (
    2 * (1 * 2 * 2) * 4 * 32 * 8  # patch embedding conv, 8 positions
    + 2 * 16 * 32
    + 2 * 32 * 32  # timestep embedder (1 position)
    + 2 * 32 * 192  # time projection to the 6 modulation vectors
    + 2 * 24 * 32 * 5
    + 2 * 32 * 32 * 5  # text embedder on 5 text tokens
    + 2
    * (  # per block
        4 * (2 * 32 * 32 * 8)  # self-attention q, k, v, out
        + 2 * (2 * 32 * 32 * 8)  # cross-attention q and out on image tokens
        + 2 * (2 * 32 * 32 * 5)  # cross-attention k and v on text tokens
        + 2 * (2 * 32 * 48 * 8)  # feed-forward up and down (ffn dim 48)
    )
    + 2 * 32 * 16 * 8  # output projection
    + 2 * (4 * 8 * 8 * 2 * 16 + 4 * 8 * 5 * 2 * 16)  # attention scores and values: self + cross, 2 blocks
)
WAN_TRAIN = 3 * WAN_FWD  # forward + backward, no recompute


def test_wan_hook_matches_the_hand_calculation():
    assert WAN_FWD == 412160
    latents, _, cond = tm.wan_batch(batch_size=2)
    assert tm.tiny_wan().flops_per_sample(latents, cond) == WAN_TRAIN == 1236480


# Hand calculation for the tiny Qwen-Image on one sample: inner dim 32 (2 heads x 16), text dim 24, 2 layers, MLP 128,
# 16 packed image tokens (latents [16, 16]), 6 text tokens; img_mod/txt_mod, timestep embedder and norm_out see one position.
QWEN_FWD = (
    2 * 256 * 32 + 2 * 32 * 32  # timestep embedder (256 sinusoidal features), 1 position
    + 2 * 16 * 32 * 16  # img_in
    + 2 * 24 * 32 * 6  # txt_in
    + 2  # blocks
    * (
        2 * (2 * 32 * 192)  # img_mod and txt_mod
        + 4 * (2 * 32 * 32 * 16)  # image stream attention q, k, v, out
        + 4 * (2 * 32 * 32 * 6)  # text stream attention add_q, add_k, add_v, to_add_out
        + 2 * (2 * 32 * 128 * 16)  # img_mlp up and down
        + 2 * (2 * 32 * 128 * 6)  # txt_mlp up and down
    )
    + 2 * 32 * 64  # norm_out (scale and shift), 1 position
    + 2 * 32 * 16 * 16  # proj_out: 32 -> patch^2 * out_channels = 16
    + 2 * 4 * 22 * 22 * 2 * 16  # joint attention over 16 + 6 tokens, 2 blocks
)  # fmt: skip
# the last block's to_add_out and txt_mlp run forward only (their output is dropped by stock diffusers): 1x, not 3x
QWEN_UNUSED = 2 * 32 * 32 * 6 + 2 * (2 * 32 * 128 * 6)
QWEN_TRAIN = 3 * QWEN_FWD - 2 * QWEN_UNUSED


def test_qwen_hook_matches_the_hand_calculation():
    assert QWEN_FWD == 1318912
    latents, _, cond = tm.qwen_batch(batch_size=2)
    assert tm.tiny_qwen_image().flops_per_sample(latents, cond) == QWEN_TRAIN == 3735552


def test_real_classes_report_flops_and_the_flux_convention_is_the_same():
    """The hook exists on the production classes themselves, not just the fixtures."""
    from primus.backends.diffusion.diffusers.interface import PrimusDiffusionModel
    from primus.backends.diffusion.diffusers.models.qwen_image.model import (
        PrimusQwenImageTransformer,
    )
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    for cls in (PrimusWanTransformer, PrimusQwenImageTransformer):
        assert cls.flops_per_sample is not PrimusDiffusionModel.flops_per_sample
        assert "flops_per_sample" in vars(cls)


def _counter_sdpa_factors():
    """(forward, forward + backward) attention FLOPs that FlopCounterMode itself reports for CPU SDPA, as multiples
    of the 4 * batch * heads * q_len * kv_len * head_dim forward count. torch 2.14 does not see the CPU kernels:
    (0, 0). torch 2.16 does and counts the backward as 2.5x (it models the recompute), so (1.0, 3.5). The test adds
    only what the counter misses, so that the total is always the convention: 1x forward, 2x backward."""
    q = torch.zeros(1, 1, 2, 4, requires_grad=True)
    base = 4 * 1 * 1 * 2 * 2 * 4
    with FlopCounterMode(display=False) as counter:
        torch.nn.functional.scaled_dot_product_attention(q, q, q)
    fwd = counter.get_total_flops() / base
    assert fwd in (0.0, 1.0), f"unexpected FlopCounterMode SDPA forward factor {fwd}"
    with FlopCounterMode(display=False) as counter:
        torch.nn.functional.scaled_dot_product_attention(q, q, q).sum().backward()
    return fwd, counter.get_total_flops() / base


class _SdpaCounter:
    """Counts the attention matmuls of a real forward where FlopCounterMode cannot see the CPU SDPA kernels (torch
    <= 2.14): 4 * batch * heads * q_len * kv_len * head_dim per call, from the q and k shapes the model actually
    passes. Where the counter sees them itself (torch 2.16) it counts the forward attention, so ``flops`` is only used
    for the non-vacuity check and the 2x backward convention.
    """

    def __init__(self, monkeypatch):
        self.flops = 0
        self.counter_factors = _counter_sdpa_factors()
        real = torch.nn.functional.scaled_dot_product_attention

        def counted(query, key, value, *args, **kwargs):
            self.flops += 4 * query.shape[0] * query.shape[1] * query.shape[2] * key.shape[2] * query.shape[3]
            return real(query, key, value, *args, **kwargs)

        monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", counted)


def _needs_grad(latents, t, cond):
    """Inputs that require a gradient, so every layer runs its activation-gradient matmul as the hook assumes (a
    real run skips it for the first layers, whose inputs are data; see ``matmul_flops``)."""
    latents = latents.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    cond = {
        k: (v.clone().requires_grad_(True) if torch.is_tensor(v) and v.is_floating_point() else v)
        for k, v in cond.items()
    }
    return latents, t, cond


def _counted_flops(model, latents, t, cond, monkeypatch, backward):
    """Forward (or forward + backward) FLOPs of a real run: FlopCounterMode for the linear/conv matmuls, the
    attention matmuls from the real q/k shapes. The counter's own SDPA share (probed per torch version) is topped up
    to the convention, 1x forward and 3x forward + backward; everything else is what autograd ran.
    """
    sdpa = _SdpaCounter(monkeypatch)
    if backward:
        latents, t, cond = _needs_grad(latents, t, cond)
    with FlopCounterMode(display=False) as counter:
        if backward:
            model.predict(latents, t, cond).float().pow(2).mean().backward()
        else:
            with torch.no_grad():
                model.predict(latents, t, cond)
    assert sdpa.flops > 0, "the attention hook did not see the forward: the check would pass vacuously"
    seen = sdpa.counter_factors[
        1 if backward else 0
    ]  # attention the counter already included, in forward units
    return counter.get_total_flops() + ((3 if backward else 1) - seen) * sdpa.flops


def _lora(model, rank=2):
    """The model with LoRA on every linear as the engine builds it (frozen base layers, trainable adapters)."""
    pytest.importorskip("peft")
    from primus.backends.diffusion.diffusers.engine import (
        DiffusersEngine,
        EngineConfig,
        LoraConfig,
    )

    eng = DiffusersEngine(model, EngineConfig(lora=LoraConfig(rank=rank)))
    eng.initialize()
    return eng._base_model()


@pytest.mark.parametrize("which", ["wan", "qwen"])
def test_forward_flops_equal_the_torch_flop_counter_exactly(which, monkeypatch):
    """With all weights trainable the training FLOPs are exactly 3x the forward FLOPs of a real CPU forward (both
    count 2*m*n*k per matmul and nothing elementwise), less 2x the forward of Qwen-Image's last-block text stream,
    which has no backward."""
    model, (latents, t, cond) = (
        (tm.tiny_wan(), tm.wan_batch(1)) if which == "wan" else (tm.tiny_qwen_image(), tm.qwen_batch(1))
    )
    unused = QWEN_UNUSED if which == "qwen" else 0
    assert (
        model.flops_per_sample(latents, cond)
        == 3 * _counted_flops(model, latents, t, cond, monkeypatch, False) - 2 * unused
    )


@pytest.mark.parametrize("which", ["wan", "qwen"])
@pytest.mark.parametrize("training", ["full", "lora"])
def test_training_flops_equal_the_torch_flop_counter_forward_plus_backward(which, training, monkeypatch):
    """Full training and LoRA-on-every-linear: the real forward + backward under FlopCounterMode (frozen base
    layers have no weight-gradient matmul, 2x; Qwen-Image's dropped last-block text stream has no backward, 1x).
    """
    model, (latents, t, cond) = (
        (tm.tiny_wan(), tm.wan_batch(1)) if which == "wan" else (tm.tiny_qwen_image(), tm.qwen_batch(1))
    )
    if training == "lora":
        model = _lora(model)
        assert not any(p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)
    counted = _counted_flops(model, latents, t, cond, monkeypatch, True)
    assert model.flops_per_sample(latents, cond) == counted


def _recorded_tokens(model, latents, t, cond):
    """Positions per sample each linear/conv layer actually ran on in a forward (batch 1)."""
    seen, handles = {}, []

    def hook_for(name, mod):
        def hook(_, args, out):
            if isinstance(mod, torch.nn.Linear):
                seen[name] = args[0].numel() // mod.in_features
            else:
                seen[name] = out.numel() // mod.out_channels

        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, (torch.nn.Linear, torch.nn.modules.conv._ConvNd)):
            handles.append(mod.register_forward_hook(hook_for(name, mod)))
    with torch.no_grad():
        model.predict(latents, t, cond)
    for h in handles:
        h.remove()
    return seen


def _wan_i2v():
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    torch.manual_seed(0)
    model = PrimusWanTransformer(**tm.WAN_CONFIG, image_dim=8, added_kv_proj_dim=32)
    latents, t, cond = tm.wan_batch(1)
    # stock diffusers splits the concatenated context at shape[1] - 512: the text context must be 512 tokens
    cond = {
        "encoder_hidden_states": torch.randn(1, 512, tm.WAN_CONFIG["text_dim"]),
        "encoder_hidden_states_image": torch.randn(1, 3, 8),
    }
    return model, (latents, t, cond)


CASES = {
    "wan": lambda: (tm.tiny_wan(), tm.wan_batch(1)),
    "wan-i2v": _wan_i2v,
    "qwen": lambda: (tm.tiny_qwen_image(), tm.qwen_batch(1)),
}


@pytest.mark.parametrize("which", list(CASES))
def test_assigned_token_counts_equal_the_positions_a_real_forward_runs(which):
    """Each layer's rule-assigned position count is compared with what a forward hook measures on that layer, so
    compensating errors (one layer over-, another under-counted) cannot cancel in the total."""
    from primus.backends.diffusion.diffusers.metrics import flops as flops_lib

    model, (latents, t, cond) = CASES[which]()
    rules, default, *_ = model._flops_rules(latents, cond)
    assigned = flops_lib.layer_tokens(model, rules, default)
    recorded = _recorded_tokens(model, latents, t, cond)
    assert set(assigned) == set(recorded), set(assigned) ^ set(recorded)
    wrong = {n: (assigned[n], recorded[n]) for n in assigned if assigned[n] != recorded[n]}
    assert not wrong, wrong
    if which == "wan-i2v":  # the image context really is in play: the three kinds of positions all occur
        assert {
            recorded["blocks.0.attn2.add_k_proj"],
            recorded["blocks.0.attn2.to_k"],
            recorded["blocks.0.attn1.to_q"],
        } == {3, 512, 8}


def test_wan_image_context_is_counted(monkeypatch):
    """An I2V-style Wan (image embedder + add_k/add_v projections, 512-token text): the hook follows the forward."""
    model, (latents, t, cond) = _wan_i2v()
    assert model.flops_per_sample(latents, cond) == 3 * _counted_flops(
        model, latents, t, cond, monkeypatch, False
    )
    plain = {k: v for k, v in cond.items() if k != "encoder_hidden_states_image"}
    assert model.flops_per_sample(latents, cond) > model.flops_per_sample(latents, plain)


def test_lora_adapters_follow_the_layer_they_wrap():
    """peft wraps ``to_k`` as ``to_k.base_layer`` + ``to_k.lora_A/B``: all of them get the text-token count, and
    the wrapped model reports the same positions as a forward measures (FSDP/AC/compile wrappers are stripped).
    """
    from primus.backends.diffusion.diffusers.metrics import flops as flops_lib

    model = _lora(tm.tiny_wan())
    latents, t, cond = tm.wan_batch(1)
    rules, default, *_ = model._flops_rules(latents, cond)
    assigned = flops_lib.layer_tokens(model, rules, default)
    cross = {n: v for n, v in assigned.items() if n.startswith("blocks.0.attn2.to_k.")}
    assert set(cross) == {
        "blocks.0.attn2.to_k.base_layer",
        "blocks.0.attn2.to_k.lora_A.default",
        "blocks.0.attn2.to_k.lora_B.default",
    }
    assert set(cross.values()) == {5}  # text tokens, not the 8 image tokens
    assert _recorded_tokens(model, latents, t, cond) == assigned
    assert (
        flops_lib._clean("_orig_mod.blocks.0._checkpoint_wrapped_module.attn1.to_q.base_layer")
        == "blocks.0.attn1.to_q"
    )


@pytest.mark.parametrize("which", ["wan", "qwen"])
def test_lora_everywhere_costs_less_than_full_training(which):
    """Every base weight frozen: 2x instead of 3x on the base linears; the adapters add rank-sized trainable layers."""
    model, (latents, _, cond) = CASES[which]()
    full = model.flops_per_sample(latents, cond)
    lora = _lora(model, rank=1).flops_per_sample(latents, cond)
    assert lora < full


def test_batch_size_does_not_change_per_sample_flops():
    m = tm.tiny_wan()
    a = m.flops_per_sample(*[tm.wan_batch(1)[i] for i in (0, 2)])
    b = m.flops_per_sample(*[tm.wan_batch(4)[i] for i in (0, 2)])
    assert a == b


def test_activation_checkpoint_wrapping_does_not_add_flops():
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper,
    )

    latents, _, cond = tm.wan_batch(1)
    plain = tm.tiny_wan()
    wrapped = tm.tiny_wan()
    for i, blk in enumerate(wrapped.blocks):
        wrapped.blocks[i] = checkpoint_wrapper(blk)
    assert wrapped.flops_per_sample(latents, cond) == plain.flops_per_sample(latents, cond)


def test_default_hook_is_none():
    class M(PrimusDiffusionModel):
        pass

    assert M().flops_per_sample(torch.zeros(1), {}) is None


def test_generic_counters():
    assert F.attention_flops(8, 8, 2, 16) == 4 * 8 * 8 * 2 * 16
    lin = nn.Linear(4, 6)
    assert F.layer_flops(lin, 10) == 2 * 4 * 6 * 10
    assert F.layer_flops(nn.Conv2d(3, 5, (2, 2)), 7) == 2 * 4 * 3 * 5 * 7
    assert F.layer_flops(nn.Conv2d(4, 4, 1, groups=2), 1) == 2 * 1 * 2 * 4
    net = nn.Sequential(nn.Linear(4, 6), nn.Linear(6, 2))
    assert F.matmul_flops(net, [("0", 3)], default_tokens=5) == 2 * 4 * 6 * 3 + 2 * 6 * 2 * 5
    assert F.training_flops(10) == 30


def test_peak_table():
    assert F.device_peak_tflops("gfx942:sramecc+:xnack-") == 1307.4
    assert F.device_peak_tflops("gfx950", "fp8") == 5033.2
    assert F.device_peak_tflops("gfx950", "fp4") == 10066.4
    assert F.device_peak_tflops("gfx950") == 2516.6
    assert F.device_peak_tflops("gfx942", "fp4") is None
    assert F.device_peak_tflops("gfx90a") is None and F.device_peak_tflops(None) is None
    assert F.mfu(250.0, 1000.0) == 0.25 and F.mfu(1.0, None) is None


class _Engine:
    def __init__(self, model, dp=1):
        self.model, self.dp = model, dp

    def _base_model(self):
        return self.model

    def get_data_parallel_size(self):
        return self.dp


class _Loop:
    def __init__(self, model, grad_accum=1, dp=1):
        self.engine = _Engine(model, dp)
        self.grad_accum = grad_accum
        latents, _, cond = tm.wan_batch(batch_size=2)
        self.last_batch = {"latents": latents, "conditioning": cond}
        self.step_batches = [self.last_batch] * grad_accum


def test_throughput_metrics_match_a_hand_calculation():
    cb = ThroughputCallback(peak_tflops=0.5)  # a made-up peak so the numbers are not tiny
    loop = _Loop(tm.tiny_wan(), grad_accum=3)
    out = cb.compute(loop, dt=2.0)
    samples = 2 * 3  # batch 2 x accumulation 3 x dp 1
    assert out["step_time_s"] == 2.0
    assert out["samples_per_s"] == samples / 2.0
    tflops = WAN_TRAIN * samples / 2.0 / 1e12
    assert out["tflops_per_gpu"] == pytest.approx(tflops)
    assert out["mfu"] == pytest.approx(tflops / 0.5)


def test_a_dpo_batch_counts_three_times_the_per_sample_flops():
    """Policy fwd+bwd on both sides plus the reference forward on both: 3x the hook's per-sample count (an estimate)."""
    cb = ThroughputCallback(peak_tflops=1.0)
    plain = cb.compute(_Loop(tm.tiny_wan()), dt=1.0)["tflops_per_gpu"]
    loop = _Loop(tm.tiny_wan())
    loop.last_batch["rejected_latents"] = loop.last_batch["latents"]
    loop.step_batches = [loop.last_batch]
    dpo = cb.compute(loop, dt=1.0)["tflops_per_gpu"]
    assert dpo == pytest.approx(3.0 * plain) and ThroughputCallback.DPO_PAIR_FACTOR == 3.0


def test_run_summary_counts_the_dpo_pair_factor_like_the_throughput_figure():
    """A DPO batch: run_summary.json holds the hook's count times the pair factor, as the logged TFLOPs do."""
    throughput = ThroughputCallback(peak_tflops=1.0)
    summary = RunSummaryCallback(StepTimingCallback(), throughput=throughput, git=lambda: {})
    loop = _Loop(tm.tiny_wan())
    assert summary.build(loop)["flops_per_sample"] == WAN_TRAIN
    loop.last_batch["rejected_latents"] = loop.last_batch["latents"]
    loop.step_batches = [loop.last_batch]
    recorded = summary.build(loop)["flops_per_sample"]
    assert recorded == pytest.approx(ThroughputCallback.DPO_PAIR_FACTOR * WAN_TRAIN)
    logged = throughput.compute(loop, dt=1.0)["tflops_per_gpu"]
    assert logged == pytest.approx(recorded * 2 / 1e12)  # the batch holds 2 samples, one GPU, dt 1 s


def test_per_gpu_tflops_and_mfu_divide_by_the_tensor_parallel_degree_like_cp():
    """TP peers read the same sample (dp excludes tp) and each does 1/tp of the model's FLOPs: the per-GPU figure is
    the job's model FLOPs over the world size, so dp 2 x tp 2 on 4 GPUs reads half of dp 2 on 2 GPUs. The FLOPs
    hook keeps the full head count (the numerator is the model's, not one rank's)."""
    from primus.backends.diffusion.diffusers.distributed.mesh import resolve_dims

    def run(world, **kw):
        dims = resolve_dims(world, **kw)
        cb = ThroughputCallback(peak_tflops=1.0)
        cb.world_and_dp = staticmethod(lambda trainer: (dims.world_size, dims.dp_size))
        return cb.compute(_Loop(tm.tiny_wan()), dt=1.0)

    dp_only, with_tp, with_cp = run(2), run(4, tp=2), run(4, cp=2)
    assert dp_only["tflops_per_gpu"] == pytest.approx(WAN_TRAIN * 2 * 2 / 2 / 1e12)  # batch 2, dp 2, world 2
    assert with_tp["tflops_per_gpu"] == pytest.approx(dp_only["tflops_per_gpu"] / 2)
    assert with_tp["mfu"] == pytest.approx(dp_only["mfu"] / 2)
    assert with_tp["samples_per_s"] == dp_only["samples_per_s"]  # the TP peers share their samples
    assert with_cp["tflops_per_gpu"] == pytest.approx(with_tp["tflops_per_gpu"])  # tp and cp divide alike


def test_the_flops_cache_stays_bounded_when_every_batch_has_a_new_packing():
    """Packed text puts the prompt lengths into the conditioning, so each step can be a new cache key. The cache keeps
    the last ``CACHE_ENTRIES`` shapes, and every count is the one the hook gives."""

    class Hook:
        calls = 0

        def flops_per_sample(self, latents, conditioning):
            Hook.calls += 1
            return float(sum(conditioning["text_packing"]) * latents.shape[1])

    class Loop:
        def __init__(self):
            self.engine = _Engine(Hook())

    def batch(lengths):
        return {"latents": torch.zeros(1, 4), "conditioning": {"text_packing": tuple(lengths)}}

    cb = ThroughputCallback()
    loop, limit = Loop(), ThroughputCallback.CACHE_ENTRIES
    lengths = [(n, 7 + n % 5, 3) for n in range(limit * 4)]  # four cache sizes of distinct packings
    for lens in lengths:
        assert cb._batch_flops(loop, batch(lens)) == float(sum(lens) * 4)  # what the hook gives, uncached
        assert len(cb._cache) <= limit
    assert len(cb._cache) == limit and Hook.calls == len(lengths)
    cb._batch_flops(loop, batch(lengths[-1]))  # the most recent packing is still cached
    assert Hook.calls == len(lengths)
    assert cb._batch_flops(loop, batch(lengths[0])) == float(
        sum(lengths[0]) * 4
    )  # dropped: counted again, same value
    assert Hook.calls == len(lengths) + 1


def test_a_flops_cache_hit_refreshes_the_entry_so_the_least_recently_used_one_is_dropped():
    """The cache drops the least recently used shape, not the oldest one inserted: a shape that is read again stays."""

    class Hook:
        calls = 0

        def flops_per_sample(self, latents, conditioning):
            Hook.calls += 1
            return float(sum(conditioning["text_packing"]))

    class Loop:
        engine = _Engine(Hook())

    def count(n):
        return ThroughputCallback._batch_flops(
            cb, Loop, {"latents": torch.zeros(1, 4), "conditioning": {"text_packing": (n, 1)}}
        )

    cb = ThroughputCallback()
    limit = ThroughputCallback.CACHE_ENTRIES
    for n in range(limit):  # the cache is full, entry 0 is the oldest
        count(n)
    assert Hook.calls == limit
    count(0)  # a hit: entry 0 is now the most recently used, entry 1 the least
    count(limit)  # a new shape: one entry has to go
    assert Hook.calls == limit + 1
    count(0)  # still cached
    assert Hook.calls == limit + 1
    assert count(1) == 2.0  # dropped, so the hook runs again, with the same value
    assert Hook.calls == limit + 2


def test_throughput_divides_by_world_size_with_data_parallel():
    cb = ThroughputCallback(peak_tflops=1.0)
    cb.world_and_dp = staticmethod(lambda trainer: (4, 2))  # 4 GPUs: dp 2 x cp 2
    out = cb.compute(_Loop(tm.tiny_wan()), dt=1.0)
    assert out["samples_per_s"] == 2 * 2  # dp 2 ranks read different samples; cp ranks share them
    assert out["tflops_per_gpu"] == pytest.approx(WAN_TRAIN * 4 / 4 / 1e12)


def test_no_flops_hook_reports_samples_only_and_no_peak_reports_no_mfu():
    class Plain(PrimusDiffusionModel):
        pass

    out = ThroughputCallback().compute(_Loop(Plain()), dt=1.0)
    assert set(out) == {"step_time_s", "samples_per_s"}
    out = ThroughputCallback(peak_tflops=None).compute(_Loop(tm.tiny_wan()), dt=1.0)  # CPU: no peak
    assert "tflops_per_gpu" in out and "mfu" not in out


def test_frozen_layers_have_no_weight_gradient_matmul():
    latents, _, cond = tm.wan_batch(1)
    m = tm.tiny_wan()
    all_trainable = m.flops_per_sample(latents, cond)
    for p in m.blocks.parameters():
        p.requires_grad_(False)  # like the base layers under LoRA
    block_fwd = F.matmul_flops(m.blocks, [("*attn2.to_k", 5), ("*attn2.to_v", 5)], default_tokens=8)
    assert m.flops_per_sample(latents, cond) == all_trainable - block_fwd  # 3x -> 2x on the blocks' layers


def test_peak_dtype_follows_the_precision_option():
    assert F.precision_peak_dtype("mxfp8") == "fp8" and F.precision_peak_dtype("fp8") == "fp8"
    assert F.precision_peak_dtype("mxfp4") == "fp4" and F.precision_peak_dtype(None) == "bf16"
    assert F.precision_peak_dtype("bf16") == "bf16"
    assert F.precision_peak_dtype("mxfp6") == "fp6"


def test_peak_is_chosen_from_precision_unless_overridden(fresh_options, monkeypatch):
    monkeypatch.setattr(F, "current_device_arch", lambda: "gfx950:sramecc+")
    logs = []
    options.load({"primus_diffusion_precision": {"linear": "mxfp8"}})
    cb = ThroughputCallback.from_options(log=logs.append)
    cb.on_train_begin(None)
    assert cb.peak_tflops == 5033.2 and any("MI355X" in m for m in logs)
    options.load({"primus_diffusion_precision": {"linear": "mxfp8"}, SECTION: {"peak_dtype": "bf16"}})
    cb = ThroughputCallback.from_options(log=logs.append)
    cb.on_train_begin(None)
    assert cb.peak_tflops == 2516.6  # explicit peak_dtype wins
    options.load({SECTION: {"peak_tflops": 999}})
    cb = ThroughputCallback.from_options(log=logs.append)
    cb.on_train_begin(None)
    assert cb.peak_tflops == 999 and any("peak_tflops option" in m for m in logs)


def test_failing_hook_or_engine_without_base_model_does_not_crash():
    class Boom(tm.TinyWan):
        def flops_per_sample(self, latents, conditioning):
            raise RuntimeError("bad shapes")

    cb = ThroughputCallback(peak_tflops=1.0)
    out = cb.compute(_Loop(Boom(**tm.WAN_CONFIG)), 1.0)
    assert "samples_per_s" in out and "tflops_per_gpu" not in out
    loop = _Loop(tm.tiny_wan())
    loop.engine = object()  # no _base_model
    out = ThroughputCallback(peak_tflops=1.0).compute(loop, 1.0)
    assert "samples_per_s" in out and "tflops_per_gpu" not in out
    metrics = {}
    cb2 = ThroughputCallback()
    cb2.on_step_end(object(), 1, metrics)  # not even a loop: logged once, never raised
    assert cb2.enabled is False


def test_every_micro_batch_is_counted_with_its_own_shape():
    cb = ThroughputCallback(peak_tflops=1.0)
    m = tm.tiny_wan()
    loop = _Loop(m)
    small = {"latents": tm.wan_batch(1)[0], "conditioning": tm.wan_batch(1)[2]}
    loop.step_batches = [loop.last_batch, small]  # batch sizes 2 and 1
    out = cb.compute(loop, dt=1.0)
    assert out["samples_per_s"] == 3
    assert out["tflops_per_gpu"] == pytest.approx(WAN_TRAIN * 3 / 1e12)


def test_flops_are_computed_once_per_shape():
    calls = []

    class Counting(tm.TinyWan):
        def flops_per_sample(self, latents, conditioning):
            calls.append(1)
            return 1.0

    cb = ThroughputCallback()
    loop = _Loop(Counting(**tm.WAN_CONFIG))
    for _ in range(3):
        cb.compute(loop, 1.0)
    assert len(calls) == 1


# ------------------------------------------------------------------ MLflow
class _FakeMlflow:
    def __init__(self):
        self.calls = []
        self._run = None

    def set_tracking_uri(self, u):
        self.calls.append(("uri", u))

    def set_experiment(self, e):
        self.calls.append(("experiment", e))

    def active_run(self):
        return self._run

    def start_run(self, run_name=None):
        self._run = object()
        self.calls.append(("start", run_name))

    def log_params(self, p):
        self.calls.append(("params", p))

    def log_metrics(self, m, step):
        self.calls.append(("metrics", dict(m), step))

    def log_param(self, k, v):
        self.calls.append(("param", k, v))

    def end_run(self, status="FINISHED"):
        self.calls.append(("end",) if status == "FINISHED" else ("end", status))


class _TrainerStub:
    steps, grad_accum, save_steps, output_dir, last_checkpoint = 5, 1, 2, "/o", "/o/step_5"


def test_mlflow_logs_params_metrics_and_final_checkpoint(fresh_options):
    options.load({SECTION: {"mlflow": True, "mlflow_experiment": "exp", "mlflow_run_name": "r1"}})
    fake = _FakeMlflow()
    cb = MLflowCallback(mlflow_module=fake)
    cb.on_train_begin(_TrainerStub())
    cb.on_step_end(_TrainerStub(), 1, {"loss": 0.5, "grad_norm": float("nan"), "mfu": 0.3})
    cb.on_train_end(_TrainerStub())
    kinds = [c[0] for c in fake.calls]
    assert kinds == ["experiment", "start", "params", "metrics", "param", "end"]
    params = fake.calls[2][1]
    assert params["steps"] == 5 and params[SECTION + ".mlflow_experiment"] == "exp"
    assert fake.calls[3][1] == {"loss": 0.5, "mfu": 0.3}  # non-finite values are not logged
    assert fake.calls[4] == ("param", "final_checkpoint", "/o/step_5")


def test_mlflow_is_a_noop_when_off_or_missing_or_not_rank0(fresh_options, monkeypatch):
    fake = _FakeMlflow()
    cb = MLflowCallback(mlflow_module=fake)  # option off (default)
    cb.on_train_begin(_TrainerStub())
    cb.on_step_end(_TrainerStub(), 1, {"loss": 1.0})
    cb.on_train_end(_TrainerStub())
    assert fake.calls == [] and not cb.active

    options.load({SECTION: {"mlflow": True}})
    import primus.backends.diffusion.diffusers.metrics.mlflow_logger as ml

    monkeypatch.setattr(ml, "_import_mlflow", lambda: None)  # package absent
    cb2 = MLflowCallback()
    cb2.on_train_begin(_TrainerStub())
    cb2.on_step_end(_TrainerStub(), 1, {"loss": 1.0})
    cb2.on_train_end(_TrainerStub())
    assert not cb2.active

    monkeypatch.setattr(ml, "_rank", lambda: 1)
    cb3 = MLflowCallback(mlflow_module=fake)
    cb3.on_train_begin(_TrainerStub())
    assert not cb3.active and fake.calls == []


def test_mlflow_server_error_does_not_raise(fresh_options):
    class Broken(_FakeMlflow):
        def log_metrics(self, m, step):
            raise ConnectionError("tracking server down")

    options.load({SECTION: {"mlflow": True}})
    cb = MLflowCallback(mlflow_module=Broken())
    cb.on_train_begin(_TrainerStub())
    cb.on_step_end(_TrainerStub(), 1, {"loss": 1.0})  # logged, not raised
    cb.on_train_end(_TrainerStub())


def test_mlflow_interval_and_async_logging_and_abort(fresh_options):
    options.load({SECTION: {"mlflow": True, "mlflow_log_interval": 2}})

    class Async(_FakeMlflow):
        def log_metrics(self, m, step, synchronous=True):
            self.calls.append(("metrics", step, synchronous))

    fake = Async()
    cb = MLflowCallback(mlflow_module=fake)
    cb.on_train_begin(_TrainerStub())
    for step in range(1, 5):
        cb.on_step_end(_TrainerStub(), step, {"loss": 1.0})
    assert [c for c in fake.calls if c[0] == "metrics"] == [("metrics", 2, False), ("metrics", 4, False)]
    cb.on_train_abort(_TrainerStub())
    assert fake.calls[-1] == ("end",) or fake.calls[-1] == ("end", "FAILED")
    assert not cb.active


def test_metrics_options_are_declared(fresh_options):
    options.load({SECTION: {"throughput": True, "peak_tflops": 100, "mlflow": False}})
    assert options.undeclared() == []
