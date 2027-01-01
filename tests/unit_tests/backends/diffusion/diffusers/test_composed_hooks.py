###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc.
#
# See LICENSE for license information.
###############################################################################

"""The whole model-build hook chain together: attention 100 < quantization 200 < LoRA 250 < CP 260 <
activation checkpointing 300 < FSDP 400, with a save/resume of the checkpoint.

What runs here (CPU, 2 gloo ranks): quantization swap (a fake linear stands in for Primus-Turbo), LoRA over the
swapped linears, activation checkpointing, FSDP2, checkpoint save + resume into a rebuilt chain.
What is only ordering and config validation on CPU: the attention hook (it runs on every build and, on CPU, leaves
sdpa in place and records it; the Turbo backends need CUDA and Primus-Turbo) and context parallelism (Ulysses needs
the Turbo attention backend). Both run for real in the GPU test
(tests/integration_tests/backends/diffusion/diffusers/distributed/test_composed_gpu.py).
"""

import ast
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
# requires-diffusers: collected only when diffusers imports (see conftest.py)
pytest.importorskip("peft")

import torch.multiprocessing as mp  # noqa: E402

from primus.backends.diffusion.diffusers import components, registry  # noqa: E402
from primus.backends.diffusion.diffusers.protocols import extension_points  # noqa: E402
from tests.unit_tests.backends.diffusion.diffusers.distributed import (  # noqa: E402
    composed_worker,
)
from tests.unit_tests.backends.diffusion.diffusers.fixtures import (  # noqa: E402
    tiny_models as tm,
)

ROOT = Path(__file__).resolve().parents[5]


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_hook_orders_and_discovery(fresh_options):
    # discovery: quantization registers itself like the other packages (nothing in the trainer names it)
    assert {"attention", "quantization", "distributed"} <= set(components.load_all())

    from primus.backends.diffusion.diffusers.attention.cp import CP_HOOK_ORDER
    from primus.backends.diffusion.diffusers.attention.turbo import ATTENTION_HOOK_ORDER
    from primus.backends.diffusion.diffusers.compile.hook import (
        COMPILE_HOOK_ORDER,
        COMPILE_PREPARE_HOOK_ORDER,
    )
    from primus.backends.diffusion.diffusers.distributed.fsdp import (
        AC_HOOK_ORDER,
        FSDP_HOOK_ORDER,
    )
    from primus.backends.diffusion.diffusers.distributed.mx6_prequant_gather import (
        COPY_OUT_HOOK_ORDER,
        PREQUANT_HOOK_ORDER,
    )
    from primus.backends.diffusion.diffusers.distributed.tp import TP_HOOK_ORDER
    from primus.backends.diffusion.diffusers.engine.engine import LORA_ORDER
    from primus.backends.diffusion.diffusers.quantization.hook import (
        QUANTIZATION_HOOK_ORDER,
    )

    chain = [
        ATTENTION_HOOK_ORDER,
        150,  # projection fusion (fused_qkv)
        QUANTIZATION_HOOK_ORDER,
        LORA_ORDER,  # applied by the engine between the <= 249 and >= 251 halves
        CP_HOOK_ORDER,
        TP_HOOK_ORDER,  # after CP, before the AC wrapper and FSDP: FSDP2 shards parameters that are already TP DTensors
        COMPILE_PREPARE_HOOK_ORDER,
        AC_HOOK_ORDER,
        PREQUANT_HOOK_ORDER,  # the pre-quantized FSDP2 all-gather wraps the weights FSDP is about to shard
        FSDP_HOOK_ORDER,
        COPY_OUT_HOOK_ORDER,  # the one-pass copy-out goes onto the param groups FSDP just made
    ]

    chain.append(COMPILE_HOOK_ORDER)  # compile runs after FSDP wrapping
    assert chain == [100, 150, 200, 250, 260, 270, 290, 300, 350, 400, 450, 500] and chain == sorted(chain)
    # the registered hooks, strictly, in a fresh interpreter (other tests in this process swap the registry's contents)
    code = (
        "from primus.backends.diffusion.diffusers import components\n"
        "from primus.backends.diffusion.diffusers.protocols import extension_points as e\n"
        "components.load_all()\n"
        "print([(h.name, h.order) for h in e.model_build_hooks])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT)
    assert ast.literal_eval(out.stdout.strip().splitlines()[-1]) == [
        ("attention", 100),
        ("varlen", 110),
        ("projection_fusion", 150),
        ("quantization", 200),
        ("context_parallel", 260),
        ("tensor_parallel", 270),
        (
            "token_choice_layer_swap",
            271,
        ),  # first of the MoE hooks: the swapped layers are what 272-275 act on
        ("expert_choice_bmm_ep1", 272),
        ("token_choice_expert_backend", 273),
        ("moe_router_fp32", 274),
        ("expert_parallel", 275),
        ("compile_prepare", 290),
        ("activation_checkpointing", 300),
        ("pipeline_parallel", 350),
        ("pipeline_slice", 350),
        ("mxfp6_prequant_gather", 350),
        ("expert_parallel_fsdp", 390),
        ("fsdp", 400),
        ("pipeline_slice_fsdp", 400),  # registered between the FSDP and DDP hooks (distributed/register.py)
        ("ddp", 400),
        ("zero1_flat", 400),
        ("mxfp6_a6w4_copy_out", 450),
        # a meta-built stage is allocated and filled last: after the pipeline trim and the FSDP / DDP wrapping (4xx) that run on the meta
        # model, before compile (500), which wants real parameters
        ("meta_materialize", 450),
        ("compile", 500),
    ]


def test_a_hook_cannot_take_the_lora_slot():
    from primus.backends.diffusion.diffusers.protocols import ExtensionPoints

    class H:
        name, order = "x", 250

        def applies(self, model, config):
            return False

        def apply(self, model, config):
            return model

    with pytest.raises(ValueError, match="LoRA slot"):
        ExtensionPoints().add_model_build_hook(H())


def test_capability_requests_are_merged_from_every_hook(fresh_options):
    from primus.backends.diffusion.diffusers.attention.turbo import AttentionBuildHook
    from primus.backends.diffusion.diffusers.protocols import ExtensionPoints
    from primus.backends.diffusion.diffusers.quantization.hook import (
        QuantizationBuildHook,
    )

    class Plain:  # a hook without the optional method
        name, order = "plain", 150

        def applies(self, model, config):
            return False

        def apply(self, model, config):
            return model

    ext = ExtensionPoints()
    for hook in (AttentionBuildHook(), QuantizationBuildHook(), Plain()):
        ext.add_model_build_hook(hook)
    components.load_all()
    assert ext.capability_requests(None) == {
        "fp8": False,
        "mx": False,
        "mxfp8": False,
        "mxfp6": False,
        "mxfp4": False,
    }
    fresh_options.load({"primus_diffusion_attention": {"backend": "fp8"}})
    assert ext.capability_requests(None) == {
        "fp8": True,
        "mx": False,
        "mxfp8": False,
        "mxfp6": False,
        "mxfp4": False,
    }
    fresh_options.load({"primus_diffusion_precision": {"linear": "mxfp8"}})
    assert ext.capability_requests(None) == {
        "fp8": False,
        "mx": True,
        "mxfp8": True,
        "mxfp6": False,
        "mxfp4": False,
    }
    fresh_options.load(
        {
            "primus_diffusion_attention": {"backend": "fp8"},
            "primus_diffusion_precision": {"linear": "mxfp4", "mxfp4_sensitive_layers": True},
        }
    )
    assert ext.capability_requests(None) == {
        "fp8": True,
        "mx": True,
        "mxfp8": False,
        "mxfp6": False,
        "mxfp4": True,
    }  # band in tw_fp8 runs FP8 kernels
    fresh_options.load(
        {"primus_diffusion_precision": {"linear": "mxfp4", "mxfp4_sensitive_layers": True,
                                        "mxfp4_sensitive_precision": "bf16"}}
    )  # fmt: skip
    assert ext.capability_requests(None) == {
        "fp8": False,
        "mx": True,
        "mxfp8": False,
        "mxfp6": False,
        "mxfp4": True,
    }


def test_precision_state_is_recorded_and_a_changed_mode_warns_on_resume(fresh_options, caplog):
    import logging

    components.load_all()
    provider = extension_points.state_providers["precision"]
    fresh_options.load({"primus_diffusion_precision": {"linear": "fp8"}})
    saved = provider.state_dict()
    assert saved["linear"] == "fp8"
    with caplog.at_level(logging.WARNING):
        provider.load_state_dict(saved)
    assert not caplog.records
    fresh_options.load({"primus_diffusion_precision": {"linear": "mxfp8"}})
    with caplog.at_level(logging.WARNING):
        provider.load_state_dict(saved)
    assert any("different precision" in r.message for r in caplog.records)


def test_precision_section_validates_and_requests_reach_the_capability_check(fresh_options):
    components.load_all()
    fresh_options.load({"primus_diffusion_precision": {"linear": "mxfp4"}})
    fresh_options.validate()
    fresh_options.load({"primus_diffusion_precision": {"linaer": "fp8"}})
    with pytest.raises(Exception, match="linaer"):
        fresh_options.validate()

    from primus.backends.diffusion.diffusers.quantization.precision import Precision

    def requests(linear):
        fresh_options.load({"primus_diffusion_precision": {"linear": linear}})
        return Precision.from_options().capability_requests()

    assert requests("bf16") == {"fp8": False, "mx": False, "mxfp8": False, "mxfp6": False, "mxfp4": False}
    assert requests("fp8") == {"fp8": True, "mx": False, "mxfp8": False, "mxfp6": False, "mxfp4": False}
    assert requests("mxfp8") == {"fp8": False, "mx": True, "mxfp8": True, "mxfp6": False, "mxfp4": False}
    assert requests("mxfp4") == {"fp8": False, "mx": True, "mxfp8": False, "mxfp6": False, "mxfp4": True}

    from primus.backends.diffusion.diffusers.models.flux.model import (
        PrimusFluxTransformer,
    )
    from primus.backends.diffusion.diffusers.models.qwen_image.model import (
        PrimusQwenImageTransformer,
    )
    from primus.backends.diffusion.diffusers.models.wan.model import (
        PrimusWanTransformer,
    )

    for linear in ("fp8", "mxfp8", "mxfp4"):  # Flux declares fp8 and mx
        registry.validate_requests(PrimusFluxTransformer, requests(linear))
    registry.validate_requests(PrimusFluxTransformer, {"cp": 2, **requests("fp8")})  # and cp
    with pytest.raises(registry.RegistryError):  # but not what it has not tested
        registry.validate_requests(PrimusFluxTransformer, {"ep": 2, **requests("fp8")})
    registry.validate_requests(PrimusWanTransformer, {"cp": 2, "lora": True, **requests("mxfp4")})
    registry.validate_requests(PrimusWanTransformer, requests("fp8"))
    registry.validate_requests(PrimusQwenImageTransformer, requests("fp8"))
    with pytest.raises(registry.RegistryError):  # Qwen-Image declares fp8 but not mx
        registry.validate_requests(PrimusQwenImageTransformer, requests("mxfp4"))


def test_trainer_setup_rejects_a_precision_the_model_does_not_declare(tmp_path, registered_tiny_models):
    from primus.backends.diffusion.diffusers.args import DiffusersArgBuilder
    from primus.backends.diffusion.diffusers.trainer import DiffusersTrainer

    tm.tiny_qwen_image().save_pretrained(tmp_path / "model")
    b = DiffusersArgBuilder()
    b.update(
        {
            "model": {
                "name": "tiny-qwen-image",
                "impl": "diffusers",
                "config": {"load_from_pretrained_path": str(tmp_path / "model")},
            },
            "training": {"steps": 1, "output_dir": str(tmp_path / "out")},
            "data": {"source": "none"},
            "primus_diffusion_precision": {"linear": "mxfp4"},
        }
    )
    trainer = DiffusersTrainer.__new__(DiffusersTrainer)  # skip the Primus runtime constructor
    trainer.backend_args, trainer.loop, trainer.engine = b.finalize(), None, None
    with pytest.raises(registry.RegistryError, match="mx"):
        trainer.setup()


def test_quantization_lora_checkpointing_fsdp_chain_with_checkpoint_resume():
    world = 2
    with tempfile.TemporaryDirectory() as d:
        mp.spawn(composed_worker.run, args=(world, _free_port(), d), nprocs=world, join=True)
