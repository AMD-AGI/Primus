###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""EP4 parity test: Kimi K3 ``KimiK3MegaMoE`` vs ``StableLatentMoE`` at Kimi K3.1 Pro shapes.

Same structure as ``tests/unit_tests/megatron/moe/test_mega_moe.py``: both layers are built on every rank,
the reference's weights are copied into the MegaMoE layer, and num_ga gradient-accumulation micro-batches
run forward + backward on both without zeroing grads. The reference runs the routed experts as a
SequentialMLP with eager situ, so it shares no kernel with the fused op.
"""

import os
from copy import copy
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip(
    "megatron.core.transformer.module",
    reason="megatron.core is not importable in this environment",
)

import torch.distributed as dist  # noqa: E402
from megatron.core import parallel_state  # noqa: E402
from megatron.core.extensions.transformer_engine import TENorm  # noqa: E402
from megatron.core.process_groups_config import ProcessGroupCollection  # noqa: E402
from megatron.core.tensor_parallel.layers import (  # noqa: E402
    ColumnParallelLinear,
    RowParallelLinear,
)
from megatron.core.transformer.mlp import MLPSubmodules  # noqa: E402
from megatron.core.transformer.moe.experts import SequentialMLP  # noqa: E402
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP  # noqa: E402
from megatron.core.transformer.spec_utils import ModuleSpec  # noqa: E402
from megatron.core.transformer.transformer_config import TransformerConfig  # noqa: E402
from megatron.training.global_vars import set_args  # noqa: E402
from megatron.training.initialize import _set_random_seed  # noqa: E402
from torch.testing._internal.common_distributed import (  # noqa: E402
    MultiProcessTestCase,
    skip_if_lt_x_gpu,
)
from torch.testing._internal.common_utils import (  # noqa: E402
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)

from primus.core.utils.gpu_arch import is_gfx1250  # noqa: E402

if not torch.cuda.is_available() or not is_gfx1250():
    pytest.skip("Kimi K3 MegaMoE (situ) is gfx1250 only", allow_module_level=True)

from primus_turbo.flydsl.mega.gfx1250 import symm_buffer

from primus.backends.megatron.core.extensions.mega_moe import GLUActivation

if not hasattr(GLUActivation, "situ"):
    pytest.skip("this Primus-Turbo's MegaMoE does not compute situ", allow_module_level=True)

from primus.backends.megatron.core.transformer.kimi_k3.moe.k3_mega_moe import (
    KimiK3MegaMoE,
)
from primus.backends.megatron.core.transformer.kimi_k3.moe.k3_stable_latent_moe import (
    StableLatentMoE,
    StableLatentMoESubmodules,
)
from primus.backends.megatron.core.transformer.kimi_k3.situ_activation import (
    SituActivation,
)

# Kimi K3.1 Pro (primus/configs/models/megatron/kimi_k3.yaml, kimi_k3_base.yaml)
HIDDEN, LATENT, FFN, SHARED_FFN, EXPERTS, TOPK = 7168, 3584, 3072, 6144, 896, 16
# the token count of the recipe's micro-batch (MBS 2 x seq 4096) per rank, as one sequence at batch 1
SEQ, BATCH = 8192, 1
COS_FLOOR, REL_CEIL = 0.99, 2e-2


def _create_args():
    return SimpleNamespace(
        enable_primus_turbo=True,
        use_turbo_mega_moe=True,
        turbo_mega_moe_precision="bf16",
        disable_primus_topk_router=False,
        sequence_parallel=False,
        context_parallel_size=1,
        micro_batch_size=1,
        moe_router_force_load_balancing=False,
        moe_use_legacy_grouped_gemm=False,
        use_turbo_grouped_gemm=False,
        moe_use_fused_router_with_aux_score=False,
        router_logit_softcapping=None,
    )


def _build_config(ep_size):
    config = TransformerConfig(
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=8,
        tensor_model_parallel_size=1,
        expert_model_parallel_size=ep_size,
        pipeline_model_parallel_size=1,
        num_moe_experts=EXPERTS,
        moe_ffn_hidden_size=FFN,
        moe_router_topk=TOPK,
        moe_router_score_function="sigmoid",
        moe_router_pre_softmax=False,
        moe_router_topk_scaling_factor=1.0,
        moe_router_enable_expert_bias=True,
        # aux loss off: keeps every weight's grad a clean fwd/bwd parity check
        moe_router_load_balancing_type="aux_loss",
        moe_aux_loss_coeff=0.0,
        moe_shared_expert_intermediate_size=SHARED_FFN,
        moe_shared_expert_overlap=False,
        moe_token_dispatcher_type="alltoall",
        # fp64 as in test_mega_moe.py: fp32 router hits a broken TE general_gemm(workspace=) path
        moe_router_dtype="fp64",
        moe_grouped_gemm=False,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        add_bias_linear=False,
        bias_activation_fusion=False,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        use_cpu_initialization=False,
        params_dtype=torch.bfloat16,
        bf16=True,
    )
    # KimiK3TransformerConfig's fields
    config.routed_expert_hidden_size = LATENT
    config.latent_moe_use_norm = True
    config.activation_situ_beta = 4.0
    config.activation_situ_linear_beta = 25.0
    config.use_te_activation_func = True
    config.situ_backend = "eager"
    return config


def _submodules():
    mlp = MLPSubmodules(
        linear_fc1=ColumnParallelLinear, linear_fc2=RowParallelLinear, activation_func=SituActivation
    )
    return StableLatentMoESubmodules(
        experts=ModuleSpec(module=SequentialMLP, submodules=mlp),
        shared_experts=ModuleSpec(module=SharedExpertMLP, submodules=mlp),
        latent_norm=ModuleSpec(module=TENorm),
    )


# rocBLAS dot takes the vector length as a 32-bit int; one rank's expert fc1 grad is 224 * (2 * 3072) * 3584
# elements, past that bound, so dot products are summed over slices.
_BLAS_N = 1 << 30


def _dot(a, b):
    return sum(a[i : i + _BLAS_N] @ b[i : i + _BLAS_N] for i in range(0, a.numel(), _BLAS_N))


def _cosine(a, b):
    a, b = a.detach().reshape(-1).float(), b.detach().reshape(-1).float()
    return (_dot(a, b) / (_dot(a, a).sqrt() * _dot(b, b).sqrt() + 1e-12)).item()


def _rel(a, b):
    a, b = a.detach().reshape(-1).float(), b.detach().reshape(-1).float()
    d = a - b
    return (_dot(d, d).sqrt() / (_dot(b, b).sqrt() + 1e-12)).item()


def _non_expert_params(layer):
    return {n: p for n, p in layer.named_parameters() if not n.startswith("experts.")}


@instantiate_parametrized_tests
class TestKimiK3MegaMoEParity(MultiProcessTestCase):
    def setUp(self) -> None:
        super().setUp()
        self._spawn_processes()

    def tearDown(self) -> None:
        super().tearDown()

    @property
    def world_size(self) -> int:
        return 4

    @property
    def device(self) -> torch.device:
        return torch.device("cuda", self.rank)

    def _init_process(self):
        # With RCCL's cuMem buffers, ProcessGroupNCCL::shutdown segfaults in hipMemUnmap in about one run
        # in four after the MegaMoE heap was used and freed; RCCL reads this when the communicator is created.
        os.environ["NCCL_CUMEM_ENABLE"] = "0"
        torch.cuda.set_device(self.device)
        store = dist.FileStore(self.file_name, self.world_size)
        dist.init_process_group(backend="nccl", world_size=self.world_size, rank=self.rank, store=store)
        set_args(_create_args())
        import logging

        from primus.core.utils import logger as _primus_logger

        if _primus_logger._logger is None:
            _primus_logger._logger = logging.getLogger("k3_mega_moe_test")
        parallel_state.destroy_model_parallel()
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=self.world_size,
        )

    def _build(self, config):
        pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        _set_random_seed(seed_=123, data_parallel_random_init=False)
        ref = StableLatentMoE(config, _submodules(), layer_number=1, pg_collection=pg_collection).cuda()
        ref = ref.to(torch.bfloat16)
        # every MegaMoE weight is overwritten below; drawing all 896 experts per rank would take minutes
        mega_config = copy(config)
        mega_config.perform_initialization = False
        mega = KimiK3MegaMoE(mega_config, _submodules(), layer_number=1, pg_collection=pg_collection).cuda()
        ref.set_layer_number(1)
        mega.set_layer_number(1)

        ref_params, mega_params = _non_expert_params(ref), _non_expert_params(mega)
        self.assertEqual(sorted(ref_params), sorted(mega_params))
        experts = ref.experts.local_experts
        mega_w1, mega_w2 = mega.experts.fc1_weight.weight, mega.experts.fc2_weight.weight
        self.assertEqual(len(experts), mega_w1.shape[0])
        with torch.no_grad():
            for name, p in ref_params.items():
                mega_params[name].copy_(p)
            # zero noaux_tc expert bias -> selection is pure sigmoid top-k on both routers
            for r in (ref.router, mega.router):
                r.expert_bias.zero_()
            for i, expert in enumerate(experts):
                mega_w1[i].copy_(expert.linear_fc1.weight)
                mega_w2[i].copy_(expert.linear_fc2.weight)
        return ref, mega

    @skip_if_lt_x_gpu(4)
    @parametrize("x_gain", [1.0, 3.0])
    def test_forward_backward(self, x_gain):
        # num_ga gradient-accumulation micro-batches without zeroing grads, as in training.
        # x_gain 3.0 drives more of the fc1 output into situ's soft-clamp region.
        num_ga = 4
        self._init_process()
        try:
            ref, mega = self._build(_build_config(self.world_size))
            ref.train(True)
            mega.train(True)
            failures = []

            def check(tag, a, b):
                cos, rel = _cosine(a, b), _rel(a, b)
                if self.rank == 0:
                    print(f"[x_gain {x_gain}] {tag}: cos={cos:.6f} rel={rel:.3e}", flush=True)
                # negated compares so a NaN fails instead of slipping through
                if not cos > COS_FLOOR or not rel < REL_CEIL:
                    failures.append(f"rank {self.rank} {tag} cos {cos:.6f} rel {rel:.3e}")

            for step in range(num_ga):
                torch.manual_seed(1000 + self.rank + step * 97)
                x = torch.randn((SEQ, BATCH, HIDDEN), dtype=torch.bfloat16, device=self.device) * x_gain
                g = torch.randn((SEQ, BATCH, HIDDEN), dtype=torch.bfloat16, device=self.device)
                x_ref = x.clone().requires_grad_(True)
                out_ref, _ = ref(x_ref)
                out_ref.backward(g)
                x_meg = x.clone().requires_grad_(True)
                out_meg, _ = mega(x_meg)
                out_meg.backward(g)
                check(f"ga{step} fwd", out_meg, out_ref)
                check(f"ga{step} dx", x_meg.grad, x_ref.grad)

            mega_params = _non_expert_params(mega)
            for name, p in _non_expert_params(ref).items():
                check(f"grad {name}", mega_params[name].grad, p.grad)
            experts = ref.experts.local_experts
            check(
                "grad experts dW1",
                mega.experts.fc1_weight.weight.grad,
                torch.stack([e.linear_fc1.weight.grad for e in experts]),
            )
            check(
                "grad experts dW2",
                mega.experts.fc2_weight.weight.grad,
                torch.stack([e.linear_fc2.weight.grad for e in experts]),
            )
            self.assertEqual(failures, [])
        finally:
            # Free MegaMoE's peer-mapped heap while its group is alive; left to process exit,
            # ranks hang in or segfault after the process group teardown.
            torch.cuda.synchronize()
            if symm_buffer._CURRENT_SYMM_BUFFER is not None:
                symm_buffer._CURRENT_SYMM_BUFFER.destroy()
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


if __name__ == "__main__":
    run_tests()
