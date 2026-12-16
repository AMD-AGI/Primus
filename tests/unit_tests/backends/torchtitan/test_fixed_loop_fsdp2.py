"""Opt-in two-GPU qualification for fixed loops.

Set PRIMUS_TEST_FIXED_LOOP_FSDP=1 and run this file with pytest. The test
starts two local processes and exercises TorchTitan's native parallelizer.
"""

import os
from datetime import timedelta

import pytest

from tests.unit_tests.backends.torchtitan.test_fixed_loop import tiny_models


def _worker(rank, rendezvous, checkpoint, backbone, visits, precision):
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_state_dict,
        set_model_state_dict,
        set_state_dict,
    )
    from torchtitan.config import JobConfig
    from torchtitan.distributed import ParallelDims
    from torchtitan.protocols.train_spec import get_train_spec

    from primus.backends.torchtitan.patches.fsdp_weight_tying_patches import (
        patch_torchtitan_fsdp_weight_tying,
    )

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        if backbone == "qwen3":
            patch_torchtitan_fsdp_weight_tying(None)
        spec = get_train_spec(backbone)
        job = JobConfig()
        job.compile.enable = False
        job.training.seq_len = 4
        job.training.mixed_precision_param = precision
        parallel = ParallelDims(dp_replicate=1, dp_shard=2, cp=1, tp=1, pp=1, ep=1, etp=1, world_size=2)

        def candidates(recompute):
            torch.manual_seed(27)
            _, _, model = tiny_models(backbone, visits)
            if recompute is None:
                model = model.to(device)
                return model, torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
            physical_state = model.state_dict()
            with torch.device("meta"):
                model = type(model)(model.model_args)
            job.activation_checkpoint.mode = "full" if recompute else "none"
            model = spec.parallelize_fn(model, parallel, job)
            model.to_empty(device=device)
            with torch.no_grad():
                model.init_weights()
            set_model_state_dict(model, physical_state, options=StateDictOptions(full_state_dict=True))
            optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
            return model, optimizer

        inputs = torch.tensor([[1, 2, 3, 4], [9, 10, 11, 12]], device=device)
        targets = torch.tensor([[2, 3, 4, 5], [10, 11, -100, -100]], device=device)
        denominator = targets.ne(-100).sum() * 2
        offsets = [0, 1]  # Two microbatches per optimizer update.
        tol = {"rtol": 2e-2, "atol": 3e-3} if precision == "bfloat16" else {"rtol": 1e-5, "atol": 2e-6}

        def backward(model, optimizer, step, sharded):
            optimizer.zero_grad()
            logits_by_microbatch = []
            total_loss = torch.zeros((), device=device)
            for offset in offsets:
                tokens = (inputs + step + offset) % 32
                labels = targets
                if sharded:
                    tokens = tokens[rank : rank + 1]
                    labels = labels[rank : rank + 1]
                if not sharded and precision == "bfloat16":
                    # FSDP2 casts live parameters for forward while retaining FP32
                    # optimizer weights. Autocast alone leaves ops like embeddings
                    # on FP32 weights and exercises a different numerical path.
                    compute_params = {
                        name: parameter.to(torch.bfloat16) for name, parameter in model.named_parameters()
                    }
                    logits = torch.func.functional_call(model, compute_params, (tokens,))
                else:
                    logits = model(tokens)
                loss = (
                    torch.nn.functional.cross_entropy(
                        logits.float().flatten(0, 1), labels.flatten(), reduction="sum"
                    )
                    / denominator
                )
                loss.backward()
                logits_by_microbatch.append(logits.detach().float())
                total_loss += loss.detach()
            if sharded:
                dist.all_reduce(total_loss)
            return logits_by_microbatch, total_loss

        def full(value):
            return value.full_tensor() if hasattr(value, "full_tensor") else value

        def physical_parameters(model):
            # Checkpoint wrappers are implementation details, not physical layer names.
            return {
                name.replace("._checkpoint_wrapped_module.", "."): parameter
                for name, parameter in model.named_parameters()
            }

        def compare(left, right):
            torch.testing.assert_close(
                {name: full(parameter) for name, parameter in physical_parameters(left).items()},
                {name: full(parameter) for name, parameter in physical_parameters(right).items()},
                **tol,
            )

        def compare_step(reference, reference_optimizer, model, optimizer, step):
            reference_logits, reference_loss = backward(reference, reference_optimizer, step, False)
            actual_logits, actual_loss = backward(model, optimizer, step, True)
            for actual, expected in zip(actual_logits, reference_logits):
                torch.testing.assert_close(actual, expected[rank : rank + 1], **tol)
            torch.testing.assert_close(actual_loss, reference_loss, **tol)
            torch.testing.assert_close(
                {name: full(parameter.grad) for name, parameter in physical_parameters(model).items()},
                {name: parameter.grad for name, parameter in physical_parameters(reference).items()},
                **tol,
            )
            optimizer.step()

        reference, reference_optimizer = candidates(None)
        plain, plain_optimizer = candidates(False)
        recomputed, recomputed_optimizer = candidates(True)
        for step in (0, 1):
            compare_step(reference, reference_optimizer, plain, plain_optimizer, step)
            compare_step(reference, reference_optimizer, recomputed, recomputed_optimizer, step)
            reference_optimizer.step()
            compare(plain, reference)
            compare(recomputed, reference)

        model_state, optim_state = get_state_dict(recomputed, recomputed_optimizer)
        dcp.save({"model": model_state, "optimizer": optim_state}, checkpoint_id=checkpoint)
        resumed, resumed_optimizer = candidates(True)
        model_state, optim_state = get_state_dict(resumed, resumed_optimizer)
        payload = {"model": model_state, "optimizer": optim_state}
        dcp.load(payload, checkpoint_id=checkpoint)
        set_state_dict(
            resumed,
            resumed_optimizer,
            model_state_dict=payload["model"],
            optim_state_dict=payload["optimizer"],
        )
        # Compare continuation against the same sharded execution. The global
        # batch oracle above checks math across two updates, while this checks
        # for changes caused specifically by checkpoint save and load.
        expected = backward(recomputed, recomputed_optimizer, 2, True)
        actual = backward(resumed, resumed_optimizer, 2, True)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(
            {name: full(parameter.grad) for name, parameter in physical_parameters(resumed).items()},
            {name: full(parameter.grad) for name, parameter in physical_parameters(recomputed).items()},
            atol=0,
            rtol=0,
        )
        recomputed_optimizer.step()
        resumed_optimizer.step()
        compare(resumed, recomputed)
        for name, parameter in resumed.named_parameters():
            expected_parameter = recomputed.get_parameter(name)
            torch.testing.assert_close(
                full(resumed_optimizer.state[parameter]["momentum_buffer"]),
                full(recomputed_optimizer.state[expected_parameter]["momentum_buffer"]),
                **tol,
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(os.environ.get("PRIMUS_TEST_FIXED_LOOP_FSDP") != "1", reason="requires two assigned GPUs")
@pytest.mark.parametrize(
    ("backbone", "visits", "precision"),
    [
        ("llama3", 2, "float32"),
        ("qwen3", 2, "float32"),
        ("llama3", 3, "bfloat16"),
        ("qwen3", 3, "bfloat16"),
    ],
)
def test_fixed_loop_fsdp2_global_batch_and_resume(tmp_path, backbone, visits, precision):
    import torch

    if torch.cuda.device_count() < 2:
        pytest.fail("PRIMUS_TEST_FIXED_LOOP_FSDP=1 requires two GPUs")
    torch.multiprocessing.spawn(
        _worker,
        args=((tmp_path / "rendezvous").as_uri(), str(tmp_path / "checkpoint"), backbone, visits, precision),
        nprocs=2,
    )
