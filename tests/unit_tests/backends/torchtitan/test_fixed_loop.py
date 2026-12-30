from copy import deepcopy

import pytest

from primus.looped import FixedLoop


@pytest.mark.parametrize(
    ("loop", "depth", "order"),
    [
        (FixedLoop(1, 2, 1, 3), 4, [0, 1, 2, 1, 2, 1, 2, 3]),
        (FixedLoop(0, 2, 0, 2), 2, [0, 1, 0, 1]),
        (FixedLoop(0, 1, 2, 1), 3, [0, 1, 2]),
    ],
)
def test_layer_order(loop, depth, order):
    assert list(loop.layer_order(depth)) == order


@pytest.mark.parametrize("values", [(1, 0, 1, 2), (1, 1, -1, 2), (1, 1, 1, 0), (True, 1, 1, 1)])
def test_rejects_invalid_configuration(values):
    with pytest.raises(ValueError, match="must be an integer"):
        FixedLoop(*values)


def test_rejects_mismatched_depth():
    with pytest.raises(ValueError, match="effective backbone depth"):
        FixedLoop(1, 2, 1, 2).layer_order(3)


CPU_GRADIENT_BACKBONES = ("llama3", "qwen3", "llama4", "deepseek_v3")


def tiny_models(backbone, visits, *, flex=False):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchtitan")
    from torchtitan.config import JobConfig
    from torchtitan.models.deepseek_v3 import DeepSeekV3Model, DeepSeekV3ModelArgs
    from torchtitan.models.gpt_oss import GptOssModel, GptOssModelArgs
    from torchtitan.models.llama3.model.args import TransformerModelArgs
    from torchtitan.models.llama3.model.model import Transformer
    from torchtitan.models.llama4.model.args import (
        TransformerModelArgs as Llama4ModelArgs,
    )
    from torchtitan.models.llama4.model.model import Transformer as Llama4Transformer
    from torchtitan.models.moe import MoEArgs
    from torchtitan.models.qwen3.model.args import Qwen3ModelArgs
    from torchtitan.models.qwen3.model.model import Qwen3Model

    from primus.backends.torchtitan.models.fixed_loop import (
        LoopedDeepSeekV3,
        LoopedGptOss,
        LoopedLlama3,
        LoopedLlama4,
        LoopedQwen3,
    )

    common = {"dim": 32, "n_layers": 4, "n_heads": 4, "n_kv_heads": 2, "vocab_size": 32, "max_seq_len": 16}
    if backbone == "llama3":
        args = TransformerModelArgs(**common, multiple_of=8)
        base_cls, loop_cls = Transformer, LoopedLlama3
    elif backbone == "qwen3":
        args = Qwen3ModelArgs(**common, head_dim=8, hidden_dim=64, enable_weight_tying=True)
        base_cls, loop_cls = Qwen3Model, LoopedQwen3
    else:
        moe = MoEArgs(num_experts=4, top_k=2, use_grouped_mm=False, score_func="softmax", route_norm=True)
        attn_type = "flex" if flex else "sdpa"
        if backbone == "llama4":
            args = Llama4ModelArgs(
                **{**common, "n_heads": 2, "n_kv_heads": 1},
                moe_args=moe,
                multiple_of=8,
                attn_type=attn_type,
                every_n_layers_nope=2,
                fixed_attn_block_size=2,
            )
            base_cls, loop_cls = Llama4Transformer, LoopedLlama4
        elif backbone == "deepseek_v3":
            common.pop("n_kv_heads")
            args = DeepSeekV3ModelArgs(
                **common,
                inter_dim=64,
                moe_inter_dim=32,
                moe_args=moe,
                n_dense_layers=1,
                q_lora_rank=8,
                kv_lora_rank=8,
                qk_nope_head_dim=8,
                qk_rope_head_dim=8,
                v_head_dim=16,
                attn_type=attn_type,
            )
            job = JobConfig()
            job.training.seq_len = common["max_seq_len"]
            args.update_from_config(job)
            base_cls, loop_cls = DeepSeekV3Model, LoopedDeepSeekV3
        else:
            moe.num_shared_experts = 0
            moe.gate_bias = True
            moe.score_before_experts = False
            args = GptOssModelArgs(
                **common, moe_args=moe, moe_inter_dim=32, head_dim=16, rope_factor=1.0, sliding_window_size=2
            )
            base_cls, loop_cls = GptOssModel, LoopedGptOss
    stock = base_cls(args)
    loop_args = deepcopy(args)
    loop_args.fixed_loop = FixedLoop(1, 2, 1, visits)
    looped = loop_cls(loop_args)
    with torch.no_grad():
        stock.init_weights()
        looped.init_weights()
        looped.load_state_dict(stock.state_dict())
    return torch, stock, looped


def attention_inputs(model, tokens):
    if model.model_args.attn_type == "flex":
        return {"attention_masks": model.get_attention_masks(tokens, tokenizer=None)}
    return {}


def cpu_models(backbone, visits, monkeypatch):
    torch, stock, looped = tiny_models(backbone, visits)
    if backbone in ("llama4", "deepseek_v3", "gpt_oss"):
        # TorchTitan passes integer expert indices to histc, supported on GPU.
        histc = torch.histc

        def cpu_histc(values, *args, **kwargs):
            if not values.is_floating_point():
                return histc(values.float(), *args, **kwargs).to(values.dtype)
            return histc(values, *args, **kwargs)

        monkeypatch.setattr(torch, "histc", cpu_histc)
    if backbone == "gpt_oss":
        from torchtitan.models import attention

        def cpu_block_mask(*args, **kwargs):
            return attention.create_block_mask(*args, **{**kwargs, "device": "cpu"})

        monkeypatch.setattr(attention, "_compiled_create_block_mask", cpu_block_mask)
        monkeypatch.setattr(
            attention.FlexAttentionWrapper, "_compiled_flex_attn", staticmethod(attention.flex_attention)
        )
        stock.float()
        looped.float()
    return torch, stock, looped


@pytest.mark.parametrize("backbone", CPU_GRADIENT_BACKBONES)
def test_one_visit_matches_stock(backbone, monkeypatch):
    torch, stock, looped = cpu_models(backbone, 1, monkeypatch)
    inputs = torch.tensor([[1, 4, 7, 9], [2, 5, 8, 10]])
    targets = torch.roll(inputs, shifts=-1, dims=1).flatten()
    for model in (stock, looped):
        output = model(inputs, **attention_inputs(model, inputs))
        torch.nn.functional.cross_entropy(output.flatten(0, 1), targets).backward()
    assert stock.state_dict().keys() == looped.state_dict().keys()
    torch.testing.assert_close(
        looped(inputs, **attention_inputs(looped, inputs)),
        stock(inputs, **attention_inputs(stock, inputs)),
        atol=0,
        rtol=0,
    )
    for name, parameter in looped.named_parameters():
        torch.testing.assert_close(parameter.grad, stock.get_parameter(name).grad, atol=0, rtol=0)
    for model in (stock, looped):
        torch.optim.AdamW(model.parameters(), lr=0.001).step()
    torch.testing.assert_close(looped.state_dict(), stock.state_dict(), atol=0, rtol=0)


def test_gpt_oss_one_visit_preserves_attention_masks(monkeypatch):
    torch, stock, looped = cpu_models("gpt_oss", 1, monkeypatch)
    tokens = torch.tensor([[1, 4, 7, 9], [2, 5, 8, 10]])
    with torch.no_grad():
        masks = attention_inputs(stock, tokens)
        torch.testing.assert_close(looped(tokens, **masks), stock(tokens, **masks), atol=0, rtol=0)
    assert stock.state_dict().keys() == looped.state_dict().keys()


@pytest.mark.parametrize("backbone", CPU_GRADIENT_BACKBONES)
@pytest.mark.parametrize("visits", [2, 3])
def test_shared_gradients_match_independent_visits(backbone, visits, monkeypatch):
    torch, stock, looped = cpu_models(backbone, visits, monkeypatch)
    inputs = torch.tensor([[1, 4, 7, 9], [2, 5, 8, 10]])
    targets = torch.roll(inputs, shifts=-1, dims=1).flatten()
    order = [0] + [1, 2] * visits + [3]
    executed = []
    handles = [
        layer.register_forward_hook(lambda module, args, output: executed.append(id(module)))
        for layer in looped.layers.values()
    ]
    model_inputs = attention_inputs(stock, inputs)
    actual = looped(inputs, **model_inputs)
    for handle in handles:
        handle.remove()
    assert executed == [id(looped.layers[str(index)]) for index in order]
    assert stock.state_dict().keys() == looped.state_dict().keys()
    assert len(list(stock.parameters())) == len(list(looped.parameters()))
    if backbone == "qwen3":
        assert looped.output.weight is looped.tok_embeddings.weight

    # Every core occurrence has independent leaf parameters in the oracle.
    oracle_blocks = [
        deepcopy(stock.layers[str(index)]) if index in (1, 2) else stock.layers[str(index)] for index in order
    ]
    if backbone == "gpt_oss":
        block_inputs = (stock.rope_cache, model_inputs["attention_masks"])
    else:
        rope = getattr(stock, looped._rope_buffer_name)
        block_inputs = (rope, model_inputs.get("attention_masks"), None)
    hidden = stock.tok_embeddings(inputs)
    for block in oracle_blocks:
        hidden = block(hidden, *block_inputs)
    expected = stock.output(stock.norm(hidden))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for logits in (actual, expected):
        torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets).backward()

    assert any(parameter.grad.abs().max() > 1e-7 for parameter in oracle_blocks[1].parameters())
    for name, parameter in looped.named_parameters():
        if name.startswith("layers."):
            _, index, local_name = name.split(".", maxsplit=2)
            gradients = [
                block.get_parameter(local_name).grad
                for occurrence, block in zip(order, oracle_blocks)
                if occurrence == int(index)
            ]
            expected_gradient = sum(gradients)
        else:
            expected_gradient = stock.get_parameter(name).grad
        torch.testing.assert_close(parameter.grad, expected_gradient, atol=1e-6, rtol=1e-5)
        stock.get_parameter(name).grad = expected_gradient

    optimizers = [torch.optim.AdamW(model.parameters(), lr=0.001) for model in (stock, looped)]
    for optimizer in optimizers:
        optimizer.step()
    for optimizer, model in zip(optimizers, (stock, looped)):
        assert set(optimizer.state) == set(model.parameters())
    torch.testing.assert_close(looped.state_dict(), stock.state_dict(), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(optimizers[0].state_dict(), optimizers[1].state_dict(), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    ("backbone", "flavor"),
    [
        ("llama3", "8B"),
        ("qwen3", "0.6B"),
        ("llama4", "17bx16e_irope"),
        ("deepseek_v3", "16B"),
        ("gpt_oss", "20b"),
    ],
)
def test_train_spec_registration_preserves_backbone_and_validates_effective_depth(backbone, flavor):
    pytest.importorskip("torchtitan")
    from torchtitan.config import JobConfig
    from torchtitan.protocols.train_spec import get_train_spec

    from primus.backends.torchtitan.fixed_loop import configure_fixed_loop

    job = JobConfig()
    job.model.name = backbone
    job.model.flavor = flavor
    job.compile.enable = False
    job.activation_checkpoint.mode = "none"
    stock = get_train_spec(job.model.name)
    job.model.extra_model_option = "keep me"
    assert configure_fixed_loop(job) == (job, None)
    job.loop = {"prelude_layers": 1, "core_layers": 2, "coda_layers": 1, "num_core_visits": 3}
    with pytest.raises(ValueError, match="effective backbone depth"):
        configure_fixed_loop(job)

    def use_tiny_depth(model_args, job_config):
        assert job_config is job
        model_args.n_layers = 4

    adapted, contract = configure_fixed_loop(job, apply_model_args_overrides=use_tiny_depth)
    loop_spec = get_train_spec(adapted.model.name)
    assert job.model.name == backbone
    assert adapted.model.extra_model_option == "keep me"
    adapted.parallelism.data_parallel_shard_degree = 2
    assert job.parallelism.data_parallel_shard_degree != 2
    assert issubclass(loop_spec.model_cls, stock.model_cls)
    assert contract == {"backbone": backbone, "flavor": flavor, **job.loop}
    assert loop_spec.model_args[flavor].n_layers == 4
    assert stock.model_args[flavor].n_layers != 4
    assert loop_spec.parallelize_fn is stock.parallelize_fn
    assert loop_spec.build_loss_fn is stock.build_loss_fn
    assert loop_spec.state_dict_adapter is stock.state_dict_adapter

    for axis in ("pipeline_parallel_degree", "expert_parallel_degree"):
        setattr(job.parallelism, axis, 2)
        with pytest.raises(ValueError, match=axis):
            configure_fixed_loop(job, apply_model_args_overrides=use_tiny_depth)
        setattr(job.parallelism, axis, 1)


def test_checkpoint_contract_rejects_different_schedule(tmp_path):
    pytest.importorskip("torchtitan")
    import torch.distributed.checkpoint as dcp

    from primus.backends.torchtitan.fixed_loop_trainer import FixedLoopTrainer

    trainer = FixedLoopTrainer.__new__(FixedLoopTrainer)
    trainer.loop_contract = {"backbone": "llama3", "num_core_visits": 2}
    trainer.step = 1
    trainer.ntokens_seen = 12
    dcp.save({"train_state": trainer}, checkpoint_id=tmp_path)
    trainer.step = 3
    dcp.load({"train_state": trainer}, checkpoint_id=tmp_path)
    assert trainer.step == 1
    trainer.loop_contract = {**trainer.loop_contract, "num_core_visits": 3}
    with pytest.raises(ValueError, match="Incompatible fixed-loop checkpoint"):
        dcp.load({"train_state": trainer}, checkpoint_id=tmp_path)


def test_stock_checkpoint_guard_allows_stock_resume_and_loop_weights(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchtitan")
    import torch.distributed.checkpoint as dcp
    from torchtitan.components.checkpoint import CheckpointManager

    from primus.backends.torchtitan.fixed_loop_trainer import guard_checkpoint_load

    stock_path = tmp_path / "stock"
    loop_path = tmp_path / "loop"
    stock_state = {"weight": torch.ones(2), "train_state": {"step": 2}}
    loop_state = {
        "weight": torch.full((2,), 3.0),
        "train_state": {"step": 3, "fixed_loop": {"backbone": "llama3", "num_core_visits": 2}},
    }
    dcp.save(stock_state, checkpoint_id=stock_path)
    dcp.save(loop_state, checkpoint_id=loop_path)
    manager = CheckpointManager.__new__(CheckpointManager)
    manager.states = {}
    guard_checkpoint_load(manager, expect_loop=False)

    metadata_reads = []
    read_metadata = dcp.FileSystemReader.read_metadata

    def record_metadata_read(reader):
        metadata_reads.append(reader)
        return read_metadata(reader)

    monkeypatch.setattr(dcp.FileSystemReader, "read_metadata", record_metadata_read)
    resumed = {"weight": torch.zeros(2), "train_state": {"step": 0}}
    manager.dcp_load(resumed, checkpoint_id=stock_path, from_hf=False, from_quantized=False)
    assert len(metadata_reads) == 1
    torch.testing.assert_close(resumed["weight"], stock_state["weight"])
    assert resumed["train_state"]["step"] == 2

    with pytest.raises(dcp.CheckpointException, match="without its loop configuration"):
        manager.dcp_load(resumed, checkpoint_id=loop_path, from_hf=False, from_quantized=False)
    torch.testing.assert_close(resumed["weight"], stock_state["weight"])

    warm_start = {"weight": torch.zeros(2)}
    manager.dcp_load(warm_start, checkpoint_id=loop_path, from_hf=False, from_quantized=False)
    torch.testing.assert_close(warm_start["weight"], loop_state["weight"])

    loop_manager = CheckpointManager.__new__(CheckpointManager)
    loop_manager.states = {}
    guard_checkpoint_load(loop_manager, expect_loop=True)
    with pytest.raises(dcp.CheckpointException, match="checkpoint without a loop configuration"):
        loop_manager.dcp_load(resumed, checkpoint_id=stock_path, from_hf=False, from_quantized=False)
    loop_manager.dcp_load(warm_start, checkpoint_id=stock_path, from_hf=False, from_quantized=False)
    torch.testing.assert_close(warm_start["weight"], stock_state["weight"])


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("parallelism.tensor_parallel_degree", 2, "tensor_parallel_degree"),
        ("parallelism.context_parallel_degree", 2, "context_parallel_degree"),
        ("parallelism.expert_tensor_parallel_degree", 2, "expert_tensor_parallel_degree"),
        ("training.dtype", "bfloat16", "training.dtype"),
        ("training.mixed_precision_param", "float32", "mixed_precision_param"),
        ("model.converters", ["float8"], "primus_turbo model converter"),
        ("compile.enable", True, "compile and CPU offload"),
        ("training.enable_cpu_offload", True, "compile and CPU offload"),
        ("activation_checkpoint.mode", "selective", "mode=none or full"),
        ("optimizer.early_step_in_backward", True, "step after backward"),
        ("checkpoint.exclude_from_loading", ["train_state"], "train_state validation"),
        ("model.name", "unknown", "support these TorchTitan models"),
        ("model.flavor", "unknown", "has no llama3 flavor"),
    ],
)
def test_fixed_loop_rejects_unsupported_job(path, value, message):
    pytest.importorskip("torchtitan")
    from torchtitan.config import JobConfig

    from primus.backends.torchtitan.fixed_loop import configure_fixed_loop

    job = JobConfig()
    job.model.name = "llama3"
    job.model.flavor = "8B"
    job.compile.enable = False
    job.activation_checkpoint.mode = "none"
    job.loop = {"prelude_layers": 0, "core_layers": 32, "coda_layers": 0, "num_core_visits": 2}
    section, key = path.split(".")
    setattr(getattr(job, section), key, value)

    with pytest.raises(ValueError, match=message):
        configure_fixed_loop(job)


def test_fixed_loop_model_builder_applies_staged_overrides(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchtitan")
    from torchtitan.config import JobConfig
    from torchtitan.distributed import utils as dist_utils

    from primus.backends.torchtitan import model_builder

    job = JobConfig()
    job.model.name = "llama3"
    job.model.flavor = "8B"
    job.compile.enable = False
    job.activation_checkpoint.mode = "none"
    job.training.seq_len = 8
    job.loop = {"prelude_layers": 1, "core_layers": 2, "coda_layers": 1, "num_core_visits": 2}
    job.primus_projection = {
        "model_args_overrides": {
            "n_layers": 4,
            "dim": 32,
            "n_heads": 4,
            "n_kv_heads": 2,
            "multiple_of": 8,
            "vocab_size": 32,
        }
    }
    monkeypatch.setattr(dist_utils, "init_distributed", lambda *args, **kwargs: 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(model_builder, "_device_type", lambda: "cpu")
    models, _, _ = model_builder.build_model_only(job)

    assert models[0].model_args.dim == 32
    assert len(models[0].layers) == 4
    assert models[0].loop_order == (0, 1, 2, 1, 2, 3)


def test_projection_rejects_fixed_loops_before_reducing_depth():
    from types import SimpleNamespace

    from primus.core.projection.frameworks.torchtitan import (
        torchtitan_apply_bench_overrides,
    )

    args = SimpleNamespace(loop={"num_core_visits": 2}, num_layers=2)
    with pytest.raises(ValueError, match="layer projection does not support fixed loops"):
        torchtitan_apply_bench_overrides(args)


def test_llama4_flex_selects_the_physical_layers_mask(monkeypatch):
    pytest.importorskip("torchtitan")
    from torchtitan.models.attention import FlexAttentionWrapper

    from primus.backends.torchtitan.models.fixed_loop import Llama4FlexAttention

    monkeypatch.setattr(FlexAttentionWrapper, "forward", lambda self, q, k, v, *, block_mask: block_mask)
    masks = {"rope": object(), "nope": object()}
    assert Llama4FlexAttention(True)(None, None, None, block_mask=masks) is masks["rope"]
    assert Llama4FlexAttention(False)(None, None, None, block_mask=masks) is masks["nope"]


def test_pretrain_init_selects_fixed_loop_trainer(monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("torchtitan")
    from torchtitan.config import JobConfig
    from torchtitan.protocols.train_spec import get_train_spec
    from torchtitan.train import Trainer

    from primus.backends.torchtitan import torchtitan_pretrain_trainer as pretrain
    from primus.backends.torchtitan.fixed_loop_trainer import FixedLoopTrainer
    from primus.backends.torchtitan.models.fixed_loop import LoopedLlama3

    job = JobConfig()
    job.model.name = "llama3"
    job.model.flavor = "8B"
    job.compile.enable = False
    job.activation_checkpoint.mode = "none"
    job.loop = {"prelude_layers": 7, "core_layers": 18, "coda_layers": 7, "num_core_visits": 2}

    def record_init(self, config):
        self.spec = get_train_spec(config.model.name)
        self.checkpointer = SimpleNamespace(dcp_load=lambda *args, **kwargs: None)

    monkeypatch.setattr(Trainer, "__init__", record_init)
    monkeypatch.setattr(pretrain, "build_job_config_from_namespace", lambda args: job)
    wrapper = pretrain.TorchTitanPretrainTrainer.__new__(pretrain.TorchTitanPretrainTrainer)
    wrapper.backend_args = None
    wrapper.init()
    assert isinstance(wrapper._trainer, FixedLoopTrainer)
    assert wrapper._trainer.spec.model_cls is LoopedLlama3
    assert wrapper._trainer.loop_contract["num_core_visits"] == 2


def test_fixed_loop_rejects_qwen3_moe():
    pytest.importorskip("torchtitan")
    from torchtitan.config import JobConfig

    from primus.backends.torchtitan.fixed_loop import configure_fixed_loop

    job = JobConfig()
    job.model.name = "qwen3"
    job.model.flavor = "0.6B"
    job.compile.enable = False
    job.activation_checkpoint.mode = "none"
    job.loop = {"prelude_layers": 7, "core_layers": 14, "coda_layers": 7, "num_core_visits": 2}

    def use_moe(model_args, job_config):
        model_args.moe_enabled = True

    with pytest.raises(ValueError, match="requires a dense flavor"):
        configure_fixed_loop(job, apply_model_args_overrides=use_moe)
