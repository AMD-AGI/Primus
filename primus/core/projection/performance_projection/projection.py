###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

import contextlib
import copy
import io
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from primus.core.launcher.parser import load_primus_config
from primus.core.projection import kernel_report, param_counts
from primus.core.projection.bench_harness import get_bench_runner, resolve_model_adapter
from primus.core.projection.ceiling import (
    active_levers,
    at_ceiling,
    ceiling_levers,
    check_simulate_only,
    format_headroom,
    headroom,
    parse_levers,
)
from primus.core.projection.config_validation import (
    assert_recompute_pipeline_compat,
    recompute_is_enabled,
)
from primus.core.projection.frameworks import framework_of, normalize_primus_config
from primus.core.projection.hardware_calibration import SKIP_ENV as _HW_CALIB_SKIP_ENV
from primus.core.projection.hardware_calibration import TAG as _HW_TAG
from primus.core.projection.memory_capture import MemoryBenchmarkRecorder, format_bytes
from primus.core.projection.module_profilers import collective_model as cm
from primus.core.projection.module_profilers.collective_args import get_default_args
from primus.core.projection.module_profilers.language_model import (
    LanguageModelProfiler,
    build_profiler,
    get_language_model_profiler_spec,
)
from primus.core.projection.module_profilers.optimizer import OptimizerProfiler
from primus.core.projection.performance_projection.simulator import (
    SchedulerSimulationRunner,
)
from primus.core.projection.simulation_backends.base import (
    HBM_BANDWIDTH_ENV,
    set_calibrated_hbm_bandwidth,
    set_hbm_bandwidth_override,
    user_hbm_bandwidth_gbps,
)
from primus.core.projection.simulation_backends.factory import (
    get_gemm_simulation_backend,
    get_sdpa_simulation_backend,
)
from primus.core.projection.training_config import (
    convert_primus_config_to_projection_config,
)

# NOTE: The core runtime (PrimusRuntime) and megatron backend are imported
# lazily inside _run_layer_benchmark() to avoid pulling in the megatron
# dependency when running in pure simulation mode (--profiling-mode simulate).

_MAX_EXPERT_PARALLEL_SIZE = 8
_BYTES_PER_GB = 1024**3


# ─────────────────────────────────────────────────────────────────────────────
# Hybrid sourcing: save/load/merge profiling results
# ─────────────────────────────────────────────────────────────────────────────


# Bench-artifact JSON schema versions:
#   v1: original — only profiling_results + metadata.
#   v2: adds memory_results (top-level), extended metadata (gpus_per_node,
#       framework_versions, gpu_arch, alloc_conf), and an explicit
#       schema_version field.
_ARTIFACT_SCHEMA_VERSION = 2


def _collect_environment_metadata():
    """Best-effort capture of host/library/runtime context for the artifact.

    Captured on rank 0 only.  All fields are optional: anything that fails
    to read is omitted rather than crashing the bench.
    """
    env: Dict[str, Any] = {
        "alloc_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or os.environ.get("PYTORCH_HIP_ALLOC_CONF"),
        "gpus_per_node": int(os.getenv("GPUS_PER_NODE", "8")),
    }

    versions: Dict[str, str] = {}
    try:
        import torch

        versions["torch"] = getattr(torch, "__version__", "")
        if torch.cuda.is_available():
            try:
                env["gpu_arch"] = torch.cuda.get_device_properties(0).gcnArchName  # ROCm-specific
            except Exception:
                env["gpu_arch"] = torch.cuda.get_device_name(0)
            try:
                env["hip_version"] = torch.version.hip  # type: ignore[attr-defined]
            except Exception:
                # Best-effort metadata collection: HIP version may be unavailable
                # on non-ROCm builds/backends, so we intentionally omit it.
                pass
            try:
                env["cuda_version"] = torch.version.cuda  # type: ignore[attr-defined]
            except Exception:
                # Best-effort metadata capture: CUDA version may be unavailable
                # on non-CUDA/ROCm-only builds; ignore and continue.
                pass
    except Exception:
        # Best-effort metadata collection: torch may be unavailable or partially initialized.
        # Intentionally ignore errors to avoid failing benchmark/projection execution.
        pass

    try:
        import megatron  # type: ignore

        versions["megatron"] = getattr(megatron, "__version__", "")
    except Exception:
        # Best-effort metadata collection: megatron may be unavailable or fail
        # to import in simulation/lightweight environments; ignore and continue.
        pass

    try:
        import primus  # type: ignore

        versions["primus"] = getattr(primus, "__version__", "")
    except Exception:
        # Optional best-effort metadata: ignore failures so projection never aborts.
        pass

    if versions:
        env["framework_versions"] = versions
    return env


def _save_profiling_results(profiling_results, reduction_info, save_path):
    """Serialize profiling results + metadata to JSON for later hybrid sourcing.

    The on-disk format is schema v2:

        {
            "schema_version": 2,
            "metadata": {...},                     # bench parallelism + env
            "profiling_results": {...},            # per-layer timings (ints/strs)
            "memory_results": {...} | null         # MemoryBenchmarkRecorder payload
        }

    Memory data is hoisted out of ``profiling_results["_memory_benchmark"]``
    into a top-level ``memory_results`` field so consumers can read it
    without traversing the per-layer dict.
    """
    serializable: Dict[str, Any] = {}
    memory_results: Optional[Dict[str, Any]] = None
    for key, value in profiling_results.items():
        if key == "_memory_benchmark":
            # Hoist to top-level memory_results.
            if isinstance(value, dict):
                memory_results = copy.deepcopy(value)
            continue
        str_key = str(key)
        if isinstance(value, dict):
            serializable[str_key] = copy.deepcopy(value)
        else:
            serializable[str_key] = value

    metadata: Dict[str, Any] = {
        "benchmark_ep": reduction_info.get("benchmark_ep", 1),
        "benchmark_tp": reduction_info.get("benchmark_tp", 1),
        "benchmark_pp": reduction_info.get("benchmark_pp", 1),
        "benchmark_gpus": reduction_info.get("benchmark_gpus", 1),
        "benchmark_world_size": int(os.getenv("WORLD_SIZE", "1")),
        "original_ep": reduction_info.get("original_ep", 1),
        "original_tp": reduction_info.get("original_tp", reduction_info.get("benchmark_tp", 1)),
        "original_pp": reduction_info.get("original_pp", reduction_info.get("benchmark_pp", 1)),
        "original_cp": reduction_info.get("original_cp", 1),
        "original_num_experts": reduction_info.get("original_num_experts"),
        "benchmark_num_experts": reduction_info.get("benchmark_num_experts"),
    }
    # Bench training-config summary (effective num_layers / moe_pattern after
    # `_limit_layers_for_projection`).  Needed by the memory extrapolator
    # when loading an artifact: it has to recreate the bench-shaped
    # training_config to evaluate analytical-at-bench correctly.
    bench_summary = reduction_info.get("bench_training_config_summary")
    if bench_summary is not None:
        metadata["bench_training_config_summary"] = bench_summary
    metadata.update(_collect_environment_metadata())

    payload = {
        "schema_version": _ARTIFACT_SCHEMA_VERSION,
        "metadata": metadata,
        "profiling_results": serializable,
        "memory_results": memory_results,
    }
    # JSON turns every dict key into a string.  The layer indices at the top
    # level are restored by the loader; nested blocks looked up by number (the
    # TP all-reduce measurements, keyed by group size) are named here so the
    # loader can restore those too.
    from primus.core.projection.performance_projection.bench_cache import (
        int_keyed_paths,
    )

    nested = int_keyed_paths(serializable)
    if nested:
        payload["int_keyed"] = nested

    with open(save_path, "w") as f:
        json.dump(payload, f, indent=2)


def _upgrade_artifact_to_v2(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Best-effort upgrade of pre-versioned (v1) artifacts to the v2 schema.

    The mutation is in-place and returns the same dict.  v1 artifacts have
    no ``schema_version`` field, no ``memory_results``, and a smaller
    ``metadata`` block.
    """
    if payload.get("schema_version") == _ARTIFACT_SCHEMA_VERSION:
        return payload

    payload.setdefault("metadata", {})
    payload.setdefault("profiling_results", {})

    # v1 may have buried memory data inside profiling_results; hoist if found.
    pr = payload["profiling_results"]
    if "_memory_benchmark" in pr and "memory_results" not in payload:
        payload["memory_results"] = pr.pop("_memory_benchmark")

    payload.setdefault("memory_results", None)
    payload["schema_version"] = _ARTIFACT_SCHEMA_VERSION
    return payload


def _load_profiling_results(load_path):
    """Load profiling results + metadata from a JSON file.

    Always returns the v2-shaped tuple ``(profiling_results, metadata)``
    where ``profiling_results`` keeps a back-compat ``_memory_benchmark``
    entry pointing at the top-level ``memory_results`` block.  Older
    callers that only consume timing data are unaffected.

    For new code that needs the memory payload directly, prefer
    :func:`_load_artifact` which returns the full v2 dict.
    """
    payload = _load_artifact(load_path)

    raw = payload["profiling_results"]
    profiling_results: Dict[Any, Any] = {}
    for key, value in raw.items():
        try:
            int_key = int(key)
            profiling_results[int_key] = value
        except ValueError:
            profiling_results[key] = value
    _restore_nested_int_keys(profiling_results, payload.get("int_keyed"))

    # Re-inject memory_results as a `_memory_benchmark` entry so any
    # consumer that previously read it from profiling_results keeps working.
    mem = payload.get("memory_results")
    if mem is not None:
        profiling_results["_memory_benchmark"] = mem

    return profiling_results, payload.get("metadata", {})


# Blocks keyed by number in artifacts written before the artifact named them.
_INT_KEYED_BLOCKS = ("_tp_allreduce_benchmark",)


def _restore_nested_int_keys(profiling_results: Dict[Any, Any], paths) -> None:
    """Give nested blocks that are looked up by number their int keys back.

    Without this a loaded artifact silently loses those measurements: the TP
    all-reduce timings are keyed by group size, ``.get(2)`` on the reloaded
    block finds nothing under ``"2"``, and the projection falls back to the
    analytical collective model while reporting no error.

    *paths* is what the artifact recorded when it was saved.  An artifact
    from before that carries none, so the blocks known to be keyed by number
    are restored when every one of their keys reads as an int.
    """
    from primus.core.projection.performance_projection.bench_cache import (
        restore_int_keys,
    )

    if paths is None:
        paths = []
        for name in _INT_KEYED_BLOCKS:
            block = profiling_results.get(name)
            if (
                isinstance(block, dict)
                and block
                and all(isinstance(k, str) and k.lstrip("-").isdigit() for k in block)
            ):
                paths.append([name])
    restore_int_keys(profiling_results, [list(p) for p in paths])


def _load_artifact(load_path):
    """Load a bench artifact and upgrade it to v2 if needed.

    Returns the full payload dict (with ``schema_version``,
    ``metadata``, ``profiling_results``, ``memory_results``).
    """
    with open(load_path, "r") as f:
        payload = json.load(f)
    return _upgrade_artifact_to_v2(payload)


def _merge_hybrid_profiling(
    current_results,
    baseline_results,
    baseline_metadata,
    current_benchmark_ep,
):
    """Replace current profiling compute times with clean baseline values.

    For MoE layers:
      - Attention times are taken from baseline (no AllToAll contention).
      - MLP compute is taken from baseline and scaled by EP_baseline / EP_current
        to account for per-GPU workload differences (tokens × topk / EP).
      - Measured A2A times are kept from the current (bg=N) profiling.

    For dense layers:
      - All times are replaced with baseline values.

    Returns the number of layers merged and a dict of diagnostics.
    """
    # EP compute scaling: in theory, per-GPU MoE compute scales as topk/EP.
    # In practice, MoE MLP time is dominated by fixed overhead (routing,
    # permutation, GroupedGEMM setup) that doesn't scale with EP.  Using
    # the raw baseline compute (scale=1.0) works well because the bg=1
    # MLP time (routing overhead + compute for all local experts) is a
    # reasonable proxy for the non-A2A MLP cost at any EP.  The subsequent
    # EP adjustment step then correctly scales only the A2A portion.
    ep_compute_scale = 1.0

    merged_count = 0
    diagnostics = {}

    for layer_idx, current_data in current_results.items():
        if not isinstance(current_data, dict):
            continue
        if layer_idx in ("embedding", "output") or str(layer_idx).startswith("_"):
            continue

        # Find matching baseline layer (by index, or use the representative
        # layer of the same type if exact match is missing).
        baseline_data = baseline_results.get(layer_idx)
        if baseline_data is None:
            baseline_data = baseline_results.get(str(layer_idx))
        if baseline_data is None:
            continue

        layer_type = current_data.get("type", "dense")

        if layer_type == "moe":
            cur_attn = current_data.get("attention", {})
            base_attn = baseline_data.get("attention", {})
            cur_mlp = current_data.get("mlp", {})
            base_mlp = baseline_data.get("mlp", {})

            # At EP=1 (bg=1), there's no A2A, so baseline mlp fwd is pure compute.
            base_mlp_compute_fwd = base_mlp.get("forward_time_ms", 0)
            base_mlp_compute_bwd = base_mlp.get("backward_time_ms", 0)

            scaled_compute_fwd = base_mlp_compute_fwd * ep_compute_scale
            scaled_compute_bwd = base_mlp_compute_bwd * ep_compute_scale

            cur_a2a_fwd = cur_mlp.get("a2a_forward_time_ms", 0)
            cur_a2a_bwd = cur_mlp.get("a2a_backward_time_ms", 0)

            new_mlp_fwd = scaled_compute_fwd + cur_a2a_fwd
            new_mlp_bwd = scaled_compute_bwd + cur_a2a_bwd

            base_attn_fwd = base_attn.get("forward_time_ms", cur_attn.get("forward_time_ms", 0))
            base_attn_bwd = base_attn.get("backward_time_ms", cur_attn.get("backward_time_ms", 0))

            new_fwd = base_attn_fwd + new_mlp_fwd
            new_bwd = base_attn_bwd + new_mlp_bwd

            if merged_count == 0:
                diagnostics = {
                    "cur_attn_fwd": cur_attn.get("forward_time_ms", 0),
                    "base_attn_fwd": base_attn_fwd,
                    "attn_contention_ratio": (
                        cur_attn.get("forward_time_ms", 0) / base_attn_fwd if base_attn_fwd > 0 else 0
                    ),
                    "base_mlp_compute_fwd": base_mlp_compute_fwd,
                    "scaled_compute_fwd": scaled_compute_fwd,
                    "cur_a2a_fwd": cur_a2a_fwd,
                    "ep_compute_scale": ep_compute_scale,
                    "old_layer_fwd": current_data.get("forward_time_ms", 0),
                    "new_layer_fwd": new_fwd,
                }

            current_data["forward_time_ms"] = new_fwd
            current_data["backward_time_ms"] = new_bwd
            cur_attn["forward_time_ms"] = base_attn_fwd
            cur_attn["backward_time_ms"] = base_attn_bwd
            cur_mlp["forward_time_ms"] = new_mlp_fwd
            cur_mlp["backward_time_ms"] = new_mlp_bwd

        else:
            # Dense layer: replace times entirely with baseline
            current_data["forward_time_ms"] = baseline_data.get(
                "forward_time_ms", current_data.get("forward_time_ms", 0)
            )
            current_data["backward_time_ms"] = baseline_data.get(
                "backward_time_ms", current_data.get("backward_time_ms", 0)
            )
            base_attn = baseline_data.get("attention", {})
            if base_attn and "attention" in current_data:
                current_data["attention"]["forward_time_ms"] = base_attn.get(
                    "forward_time_ms",
                    current_data["attention"].get("forward_time_ms", 0),
                )
                current_data["attention"]["backward_time_ms"] = base_attn.get(
                    "backward_time_ms",
                    current_data["attention"].get("backward_time_ms", 0),
                )
            base_mlp_d = baseline_data.get("mlp", {})
            if base_mlp_d and "mlp" in current_data:
                current_data["mlp"]["forward_time_ms"] = base_mlp_d.get(
                    "forward_time_ms",
                    current_data["mlp"].get("forward_time_ms", 0),
                )
                current_data["mlp"]["backward_time_ms"] = base_mlp_d.get(
                    "backward_time_ms",
                    current_data["mlp"].get("backward_time_ms", 0),
                )

        merged_count += 1

    return merged_count, diagnostics


def _run_automatic_bg1_baseline(args, reduction_info):
    """Run bg=1 profiling in a subprocess to get clean compute baselines.

    Only rank 0 spawns the subprocess; all ranks poll for the result file.
    Returns (profiling_results, metadata) or (None, None) on failure.
    """
    rank = int(os.getenv("RANK", "0"))
    master_port = os.getenv("MASTER_PORT", "29500")
    save_path = f"/tmp/primus_bg1_baseline_{master_port}.json"

    if rank == 0:
        if os.path.exists(save_path):
            os.remove(save_path)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("", 0))
            free_port = s.getsockname()[1]

        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node=1",
            "--nnodes=1",
            "--node_rank=0",
            "--master_addr=localhost",
            f"--master_port={free_port}",
            "-m",
            "primus.cli.main",
            "projection",
            "performance",
            "--config",
            str(args.config),
            "--benchmark-gpus",
            "1",
            "--save-profiling",
            save_path,
            "--profile-only",
        ]

        hw = getattr(args, "hardware_config", None)
        if hw:
            cmd.extend(["--hardware-config", hw])

        target = getattr(args, "target_nodes", None) or getattr(args, "target_num_nodes", None)
        if target:
            cmd.extend(["--target-num-nodes", str(target)])

        for attr, flag in [
            ("target_ep_size", "--target-ep-size"),
            ("micro_batch_size", "--micro-batch-size"),
            ("global_batch_size", "--global-batch-size"),
        ]:
            val = getattr(args, attr, None)
            if val is not None:
                cmd.extend([flag, str(val)])

        print("[Primus:Performance Projection] Running bg=1 compute baseline " "(subprocess)...")

        env = os.environ.copy()
        local_gpu = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        env["CUDA_VISIBLE_DEVICES"] = local_gpu

        result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)

        if result.returncode != 0:
            stderr_tail = result.stderr[-1000:] if result.stderr else "(empty)"
            print(
                f"[WARNING] bg=1 compute baseline subprocess failed "
                f"(exit {result.returncode}):\n{stderr_tail}"
            )
            with open(save_path + ".failed", "w") as f:
                f.write("failed")

    for _ in range(600):
        if os.path.exists(save_path) and os.path.getsize(save_path) > 10:
            break
        if os.path.exists(save_path + ".failed"):
            return None, None
        time.sleep(0.5)

    if not os.path.exists(save_path) or os.path.getsize(save_path) < 10:
        if rank == 0:
            print("[WARNING] bg=1 compute baseline timed out.")
        return None, None

    results, metadata = _load_profiling_results(save_path)

    if rank == 0:
        print(
            f"[Primus:Performance Projection] bg=1 compute baseline loaded "
            f"({len([k for k in results if isinstance(k, int)])} layers)"
        )

    return results, metadata


def _calculate_min_gpus(tp, pp, ep, cp):
    """Calculate minimum GPUs required by parallelism config.

    For MoE models (EP > 1), CP is folded into EP via MoE Parallel Folding:
    the CP ranks are a subset of the EP ranks, so the minimum GPU count is
    TP × PP × EP.  Constraints: CP ≤ EP and EP % CP == 0.

    For dense models (EP ≤ 1), CP is an independent parallelism axis, so the
    minimum GPU count is TP × PP × CP.

    Note: DP is *not* affected by this folding — EP borrows from the DP
    dimension, so DP = world_size / (TP × PP × CP) in both cases.
    """
    if ep > 1:
        # MoE: CP is folded into EP (MoE Parallel Folding)
        return tp * pp * ep
    else:
        # Dense: CP is an independent axis
        return tp * pp * cp


# =============================================================================
# Hardware and Communication Functions (moved from multinode_projection)
# =============================================================================


def load_hardware_config(config_path: str) -> Dict[str, Any]:
    """Load hardware configuration from YAML file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config.get("hardware_config", {})


def calculate_collective_communication_time(
    training_config,
    num_nodes: int,
    gpus_per_node: int,
    tp: int,
    pp: int,
    ep: int,
    cp: int,
    dp: int,
    hardware_config: Dict[str, Any] = None,
    compute_time_ms: float = None,
) -> Tuple[float, Dict[str, float], Dict[str, Any], list]:
    """
    Calculate collective communication time for given configuration.

    Args:
        compute_time_ms: Optional per-microbatch compute time (ms). When provided
            along with FSDP enabled, the FSDP overlap fraction is computed from
            the per-layer compute/comm ratio (physics-based) rather than the
            legacy constant ceiling. This generalizes across model sizes.

    Returns:
        (total_comm_time_ms, breakdown_dict, message_info_dict, per_layer_info_list)
    """
    model_config = training_config.model_config
    runtime_config = training_config.runtime_config

    hw = dict(hardware_config) if hardware_config else {}

    # Setup collective args
    coll_args = get_default_args(
        num_nodes=num_nodes,
        gpus_per_node=gpus_per_node,
        tp=tp,
        pp=pp,
        ep=ep,
        cp=cp,
        hardware_config=hw if hw else None,
    )

    # Model parameters
    hidden_size = model_config.hidden_size
    num_layers = model_config.num_layers
    moe_router_topk = model_config.moe_router_topk
    moe_pattern = model_config.moe_pattern
    batch_size = runtime_config.micro_batch_size
    seq_len = runtime_config.sequence_length

    # Count MoE layers
    num_moe_layers = sum(1 for p in moe_pattern if p == 1)
    num_dense_layers = num_layers - num_moe_layers

    # Calculate per-rank parameters — MoE-aware
    # For MoE models, expert params are much larger than the dense approximation.
    # Dense layers: attention (4*h^2) + MLP (3*h*ffn) per layer
    # MoE layers: attention (4*h^2) + num_experts * MLP (3*h*moe_ffn) per layer
    ffn_hidden = model_config.ffn_hidden_size or hidden_size * 4
    moe_ffn = model_config.moe_ffn_hidden_size or ffn_hidden
    num_experts = model_config.num_experts or 1
    kv_channels = getattr(model_config, "kv_channels", 0) or (
        hidden_size // max(1, getattr(model_config, "num_attention_heads", 0) or 1)
    )
    q_width = (getattr(model_config, "num_attention_heads", 0) or 0) * kv_channels or hidden_size
    kv_groups = (
        getattr(model_config, "num_query_groups", 0)
        if getattr(model_config, "group_query_attention", False)
        else getattr(model_config, "num_attention_heads", 0)
    ) or 0
    kv_width = kv_groups * kv_channels or hidden_size
    attn_params = hidden_size * (q_width + 2 * kv_width) + q_width * hidden_size  # QKV + O
    dense_mlp_params = 3 * hidden_size * ffn_hidden  # gate, up, down
    expert_mlp_params = 3 * hidden_size * moe_ffn  # per expert
    moe_replicated_params = hidden_size * num_experts
    # Shared experts are replicated (synced over the full DP group like attention).
    moe_replicated_params += (
        3 * hidden_size * (getattr(model_config, "moe_shared_expert_intermediate_size", 0) or 0)
    )

    # Non-expert params are replicated across EP; expert params are partitioned by EP
    non_expert_params = (
        num_layers * attn_params
        + num_dense_layers * dense_mlp_params
        + num_moe_layers * moe_replicated_params
    )
    expert_total_params = num_moe_layers * num_experts * expert_mlp_params
    vocab_params = (getattr(model_config, "padded_vocab_size", 0) or 0) * hidden_size // tp
    untied = not getattr(model_config, "share_embeddings_and_output_weights", False)
    # Parameters on the most loaded stage, split by the data-parallel group that replicates them.
    local = param_counts.local_params(training_config)
    edp = param_counts.expert_dp_size(training_config, dp)
    non_expert_params_per_rank = local.dense
    num_params_per_rank = local.total

    breakdown = {}
    message_info = {}
    per_layer_info = []  # Store per-layer communication details

    # Get model parallel config
    mp_config = training_config.model_parallel_config
    # Note: use_torch_fsdp2 = True means actual FSDP (shards weights, uses all-gather/reduce-scatter)
    # use_distributed_optimizer = True means ZeRO-1 style (shards optimizer state only, uses all-reduce)
    # These are DIFFERENT! Only FSDP2 replaces gradient all-reduce with reduce-scatter.
    use_fsdp = getattr(mp_config, "use_torch_fsdp2", False)
    # Bytes per gradient element on the wire (DDP grad buffer dtype).
    grad_bytes = 2 if getattr(mp_config, "grad_reduce_in_bf16", False) else 4

    # 1. Gradient AllReduce (DP group) - ONLY if NOT using FSDP2
    # With FSDP2, gradient sync is handled by reduce-scatter, not all-reduce
    # With distributed_optimizer (ZeRO-1), we still need gradient all-reduce
    if dp > 1 and not use_fsdp:
        # Dense gradients reduce over the full DP group, expert gradients over the expert
        # data-parallel group only (none when expert parallelism fills the DP group).
        dp_replicas = edp

        if ep > 1 and num_moe_layers > 0:
            expert_grad_size = local.expert * grad_bytes if dp_replicas > 1 else 0
            # Single-NIC inter-node ring. Because EP fills the node (EP ==
            # gpus_per_node), each expert lives on exactly ONE GPU per node, so a
            # given expert's gradient is replicated only ACROSS nodes (1 GPU per
            # node). Two consequences:
            #   - The ring runs over inter-node links with a single NIC per rank,
            #     so the per-NIC pod_bw (not the aggregate pod_bw*nics_per_node the
            #     full-DP all-reduce can stripe across) is the right bandwidth.
            #   - Hierarchical all-reduce does NOT apply: it needs intra-node
            #     replicas of the same tensor to pre-reduce, but the node's other
            #     GPUs hold DIFFERENT experts. The collective is already at its
            #     inter-node-only form (the 8 experts run as 8 parallel single-NIC
            #     rings, one per GPU/NIC).
            #
            # Ring all-reduce moves 2*(N-1)/N * msg per GPU (reduce-scatter +
            # all-gather), each GPU driving its own NIC.
            pod_bw = getattr(coll_args, "pod_bw", 50.0)
            ring_factor = (dp_replicas - 1) / dp_replicas
            expert_ar_time_ms = 2 * expert_grad_size * ring_factor / (pod_bw * 1e9) * 1e3

            # Non-expert gradient allreduce: across full DP group
            non_expert_grad_size = local.dense * grad_bytes
            non_expert_ar_time = cm.allreduce(coll_args, non_expert_grad_size, dp, groups=["dp"])
            non_expert_ar_ms = non_expert_ar_time / 1000

            total_ar_ms = expert_ar_time_ms + non_expert_ar_ms
            message_info["non_expert_ar_ms_per_param"] = non_expert_ar_ms / max(1, local.dense)
            message_info["expert_ar_ms_per_param"] = expert_ar_time_ms / max(1, local.expert)
            total_grad_size = expert_grad_size + non_expert_grad_size

            breakdown["gradient_allreduce"] = total_ar_ms
            message_info["gradient_allreduce_size"] = total_grad_size
            message_info["gradient_allreduce_size_mb"] = total_grad_size / (1024 * 1024)
            message_info["expert_ar_dp_replicas"] = dp_replicas
            message_info["expert_ar_time_ms"] = expert_ar_time_ms
            message_info["non_expert_ar_time_ms"] = non_expert_ar_ms
            # With overlap_grad_reduce, Megatron's bucketed DDP issues the
            # expert/non-expert grad all-reduces on a dedicated stream that
            # overlaps with subsequent backward compute. Only treat the AR as
            # exposed (non-overlapped) when overlap_grad_reduce is disabled.
            overlap_grad_reduce_cfg = getattr(mp_config, "overlap_grad_reduce", True)
            message_info["moe_ar_no_overlap"] = not overlap_grad_reduce_cfg
        else:
            moe_sharded = False
            grad_size = local.total * grad_bytes
            ar_time_dp = cm.allreduce(coll_args, grad_size, dp, groups=["dp"])
            breakdown["gradient_allreduce"] = ar_time_dp / 1000  # Convert to ms
            message_info["non_expert_ar_ms_per_param"] = ar_time_dp / 1000 / max(1, grad_size // grad_bytes)
            message_info["expert_ar_ms_per_param"] = (
                0.0 if moe_sharded else message_info["non_expert_ar_ms_per_param"]
            )
            message_info["gradient_allreduce_size"] = grad_size
            message_info["gradient_allreduce_size_mb"] = grad_size / (1024 * 1024)
            message_info["moe_ar_no_overlap"] = False
    else:
        breakdown["gradient_allreduce"] = 0.0
        message_info["gradient_allreduce_size"] = 0
        message_info["gradient_allreduce_size_mb"] = 0.0
        message_info["moe_ar_no_overlap"] = False

    message_info["grad_params_per_rank"] = num_params_per_rank
    message_info["dense_params_per_layer"] = non_expert_params / max(1, num_layers) / tp
    message_info["expert_params_per_layer"] = expert_total_params / max(1, ep) / max(1, num_layers) / tp
    message_info["vocab_params"] = vocab_params
    message_info["untied_embeddings"] = untied
    message_info["non_expert_params_per_rank"] = non_expert_params_per_rank
    message_info["expert_params_per_rank"] = num_params_per_rank - non_expert_params_per_rank
    # 1b. The distributed optimizer's parameter all-gather (bf16 model weights), over the same
    # groups the gradients reduce in. Kept out of ``breakdown``: the iteration adds its exposed part.
    param_ag_ms = 0.0
    if dp > 1 and not use_fsdp and getattr(mp_config, "use_distributed_optimizer", False):
        param_ag_ms = cm.allgather(coll_args, local.dense * 2, dp, groups=["dp"]) / 1000
        if edp > 1:
            param_ag_ms += cm.allgather(coll_args, local.expert * 2, edp, groups=["dp"]) / 1000
    message_info["param_allgather_ms"] = param_ag_ms

    # 2. MoE All-to-All (EP group)
    # With TP > 1 and sequence parallelism, each GPU holds S/TP tokens.
    # The A2A dispatches these S/TP tokens; AG(TP) recovers full S after A2A.
    if ep > 1 and num_moe_layers > 0:
        tokens_per_gpu = seq_len * batch_size // max(tp, 1)  # S/TP with seq parallel
        dispatch_size = tokens_per_gpu * hidden_size * moe_router_topk * 2  # BF16

        # Use the corrected component-based A2A model
        a2a_per_layer_ms = _estimate_a2a_per_layer_ms(training_config, ep, hardware_config)

        total_a2a_fwd = a2a_per_layer_ms * num_moe_layers
        total_a2a_bwd = total_a2a_fwd

        breakdown["moe_a2a_fwd"] = total_a2a_fwd
        breakdown["moe_a2a_bwd"] = total_a2a_bwd
        message_info["moe_a2a_size"] = dispatch_size
        message_info["moe_a2a_size_mb"] = dispatch_size / (1024 * 1024)
        message_info["moe_a2a_per_layer_fwd"] = a2a_per_layer_ms
        message_info["num_moe_layers"] = num_moe_layers
    else:
        breakdown["moe_a2a_fwd"] = 0.0
        breakdown["moe_a2a_bwd"] = 0.0
        message_info["moe_a2a_size"] = 0
        message_info["moe_a2a_size_mb"] = 0.0
        message_info["moe_a2a_per_layer_fwd"] = 0.0
        message_info["num_moe_layers"] = 0

    # Note: TP AllReduce is already included in the benchmarked run, so we don't add it here
    message_info["num_layers"] = num_layers

    # 3. FSDP Communication (if enabled)
    # FSDP shards weights across DP ranks. Each layer needs:
    #   - Forward: All-gather to reconstruct full weights
    #   - Backward: Reduce-scatter to distribute gradients back to shards
    #
    # Recompute correction: with recompute_granularity="full", every backward
    # layer recomputes its forward pass, requiring a SECOND AllGather per
    # layer to re-fetch the sharded weights.
    # Note: use_fsdp and mp_config already defined above

    if use_fsdp and dp > 1:
        # Per-layer weight size (simplified estimate)
        # Dense layer: ~12 * hidden^2 params (qkv_proj, o_proj, mlp up/down/gate)
        # MoE layer: similar attention + num_experts * expert_params
        ffn_hidden = model_config.ffn_hidden_size or hidden_size * 4
        params_per_dense_layer = hidden_size * hidden_size * 4 + hidden_size * ffn_hidden * 3  # attn + MLP
        params_per_dense_layer = params_per_dense_layer // tp  # Divide by TP (params are TP-sharded)

        # Weight size in bytes (BF16 = 2 bytes)
        weight_size_per_layer = params_per_dense_layer * 2

        # All-gather: each rank sends its shard (1/DP), receives full weights
        # Total data moved = weight_size * (DP-1)/DP per rank
        ag_time_per_layer_us = cm.allgather(coll_args, weight_size_per_layer, dp, groups=["dp"])

        # Reduce-scatter: each rank sends full gradients, receives its shard
        grad_size_per_layer = params_per_dense_layer * 2  # BF16 gradients for communication
        rs_time_per_layer_us = cm.reduce_scatter(coll_args, grad_size_per_layer, dp, groups=["dp"])

        # --- Recompute correction ---
        # With recompute_granularity="full", during the backward pass each layer
        # re-runs its forward pass.  This means the weights must be AllGathered
        # AGAIN for each recomputed layer (the first AG result was freed after
        # the initial forward).  The ReduceScatter count is unchanged (1 per
        # layer backward).
        recompute_gran = getattr(mp_config, "recompute_granularity", None)
        recomp_n_layers = _recompute_layer_count(mp_config, num_layers)
        ag_multiplier = 1  # default: AG once per layer (forward)
        if recompute_gran == "full" and recomp_n_layers > 0:
            # Each recomputed layer needs a second AG in backward
            recomp_ratio = recomp_n_layers / num_layers if num_layers > 0 else 0.0
            ag_multiplier = 1 + recomp_ratio  # e.g. 2.0 when all layers recomputed

        # Calculate total FSDP time for all layers
        total_fsdp_ag_fwd = (ag_time_per_layer_us * num_layers * ag_multiplier) / 1000  # ms
        total_fsdp_rs_bwd = (rs_time_per_layer_us * num_layers) / 1000  # ms

        breakdown["fsdp_allgather_fwd"] = total_fsdp_ag_fwd
        breakdown["fsdp_reducescatter_bwd"] = total_fsdp_rs_bwd
        message_info["fsdp_weight_size_per_layer_mb"] = weight_size_per_layer / (1024 * 1024)
        message_info["fsdp_ag_per_layer_ms"] = ag_time_per_layer_us / 1000
        message_info["fsdp_rs_per_layer_ms"] = rs_time_per_layer_us / 1000
        # The same collectives within one node, which the in-situ term scales with.
        node_dp = min(dp, max(1, gpus_per_node // max(1, tp * pp * cp)))
        if num_nodes > 1 and node_dp > 1:
            node_args = get_default_args(
                num_nodes=1,
                gpus_per_node=gpus_per_node,
                tp=tp,
                pp=pp,
                ep=ep,
                cp=cp,
                hardware_config=hw if hw else None,
            )
            node_ag_us = cm.allgather(node_args, weight_size_per_layer, node_dp, groups=["dp"])
            node_rs_us = cm.reduce_scatter(node_args, grad_size_per_layer, node_dp, groups=["dp"])
        else:
            node_ag_us, node_rs_us = ag_time_per_layer_us, rs_time_per_layer_us
        message_info["fsdp_node_ag_per_layer_ms"] = node_ag_us / 1000
        message_info["fsdp_node_rs_per_layer_ms"] = node_rs_us / 1000
        message_info["fsdp_ag_multiplier"] = ag_multiplier
        message_info["fsdp_enabled"] = True
    else:
        breakdown["fsdp_allgather_fwd"] = 0.0
        breakdown["fsdp_reducescatter_bwd"] = 0.0
        message_info["fsdp_enabled"] = False

    # Note: PP P2P communication is NOT calculated here because it's already
    # accounted for in the pipeline scheduler simulator (simulator.py).
    # The simulator handles send/receive synchronization and bubble time.

    # Build per-layer communication information
    for layer_idx in range(num_layers):
        layer_comm = {
            "layer_idx": layer_idx,
            "layer_type": "MoE" if moe_pattern[layer_idx] == 1 else "Dense",
            "communications": [],
        }

        # MoE All-to-All (if EP > 1 and this is a MoE layer)
        # Note: TP AllReduce is already included in benchmarked run, so not added here
        if ep > 1 and moe_pattern[layer_idx] == 1:
            # Use the corrected component-based A2A model
            a2a_per_layer_ms = _estimate_a2a_per_layer_ms(training_config, ep, hardware_config)
            layer_comm["communications"].append(
                {
                    "type": "MoE All-to-All (fwd+bwd)",
                    "time_ms": a2a_per_layer_ms * 2,  # fwd + bwd
                    "message_size_mb": dispatch_size / (1024 * 1024),
                    "group_size": ep,
                }
            )

        per_layer_info.append(layer_comm)

    total_comm_time = sum(breakdown.values())

    # Check if gradient all-reduce should be overlapped
    overlap_grad_reduce = getattr(mp_config, "overlap_grad_reduce", True)  # Default to True

    # If overlapped and NOT MoE-no-overlap, don't add to critical path
    moe_no_overlap = message_info.get("moe_ar_no_overlap", False)
    if overlap_grad_reduce and not moe_no_overlap and "gradient_allreduce" in breakdown:
        total_comm_time -= breakdown["gradient_allreduce"]
        message_info["gradient_allreduce_overlapped"] = True
    else:
        message_info["gradient_allreduce_overlapped"] = False

    if use_fsdp and dp > 1:
        overlap_fsdp = getattr(mp_config, "use_torch_fsdp2", False)
        if overlap_fsdp:
            total_fsdp_ag = breakdown.get("fsdp_allgather_fwd", 0)
            total_fsdp_rs = breakdown.get("fsdp_reducescatter_bwd", 0)
            ag_per_layer_ms = message_info.get("fsdp_ag_per_layer_ms", 0.0)
            rs_per_layer_ms = message_info.get("fsdp_rs_per_layer_ms", 0.0)
            ag_multiplier = message_info.get("fsdp_ag_multiplier", 1.0)

            # Legacy ceiling (used when compute_time_ms not provided)
            FSDP_OVERLAP_LEGACY = 1.0 if at_ceiling("overlap") else 0.93

            if compute_time_ms is not None and num_layers > 0 and compute_time_ms > 0:
                # Physics-based per-layer overlap:
                #
                # FSDP comm hides behind adjacent-layer compute via prefetch.
                # The fraction that can hide depends on the compute/comm ratio
                # PER LAYER (total ratios don't matter — sequential layers
                # can't "borrow" compute from each other).
                #
                # Split compute using empirical fwd/bwd ratio (0.37/0.63 of
                # per-microbatch time). Backward includes recompute fwd when
                # recompute_granularity=full.
                compute_per_layer_ms = compute_time_ms / num_layers
                fwd_per_layer_ms = compute_per_layer_ms * 0.37
                bwd_per_layer_ms = compute_per_layer_ms * 0.63

                # Hiding windows per comm phase. Ceilings model real-world
                # scheduling inefficiencies (kernel launch gaps, stream sync,
                # bus contention) that prevent 100% overlap even when compute
                # vastly exceeds comm. Calibrated to match observed 0.93
                # overall overlap on Llama 3.1 70B BF16 (compute-dominated).
                #  - AG forward: single-hop prefetch, near-ideal. 0.95
                #  - AG recompute: competes with RS in backward. 0.93
                #  - RS: depends on bwd results, slightly tighter pipe. 0.92
                AG_FWD_CEILING = 0.95
                AG_RECOMPUTE_CEILING = 0.93
                RS_CEILING = 0.92
                if at_ceiling("overlap"):
                    AG_FWD_CEILING = AG_RECOMPUTE_CEILING = RS_CEILING = 1.0

                def _overlap(comm_ms, compute_ms, ceiling):
                    if comm_ms <= 0 or compute_ms <= 0:
                        return 0.0
                    return min(1.0, compute_ms / comm_ms) * ceiling

                ag_fwd_ovl = _overlap(ag_per_layer_ms, fwd_per_layer_ms, AG_FWD_CEILING)
                ag_recomp_ovl = _overlap(ag_per_layer_ms, bwd_per_layer_ms, AG_RECOMPUTE_CEILING)
                rs_ovl = _overlap(rs_per_layer_ms, bwd_per_layer_ms, RS_CEILING)

                # Split total AG into fwd (1 per layer) and recompute
                # ((ag_multiplier - 1) per layer).
                recomp_fraction = max(0.0, ag_multiplier - 1.0) / max(ag_multiplier, 1e-9)
                fwd_fraction = 1.0 - recomp_fraction

                ag_fwd_portion = total_fsdp_ag * fwd_fraction
                ag_recomp_portion = total_fsdp_ag * recomp_fraction

                total_hidden = (
                    ag_fwd_portion * ag_fwd_ovl + ag_recomp_portion * ag_recomp_ovl + total_fsdp_rs * rs_ovl
                )
                total_fsdp = total_fsdp_ag + total_fsdp_rs
                total_comm_time -= total_hidden
                effective_overlap = total_hidden / total_fsdp if total_fsdp > 0 else 0.0
                message_info["fsdp_overlapped"] = True
                message_info["fsdp_overlap"] = effective_overlap
                message_info["fsdp_overall_overlap"] = effective_overlap
                message_info["fsdp_ag_fwd_overlap"] = ag_fwd_ovl
                message_info["fsdp_ag_recompute_overlap"] = ag_recomp_ovl
                message_info["fsdp_rs_overlap"] = rs_ovl
                message_info["fsdp_compute_per_layer_ms"] = compute_per_layer_ms
                message_info["fsdp_exposed_ms"] = total_fsdp - total_hidden
            else:
                # Fallback: legacy constant overlap (when compute time not
                # provided, e.g. early in the pipeline before benchmark).
                total_fsdp = total_fsdp_ag + total_fsdp_rs
                total_hidden = total_fsdp * FSDP_OVERLAP_LEGACY
                total_comm_time -= total_hidden
                message_info["fsdp_overlapped"] = True
                message_info["fsdp_overlap"] = FSDP_OVERLAP_LEGACY
                message_info["fsdp_overall_overlap"] = FSDP_OVERLAP_LEGACY
                message_info["fsdp_exposed_ms"] = total_fsdp - total_hidden
        else:
            message_info["fsdp_overlapped"] = False

    return total_comm_time, breakdown, message_info, per_layer_info


def extract_single_node_time_from_profiling(profiling_results: dict, training_config) -> float:
    """
    Extract total single-node time from profiling results.

    The profiling phase only benchmarks a few representative layers (1 dense + 1 MoE) to save time.
    This function extrapolates those results to the full model by calculating averages and scaling.

    Args:
        profiling_results: Dict with integer keys for layers (0, 1, ...) and "embedding", "output"
        training_config: Training configuration containing model config

    Returns:
        Total single-node time in milliseconds for the full model
    """
    is_rank_0 = int(os.getenv("RANK", "0")) == 0

    if is_rank_0:
        print("[Primus:Performance Projection] Extracting timing from benchmark results...")
        print("-" * 100)

    model_config = training_config.model_config
    mp_config = training_config.model_parallel_config
    moe_pattern = model_config.moe_pattern  # Full model pattern (e.g., 27 layers)

    num_total_layers = len(moe_pattern)

    # Get recomputation settings
    recompute_granularity = getattr(mp_config, "recompute_granularity", None)
    if getattr(mp_config, "recompute_measured_in_backward", False):
        recompute_granularity = None
    recompute_layer_ids = _normalized_recompute_layer_ids(mp_config)
    recompute_num_layers = _recompute_layer_count(mp_config, num_total_layers)

    # Get profiled layer indices
    profiled_layer_indices = sorted([k for k in profiling_results.keys() if isinstance(k, int)])
    if is_rank_0:
        print(f"  Profiled layers: {profiled_layer_indices}")
        print(f"  Full model has {num_total_layers} transformer layers")
        if recompute_granularity == "full" and recompute_num_layers > 0:
            if recompute_layer_ids is not None:
                print(
                    f"  Recomputation: {recompute_num_layers} layers via "
                    f"recompute_layer_ids (granularity={recompute_granularity})"
                )
            else:
                print(f"  Recomputation: {recompute_num_layers} layers (granularity={recompute_granularity})")

    total_time_ms = 0.0

    # Embedding layer
    if "embedding" in profiling_results:
        emb = profiling_results["embedding"]
        emb_time = emb.get("forward_time_ms", 0) + emb.get("backward_time_ms", 0)
        total_time_ms += emb_time
        if is_rank_0:
            print(f"  Embedding: {emb_time:.2f} ms")

    # Analyze profiled transformer layers - track forward times separately for recompute
    profiled_dense_times = []
    profiled_dense_fwd_times = []
    profiled_moe_times = []
    profiled_moe_fwd_times = []

    for layer_idx in profiled_layer_indices:
        if layer_idx < len(moe_pattern):
            layer_data = profiling_results[layer_idx]
            fwd_time = layer_data.get("forward_time_ms", 0)
            bwd_time = layer_data.get("backward_time_ms", 0)
            layer_time = fwd_time + bwd_time

            # Bucket by the profiler-observed layer type (what Megatron actually
            # built in the benchmark subprocess), not by the original
            # moe_pattern. `_limit_layers_for_projection` can force a dense-
            # then-MoE profile layout even for all-MoE target models (e.g.
            # Qwen3-30B with moe_layer_freq="1"), which would otherwise cause
            # the fast dense-layer profile to be incorrectly averaged into
            # the MoE bucket and scaled to every layer of the full model.
            # When the full model contains no dense layers, the captured
            # dense profile is implicitly discarded below because
            # num_dense_layers=0.
            observed_type = layer_data.get("type")
            if "hybrid_kinds" in layer_data:
                # A hybrid stack's per-layer average already weights every layer
                # kind, so it stands for every layer, dense or MoE.
                profiled_dense_times.append(layer_time)
                profiled_dense_fwd_times.append(fwd_time)
                profiled_moe_times.append(layer_time)
                profiled_moe_fwd_times.append(fwd_time)
                continue
            if observed_type == "dense":
                is_dense = True
            elif observed_type == "moe":
                is_dense = False
            else:
                is_dense = moe_pattern[layer_idx] == 0

            if is_dense:
                profiled_dense_times.append(layer_time)
                profiled_dense_fwd_times.append(fwd_time)
            else:
                profiled_moe_times.append(layer_time)
                profiled_moe_fwd_times.append(fwd_time)

    # Calculate averages from profiled layers
    avg_dense_time = sum(profiled_dense_times) / len(profiled_dense_times) if profiled_dense_times else 0
    avg_dense_fwd = (
        sum(profiled_dense_fwd_times) / len(profiled_dense_fwd_times) if profiled_dense_fwd_times else 0
    )
    avg_moe_time = sum(profiled_moe_times) / len(profiled_moe_times) if profiled_moe_times else 0
    avg_moe_fwd = sum(profiled_moe_fwd_times) / len(profiled_moe_fwd_times) if profiled_moe_fwd_times else 0

    # Count total dense and MoE layers in full model
    num_dense_layers = sum(1 for x in moe_pattern if x == 0)
    num_moe_layers = sum(1 for x in moe_pattern if x == 1)

    # Extrapolate to full model
    total_dense_time = avg_dense_time * num_dense_layers
    total_moe_time = avg_moe_time * num_moe_layers
    total_transformer_time = total_dense_time + total_moe_time

    total_time_ms += total_transformer_time

    # Print detailed breakdown
    if is_rank_0:
        if profiled_dense_times:
            print(f"  Dense Layers: {len(profiled_dense_times)} profiled → {num_dense_layers} total")
            print(f"    Avg per layer: {avg_dense_time:.2f} ms (fwd={avg_dense_fwd:.2f} ms)")
            print(f"    Total time: {total_dense_time:.2f} ms")

        if profiled_moe_times:
            print(f"  MoE Layers: {len(profiled_moe_times)} profiled → {num_moe_layers} total")
            print(f"    Avg per layer: {avg_moe_time:.2f} ms (fwd={avg_moe_fwd:.2f} ms)")
            print(f"    Total time: {total_moe_time:.2f} ms")

    # Output layer
    if "output" in profiling_results:
        out = profiling_results["output"]
        out_time = out.get("forward_time_ms", 0) + out.get("backward_time_ms", 0)
        total_time_ms += out_time
        if is_rank_0:
            print(f"  Output Layer: {out_time:.2f} ms")

    # Add recomputation overhead
    # With recompute_granularity="full", during backward pass the forward is re-run for recomputed layers
    # This adds approximately 1x forward time per recomputed layer
    recompute_overhead_ms = 0.0
    recompute_dense_layers = 0
    recompute_moe_layers = 0
    if recompute_granularity == "full" and recompute_num_layers > 0:
        if recompute_layer_ids is not None:
            for layer_idx in sorted(recompute_layer_ids):
                if layer_idx >= len(moe_pattern):
                    continue
                if moe_pattern[layer_idx]:
                    recompute_moe_layers += 1
                    recompute_overhead_ms += avg_moe_fwd
                else:
                    recompute_dense_layers += 1
                    recompute_overhead_ms += avg_dense_fwd
        else:
            recompute_ratio = min(recompute_num_layers, num_total_layers) / num_total_layers
            recompute_dense_layers = int(num_dense_layers * recompute_ratio)
            recompute_moe_layers = int(num_moe_layers * recompute_ratio)
            recompute_overhead_ms = (avg_dense_fwd * recompute_dense_layers) + (
                avg_moe_fwd * recompute_moe_layers
            )
        total_time_ms += recompute_overhead_ms

        if is_rank_0:
            print(f"  Recomputation Overhead: {recompute_overhead_ms:.2f} ms")
            print(f"    ({recompute_dense_layers} dense + {recompute_moe_layers} MoE layers recomputed)")

    if is_rank_0:
        print("-" * 100)
        print(f"[Primus:Performance Projection] Extrapolated Baseline Time: {total_time_ms:.2f} ms/iteration")
        if recompute_overhead_ms > 0:
            print(f"  (Includes {recompute_overhead_ms:.2f} ms recomputation overhead)")
        print(f"  (Based on {len(profiled_layer_indices)} profiled layers → {num_total_layers} total layers)")
        print("=" * 100)

    return total_time_ms


# =============================================================================
# Layer Configuration Functions
# =============================================================================


def _has_dense_layers(moe_layer_freq):
    """Best-effort detection of whether the original config contains dense layers."""
    if moe_layer_freq is None:
        return True
    if isinstance(moe_layer_freq, int):
        return moe_layer_freq != 1  # 1 => every layer is MoE
    if isinstance(moe_layer_freq, (list, tuple)):
        return any(layer_flag == 0 for layer_flag in moe_layer_freq)
    if isinstance(moe_layer_freq, str):
        evaluated = eval(moe_layer_freq, {}, {})
        if isinstance(evaluated, (list, tuple)):
            return any(layer_flag == 0 for layer_flag in evaluated)
    return True


def _distinct_compress_ratios(module_config):
    """Return the set of distinct per-layer compress ratios for a DeepSeek-V4
    hybrid-attention model, or ``None`` if the model has no per-layer
    compress_ratios schedule.  Accepts either a list/tuple or a string form
    (e.g. ``"[0,0,4,128,4,128,4,0]"``)."""
    crs = getattr(module_config, "compress_ratios", None)
    if crs is None:
        return None
    if isinstance(crs, str):
        crs = crs.strip("[] ")
        if not crs:
            return None
        try:
            crs = [int(x) for x in crs.split(",")]
        except ValueError:
            return None
    if not isinstance(crs, (list, tuple)) or not crs:
        return None
    return set(int(x) for x in crs)


def _flatten_pipeline_for_single_node(module_config):
    """Disable PP / virtual-PP so the stack profiles on a single node."""
    module_config.pipeline_model_parallel_size = 1
    if hasattr(module_config, "virtual_pipeline_model_parallel_size"):
        module_config.virtual_pipeline_model_parallel_size = 1
    if hasattr(module_config, "pipeline_model_parallel_layout"):
        module_config.pipeline_model_parallel_layout = None
    for attr in (
        "num_layers_per_virtual_pipeline_stage",
        "num_virtual_stages_per_pipeline_rank",
    ):
        if hasattr(module_config, attr):
            setattr(module_config, attr, None)


def _limit_hybrid_layers_for_projection(module_config) -> bool:
    """Shrink a hybrid stack to the shortest stretch that still has every layer kind.

    A hybrid stack is built in mixer/MLP pairs, so the default 1-layer cap builds
    no layers at all. Returns False for non-hybrid models.
    """
    from primus.core.projection.training_config import (
        allocate_hybrid_layers,
        hybrid_layer_pattern,
        hybrid_layer_types,
    )

    full = hybrid_layer_types(module_config)
    if full is None:
        return False
    if not full:
        raise ValueError("hybrid model has no decoder layers: check hybrid_layer_pattern / num_layers")
    kinds = set(full)
    shortest = next(n for n in range(1, len(full) + 1) if set(full[:n]) == kinds)
    # A smaller explicit cap would drop layer kinds the projection must price.
    cap = max(shortest, int(os.environ.get("PRIMUS_PROJ_MAX_LAYERS") or 0))
    pattern = hybrid_layer_pattern(module_config)
    if getattr(module_config, "model_type", None) == "zaya1":
        if getattr(module_config, "zaya_layers", None):
            module_config.zaya_layers = list(module_config.zaya_layers)[:cap]
        module_config.num_layers = cap
    elif pattern is not None:
        trimmed = pattern[:cap]
        for name in ("hybrid_layer_pattern", "hybrid_override_pattern"):
            if getattr(module_config, name, None):
                setattr(module_config, name, trimmed)
        module_config.num_layers = len(trimmed)
    else:
        ratio = getattr(module_config, "hybrid_attention_ratio", 0.0) or 0.0
        layers = next(
            (
                n
                for n in range(2, len(full) + 1, 2)
                if set(allocate_hybrid_layers(n, ratio)) == kinds and n >= cap
            ),
            len(full),
        )
        module_config.num_layers = layers
    module_config.moe_layer_freq = [0] * module_config.num_layers
    return True


def _limit_layers_for_projection(module_config):
    """
    Restrict the transformer stack to a small number of layers for profiling.
    Using more layers provides better accuracy by capturing inter-layer effects
    and reducing per-layer overhead percentage.
    """
    has_moe = getattr(module_config, "num_experts", None)
    has_moe = has_moe is not None and module_config.num_experts > 0
    original_layers = getattr(module_config, "num_layers", 1) or 1
    # Op models that run on a share of the layers (hybrid linear attention)
    # need the full count after the stack is trimmed below.
    if not getattr(module_config, "projection_full_num_layers", None):
        module_config.projection_full_num_layers = original_layers
    original_moe_layout = getattr(module_config, "moe_layer_freq", None)
    dense_layers_present = _has_dense_layers(original_moe_layout)

    # DeepSeek-V4 hybrid attention: per-layer compress_ratio (0=dense/SWA,
    # 4=CSA, 128=HCA) makes attention cost layer-dependent.  Collapsing the
    # stack onto a single representative under-counts the expensive CSA/HCA
    # layers (measured at P32 EP=8: ~178 ms with 1 rep vs ~228 ms cr-aware vs
    # ~386 ms silicon).  When the model has >1 distinct compress_ratio, keep the
    # full layer schedule: the cr-aware profiler (language_model.py) still only
    # benchmarks ONE representative per distinct cr (so the wall-cost is just
    # N_distinct layer benchmarks, not num_layers), but the composition then
    # weights each cr by its true layer count instead of averaging.  An explicit
    # PRIMUS_PROJ_MAX_LAYERS override still wins.
    _distinct_crs = _distinct_compress_ratios(module_config)
    if (
        _distinct_crs is not None
        and len(_distinct_crs) > 1
        and os.environ.get("PRIMUS_PROJ_MAX_LAYERS") is None
    ):
        _flatten_pipeline_for_single_node(module_config)
        return
    if _limit_hybrid_layers_for_projection(module_config):
        _flatten_pipeline_for_single_node(module_config)
        return
    # Use 1 layer for fast profiling - results are extrapolated to full model.
    # PRIMUS_PROJ_MAX_LAYERS lets the caller benchmark more representative layers
    # (e.g. =2 to capture both the DeepSeek-V4 HCA(cr=128) and CSA(cr=4) attention
    # kinds, which alternate). Otherwise default to 2 when the model mixes dense
    # and MoE layers (so extraction can classify both using the full model's
    # moe_pattern where layer 0 is typically dense) and 1 for a uniform stack.
    _env_max_layers = os.environ.get("PRIMUS_PROJ_MAX_LAYERS")
    if _env_max_layers is not None:
        max_layers = int(_env_max_layers)
    elif has_moe and dense_layers_present:
        max_layers = 2
    else:
        max_layers = 1
    target_layers = max(1, min(original_layers, max_layers))
    module_config.num_layers = target_layers
    # Set the benchmarked layers' attention kinds. PRIMUS_PROJ_COMPRESS_RATIOS
    # (e.g. "128,4") picks exactly one HCA + one CSA; otherwise trim the model's
    # own schedule to the benchmarked layer count.
    _cr_env = os.environ.get("PRIMUS_PROJ_COMPRESS_RATIOS", "").strip("[] ")
    if _cr_env and hasattr(module_config, "compress_ratios"):
        module_config.compress_ratios = [int(x) for x in _cr_env.split(",")][:target_layers]
    else:
        _cr = getattr(module_config, "compress_ratios", None)
        if isinstance(_cr, (list, tuple)) and len(_cr) >= target_layers:
            module_config.compress_ratios = list(_cr[:target_layers])

    if has_moe:
        if not dense_layers_present:
            module_config.moe_layer_freq = [1] * target_layers
        else:
            dense_then_moe = [0, 1]
            if target_layers > 2:
                dense_then_moe.extend([0] * (target_layers - 2))
            elif target_layers == 1:
                dense_then_moe = [1]
            module_config.moe_layer_freq = dense_then_moe[:target_layers]
    else:
        module_config.moe_layer_freq = [0] * target_layers

    # disable pipeline model parallelism for single-node layer benchmarking
    _flatten_pipeline_for_single_node(module_config)


def _rescale_expert_parallelism(module_config):
    """
    Cap expert_model_parallel_size so that EP * TP <= GPUs_per_node and adjust num_experts.

    With MoE Parallel Folding, CP is folded into EP (CP ranks are a subset of
    EP ranks), so the minimum GPUs for a MoE config is EP * TP, not EP * TP * CP.
    """
    expert_mp_size = getattr(module_config, "expert_model_parallel_size", None)
    if expert_mp_size is None or expert_mp_size <= _MAX_EXPERT_PARALLEL_SIZE:
        current_tp = getattr(module_config, "tensor_model_parallel_size", 1) or 1
        current_cp = getattr(module_config, "context_parallel_size", 1) or 1
        if expert_mp_size is None:
            expert_mp_size = 1
        # MoE Parallel Folding: CP is folded into EP, so min GPUs = EP * TP
        if expert_mp_size * current_tp <= _MAX_EXPERT_PARALLEL_SIZE:
            return None

    num_experts = getattr(module_config, "num_experts", None)
    current_tp = getattr(module_config, "tensor_model_parallel_size", 1) or 1
    current_cp = getattr(module_config, "context_parallel_size", 1) or 1
    # MoE Parallel Folding: CP is folded into EP, so only TP contributes to
    # the per-EP-rank GPU cost.
    total_parallel_product = max(1, current_tp)
    max_ep_allowed = max(1, _MAX_EXPERT_PARALLEL_SIZE // total_parallel_product)
    new_expert_mp = min(expert_mp_size, _MAX_EXPERT_PARALLEL_SIZE, max_ep_allowed)

    if new_expert_mp == expert_mp_size:
        print(
            "[Primus:Performance Projection] Expert parallelism already within limit "
            f"(EP={expert_mp_size}, TP={current_tp}, CP={current_cp})."
        )
        return None

    prev_num_experts = num_experts
    if num_experts is not None:
        experts_per_rank = math.ceil(num_experts / expert_mp_size)
        module_config.num_experts = max(new_expert_mp * experts_per_rank, new_expert_mp)

    module_config.expert_model_parallel_size = new_expert_mp
    print(
        "[Primus:Performance Projection] Rescaled expert parallelism "
        f"(EP {expert_mp_size} -> {new_expert_mp}, TP={current_tp}, CP={current_cp})."
    )
    if prev_num_experts is not None:
        print(
            "[Primus:Performance Projection] Adjusted num_experts "
            f"{prev_num_experts} -> {module_config.num_experts} "
            "(preserving experts per rank)."
        )
    return {
        "ep_before": expert_mp_size,
        "ep_after": new_expert_mp,
        "tp": current_tp,
        "cp": current_cp,
        "num_experts_before": prev_num_experts,
        "num_experts_after": getattr(module_config, "num_experts", None),
    }


def _calculate_single_node_config(original_config, gpus_per_node=8, benchmark_gpus=None):
    """
    Calculate a reduced parallelism configuration that fits on the benchmark GPU count.

    When ``benchmark_gpus`` is smaller than ``gpus_per_node``, this enables
    *sub-node benchmarking*

    Strategy:
    1. Reduce PP to 1 (easiest to add back communication overhead)
    2. If still doesn't fit, reduce EP (with decomposed A2A benchmarking,
       measured compute stays accurate; only A2A is replaced analytically)
    3. If still doesn't fit, reduce TP (scale compute and add AllReduce overhead)
    4. Keep CP unchanged
    5. Return the adjustment info for later baseline correction

    Args:
        original_config: Original module config
        gpus_per_node: Number of GPUs per node (default 8)
        benchmark_gpus: Number of GPUs available for benchmarking.
                        If None, defaults to gpus_per_node (full node benchmarking).
                        Set to a smaller value for sub-node benchmarking.

    Returns:
        dict with keys:
            'adjusted': bool - whether adjustment was needed
            'original_pp': int - original PP value
            'benchmark_pp': int - PP for benchmarking
            'original_nodes_required': int - original minimum nodes
            'original_tp': int - original TP value
            'benchmark_tp': int - TP for benchmarking
            'original_ep': int - original EP value
            'benchmark_ep': int - EP for benchmarking
            'original_cp': int - original CP value
            'original_num_experts': int/None - original num_experts
            'benchmark_num_experts': int/None - num_experts for benchmarking
            'benchmark_gpus': int - number of GPUs used for benchmarking
    """
    if benchmark_gpus is None:
        benchmark_gpus = gpus_per_node

    tp = getattr(original_config, "tensor_model_parallel_size", 1) or 1
    pp = getattr(original_config, "pipeline_model_parallel_size", 1) or 1
    ep = getattr(original_config, "expert_model_parallel_size", 1) or 1
    cp = getattr(original_config, "context_parallel_size", 1) or 1
    num_experts = getattr(original_config, "num_experts", None)

    gpus_required = _calculate_min_gpus(tp, pp, ep, cp)
    nodes_required = (gpus_required + gpus_per_node - 1) // gpus_per_node

    # If already fits in benchmark_gpus, no adjustment needed - keep all parallelism dimensions unchanged
    if gpus_required <= benchmark_gpus:
        print(
            f"[Primus:Performance Projection] Configuration already fits on {benchmark_gpus} GPUs "
            f"(requires {gpus_required} GPUs: TP={tp}, PP={pp}, EP={ep}, CP={cp}). "
            f"No parallelism reduction needed."
        )
        return {
            "adjusted": False,
            "original_pp": pp,
            "benchmark_pp": pp,
            "original_nodes_required": nodes_required,
            "original_tp": tp,
            "benchmark_tp": tp,
            "original_ep": ep,
            "benchmark_ep": ep,
            "original_cp": cp,
            "original_num_experts": num_experts,
            "benchmark_num_experts": num_experts,
            "benchmark_gpus": benchmark_gpus,
        }

    # Step 1: Reduce PP to 1
    benchmark_pp = 1
    benchmark_tp = tp
    benchmark_ep = ep
    benchmark_num_experts = num_experts
    benchmark_gpus_required = _calculate_min_gpus(benchmark_tp, benchmark_pp, benchmark_ep, cp)

    # Step 2: If still doesn't fit, reduce EP first (preferred now that we have
    # decomposed A2A benchmarking — the measured compute stays accurate and
    # only the A2A portion is replaced analytically for the target EP)
    if benchmark_gpus_required > benchmark_gpus:
        print(
            f"[Primus:Performance Projection] After reducing PP to 1, "
            f"config still requires {benchmark_gpus_required} GPUs (TP={benchmark_tp}, EP={benchmark_ep}, CP={cp})."
        )
        print(f"[Primus:Performance Projection] Reducing EP to fit on {benchmark_gpus} GPUs...")

        # Find maximum EP that fits: TP * PP(=1) * EP * CP <= benchmark_gpus
        max_ep_for_benchmark = benchmark_gpus // max(benchmark_tp * cp, 1)
        if max_ep_for_benchmark < 1:
            max_ep_for_benchmark = 1

        # EP should not exceed original EP
        benchmark_ep = min(benchmark_ep, max_ep_for_benchmark)

        # Always reduce num_experts proportionally to preserve
        # experts_per_rank.  This keeps per-GPU compute identical to the
        # target config so no analytical expert-correction is needed.
        # The A2A measurement at the reduced num_experts is representative
        # because total A2A traffic depends on EP, not num_experts.
        # The additive A2A delta (analytical_target - analytical_bench)
        # handles the EP scaling accurately.
        if num_experts is not None and benchmark_ep < ep:
            experts_per_rank = math.ceil(num_experts / ep)
            topk = getattr(original_config, "moe_router_topk", 2) or 2
            benchmark_num_experts = max(benchmark_ep * experts_per_rank, topk)
        else:
            benchmark_num_experts = num_experts

        benchmark_gpus_required = _calculate_min_gpus(benchmark_tp, benchmark_pp, benchmark_ep, cp)

        if benchmark_ep < ep:
            print(
                f"[Primus:Performance Projection] Reduced EP: {ep} → {benchmark_ep} "
                f"to fit on {benchmark_gpus} GPUs."
            )
            print(
                "[Primus:Performance Projection] Note: EP scaling will use decomposed A2A timing — "
                "measured compute is kept, only A2A is replaced analytically."
            )

    # Step 3: If still doesn't fit after EP reduction, reduce TP
    if benchmark_gpus_required > benchmark_gpus:
        print(
            f"[Primus:Performance Projection] After reducing PP to 1 and EP to {benchmark_ep}, "
            f"config still requires {benchmark_gpus_required} GPUs (TP={benchmark_tp}, CP={cp})."
        )
        print(f"[Primus:Performance Projection] Reducing TP to fit on {benchmark_gpus} GPUs...")
        print(
            "[Primus:Performance Projection] Note: TP reduction will scale compute by benchmark_tp/target_tp "
            "and add TP AllReduce overhead analytically."
        )

        # Find largest TP that fits: TP * PP(=1) * EP * CP <= benchmark_gpus
        max_tp_for_benchmark = benchmark_gpus // max(benchmark_ep * cp, 1)
        if max_tp_for_benchmark < 1:
            max_tp_for_benchmark = 1

        # TP must be a power of 2 and divide original TP
        benchmark_tp = 1
        for candidate in [max_tp_for_benchmark, max_tp_for_benchmark // 2, 1]:
            if candidate >= 1 and candidate <= max_tp_for_benchmark and tp % candidate == 0:
                benchmark_tp = candidate
                break

        benchmark_gpus_required = _calculate_min_gpus(benchmark_tp, benchmark_pp, benchmark_ep, cp)

        if benchmark_tp < tp:
            print(
                f"[Primus:Performance Projection] Reduced TP: {tp} → {benchmark_tp} "
                f"to fit on {benchmark_gpus} GPUs."
            )
            print(
                f"[Primus:Performance Projection] Will scale compute by {benchmark_tp}/{tp} = {benchmark_tp/tp:.4f} "
                f"and add TP AllReduce overhead when projecting to TP={tp}."
            )

    # Final validation
    if benchmark_gpus_required > benchmark_gpus:
        raise ValueError(
            f"[Primus:Performance Projection] Cannot reduce config to {benchmark_gpus} GPUs. "
            f"Even with PP=1, TP={benchmark_tp}, EP={benchmark_ep}, "
            f"configuration requires {benchmark_gpus_required} GPUs (CP={cp}). "
            f"Please reduce CP or use more benchmark GPUs."
        )

    # Modify the config for benchmarking
    original_config.pipeline_model_parallel_size = benchmark_pp
    # If benchmarking collapses PP to 1, force VPP/layout off to avoid
    # Megatron interleaved-schedule assertions.
    if benchmark_pp <= 1:
        if hasattr(original_config, "virtual_pipeline_model_parallel_size"):
            original_config.virtual_pipeline_model_parallel_size = 1
        if hasattr(original_config, "pipeline_model_parallel_layout"):
            original_config.pipeline_model_parallel_layout = None
    if benchmark_tp != tp:
        original_config.tensor_model_parallel_size = benchmark_tp

    # Also disable virtual pipeline stages (already done in _limit_layers_for_projection)
    for attr in (
        "num_layers_per_virtual_pipeline_stage",
        "num_virtual_stages_per_pipeline_rank",
    ):
        if hasattr(original_config, attr):
            setattr(original_config, attr, None)

    return {
        "adjusted": True,
        "original_pp": pp,
        "benchmark_pp": benchmark_pp,
        "original_nodes_required": nodes_required,
        "original_tp": tp,
        "benchmark_tp": benchmark_tp,
        "original_ep": ep,
        "benchmark_ep": benchmark_ep,
        "original_cp": cp,
        "original_num_experts": num_experts,
        "benchmark_num_experts": benchmark_num_experts,
        "benchmark_gpus": benchmark_gpus,
    }


def _estimate_pp_communication_overhead(training_config, pp_size, hardware_config_dict=None):
    """
    Estimate the PP P2P communication overhead for a given PP size.

    Args:
        training_config: Training configuration
        pp_size: Pipeline parallelism size
        hardware_config_dict: Optional hardware config

    Returns:
        float: Estimated PP communication time in ms per iteration
    """
    if pp_size <= 1 or at_ceiling("overlap"):
        return 0.0

    mp_config = training_config.model_parallel_config
    model_config = training_config.model_config
    runtime_config = training_config.runtime_config

    tp = mp_config.tensor_model_parallel_size
    ep = getattr(mp_config, "expert_model_parallel_size", 1)
    cp = getattr(mp_config, "context_model_parallel_size", 1)

    # Get hardware setup
    gpus_per_node = int(os.getenv("GPUS_PER_NODE", "8"))
    gpus_required = _calculate_min_gpus(tp, pp_size, ep, cp)
    num_nodes = (gpus_required + gpus_per_node - 1) // gpus_per_node

    # Get collective model args
    coll_args = get_default_args(
        num_nodes=num_nodes,
        gpus_per_node=gpus_per_node,
        tp=tp,
        pp=pp_size,
        ep=ep,
        cp=cp,
        hardware_config=hardware_config_dict,
    )

    # Calculate PP P2P communication
    hidden_size = model_config.hidden_size
    batch_size = runtime_config.micro_batch_size
    seq_len = runtime_config.sequence_length

    # Activation size for P2P
    p2p_size = batch_size * seq_len * hidden_size * 2  # BF16

    # Number of microbatches
    # DP = world_size / (TP × PP × CP) — EP excluded (borrows from DP via folding)
    global_batch_size = runtime_config.global_batch_size
    data_parallel_size = (num_nodes * gpus_per_node) // (tp * pp_size * cp)
    num_microbatches = global_batch_size // (batch_size * data_parallel_size)

    # P2P time: 2 * (PP-1) sends per microbatch (forward + backward)
    # Using sendrecv as approximation (no groups parameter for sendrecv)
    p2p_time_per_transfer = cm.sendrecv(coll_args, p2p_size)

    # Total P2P time per iteration
    # Forward: (PP-1) sends, Backward: (PP-1) sends
    # Times number of microbatches
    total_p2p_time_ms = 2 * (pp_size - 1) * num_microbatches * p2p_time_per_transfer / 1000

    return total_p2p_time_ms


def _get_deepep_overlap_efficiency(model_config):
    """Return the A2A-compute overlap efficiency for DeepEP/SyncFree.

    DeepEP alone achieves ~65% overlap.  SyncFree stages progressively
    eliminate CPU synchronisation stalls and use fully-async dispatch,
    yielding higher overlap efficiencies.
    """
    if at_ceiling("overlap"):
        return 1.0
    sync_free_stage = getattr(model_config, "turbo_sync_free_moe_stage", 0)
    if sync_free_stage >= 3:
        return 0.85
    if sync_free_stage >= 2:
        return 0.80
    if sync_free_stage >= 1:
        return 0.75
    return 0.65


def _compute_ep_mlp_scale(
    model_config,
    benchmark_ep,
    original_ep,
    original_num_experts=None,
    benchmark_num_experts=None,
):
    """
    Compute the MLP time scaling factor when EP changes, accounting for
    shared experts (EP-independent) vs routed experts.

    Key insight — per-GPU routed compute is EP-invariant
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    In Megatron MoE each GPU in the EP group processes the **same**
    micro-batch.  After A2A token redistribution every GPU ends up
    computing ``batch_tokens × topk`` total token-expert pairs,
    regardless of EP.  Therefore:

    * When ``_rescale_expert_parallelism`` adjusts ``num_experts``
      proportionally (preserving ``experts_per_rank``), the profiled /
      simulated MLP time already reflects the correct per-rank workload
      → **no scaling needed** (returns 1.0).

    * When EP changes but ``num_experts`` stays fixed (hypothetical —
      our rescaling always preserves experts_per_rank), the GEMM shapes
      change (fewer, larger GEMMs vs. more, smaller GEMMs) but total
      FLOPs remain identical.  We conservatively return 1.0 because the
      simple ``benchmark_ep / original_ep`` ratio does not capture GEMM-
      efficiency differences.

    Shared expert compute is constant regardless of EP (no A2A needed).

    Args:
        model_config: Model configuration.
        benchmark_ep: EP used during profiling / simulation.
        original_ep: EP of the target deployment.
        original_num_experts: Total expert count in the target config.
        benchmark_num_experts: Total expert count after rescaling
            (may differ from ``original_num_experts`` if
            ``_rescale_expert_parallelism`` adjusted it).

    Returns:
        float: Scale factor to apply to the profiled MLP time.
              1.0 when experts_per_rank is preserved (the common case).
    """
    if benchmark_ep == original_ep:
        return 1.0

    # Determine whether experts_per_rank was preserved by rescaling.
    # When it is, per-GPU routed compute is identical — no scaling.
    if original_num_experts is not None and benchmark_num_experts is not None:
        orig_epr = original_num_experts / original_ep
        bench_epr = benchmark_num_experts / benchmark_ep
        if abs(orig_epr - bench_epr) < 0.5:
            # experts_per_rank preserved — per-GPU routed compute unchanged.
            return 1.0

    # Fallback: per-GPU MoE routed compute is EP-invariant (A2A
    # redistributes tokens so each GPU processes batch_tokens × topk).
    # The simple benchmark_ep / original_ep ratio is NOT correct because
    # total FLOPs are constant; only GEMM shapes differ.  We return 1.0
    # rather than an inaccurate heuristic.
    return 1.0


def _estimate_a2a_per_layer_ms(training_config, ep, hardware_config_dict=None):
    """
    Estimate the analytical All-to-All (dispatch + combine) time per MoE
    layer per direction for a given EP configuration.

    The analytical model uses standard RCCL-style bandwidth parameters.
    When decomposed A2A benchmarking is available, the EP scaling code
    uses *ratio-based* scaling (measured × analytical_ratio) so the
    absolute accuracy of this model does not matter -- only the relative
    scaling between EP sizes needs to be correct.

    This function returns the analytical A2A communication time only.
    Routing overhead (token permutation) is kept separate and not included here.

    Args:
        training_config: Training configuration.
        ep: Expert parallelism size to estimate A2A for.
        hardware_config_dict: Optional hardware config.

    Returns:
        float: Estimated A2A time (dispatch + combine) per layer per
               direction in milliseconds.  Returns 0.0 when ``ep <= 1``.
    """
    if ep <= 1:
        return 0.0

    mp_config = training_config.model_parallel_config
    model_config = training_config.model_config
    runtime_config = training_config.runtime_config

    tp = mp_config.tensor_model_parallel_size
    pp = mp_config.pipeline_model_parallel_size
    cp = getattr(mp_config, "context_model_parallel_size", 1)

    gpus_per_node = int(os.getenv("GPUS_PER_NODE", "8"))
    gpus_required = _calculate_min_gpus(tp, pp, ep, cp)
    num_nodes = (gpus_required + gpus_per_node - 1) // gpus_per_node

    hw_overrides = dict(hardware_config_dict) if hardware_config_dict else {}

    coll_args = get_default_args(
        num_nodes=num_nodes,
        gpus_per_node=gpus_per_node,
        tp=tp,
        pp=pp,
        ep=ep,
        cp=cp,
        hardware_config=hw_overrides if hw_overrides else None,
    )

    hidden_size = model_config.hidden_size
    batch_size = runtime_config.micro_batch_size
    seq_len = runtime_config.sequence_length
    moe_router_topk = getattr(model_config, "moe_router_topk", 2)

    tokens_per_gpu = seq_len * batch_size // max(tp, 1)
    # #11: dispatch = FP8 tokens (quantized expert inputs) under FP8 training;
    # combine = BF16 (reduced expert outputs).  The old flat BF16 (*2) on
    # dispatch over-counted it by ~2x.
    disp_bpe = 1 if getattr(model_config, "fp8", None) else 2
    dispatch_size = tokens_per_gpu * hidden_size * moe_router_topk * disp_bpe
    combine_size = tokens_per_gpu * hidden_size * moe_router_topk * 2  # BF16

    # Analytical A2A communication time (base model only)
    a2a_dispatch = cm.alltoall(coll_args, dispatch_size, ep, groups=["ep"])
    a2a_combine = cm.alltoall(coll_args, combine_size, ep, groups=["ep"])
    return (a2a_dispatch + a2a_combine) / 1000  # ms


def _estimate_ep_communication_overhead(
    training_config, original_ep, benchmark_ep, hardware_config_dict=None
):
    """
    Estimate the additional EP All-to-All communication overhead when scaling
    from benchmark_ep to original_ep.

    This is the legacy delta-based approach used as a fallback when decomposed
    A2A timings are not available (e.g. simulation mode).

    Args:
        training_config: Training configuration
        original_ep: Original expert parallelism size (e.g., 16)
        benchmark_ep: Benchmark expert parallelism size (e.g., 8)
        hardware_config_dict: Optional hardware config

    Returns:
        tuple: (forward_overhead_ms, backward_overhead_ms) - additional time per MoE layer
    """
    if original_ep <= benchmark_ep:
        return 0.0, 0.0

    a2a_original = _estimate_a2a_per_layer_ms(training_config, original_ep, hardware_config_dict)
    a2a_benchmark = _estimate_a2a_per_layer_ms(training_config, benchmark_ep, hardware_config_dict)

    fwd_overhead = a2a_original - a2a_benchmark
    bwd_overhead = fwd_overhead  # Same for backward
    return fwd_overhead, bwd_overhead


def _estimate_tp_scaling(
    training_config,
    profiling_results,
    benchmark_tp,
    target_tp,
    hardware_config_dict=None,
):
    """
    Estimate per-layer time adjustments when TP was reduced for benchmarking.

    When benchmarking with fewer GPUs (e.g. single GPU with TP=1), the per-GPU
    compute is larger because each GPU handles a bigger share of the model.
    Scaling to the target TP involves:

    1. **Compute scaling**: Per-GPU compute decreases by ``benchmark_tp / target_tp``
       because each GPU processes a proportionally smaller tensor slice.
    2. **TP AllReduce delta**: The benchmark includes TP AllReduce for
       ``benchmark_tp`` (zero when benchmark_tp=1).  The target config requires
       TP AllReduce for ``target_tp``.  We add the delta.

    This function modifies ``profiling_results`` **in-place** to reflect the
    target TP configuration.

    Args:
        training_config: Training configuration (for sizes).
        profiling_results: Benchmark results dict (modified in-place).
        benchmark_tp: TP used during benchmarking.
        target_tp: TP for the target deployment.
        hardware_config_dict: Optional hardware config for communication.

    Returns:
        float: Total time adjustment in ms (positive means target is slower
               than benchmark, negative means target is faster — usually
               negative because TP scaling reduces per-GPU compute).
    """
    if benchmark_tp == target_tp:
        return 0.0

    is_rank_0 = int(os.getenv("RANK", "0")) == 0
    tp_compute_scale = benchmark_tp / target_tp  # < 1 means target has more TP

    # Estimate TP AllReduce overhead delta per layer.
    # TP AllReduce size = 2 × batch × seq_len × hidden_size × dtype_bytes
    # (AllReduce after column-parallel GEMM in attention + MLP)
    model_config = training_config.model_config
    runtime_config = training_config.runtime_config
    mp_config = training_config.model_parallel_config

    hidden_size = model_config.hidden_size
    batch_size = runtime_config.micro_batch_size
    seq_len = runtime_config.sequence_length

    # There are 2 TP AllReduces per transformer layer (attention output + MLP output)
    # Each AllReduce message = batch × seq_len × hidden_size × 2 bytes (BF16)
    ar_msg_size = batch_size * seq_len * hidden_size * 2  # BF16 bytes

    gpus_per_node = int(os.getenv("GPUS_PER_NODE", "8"))
    pp = mp_config.pipeline_model_parallel_size
    ep = getattr(mp_config, "expert_model_parallel_size", 1) or 1
    cp = getattr(mp_config, "context_parallel_size", 1) or 1

    # ── Analytical AllReduce estimates ──
    analytical_target_ar = 0.0
    if target_tp > 1:
        gpus_required = _calculate_min_gpus(target_tp, pp, ep, cp)
        num_nodes = max(1, (gpus_required + gpus_per_node - 1) // gpus_per_node)
        coll_args_target = get_default_args(
            num_nodes=num_nodes,
            gpus_per_node=gpus_per_node,
            tp=target_tp,
            pp=pp,
            ep=ep,
            cp=cp,
            hardware_config=hardware_config_dict,
        )
        analytical_target_ar = cm.allreduce(coll_args_target, ar_msg_size, target_tp) / 1000  # ms

    analytical_bench_ar = 0.0
    if benchmark_tp > 1:
        gpus_required_b = _calculate_min_gpus(benchmark_tp, 1, 1, 1)
        num_nodes_b = max(1, (gpus_required_b + gpus_per_node - 1) // gpus_per_node)
        coll_args_bench = get_default_args(
            num_nodes=num_nodes_b,
            gpus_per_node=gpus_per_node,
            tp=benchmark_tp,
            pp=1,
            ep=1,
            cp=1,
            hardware_config=hardware_config_dict,
        )
        analytical_bench_ar = cm.allreduce(coll_args_bench, ar_msg_size, benchmark_tp) / 1000  # ms

    # If measured TP AllReduce data is available from _benchmark_tp_allreduce_on_gpu,
    # anchor to the measured value and scale by the analytical ratio:
    #   target_AR = measured_AR(bench) × [analytical(target) / analytical(bench)]
    # This trusts the analytical model's relative scaling but preserves
    # the measured absolute calibration from real hardware.
    tp_ar_measured = profiling_results.get("_tp_allreduce_benchmark", {})
    measured_bench_data = tp_ar_measured.get(benchmark_tp, {}) if benchmark_tp > 1 else {}
    measured_target_data = tp_ar_measured.get(target_tp, {}) if target_tp > 1 else {}
    measured_bench_ar = measured_bench_data.get("measured_median_ms", 0) if measured_bench_data else 0
    measured_target_ar = measured_target_data.get("measured_median_ms", 0) if measured_target_data else 0

    # Determine final AR per-op values using best available data
    target_ar_per_op = 0.0
    benchmark_ar_per_op = 0.0
    ar_source = "analytical"

    if target_tp > 1 and measured_target_ar > 0:
        # Direct measurement at target TP size available (best case)
        target_ar_per_op = measured_target_ar
        ar_source = "measured (direct)"
    elif target_tp > 1 and measured_bench_ar > 0 and analytical_bench_ar > 0:
        # Ratio-based: anchor to measured benchmark, scale by analytical ratio
        ar_ratio = analytical_target_ar / analytical_bench_ar
        target_ar_per_op = measured_bench_ar * ar_ratio
        ar_source = f"ratio-based (measured×{ar_ratio:.3f})"
    elif target_tp > 1:
        target_ar_per_op = analytical_target_ar
        ar_source = "analytical (no measured data)"

    if benchmark_tp > 1 and measured_bench_ar > 0:
        benchmark_ar_per_op = measured_bench_ar
    elif benchmark_tp > 1:
        benchmark_ar_per_op = analytical_bench_ar

    # 2 AllReduce ops per dense layer (attention + MLP), 2 per MoE layer (attention + MLP)
    # MoE layers may have additional AllReduce for shared experts
    num_ar_ops_per_layer = 2
    ar_delta_per_layer = (target_ar_per_op - benchmark_ar_per_op) * num_ar_ops_per_layer

    if is_rank_0:
        print(f"[Primus:Performance Projection] TP Scaling: {benchmark_tp} → {target_tp}")
        print(f"  Compute scale factor: {tp_compute_scale:.4f}")
        print(f"  TP AllReduce source: {ar_source}")
        if measured_bench_ar > 0 or measured_target_ar > 0:
            print(
                f"  Measured AR: bench_tp={benchmark_tp} → {measured_bench_ar:.4f} ms, "
                f"target_tp={target_tp} → {measured_target_ar:.4f} ms"
            )
        print(
            f"  Analytical AR: bench_tp={benchmark_tp} → {analytical_bench_ar:.4f} ms, "
            f"target_tp={target_tp} → {analytical_target_ar:.4f} ms"
        )
        print(
            f"  TP AllReduce per op: benchmark={benchmark_ar_per_op:.4f} ms, target={target_ar_per_op:.4f} ms"
        )
        print(f"  TP AllReduce delta per layer ({num_ar_ops_per_layer} ops): {ar_delta_per_layer:.4f} ms")

    # Apply scaling to each layer in profiling_results
    total_adjustment_ms = 0.0
    layers_adjusted = 0
    for layer_idx, layer_data in profiling_results.items():
        if not isinstance(layer_data, dict):
            continue
        if layer_idx in ("embedding", "output"):
            # Embedding/output: scale compute by TP ratio, no AllReduce
            old_fwd = layer_data.get("forward_time_ms", 0)
            old_bwd = layer_data.get("backward_time_ms", 0)
            new_fwd = old_fwd * tp_compute_scale
            new_bwd = old_bwd * tp_compute_scale
            layer_data["forward_time_ms"] = new_fwd
            layer_data["backward_time_ms"] = new_bwd
            total_adjustment_ms += (new_fwd + new_bwd) - (old_fwd + old_bwd)
            continue
        if "forward_time_ms" not in layer_data:
            continue

        old_fwd = layer_data.get("forward_time_ms", 0)
        old_bwd = layer_data.get("backward_time_ms", 0)

        layer_type = layer_data.get("type", "dense")

        if layer_type == "moe":
            # MoE layers: only attention and shared experts scale with TP.
            # Routed experts (GroupedMLP) are sharded by EP, NOT TP, so their
            # compute does not change with TP.  We scale only the attention
            # portion and keep the MLP (dominated by routed experts) unchanged.
            attn_data = layer_data.get("attention", {})
            mlp_data = layer_data.get("mlp", {})

            attn_fwd = attn_data.get("forward_time_ms", 0) if isinstance(attn_data, dict) else 0
            attn_bwd = attn_data.get("backward_time_ms", 0) if isinstance(attn_data, dict) else 0
            mlp_fwd = mlp_data.get("forward_time_ms", 0) if isinstance(mlp_data, dict) else 0
            mlp_bwd = mlp_data.get("backward_time_ms", 0) if isinstance(mlp_data, dict) else 0

            # Residual time (layernorm, residual add, etc.)
            residual_fwd = old_fwd - attn_fwd - mlp_fwd
            residual_bwd = old_bwd - attn_bwd - mlp_bwd

            # Scale attention and residual by TP, keep MLP (routed experts) unchanged
            new_attn_fwd = attn_fwd * tp_compute_scale
            new_attn_bwd = attn_bwd * tp_compute_scale
            new_residual_fwd = residual_fwd * tp_compute_scale
            new_residual_bwd = residual_bwd * tp_compute_scale

            new_fwd = new_attn_fwd + mlp_fwd + new_residual_fwd + ar_delta_per_layer / 2
            new_bwd = new_attn_bwd + mlp_bwd + new_residual_bwd + ar_delta_per_layer / 2

            # Update sub-component times
            if isinstance(attn_data, dict):
                attn_data["forward_time_ms"] = new_attn_fwd
                attn_data["backward_time_ms"] = new_attn_bwd
            # MLP sub-component stays unchanged (routed experts dominate)

            if is_rank_0:
                print(
                    f"  MoE layer: attn fwd {attn_fwd:.2f}→{new_attn_fwd:.2f} ms (×{tp_compute_scale:.2f}), "
                    f"MLP fwd {mlp_fwd:.2f} ms (unchanged), "
                    f"total fwd {old_fwd:.2f}→{new_fwd:.2f} ms"
                )
        else:
            # Dense layers: scale entire compute by TP ratio
            new_fwd = old_fwd * tp_compute_scale + ar_delta_per_layer / 2  # half AR delta in fwd
            new_bwd = old_bwd * tp_compute_scale + ar_delta_per_layer / 2  # half AR delta in bwd

            # Also scale sub-component times if available
            for sub_key in ("attention", "mlp"):
                sub_data = layer_data.get(sub_key, {})
                if isinstance(sub_data, dict):
                    if "forward_time_ms" in sub_data:
                        sub_data["forward_time_ms"] = sub_data["forward_time_ms"] * tp_compute_scale
                    if "backward_time_ms" in sub_data:
                        sub_data["backward_time_ms"] = sub_data["backward_time_ms"] * tp_compute_scale

        layer_data["forward_time_ms"] = new_fwd
        layer_data["backward_time_ms"] = new_bwd

        total_adjustment_ms += (new_fwd + new_bwd) - (old_fwd + old_bwd)
        layers_adjusted += 1

    if is_rank_0:
        print(f"  Adjusted {layers_adjusted} transformer layer(s)")
        print(f"  Total per-microbatch time delta: {total_adjustment_ms:+.3f} ms")

    return total_adjustment_ms


def _extract_layer_type_timings(layer_results: dict) -> Dict[str, dict[str, float]]:
    if not layer_results:
        return {}
    type_timings: Dict[str, dict[str, float]] = {}
    for result in layer_results.values():
        layer_type = result.get("type")
        if layer_type not in ("dense", "moe"):
            continue
        if layer_type in type_timings:
            continue
        forward = float(result.get("forward_time_ms", 0.0) or 0.0)
        backward = float(result.get("backward_time_ms", 0.0) or 0.0)
        activation = float(result.get("activation_memory_bytes", 0.0) or 0.0) / _BYTES_PER_GB
        type_timings[layer_type] = {
            "forward": forward,
            "backward": backward,
            # wgrad is already included in the benchmarked backward time,
            # so set to 0 to avoid double-counting in the simulator
            "wgrad": 0.0,
            "activation": activation,
        }
    return type_timings


def _extract_cr_timings(layer_results: dict):
    """Map ``(layer_type, compress_ratio) -> timing`` for V4 cr-aware PP sim.

    DeepSeek-V4 attention cost varies sharply by compress ratio (cr0 dense/SWA,
    cr4 CSA, cr128 HCA — CSA is ~1.7× the cost of dense here), so the pipeline
    simulator must time each layer by its OWN cr instead of collapsing every MoE
    layer onto the first profiled representative. Returns ``(cr_timings,
    type_fallback)`` where ``type_fallback`` is the first-seen timing per type
    (used when a target cr was not among the profiled representatives).
    """
    cr_timings: Dict[tuple, dict] = {}
    type_fallback: Dict[str, dict] = {}
    for result in layer_results.values():
        if not isinstance(result, dict):
            continue
        layer_type = result.get("type")
        if layer_type not in ("dense", "moe"):
            continue
        entry = {
            "forward": float(result.get("forward_time_ms", 0.0) or 0.0),
            "backward": float(result.get("backward_time_ms", 0.0) or 0.0),
            # wgrad is already folded into the benchmarked backward time.
            "wgrad": 0.0,
            "activation": float(result.get("activation_memory_bytes", 0.0) or 0.0) / _BYTES_PER_GB,
        }
        cr = result.get("compress_ratio")
        if cr is not None:
            cr_timings.setdefault((layer_type, int(cr)), entry)
        type_fallback.setdefault(layer_type, entry)
    return cr_timings, type_fallback


def _add_io_layer_timings(chunk_timings: List[list[dict]], profiling_results: dict):
    if not chunk_timings:
        return

    embedding = profiling_results.get("embedding")
    if embedding and chunk_timings[0]:
        first_chunk = chunk_timings[0][0]
        first_chunk["fwd"] += embedding.get("forward_time_ms", 0.0) or 0.0
        emb_bwd = embedding.get("backward_time_ms", 0.0) or 0.0
        first_chunk["bwd"] += emb_bwd
        # wgrad already included in backward, don't add again
        first_chunk["activation"] += (embedding.get("activation_memory_bytes", 0.0) or 0.0) / _BYTES_PER_GB

    output = profiling_results.get("output")
    if output and chunk_timings[-1]:
        last_chunk = chunk_timings[-1][-1]
        last_chunk["fwd"] += output.get("forward_time_ms", 0.0) or 0.0
        out_bwd = output.get("backward_time_ms", 0.0) or 0.0
        last_chunk["bwd"] += out_bwd
        # wgrad already included in backward, don't add again
        last_chunk["activation"] += (output.get("activation_memory_bytes", 0.0) or 0.0) / _BYTES_PER_GB


def _normalized_recompute_layer_ids(mp_cfg) -> Optional[frozenset]:
    """Parse Megatron ``recompute_layer_ids`` into a set of global layer indices."""
    raw = getattr(mp_cfg, "recompute_layer_ids", None)
    if raw is None:
        return None
    if isinstance(raw, str):
        items = [x.strip() for x in raw.split(",") if x.strip()]
    elif isinstance(raw, (list, tuple, set, frozenset)):
        items = list(raw)
    else:
        return None
    if not items:
        return None
    return frozenset(int(x) for x in items)


def _recompute_layer_count(mp_cfg, total_layers: int) -> int:
    """Number of transformer layers that recompute forward during backward."""
    layer_ids = _normalized_recompute_layer_ids(mp_cfg)
    if layer_ids is not None:
        return len(layer_ids)
    return min(getattr(mp_cfg, "recompute_num_layers", 0) or 0, total_layers)


def _layer_needs_recompute_fwd_in_bwd(
    global_layer_idx: int,
    local_layer_idx: int,
    recompute_num_layers: int,
    recompute_layer_ids: Optional[frozenset],
    total_layers: int,
    pp_size: int,
    vpp_size: int,
    recompute_method: Optional[str] = None,
) -> bool:
    """Whether to add one forward pass into backward for this layer in the PP simulator.

    ``recompute_method == "uniform"`` is true full recompute: EVERY layer replays
    one forward in backward (recompute_num_layers is only the Megatron checkpoint
    group size, not a layer count).

    When ``recompute_layer_ids`` is set (Megatron selective block recompute), only
    those global indices are recomputed.

    Otherwise (``block``) Megatron ``recompute_num_layers`` is used.  Excel's column
    is often the *model-wide* total (e.g. 48 of 61).  When YAML carries that large
    total, use ``global_layer_idx < recompute_num_layers`` instead of per-chunk local.
    """
    if total_layers <= 0:
        return False
    if recompute_method == "uniform":
        return True
    if recompute_layer_ids is not None:
        return global_layer_idx in recompute_layer_ids
    if recompute_num_layers <= 0:
        return False
    pp_vpp = max(1, pp_size * vpp_size)
    typical_chunk_layers = max(4, (total_layers + pp_vpp - 1) // pp_vpp)
    if recompute_num_layers > typical_chunk_layers:
        return global_layer_idx < recompute_num_layers
    return local_layer_idx < recompute_num_layers


def _build_chunk_time_matrix(training_config, layer_results: dict) -> Optional[List[List[dict]]]:
    model_cfg = getattr(training_config, "model_config", None)
    mp_cfg = getattr(training_config, "model_parallel_config", None)
    if model_cfg is None or mp_cfg is None:
        return None

    total_layers = getattr(model_cfg, "num_layers", 0) or 0
    if total_layers <= 0:
        return None

    layer_type_pattern = getattr(model_cfg, "moe_pattern", None)
    if not isinstance(layer_type_pattern, (list, tuple)) or len(layer_type_pattern) != total_layers:
        layer_type_pattern = [0] * total_layers
    type_timings = _extract_layer_type_timings(layer_results)
    if not type_timings:
        return None
    # V4 cr-aware composition: time each target layer by its OWN compress ratio
    # (cr0/cr4/cr128) rather than collapsing all MoE layers onto the first
    # profiled representative. Without this the heavy CSA (cr4) layers — ~47% of
    # the 43-layer model — are mis-timed as light cr0 layers, which underestimates
    # per-layer compute by ~1.4× and inflates projected throughput.
    cr_timings, cr_type_fallback = _extract_cr_timings(layer_results)
    cr_raw = getattr(model_cfg, "compress_ratios", None)
    cr_schedule = None
    if cr_raw is not None and cr_timings:
        if isinstance(cr_raw, (list, tuple)):
            cr_schedule = [int(x) for x in cr_raw]
        elif isinstance(cr_raw, str):
            try:
                _ev = eval(cr_raw.strip(), {}, {})  # noqa: S307 — trusted config literal
                cr_schedule = [int(x) for x in _ev] if isinstance(_ev, (list, tuple)) else None
            except Exception:
                cr_schedule = None

    pp_size = getattr(mp_cfg, "pipeline_model_parallel_size", 1) or 1
    vpp_size = getattr(mp_cfg, "virtual_pipeline_model_parallel_size", 1) or 1
    tp_size = getattr(mp_cfg, "tensor_model_parallel_size", 1) or 1
    cp_size = getattr(mp_cfg, "context_model_parallel_size", 1) or 1
    ep_size = getattr(mp_cfg, "expert_model_parallel_size", 1) or 1

    decoder_first = getattr(mp_cfg, "decoder_first_pipeline_num_layers", None)
    decoder_last = getattr(mp_cfg, "decoder_last_pipeline_num_layers", None)
    pipeline_layout = getattr(mp_cfg, "pipeline_model_parallel_layout", None)

    mp_group = tp_size * cp_size * ep_size
    chunk_timings: List[list[dict]] = []
    for pp_rank in range(pp_size):
        stage_chunks = LanguageModelProfiler.get_virtual_stage_layers_for_rank(
            None,
            global_rank=pp_rank * mp_group,
            n_layers=total_layers,
            pp_size=pp_size,
            tp_size=tp_size,
            cp_size=cp_size,
            ep_size=ep_size,
            num_virtual_pipeline_stages=vpp_size,
            decoder_first_pipeline_num_layers=decoder_first,
            decoder_last_pipeline_num_layers=decoder_last,
            pipeline_model_parallel_layout=pipeline_layout,
        )
        if not stage_chunks:
            chunk_timings.append(
                [{"fwd": 0.0, "bwd": 0.0, "wgrad": 0.0, "activation": 0.0} for _ in range(vpp_size)]
            )
            continue

        if len(stage_chunks) != vpp_size:
            chunk_timings.append(
                [{"fwd": 0.0, "bwd": 0.0, "wgrad": 0.0, "activation": 0.0} for _ in range(vpp_size)]
            )
            continue

        # Get recomputation settings to account for extra forward pass during backward
        recompute_granularity = getattr(mp_cfg, "recompute_granularity", None)
        if getattr(mp_cfg, "recompute_measured_in_backward", False):
            recompute_granularity = None
        recompute_layer_ids = _normalized_recompute_layer_ids(mp_cfg)
        recompute_num_layers = getattr(mp_cfg, "recompute_num_layers", 0) or 0
        recompute_method = getattr(mp_cfg, "recompute_method", None)

        rank_chunks = []
        for chunk_layers in stage_chunks:
            chunk_entry = {"fwd": 0.0, "bwd": 0.0, "wgrad": 0.0, "activation": 0.0}
            for local_idx, layer_idx in enumerate(chunk_layers):
                layer_type = "moe" if layer_type_pattern[layer_idx] else "dense"
                metrics = None
                if cr_schedule is not None and 0 <= layer_idx < len(cr_schedule):
                    cr = int(cr_schedule[layer_idx])
                    metrics = cr_timings.get((layer_type, cr)) or cr_type_fallback.get(layer_type)
                if metrics is None:
                    metrics = type_timings.get(layer_type)
                if not metrics:
                    continue
                fwd_time = metrics["forward"]
                chunk_entry["fwd"] += fwd_time
                chunk_entry["bwd"] += metrics["backward"]
                chunk_entry["wgrad"] += metrics["wgrad"]
                chunk_entry["activation"] += metrics.get("activation", 0.0)

                # Recomputation: isolated layer bench times exclude block checkpoint
                # re-forward; add one measured fwd per recomputed layer here.
                if recompute_granularity == "full" and _layer_needs_recompute_fwd_in_bwd(
                    layer_idx,
                    local_idx,
                    recompute_num_layers,
                    recompute_layer_ids,
                    total_layers,
                    pp_size,
                    vpp_size,
                    recompute_method,
                ):
                    chunk_entry["bwd"] += fwd_time
            rank_chunks.append(chunk_entry)
        chunk_timings.append(rank_chunks)
    _add_io_layer_timings(chunk_timings, layer_results)
    return chunk_timings


def _compute_micro_batches(runtime_cfg, model_parallel_config) -> int:
    global_batch = getattr(runtime_cfg, "global_batch_size", None) or 1
    micro_batch = getattr(runtime_cfg, "micro_batch_size", None) or 1
    data_parallel_size = getattr(runtime_cfg, "data_parallel_size", None) or 1

    denominator = micro_batch * data_parallel_size
    if denominator <= 0:
        return 1
    return max(1, math.ceil(global_batch / denominator))


def _build_scheduler_sim_config(
    training_config,
    profiling_results,
    enable_zero_bubble=False,
    scheduler_algorithm="auto",
    p2p_time_ms=0.0,
):
    chunk_time_matrix = _build_chunk_time_matrix(training_config, profiling_results)
    assert chunk_time_matrix is not None

    # For zero-bubble scheduling, we need to split backward into B (input grad) and W (weight grad)
    # The zero-bubble scheduler schedules these separately to minimize pipeline bubbles.
    # Typically B and W are roughly equal in duration (each ~50% of total backward).
    needs_bw_split = enable_zero_bubble or scheduler_algorithm in (
        "zerobubble",
        "zerobubble-heuristic",
        "zbv-formatted",
        "zbv-greedy-half",
        "zbv-greedy-min",
        "all",
    )
    if needs_bw_split:
        print("[Primus:Performance Projection] Splitting backward time for zero-bubble scheduling:")
        print("  B (input grad) = 50% of backward, W (weight grad) = 50% of backward")
        for rank_chunks in chunk_time_matrix:
            for chunk in rank_chunks:
                total_bwd = chunk.get("bwd", 0.0)
                # Split: bwd becomes input gradient only, wgrad becomes weight gradient
                chunk["bwd"] = total_bwd * 0.5
                chunk["wgrad"] = total_bwd * 0.5

    if chunk_time_matrix:
        print("[Primus:Performance Projection] Per-chunk timings (ms):")
        for rank_idx, rank_chunks in enumerate(chunk_time_matrix):
            for chunk_idx, chunk in enumerate(rank_chunks):
                fwd = chunk.get("fwd", 0.0)
                bwd = chunk.get("bwd", 0.0)
                wgrad = chunk.get("wgrad", 0.0)
                activation = chunk.get("activation", 0.0)
                if needs_bw_split:
                    print(
                        f"  Rank {rank_idx:02d} Chunk {chunk_idx:02d} -> "
                        f"fwd={fwd:.2f} ms, bwd(B)={bwd:.2f} ms, wgrad(W)={wgrad:.2f} ms, activation={activation:.2f} GB"
                    )
                else:
                    print(
                        f"  Rank {rank_idx:02d} Chunk {chunk_idx:02d} -> "
                        f"fwd={fwd:.2f} ms, bwd={bwd:.2f} ms, activation={activation:.2f} GB"
                    )

    mp_cfg = training_config.model_parallel_config
    pp_size = getattr(mp_cfg, "pipeline_model_parallel_size", 1) or 1
    vpp_size = getattr(mp_cfg, "virtual_pipeline_model_parallel_size", 1) or 1
    print(f"pp_size: {pp_size}, vpp_size: {vpp_size}")

    micro_batches = _compute_micro_batches(training_config.runtime_config, mp_cfg)

    # Determine which algorithms to run
    schedulers = []

    if scheduler_algorithm == "all":
        # Run ALL applicable schedulers for comparison
        if vpp_size == 1:
            # ZB basic
            schedulers.append(
                {
                    "name": "zerobubble",
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.zerobubble.ScheduleZeroBubble",
                    "pp_size": pp_size,
                    "vpp_size": 1,
                    "micro_batches": micro_batches,
                }
            )
            # ZB heuristic (tries 8 combinations, picks best)
            cost_f = [chunk_time_matrix[r][0].get("fwd", 0.0) for r in range(pp_size)]
            cost_b = [chunk_time_matrix[r][0].get("bwd", 0.0) for r in range(pp_size)]
            cost_w = [chunk_time_matrix[r][0].get("wgrad", 0.0) for r in range(pp_size)]
            schedulers.append(
                {
                    "name": "zerobubble-heuristic",
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.zerobubble_heuristic.ScheduleZeroBubbleHeuristic",
                    "pp_size": pp_size,
                    "vpp_size": 1,
                    "micro_batches": micro_batches,
                    "cost_f": cost_f,
                    "cost_b": cost_b,
                    "cost_w": cost_w,
                    "cost_comm": 0.1,
                }
            )
        else:
            # VPP > 1: interleaved 1F1B
            schedulers.append(
                {
                    "name": "interleaved_1f1b",
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.interleaved_1f1b.ScheduleInterleaved1F1B",
                    "pp_size": pp_size,
                    "vpp_size": vpp_size,
                    "micro_batches": micro_batches,
                }
            )
            if vpp_size == 2:
                # ZBV schedulers are designed for VPP=2
                schedulers.append(
                    {
                        "name": "zbv-formatted",
                        "class": "primus.core.pipeline_parallel.scheduler.algorithms.zbv_formatted.ScheduleZBVFormatted",
                        "pp_size": pp_size,
                        "vpp_size": 2,
                        "micro_batches": micro_batches,
                    }
                )
                schedulers.append(
                    {
                        "name": "zbv-greedy-half",
                        "class": "primus.core.pipeline_parallel.scheduler.algorithms.zbv_greedy.ScheduleZBVGreedy",
                        "pp_size": pp_size,
                        "vpp_size": 2,
                        "micro_batches": micro_batches,
                        "memory_config": "half",
                    }
                )
                schedulers.append(
                    {
                        "name": "zbv-greedy-min",
                        "class": "primus.core.pipeline_parallel.scheduler.algorithms.zbv_greedy.ScheduleZBVGreedy",
                        "pp_size": pp_size,
                        "vpp_size": 2,
                        "micro_batches": micro_batches,
                        "memory_config": "min",
                    }
                )
        # NOTE: seaailab-ilp is handled separately in _run_pipeline_simulation (VPP=1 only)
        sched_names = [s["name"] for s in schedulers]
        if vpp_size == 1:
            sched_names.append("seaailab-ilp")
        print(
            f"[Primus:Performance Projection] Compare-all mode: running schedulers: {', '.join(sched_names)}"
        )

    elif scheduler_algorithm == "zerobubble-heuristic":
        if vpp_size > 1:
            print("[WARNING] zerobubble-heuristic requires VPP=1, falling back to interleaved_1f1b")
            schedulers.append(
                {
                    "name": "interleaved_1f1b",
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.interleaved_1f1b.ScheduleInterleaved1F1B",
                    "pp_size": pp_size,
                    "vpp_size": vpp_size,
                    "micro_batches": micro_batches,
                }
            )
        else:
            cost_f = [chunk_time_matrix[r][0].get("fwd", 0.0) for r in range(pp_size)]
            cost_b = [chunk_time_matrix[r][0].get("bwd", 0.0) for r in range(pp_size)]
            cost_w = [chunk_time_matrix[r][0].get("wgrad", 0.0) for r in range(pp_size)]
            schedulers.append(
                {
                    "name": "zerobubble-heuristic",
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.zerobubble_heuristic.ScheduleZeroBubbleHeuristic",
                    "pp_size": pp_size,
                    "vpp_size": 1,
                    "micro_batches": micro_batches,
                    "cost_f": cost_f,
                    "cost_b": cost_b,
                    "cost_w": cost_w,
                    "cost_comm": 0.1,
                }
            )

    elif scheduler_algorithm == "zerobubble":
        if vpp_size > 1:
            print("[WARNING] zerobubble requires VPP=1, falling back to interleaved_1f1b")
            schedulers.append(
                {
                    "name": "interleaved_1f1b",
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.interleaved_1f1b.ScheduleInterleaved1F1B",
                    "pp_size": pp_size,
                    "vpp_size": vpp_size,
                    "micro_batches": micro_batches,
                }
            )
        else:
            schedulers.append(
                {
                    "name": "zerobubble",
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.zerobubble.ScheduleZeroBubble",
                    "pp_size": pp_size,
                    "vpp_size": 1,
                    "micro_batches": micro_batches,
                }
            )

    elif scheduler_algorithm == "zbv-formatted":
        if vpp_size != 2:
            print(
                f"[WARNING] zbv-formatted requires VPP=2, but VPP={vpp_size}. Falling back to interleaved_1f1b"
            )
            schedulers.append(
                {
                    "name": "interleaved_1f1b",
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.interleaved_1f1b.ScheduleInterleaved1F1B",
                    "pp_size": pp_size,
                    "vpp_size": vpp_size,
                    "micro_batches": micro_batches,
                }
            )
        else:
            schedulers.append(
                {
                    "name": "zbv-formatted",
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.zbv_formatted.ScheduleZBVFormatted",
                    "pp_size": pp_size,
                    "vpp_size": 2,
                    "micro_batches": micro_batches,
                }
            )

    elif scheduler_algorithm in ("zbv-greedy-half", "zbv-greedy-min"):
        mem_cfg = "half" if scheduler_algorithm == "zbv-greedy-half" else "min"
        if vpp_size != 2:
            print(
                f"[WARNING] {scheduler_algorithm} requires VPP=2, but VPP={vpp_size}. Falling back to interleaved_1f1b"
            )
            schedulers.append(
                {
                    "name": "interleaved_1f1b",
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.interleaved_1f1b.ScheduleInterleaved1F1B",
                    "pp_size": pp_size,
                    "vpp_size": vpp_size,
                    "micro_batches": micro_batches,
                }
            )
        else:
            schedulers.append(
                {
                    "name": scheduler_algorithm,
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.zbv_greedy.ScheduleZBVGreedy",
                    "pp_size": pp_size,
                    "vpp_size": 2,
                    "micro_batches": micro_batches,
                    "memory_config": mem_cfg,
                }
            )

    elif scheduler_algorithm == "seaailab-ilp":
        # SeaAILab ILP is handled entirely in _run_pipeline_simulation
        # but we still need a fallback Primus scheduler for the sim config
        if enable_zero_bubble and vpp_size == 1:
            schedulers.append(
                {
                    "name": "zerobubble",
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.zerobubble.ScheduleZeroBubble",
                    "pp_size": pp_size,
                    "vpp_size": 1,
                    "micro_batches": micro_batches,
                }
            )
        elif vpp_size > 1:
            schedulers.append(
                {
                    "name": "interleaved_1f1b",
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.interleaved_1f1b.ScheduleInterleaved1F1B",
                    "pp_size": pp_size,
                    "vpp_size": vpp_size,
                    "micro_batches": micro_batches,
                }
            )
        else:
            schedulers.append(
                {
                    "name": "basic_1f1b",
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.basic_1f1b.Schedule1F1B",
                    "pp_size": pp_size,
                    "vpp_size": 1,
                    "micro_batches": micro_batches,
                }
            )

    else:
        # "auto" — current default behavior
        if enable_zero_bubble and vpp_size == 1:
            schedulers.append(
                {
                    "name": "zerobubble",
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.zerobubble.ScheduleZeroBubble",
                    "pp_size": pp_size,
                    "vpp_size": 1,
                    "micro_batches": micro_batches,
                }
            )
            print("[Primus:Performance Projection] Using zero-bubble scheduler (enable_zero_bubble=True)")
        elif vpp_size > 1:
            schedulers.append(
                {
                    "name": "interleaved_1f1b",
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.interleaved_1f1b.ScheduleInterleaved1F1B",
                    "pp_size": pp_size,
                    "vpp_size": vpp_size,
                    "micro_batches": micro_batches,
                }
            )
        else:
            schedulers.append(
                {
                    "name": "basic_1f1b",
                    "class": "primus.core.pipeline_parallel.scheduler.algorithms.basic_1f1b.Schedule1F1B",
                    "pp_size": pp_size,
                    "vpp_size": 1,
                    "micro_batches": micro_batches,
                }
            )

    return {
        "chunk_time_ms": chunk_time_matrix,
        "p2p_time_ms": p2p_time_ms,
        "output_dir": str(Path.cwd() / "pp_simulation_result"),
        "schedulers": schedulers,
    }


# Timeline of the most recent pipeline simulation, for the gradient-sync model.
_LAST_PIPELINE_TIMELINE: Dict[str, Any] = {}


def _last_backward_per_chunk(rank_result: Dict[str, Any]) -> List[Tuple[float, float]]:
    """(start, end) of each model chunk's final backward on one pipeline rank.

    Megatron launches a chunk's bucketed gradient reduce-scatter during the
    backward of its last microbatch (earlier microbatches run under no_sync).
    """
    last: Dict[int, Tuple[float, float]] = {}
    for start, end, chunk in zip(
        rank_result.get("bwd_start", []), rank_result.get("bwd_end", []), rank_result.get("bwd_chunk", [])
    ):
        if chunk not in last or end > last[chunk][1]:
            last[chunk] = (start, end)
    return [last[c] for c in sorted(last)]


def _microbatch_component_times(training_config, profiling_results) -> Dict[str, float]:
    """Per-microbatch fwd/bwd times of a layer, the output head (+loss) and the embedding."""
    by_type: Dict[str, Tuple[float, float]] = {}
    for key, data in profiling_results.items():
        if isinstance(key, int) and isinstance(data, dict) and "backward_time_ms" in data:
            by_type.setdefault(data.get("type", "dense"), (data["forward_time_ms"], data["backward_time_ms"]))
    pattern = list(getattr(training_config.model_config, "moe_pattern", None) or [])
    num_layers = training_config.model_config.num_layers
    num_moe = sum(1 for p in pattern if p == 1) if pattern else 0
    moe = by_type.get("moe", by_type.get("dense", (0.0, 0.0)))
    dense = by_type.get("dense", moe)
    layer_fwd = (num_moe * moe[0] + (num_layers - num_moe) * dense[0]) / max(1, num_layers)
    layer_bwd = (num_moe * moe[1] + (num_layers - num_moe) * dense[1]) / max(1, num_layers)
    out = profiling_results.get("output") or {}
    emb = profiling_results.get("embedding") or {}
    return {
        "layer_fwd": layer_fwd,
        "layer_bwd": layer_bwd,
        "output_fwd": out.get("forward_time_ms", 0.0),
        "output_bwd": out.get("backward_time_ms", 0.0),
        "embedding_fwd": emb.get("forward_time_ms", 0.0),
        "embedding_bwd": emb.get("backward_time_ms", 0.0),
    }


def _chunk_grad_buckets(
    layers: int,
    has_embedding: bool,
    has_output: bool,
    bucket_size: Optional[int],
    sizes: Dict[str, float],
    times: Dict[str, float],
) -> List[Tuple[float, float, float, float]]:
    """Megatron DDP buckets of one model chunk, in backward (reduce) order.

    Parameters are assigned to buckets in reverse registration order (output
    head first, embedding last) and never split, so a large tensor such as the
    vocabulary embedding closes the final bucket on its own. Dense and expert
    parameters live in separate buffers. Returns, per bucket,
    ``(bwd_ready_frac, fwd_use_frac, dense_params, expert_params)`` where the
    fractions locate the bucket within the chunk's backward / forward pass.
    """
    tensors = []  # (bwd_start, bwd_end, fwd_start, fwd_end, dense, expert) in backward order
    bwd_total = (
        layers * times["layer_bwd"]
        + (times["output_bwd"] if has_output else 0.0)
        + (times["embedding_bwd"] if has_embedding else 0.0)
    ) or 1.0
    fwd_total = (
        layers * times["layer_fwd"]
        + (times["output_fwd"] if has_output else 0.0)
        + (times["embedding_fwd"] if has_embedding else 0.0)
    ) or 1.0
    b = 0.0
    f = fwd_total
    if has_output:
        tensors.append((b, b + times["output_bwd"], f - times["output_fwd"], f, sizes["vocab"], 0.0))
        b += times["output_bwd"]
        f -= times["output_fwd"]
    for _ in range(layers):
        tensors.append(
            (b, b + times["layer_bwd"], f - times["layer_fwd"], f, sizes["dense"], sizes["expert"])
        )
        b += times["layer_bwd"]
        f -= times["layer_fwd"]
    if has_embedding:
        tensors.append((b, b + times["embedding_bwd"], 0.0, times["embedding_fwd"], sizes["vocab"], 0.0))

    buckets = []
    for kind in ("dense", "expert"):
        idx = 4 if kind == "dense" else 5
        acc, fwd_use = 0.0, None
        for t in tensors:
            if t[idx] <= 0:
                continue
            acc += t[idx]
            fwd_use = t[2] if fwd_use is None else min(fwd_use, t[2])
            if bucket_size and acc >= bucket_size:
                buckets.append(
                    (
                        t[1] / bwd_total,
                        fwd_use / fwd_total,
                        acc if idx == 4 else 0.0,
                        acc if idx == 5 else 0.0,
                    )
                )
                acc, fwd_use = 0.0, None
        if acc > 0:
            last = [t for t in tensors if t[idx] > 0][-1]
            buckets.append(
                (last[1] / bwd_total, fwd_use / fwd_total, acc if idx == 4 else 0.0, acc if idx == 5 else 0.0)
            )
    return buckets


def _exposed_overlapped_grad_sync_ms(
    training_config,
    message_info: Dict[str, Any],
    dp: int,
    profiling_results,
    compute_time_ms: float,
    time_includes_all_microbatches: bool,
) -> float:
    """Exposed DP gradient reduce + parameter all-gather under overlap_grad_reduce.

    Follows Megatron DDP: each model chunk's gradient buckets are reduced on a
    communication queue once ready during that chunk's last-microbatch
    backward (earlier microbatches run under no_sync). Only pipeline rank 0's
    first chunk is bucketed; every other chunk reduces its whole buffer once
    its backward ends. The optimizer waits for every rank, so the exposed
    reduce time is how far the slowest rank's queue runs past the end of
    compute. With overlap_param_gather the next iteration's all-gathers are
    dispatched at its start (first two chunks; later chunks one chunk ahead)
    and each forward waits for its bucket; without it the all-gather runs
    synchronously after the optimizer.
    """
    mp_config = training_config.model_parallel_config
    model_config = training_config.model_config
    pp = mp_config.pipeline_model_parallel_size or 1
    vpp = getattr(mp_config, "virtual_pipeline_model_parallel_size", None) or 1
    tp = mp_config.tensor_model_parallel_size or 1
    cp = getattr(mp_config, "context_model_parallel_size", 1) or 1
    ep = getattr(mp_config, "expert_model_parallel_size", 1) or 1
    gpus_per_node = int(os.getenv("GPUS_PER_NODE", "8"))
    use_dist_opt = getattr(mp_config, "use_distributed_optimizer", False)
    grad_bytes = 2 if getattr(mp_config, "grad_reduce_in_bf16", False) else 4

    sizes = {
        "dense": message_info.get("dense_params_per_layer", 0.0),
        "expert": message_info.get("expert_params_per_layer", 0.0),
        "vocab": message_info.get("vocab_params", 0.0),
    }
    # Per-parameter cost of the reduce (reduce-scatter, or all-reduce without
    # the distributed optimizer) and of the parameter all-gather, per group.
    # Analytical all-reduce = reduce-scatter + all-gather of equal volume;
    # groups inside one node use the bandwidths measured on the benchmark node.
    reduce_share = 0.5 if use_dist_opt else 1.0
    cost = {}
    measured = (
        profiling_results.get("_dp_reduce_scatter_benchmark") if isinstance(profiling_results, dict) else None
    )
    expert_dp = max(1, dp * cp // ep)
    for kind, group, span, ar_per_param in (
        ("dense", dp, tp * cp * dp, message_info.get("non_expert_ar_ms_per_param", 0.0)),
        ("expert", expert_dp, tp * ep * expert_dp, message_info.get("expert_ar_ms_per_param", 0.0)),
    ):
        reduce_ms, gather_ms = ar_per_param * reduce_share, ar_per_param * 0.5
        if group <= 1:
            reduce_ms = gather_ms = 0.0
        elif measured and span <= gpus_per_node and measured.get("reduce_scatter_busbw_gbps"):
            share = (group - 1) / group * 1e3 / 1e9
            reduce_ms = share * grad_bytes / measured["reduce_scatter_busbw_gbps"]
            gather_ms = share * 2 / measured["all_gather_busbw_gbps"]  # bf16 params
            if not use_dist_opt:
                reduce_ms += gather_ms
        cost[kind] = (reduce_ms, gather_ms)

    times = _microbatch_component_times(training_config, profiling_results)
    num_layers = model_config.num_layers
    layers_per_chunk = num_layers / (pp * vpp)
    untied = message_info.get("untied_embeddings", True)

    timeline = _LAST_PIPELINE_TIMELINE if (time_includes_all_microbatches and pp > 1) else {}
    step_end = timeline.get("step_time_ms") or compute_time_ms
    bwd_windows = timeline.get("last_backward")
    fwd_windows = timeline.get("first_forward")
    if not bwd_windows:
        bwd = num_layers * times["layer_bwd"] + times["output_bwd"] + times["embedding_bwd"]
        fwd = num_layers * times["layer_fwd"] + times["output_fwd"] + times["embedding_fwd"]
        bwd_windows = [[(step_end - bwd, step_end)]]
        fwd_windows = [[(0.0, fwd)]]

    reduce_finish = step_end
    gather_delay = 0.0
    gather_sync_ms = 0.0
    for rank, windows in enumerate(bwd_windows):
        layers = round(layers_per_chunk * len(windows))
        rank_params = layers * (sizes["dense"] + sizes["expert"])
        rank_params += sizes["vocab"] * ((rank == 0) + (rank == pp - 1 and untied))
        bucket_size = getattr(mp_config, "ddp_bucket_size", None)
        if getattr(mp_config, "ddp_num_buckets", None):
            bucket_size = rank_params // mp_config.ddp_num_buckets
        if not bucket_size:
            bucket_size = max(40_000_000, 1_000_000 * dp * cp)

        reduces, gathers = [], []
        for chunk, (bwd_start, bwd_end) in enumerate(windows):
            virtual_stage = chunk * pp + rank
            bucketed = rank == 0 and chunk == 0
            buckets = _chunk_grad_buckets(
                round(layers_per_chunk),
                has_embedding=virtual_stage == 0,
                has_output=virtual_stage == pp * vpp - 1,
                bucket_size=bucket_size if bucketed else None,
                sizes=sizes,
                times=times,
            )
            fwd_start, fwd_end = fwd_windows[rank][chunk] if chunk < len(fwd_windows[rank]) else (0.0, 0.0)
            dispatch = 0.0 if chunk < 2 else fwd_windows[rank][chunk - 1][0]
            for bwd_frac, fwd_frac, dense_n, expert_n in buckets:
                reduce_ms = dense_n * cost["dense"][0] + expert_n * cost["expert"][0]
                gather_ms = dense_n * cost["dense"][1] + expert_n * cost["expert"][1]
                reduces.append((bwd_start + (bwd_end - bwd_start) * bwd_frac, reduce_ms))
                gathers.append((dispatch, fwd_start + (fwd_end - fwd_start) * fwd_frac, gather_ms))

        free = 0.0
        for ready, ms in sorted(reduces):
            free = max(free, ready) + ms
        reduce_finish = max(reduce_finish, free)

        if use_dist_opt:
            if getattr(mp_config, "overlap_param_gather", False):
                free = 0.0
                for dispatch, use, ms in sorted(gathers, key=lambda g: (g[0], g[1])):
                    free = max(free, dispatch) + ms
                    gather_delay = max(gather_delay, free - use)
            else:
                gather_sync_ms = max(gather_sync_ms, sum(g[2] for g in gathers))

    exposed = (reduce_finish - step_end) + max(0.0, gather_delay) + gather_sync_ms
    print(
        f"  [Grad sync] reduce tail {reduce_finish - step_end:.1f} ms, "
        f"param all-gather stall {max(0.0, gather_delay) + gather_sync_ms:.1f} ms"
    )
    return exposed


# Compute kernels overlapping an RCCL collective run ~20% slower than the same
# kernels alone (Llama 3.1 8B BF16: +22%, Qwen 2.5 7B FP8: +21%, MI325X traces).
# Under Megatron's overlap_grad_reduce the bucketed reduce-scatter, itself slowed
# by the compute, stays in flight for 64-100% of the last microbatch's backward.
_MEGATRON_DDP_OVERLAP_SLOWDOWN = 0.2


def _megatron_ddp_overlap_contention_ms(
    training_config, message_info: Dict[str, Any], dp: int, profiling_results
) -> float:
    """Per-iteration slowdown of the backward that overlaps Megatron's DDP gradient reduce.

    Scaled by the share of gradients the data-parallel group reduces: experts
    sharded across the whole DP group (EP == DP) have nothing to reduce.
    """
    mp_config = training_config.model_parallel_config
    if getattr(training_config, "framework", None) != "megatron" or dp <= 1:
        return 0.0
    if getattr(mp_config, "use_torch_fsdp2", False):
        return 0.0
    dense = message_info.get("dense_params_per_layer", 0.0)
    expert = message_info.get("expert_params_per_layer", 0.0)
    if dense + expert <= 0:
        return 0.0
    cp = getattr(mp_config, "context_model_parallel_size", 1) or 1
    ep = getattr(mp_config, "expert_model_parallel_size", 1) or 1
    reduced = dense + (expert if dp * cp // ep > 1 else 0.0)
    pp = mp_config.pipeline_model_parallel_size or 1
    times = _microbatch_component_times(training_config, profiling_results)
    stage_bwd = training_config.model_config.num_layers / pp * times["layer_bwd"]
    return _MEGATRON_DDP_OVERLAP_SLOWDOWN * stage_bwd * reduced / (dense + expert)


def _first_forward_per_chunk(rank_result: Dict[str, Any]) -> List[Tuple[float, float]]:
    """(start, end) of each model chunk's first forward on one pipeline rank."""
    first: Dict[int, Tuple[float, float]] = {}
    for start, end, chunk in zip(
        rank_result.get("fwd_start", []), rank_result.get("fwd_end", []), rank_result.get("fwd_chunk", [])
    ):
        if chunk not in first or start < first[chunk][0]:
            first[chunk] = (start, end)
    return [first[c] for c in sorted(first)]


def _mix_attention_window_variants(profiling_results, training_config) -> None:
    """Weight windowed/full attention timings by the full model's layer pattern.

    Alternating sliding-window models (windowed on odd 1-indexed layers)
    benchmark both attention variants on one representative layer; the
    per-layer times used downstream are the layer-count-weighted mix.
    """
    num_layers = training_config.model_config.num_layers
    windowed = (num_layers + 1) // 2 / num_layers
    seen = set()
    for data in profiling_results.values():
        if not isinstance(data, dict) or id(data) in seen:
            continue
        seen.add(id(data))
        attn = data.get("attention") or {}
        variants = attn.get("window_variants")
        if not variants or attn.get("window_mix") is not None:
            continue
        for phase in ("forward_time_ms", "backward_time_ms"):
            mixed = windowed * variants["windowed"][phase] + (1 - windowed) * variants["full"][phase]
            data[phase] += mixed - attn[phase]
            attn[phase] = mixed
        attn["window_mix"] = windowed
    if (
        seen
        and int(os.getenv("RANK", "0")) == 0
        and any(
            isinstance(d, dict) and (d.get("attention") or {}).get("window_mix") is not None
            for d in profiling_results.values()
        )
    ):
        print(
            f"[Primus:Performance Projection] Attention: windowed/full variants weighted "
            f"{windowed:.3f}/{1 - windowed:.3f} over {num_layers} layers"
        )


def _pp_p2p_transfer_ms(training_config, world_size, gpus_per_node, pp_size, hw, gpu_arch=None) -> float:
    """Latency + bytes / bandwidth of one pipeline send (activation or its grad).

    Megatron orders ranks tp-cp-ep-dp-pp, so neighbouring stages are
    ``world_size / pp`` ranks apart: inter-node once a stage spans a node.
    """
    if pp_size <= 1:
        return 0.0
    rt = training_config.runtime_config
    mc = training_config.model_config
    mp = training_config.model_parallel_config
    tp = getattr(mp, "tensor_model_parallel_size", 1) or 1
    cp = getattr(mp, "context_model_parallel_size", 1) or 1
    tokens = (getattr(rt, "micro_batch_size", 1) or 1) * (getattr(rt, "sequence_length", 0) or 0) // cp
    if getattr(mp, "sequence_parallel", False):
        tokens //= tp
    nbytes = tokens * mc.hidden_size * 2
    coll = get_default_args(
        num_nodes=max(1, world_size // gpus_per_node),
        gpus_per_node=gpus_per_node,
        pp=pp_size,
        hardware_config=hw,
        gpu_arch=gpu_arch,
    )
    if world_size // pp_size >= gpus_per_node:
        bw_gbps, lat_us = coll.pod_bw, coll.pod_lat
    else:
        bw_gbps, lat_us = coll.node_bw, coll.node_lat
    return lat_us / 1e3 + nbytes / (bw_gbps * 1e9) * 1e3


def _report_simulation_results(sim_results, training_config):
    """
    Report simulation results and return the step time.

    Returns:
        float: Step time in ms, or None if no results
    """
    if not sim_results:
        return None

    runtime_config = training_config.runtime_config
    seq_len = getattr(runtime_config, "sequence_length", None)
    micro_batch_size = getattr(runtime_config, "micro_batch_size", None)

    step_time_ms = None
    for sim in sim_results:
        summary = (sim or {}).get("summary") or {}
        step_time_ms = summary.get("step_time_ms")
        micro_batches = summary.get("micro_batches") or 1
        num_gpus = summary.get("pp_size")
        summary.get("rank_totals") or []

        per_rank = sim.get("per_rank") or []
        _LAST_PIPELINE_TIMELINE.clear()
        _LAST_PIPELINE_TIMELINE.update(
            step_time_ms=step_time_ms,
            last_backward=[_last_backward_per_chunk(r) for r in per_rank],
            first_forward=[_first_forward_per_chunk(r) for r in per_rank],
        )
        mp_cfg = training_config.model_parallel_config
        param_mem_cache: Dict[int, float] = {}
        rank_stats = []
        for rank_idx, scheduled_layers in enumerate(per_rank):
            fwd_time = sum(
                end - start
                for start, end in zip(
                    scheduled_layers.get("fwd_start", []),
                    scheduled_layers.get("fwd_end", []),
                )
            )
            bwd_time = sum(
                end - start
                for start, end in zip(
                    scheduled_layers.get("bwd_start", []),
                    scheduled_layers.get("bwd_end", []),
                )
            )
            wgrad_time = sum(
                end - start
                for start, end in zip(
                    scheduled_layers.get("wgrad_start", []),
                    scheduled_layers.get("wgrad_end", []),
                )
            )
            total_layer_time = fwd_time + bwd_time + wgrad_time
            bubble_time = max(0.0, step_time_ms - total_layer_time)
            bubble_ratio = bubble_time / step_time_ms

            activation_trace = scheduled_layers.get("activation_memory_usage") or []
            peak_activation = (
                max(activation_trace) if activation_trace else scheduled_layers.get("memory", 0.0)
            )

            # Map rank_idx to pipeline rank (rank_idx // vpp_size)
            vpp_size = mp_cfg.virtual_pipeline_model_parallel_size or 1
            pp_rank = rank_idx // vpp_size
            if pp_rank not in param_mem_cache:
                param_mem_cache[pp_rank] = _get_parameter_memory(training_config, pp_rank)
            param_mem_gb = param_mem_cache[pp_rank]
            total_peak_gb = peak_activation + param_mem_gb
            rank_stats.append(
                (
                    rank_idx,
                    bubble_time,
                    bubble_ratio,
                    peak_activation,
                    param_mem_gb,
                    total_peak_gb,
                )
            )

        tokens_per_step = seq_len * micro_batch_size * micro_batches
        tokens_per_gpu_sec = tokens_per_step * 1000 / step_time_ms / num_gpus
        scheduler_name = sim.get("name", "unknown")
        print(
            f"Scheduler '{scheduler_name}': {tokens_per_gpu_sec:,.2f} tokens/GPU/s "
            f"(step_time={step_time_ms:.2f}ms, seq_len={seq_len}, "
            f"micro_batch={micro_batch_size}, micro_batches={micro_batches})"
        )
        for rank_info in rank_stats:
            (
                rank_idx,
                bubble_time,
                bubble_ratio,
                peak_activation,
                param_mem_gb,
                total_peak_gb,
            ) = rank_info
            print(
                f"  Rank {rank_idx:02d} bubble: {bubble_time:.2f} ms "
                f"(ratio={bubble_ratio:.2%}), "
                f"activation_peak={peak_activation:.2f} GB, "
                f"param_memory={param_mem_gb:.2f} GB, "
                f"total_peak={total_peak_gb:.2f} GB"
            )

    return step_time_ms


def _reduction_info_from_artifact_metadata(metadata: Dict[str, Any], gpus_per_node: int) -> Dict[str, Any]:
    """Reconstruct a ``reduction_info`` dict from a loaded artifact's metadata.

    Used by the perf launcher's ``--load-benchmark`` path: the artifact
    persisted by an earlier bench run contains everything we need to
    rebuild the reduction-info shape that downstream projection logic
    expects, without re-running ``_calculate_single_node_config``.
    """
    benchmark_pp = int(metadata.get("benchmark_pp", 1) or 1)
    benchmark_tp = int(metadata.get("benchmark_tp", 1) or 1)
    benchmark_ep = int(metadata.get("benchmark_ep", 1) or 1)
    benchmark_gpus = int(metadata.get("benchmark_gpus", 1) or 1)
    original_pp = int(metadata.get("original_pp", benchmark_pp) or benchmark_pp)
    original_tp = int(metadata.get("original_tp", benchmark_tp) or benchmark_tp)
    original_ep = int(metadata.get("original_ep", benchmark_ep) or benchmark_ep)
    original_cp = int(metadata.get("original_cp", 1) or 1)
    original_num_experts = metadata.get("original_num_experts")
    benchmark_num_experts = metadata.get("benchmark_num_experts")

    adjusted = original_pp != benchmark_pp or original_tp != benchmark_tp or original_ep != benchmark_ep
    gpus_required = _calculate_min_gpus(original_tp, original_pp, original_ep, original_cp)
    nodes_required = (gpus_required + max(1, gpus_per_node) - 1) // max(1, gpus_per_node)

    return {
        "adjusted": adjusted,
        "benchmark_pp": benchmark_pp,
        "benchmark_tp": benchmark_tp,
        "benchmark_ep": benchmark_ep,
        "benchmark_gpus": benchmark_gpus,
        "benchmark_num_experts": benchmark_num_experts,
        "original_pp": original_pp,
        "original_tp": original_tp,
        "original_ep": original_ep,
        "original_cp": original_cp,
        "original_num_experts": original_num_experts,
        "original_nodes_required": nodes_required,
        "bench_training_config_summary": metadata.get("bench_training_config_summary"),
    }


def _summarize_bench_training_config(training_config) -> Dict[str, Any]:
    """Capture a small summary of the bench-shaped training config.

    Saved in the artifact metadata so the memory-projection extrapolator
    can rehydrate a bench-shaped ``TrainingConfig`` from a stored
    artifact (without needing the original primus YAML at load time).
    """
    mc = training_config.model_config
    mp = training_config.model_parallel_config
    rt = training_config.runtime_config
    return {
        "num_layers": getattr(mc, "num_layers", 0),
        "moe_pattern": list(getattr(mc, "moe_pattern", []) or []),
        "num_experts": getattr(mc, "num_experts", 0),
        "tensor_model_parallel_size": getattr(mp, "tensor_model_parallel_size", 1),
        "pipeline_model_parallel_size": getattr(mp, "pipeline_model_parallel_size", 1),
        "virtual_pipeline_model_parallel_size": getattr(mp, "virtual_pipeline_model_parallel_size", 1),
        "context_model_parallel_size": getattr(mp, "context_model_parallel_size", 1),
        "expert_model_parallel_size": getattr(mp, "expert_model_parallel_size", 1),
        "recompute_granularity": getattr(mp, "recompute_granularity", None),
        "recompute_num_layers": getattr(mp, "recompute_num_layers", 0),
        "recompute_layer_ids": (
            sorted(_normalized_recompute_layer_ids(mp))
            if _normalized_recompute_layer_ids(mp) is not None
            else None
        ),
        "micro_batch_size": getattr(rt, "micro_batch_size", 1),
        "sequence_length": getattr(rt, "sequence_length", 0),
        "global_batch_size": getattr(rt, "global_batch_size", 1),
    }


def _build_runtime_primus_config(legacy_primus_config, args, module_name="pre_trainer"):
    """Adapt the (already-mutated) legacy PrimusConfig into a runtime-shaped config.

    Performance projection loads config via the legacy ``PrimusConfig`` and mutates
    the flat ``pre_trainer`` module in place (layer limiting, EP rescale, turbo /
    overlap overrides, ...). The core runtime, however, consumes the normalized
    ``cfg.modules[*].params`` shape. This helper reuses the runtime loader to build
    a correct scaffold (exp_root_path / exp_meta_info / platform / ...), then swaps
    in the mutated ``pre_trainer`` module normalized to the runtime shape, so the
    benchmark model is built from exactly the mutated config.
    """
    from pathlib import Path

    from primus.core.config.primus_config import (
        _normalize_module_for_runtime,
        load_primus_config,
    )
    from primus.core.projection.frameworks import apply_bench_overrides

    # The driver's edits so far are written in the projection's flat vocabulary.
    # For a backend that builds from its own namespaces (TorchTitan, MaxText),
    # translate them back before the model is built, or the model will be the
    # full-size one the YAML asked for rather than the bench-sized one.
    apply_bench_overrides(legacy_primus_config, module_name)

    runtime_cfg = load_primus_config(Path(args.config), args)
    normalized = _normalize_module_for_runtime(
        legacy_primus_config.get_module_config(module_name), module_name
    )

    modules = list(getattr(runtime_cfg, "modules", []) or [])
    replaced = False
    for i, m in enumerate(modules):
        if getattr(m, "name", None) == module_name:
            modules[i] = normalized
            replaced = True
            break
    if not replaced:
        modules.append(normalized)
    runtime_cfg.modules = modules
    return runtime_cfg


def _optimizer_shard_elems(model_chunks) -> Dict[str, int]:
    """Parameter counts this rank's optimizer steps, split by sync group.

    Megatron tags expert parameters with ``allreduce=False``; the distributed
    optimizer shards dense parameters over the DP group and expert parameters
    over the expert-DP group.
    """
    dense = expert = 0
    sharded = False
    for chunk in model_chunks:
        for p in chunk.parameters():
            if not p.requires_grad:
                continue
            # FSDP parameters are DTensors; the optimizer steps only the local shard.
            numel = p.to_local().numel() if hasattr(p, "to_local") else p.numel()
            sharded = sharded or hasattr(p, "to_local")
            if getattr(p, "allreduce", True):
                dense += numel
            else:
                expert += numel
    dp = edp = 1
    try:
        from megatron.core import parallel_state as ps

        dp = ps.get_data_parallel_world_size()
        edp = ps.get_expert_data_parallel_world_size()
    except Exception:  # noqa: BLE001
        pass
    return {"dense_params": dense, "expert_params": expert, "dp": dp, "expert_dp": edp, "sharded": sharded}


def _inner_torch_optimizers(optimizer):
    found = []
    for opt in getattr(optimizer, "chained_optimizers", None) or [optimizer]:
        inner = getattr(opt, "optimizer", None)
        if inner is not None and hasattr(inner, "param_groups"):
            found.append(inner)
        # TorchTitan's OptimizersContainer holds one torch optimizer per model part.
        for inner in getattr(opt, "optimizers", None) or []:
            if hasattr(inner, "param_groups"):
                found.append(inner)
    return found


def _optimizer_per_element_ms(optimizer, numel: int = 1 << 28) -> Optional[float]:
    """Time the per-element work of one distributed-optimizer step on a dummy shard.

    Runs the same inner optimizer class over ``numel`` fp32 main params, plus
    the elementwise passes Megatron's step makes per shard element: copy the
    reduced bf16 gradient into the fp32 main grad, the grad-norm read, and the
    copy of the updated main param back into the bf16 model param.
    """
    import torch

    inners = _inner_torch_optimizers(optimizer)
    if not inners:
        return None
    inner = inners[0]
    try:
        main = torch.zeros(numel, dtype=torch.float32, device="cuda", requires_grad=True)
        main.grad = torch.randn(numel, dtype=torch.float32, device="cuda")
        model_grad = torch.randn(numel, dtype=torch.bfloat16, device="cuda")
        model_param = torch.empty(numel, dtype=torch.bfloat16, device="cuda")
        defaults = {k: v for k, v in inner.defaults.items() if k in ("lr", "betas", "eps", "weight_decay")}
        try:
            dummy = type(inner)([main], **defaults)
        except Exception:  # noqa: BLE001
            dummy = torch.optim.AdamW([main], fused=True, **defaults)

        def _step():
            main.grad.copy_(model_grad)
            torch.linalg.vector_norm(main.grad)
            dummy.step()
            model_param.copy_(main.detach())

        for _ in range(3):
            _step()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        # The result is multiplied by the full model's shard size (billions of elements), so
        # one disturbed window would dominate the projected step: keep the fastest of 3 rounds.
        rounds = []
        for _ in range(3):
            start.record()
            for _ in range(5):
                _step()
            end.record()
            torch.cuda.synchronize()
            rounds.append(start.elapsed_time(end) / 5 / numel)
        return min(rounds)
    except Exception:  # noqa: BLE001
        return None


def _optimizer_step_elems(dense_params, expert_params, dp, expert_dp, distributed) -> float:
    if not distributed:
        return float(dense_params + expert_params)
    return dense_params / max(1, dp) + expert_params / max(1, expert_dp)


def _run_hardware_calibration(training_config, framework, rank, args):
    """Measure this rank's effective compute clock and STREAM bandwidth.

    Returns ``None`` when calibration is skipped -- decided identically on
    every rank, since the payload is later gathered collectively -- and an
    ``{"error": ...}`` payload when it fails, so a failing rank still joins
    the gather.
    """
    from primus.core.projection.hardware_calibration import (
        calibration_skip_reason,
        run_hardware_calibration,
    )

    reason = calibration_skip_reason(args)
    if reason is None and get_bench_runner(framework) is not None:
        # JAX backends own the device through XLA; torch must not touch it.
        reason = f"{framework} is not benchmarked through torch"
    if reason is not None:
        if rank == 0:
            print(f"{_HW_TAG} Skipping compute-clock / memory-bandwidth calibration ({reason})")
        return None

    if rank == 0:
        print(f"{_HW_TAG} Measuring effective compute clock (workload GEMMs) and STREAM bandwidth...")
    try:
        return run_hardware_calibration(
            training_config,
            gemm_backend=getattr(args, "gemm_backend", None),
            gpu_arch=getattr(args, "gpu_arch", None),
        )
    except Exception as exc:
        print(f"{_HW_TAG} WARNING: rank {rank} calibration failed: {type(exc).__name__}: {exc}")
        return {"error": f"{type(exc).__name__}: {exc}"}


def _apply_calibrated_hbm_bandwidth(hw_calibration, rank):
    """Price the projection's memory-bound terms at the bench GPUs' measured bandwidth.

    Uses the derated STREAM result (see ``hardware_calibration.stream_bandwidth``)
    unless ``--hbm-bandwidth-gbps`` / ``PRIMUS_HBM_BANDWIDTH_GBPS`` already set
    one.  Every rank holds the same gathered per-rank list, so all ranks pick
    the same value.
    """
    from primus.core.projection.hardware_calibration import (
        calibrated_model_hbm_bandwidth_gbps,
    )

    try:
        gbps = calibrated_model_hbm_bandwidth_gbps(hw_calibration)
    except ValueError as exc:
        if rank == 0:
            print(f"{_HW_TAG} WARNING: not using the calibrated HBM bandwidth: {exc}")
        return
    if gbps is None:
        return
    existing = user_hbm_bandwidth_gbps()
    if existing is not None:
        if rank == 0:
            print(
                f"{_HW_TAG} Keeping HBM bandwidth override {existing:.0f} GB/s "
                f"(--hbm-bandwidth-gbps / {HBM_BANDWIDTH_ENV}); calibrated value was {gbps:.0f} GB/s"
            )
        return
    set_calibrated_hbm_bandwidth(gbps)
    if rank == 0:
        print(
            f"{_HW_TAG} Memory-bound terms use the calibrated HBM bandwidth "
            f"{gbps:.0f} GB/s (peak-equivalent, slowest bench GPU)"
        )


def _apply_loaded_calibration(saved_calibration, args, is_rank_0):
    """``--load-benchmark``: report the artifact's calibration and reuse its bandwidth.

    The bandwidth is re-derived with the current derate; ``--skip-hw-calibration``
    or ``PRIMUS_BENCH_SKIP_HW_CALIB=1`` keep the arch-profile bandwidth instead.
    """
    if not saved_calibration:
        return
    if is_rank_0:
        from primus.core.projection.hardware_calibration import (
            format_calibration_report,
        )

        print(f"{_HW_TAG} Calibration recorded with the loaded bench:")
        print(format_calibration_report(saved_calibration))
    if os.environ.get(_HW_CALIB_SKIP_ENV, "0") == "1" or getattr(args, "skip_hw_calibration", False):
        if is_rank_0:
            print(f"{_HW_TAG} Not reusing the recorded HBM bandwidth (calibration skipped)")
        return
    _apply_calibrated_hbm_bandwidth(saved_calibration, 0 if is_rank_0 else 1)


def _benchmark_optimizer_step(trainer, rank, num_warmup=2, num_iters=5):
    """Measure a real ``optimizer.step()`` on silicon (benchmark mode).

    The analytic ``OptimizerProfiler`` models the step as purely
    HBM-bandwidth-bound (``params/DP x 30 B / BW``).  For a DeepSeek-V4-style
    distributed AdamW step that is a large under-count: the step is dominated by
    **launch-bound** ``multi_tensor_apply`` Adam kernels + grad-norm/clip over
    hundreds of small per-expert param shards (measured ~63 ms vs ~3.4 ms
    analytic at P32 EP=8, a ~19x miss and ~40% of the projection's residual gap
    vs silicon).  Since the real model + distributed optimizer are already built
    for the layer benchmark, time the actual ``optimizer.step()`` instead of
    modeling it — same philosophy as the per-layer measurement.

    Returns ``{"step_time_ms": float, "samples_ms": [...]}`` or ``None`` if the
    optimizer/model are unavailable or the measurement raises (falls back to the
    analytic estimate).
    """
    import torch

    if os.environ.get("PRIMUS_BENCH_SKIP_OPTIMIZER", "0") == "1":
        return None

    model = getattr(trainer, "model", None)
    optimizer = getattr(trainer, "optimizer", None)
    if model is None or optimizer is None:
        return None
    if not isinstance(model, (list, tuple)):
        model = [model]

    def _fill_grads():
        # The distributed optimizer reads grads from the contiguous grad buffers
        # (``param.main_grad`` are views into ``buffer.grad_data``).  Fill them
        # with random data so the step does real work (clip + Adam) over the true
        # shapes.  Fall back to ``param.main_grad`` / ``param.grad`` if the buffer
        # layout is not exposed.
        filled = False
        for chunk in model:
            buffers = []
            # Megatron's DDP exposes grad buffers as lists; on a plain nn.Module
            # (TorchTitan's FSDP wrapping) ``buffers`` is the method.
            for name in ("buffers", "expert_parallel_buffers"):
                attr = getattr(chunk, name, None)
                if attr and not callable(attr):
                    buffers += list(attr)
            for buf in buffers:
                gd = getattr(buf, "grad_data", None)
                if gd is not None:
                    gd.normal_()
                    filled = True
        if not filled and getattr(optimizer, "optimizers", None):
            # TorchTitan: the optimizer steps the FSDP-sharded parameters, not
            # the unsharded views the module exposes during the benchmark.
            for inner in _inner_torch_optimizers(optimizer):
                for group in inner.param_groups:
                    for p in group["params"]:
                        if p.requires_grad:
                            p.grad = torch.randn_like(p) if p.grad is None else p.grad.normal_()
                            filled = True
        if not filled:
            for chunk in model:
                params = chunk.parameters() if hasattr(chunk, "parameters") else []
                for p in params:
                    if getattr(p, "main_grad", None) is not None:
                        p.main_grad.normal_()
                        filled = True
                    elif p.requires_grad:
                        p.grad = torch.randn_like(p) if p.grad is None else p.grad.normal_()
                        filled = True
        return filled

    try:
        if not _fill_grads():
            if rank == 0:
                print(
                    "[Primus:Performance Projection] Optimizer-step benchmark skipped "
                    "(no grad buffers found); using analytic estimate."
                )
            return None

        for _ in range(num_warmup):
            _fill_grads()
            optimizer.step()
        torch.cuda.synchronize()

        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        samples = []
        for _ in range(num_iters):
            _fill_grads()
            torch.cuda.synchronize()
            start_ev.record()
            optimizer.step()
            end_ev.record()
            torch.cuda.synchronize()
            samples.append(start_ev.elapsed_time(end_ev))

        samples.sort()
        median_ms = samples[len(samples) // 2]
        if rank == 0:
            print(
                f"[Primus:Performance Projection] Measured optimizer.step(): "
                f"median {median_ms:.2f} ms over {num_iters} iters "
                f"(samples: {[round(s, 2) for s in samples]})"
            )
        per_elem_ms = _optimizer_per_element_ms(optimizer)
        if rank == 0 and per_elem_ms:
            print(
                f"[Primus:Performance Projection] Optimizer per-element work: "
                f"{per_elem_ms * 1e9:.2f} ms per 1e9 elements"
            )
        return {
            "step_time_ms": median_ms,
            "samples_ms": samples,
            "per_element_ms": per_elem_ms,
            "overlap_param_gather": any(
                getattr(getattr(o, "ddp_config", None), "overlap_param_gather", False)
                for o in getattr(optimizer, "chained_optimizers", None) or [optimizer]
            ),
            **_optimizer_shard_elems(model),
        }
    except Exception as exc:  # noqa: BLE001
        if rank == 0:
            print(
                f"[Primus:Performance Projection] WARNING: optimizer-step benchmark "
                f"failed ({exc}); falling back to analytic estimate."
            )
        return None


def _apply_benchmark_overrides(cfg):
    """Set the switches the layer benchmark always runs with, whatever the YAML says."""
    # Disable overlap features and FSDP2 for profiling (they add complexity without benefiting isolated layer benchmarking)
    # FSDP2 uses DTensor which causes issues with benchmarking inputs
    cfg.overlap_grad_reduce = False
    cfg.overlap_param_gather = False
    cfg.use_torch_fsdp2 = False

    # Auto-enable Primus Turbo kernels when MLA or DeepEP is configured.
    # Do not override explicit YAML kernel choices (e.g. legacy grouped GEMM).
    _turbo_candidates = {
        "enable_primus_turbo": True,
        "use_turbo_gemm": getattr(cfg, "multi_latent_attention", False),
        "use_turbo_grouped_gemm": bool(getattr(cfg, "num_experts", 0)),
    }
    if getattr(cfg, "multi_latent_attention", False) or getattr(cfg, "use_turbo_deepep", False):
        wants_legacy_grouped = bool(getattr(cfg, "moe_use_legacy_grouped_gemm", False))
        for flag, val in _turbo_candidates.items():
            if not val:
                continue
            if flag == "use_turbo_grouped_gemm" and wants_legacy_grouped:
                if not getattr(cfg, flag, False):
                    print(
                        "[Primus:Performance Projection] Respecting "
                        "moe_use_legacy_grouped_gemm=true: NOT auto-enabling "
                        "use_turbo_grouped_gemm"
                    )
                continue
            if not getattr(cfg, flag, False):
                setattr(cfg, flag, True)
                print(f"[Primus:Performance Projection] Auto-enabled {flag} for profiling accuracy")


def _shape_config_for_benchmark(primus_config):
    """Give *primus_config* the shape ``_run_layer_benchmark`` measures, without measuring.

    The same edits, in the same order, that the benchmark makes before it
    builds the model.  Returns the bench-shaped training config.
    """
    module_config = primus_config.get_module_config("pre_trainer")
    with contextlib.redirect_stdout(io.StringIO()):
        _limit_layers_for_projection(module_config)
        _rescale_expert_parallelism(module_config)
        training_config = convert_primus_config_to_projection_config(primus_config)
        _apply_benchmark_overrides(module_config)
    return training_config


def _run_layer_benchmark_cached(primus_config, unknown_overrides, reduction_info=None, args=None):
    """``_run_layer_benchmark``, or its stored result if this benchmark was measured before.

    Returns what ``_run_layer_benchmark`` would and leaves *primus_config*,
    *reduction_info* and the calibrated HBM bandwidth as it would; see
    ``bench_cache`` for what makes two benchmarks the same.
    """
    from primus.core.projection.performance_projection import bench_cache

    rank = int(os.getenv("RANK", "0"))
    session = bench_cache.open_session(args, rank)
    if session is None:
        return _run_layer_benchmark(primus_config, unknown_overrides, reduction_info, args=args)

    def load_results(path):
        return _load_profiling_results(path)[0]

    key = None
    entry = None
    cached = None
    if rank == 0:
        # Whatever goes wrong here, the other ranks are waiting to be told what to do.
        try:
            shaped = copy.deepcopy(primus_config)
            _shape_config_for_benchmark(shaped)
            key = bench_cache.build_key(shaped, unknown_overrides, args, _ARTIFACT_SCHEMA_VERSION)
            if session.mode == bench_cache.REFRESH:
                print(f"{bench_cache.TAG} Measuring again, as asked (--bench-cache refresh).")
            else:
                entry, _, why = bench_cache.lookup(session.cache_dir, key)
                if entry is not None:
                    cached = bench_cache.load(entry, load_results)
                else:
                    print(f"{bench_cache.TAG} Measuring: {why}.")
        except Exception as exc:
            print(f"{bench_cache.TAG} Not used for this run ({type(exc).__name__}: {exc}); measuring.")
            key = entry = cached = None
        session.publish(entry)
    else:
        entry = session.follow()
        if entry is not None:
            cached = bench_cache.load(entry, load_results)

    if cached is not None:
        profiling_results, block = cached
        training_config = _shape_config_for_benchmark(primus_config)
        if reduction_info is not None:
            reduction_info["bench_training_config_summary"] = _summarize_bench_training_config(
                training_config
            )
        if rank == 0:
            print("\n".join(bench_cache.describe_hit(entry, block)))
        _apply_loaded_calibration(profiling_results.get("_hardware_calibration"), args, rank == 0)
        return profiling_results

    started = time.perf_counter()
    profiling_results = _run_layer_benchmark(primus_config, unknown_overrides, reduction_info, args=args)
    seconds = time.perf_counter() - started
    if rank == 0 and key is not None:
        try:
            stored, why_not = bench_cache.store(
                session.cache_dir,
                key,
                profiling_results,
                seconds,
                lambda path: _save_profiling_results(profiling_results, reduction_info or {}, path),
                load_results,
            )
        except Exception as exc:
            stored, why_not = None, f"{type(exc).__name__}: {exc}"
        if stored is not None:
            print(f"{bench_cache.TAG} Kept this measurement ({seconds:.0f} s) for later runs: {stored}")
        else:
            print(f"{bench_cache.TAG} This measurement was not kept: {why_not}.")
    return profiling_results


def _run_layer_benchmark(primus_config, unknown_overrides, reduction_info=None, args=None):
    module_config = primus_config.get_module_config("pre_trainer")
    _limit_layers_for_projection(module_config)
    rescale_info = _rescale_expert_parallelism(module_config)
    training_config = convert_primus_config_to_projection_config(primus_config)
    # Surface the bench-shaped training config to the caller so it can be
    # persisted in the artifact (used by the memory extrapolator's load
    # path).  This is a no-op when reduction_info is None.
    if reduction_info is not None:
        reduction_info["bench_training_config_summary"] = _summarize_bench_training_config(training_config)

    rank = int(os.getenv("RANK", "0"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))

    # Runs before the first memory snapshot: the GPU is idle, has memory to
    # spare, and the calibration's buffers are freed (and peak stats reset)
    # before the recorder starts tracking the high-water mark.
    hw_calibration = _run_hardware_calibration(training_config, framework_of(module_config), rank, args)

    # Memory benchmark recorder: snapshots per-rank GPU memory at key phases
    # so the memory-projection extrapolator can predict target-cluster peak.
    # Snapshots are rank-0-only (see MemoryBenchmarkRecorder).
    mem_recorder = MemoryBenchmarkRecorder(rank=rank)
    mem_recorder.snapshot("pre_trainer_init")

    print("[Primus:Performance Projection] Preparing benchmark model build...")
    cfg = primus_config.get_module_config("pre_trainer")
    framework = framework_of(cfg)

    _apply_benchmark_overrides(cfg)

    print("[Primus:Performance Projection] Config (with profiling overrides):")
    print(f"  overlap_grad_reduce: {cfg.overlap_grad_reduce}")
    print(f"  overlap_param_gather: {cfg.overlap_param_gather}")
    print(f"  use_torch_fsdp2: {cfg.use_torch_fsdp2}")
    if getattr(cfg, "multi_latent_attention", False):
        print(f"  enable_primus_turbo: {cfg.enable_primus_turbo}")
        print(f"  use_turbo_gemm: {cfg.use_turbo_gemm}")

    # Build the model via the new core runtime instead of the legacy trainer.
    # The runtime reuses the exact real-training init pipeline (adapter config
    # conversion + build_args/setup/before_train patches + megatron
    # initialize_megatron + setup_model_and_optimizer) but stops before the
    # training loop, giving us a model identical to real training for the
    # per-layer benchmark. `args` provides data_path / backend_path / config.
    from primus.core.runtime.train_runtime import PrimusRuntime

    if args is None:
        raise ValueError(
            "[Primus:Performance Projection] _run_layer_benchmark requires `args` "
            "(CLI namespace with config/data_path/backend_path) to build the model "
            "via the core runtime."
        )

    runtime_primus_config = _build_runtime_primus_config(primus_config, args, module_name="pre_trainer")

    print(f"[Primus:Performance Projection] Initializing {framework} and building model...")
    runtime = PrimusRuntime(args=args)
    trainer = runtime.setup_model_only(
        module_name="pre_trainer",
        overrides=unknown_overrides,
        primus_config=runtime_primus_config,
    )
    mem_recorder.snapshot("post_megatron_init")
    # post_setup captures: params + distributed-optimizer state + grad buffers
    # at the bench config.  This is the "static" memory anchor — what every
    # rank pays before any forward pass.
    mem_recorder.snapshot("post_setup")

    from primus.core.projection.hardware_calibration import (
        format_calibration_report,
        gather_rank_summaries,
    )

    # Collective: every rank joins, even one that skipped calibration.
    gather_rank_summaries(hw_calibration)
    if hw_calibration is not None:
        if rank == 0:
            print(format_calibration_report(hw_calibration))
        _apply_calibrated_hbm_bandwidth(hw_calibration, rank)

    print("[Primus:Performance Projection] Building model profiler...")
    model_profiler_spec = get_language_model_profiler_spec(training_config)
    model_profiler = build_profiler(model_profiler_spec)
    # A backend with its own runner measures itself; MaxText does, because its
    # Flax layers have no autograd to hook and no caching allocator to read. The
    # rest drive real torch modules through this tree, and only need to be told
    # where their layers live and what their forward wants.
    bench_runner = get_bench_runner(framework)
    if bench_runner is None:
        model_profiler.set_bench_adapter(resolve_model_adapter(framework))

    seq_len = training_config.runtime_config.sequence_length
    batch_size = training_config.runtime_config.micro_batch_size

    print("[Primus:Performance Projection] Benchmarking with:")
    print(f"  Rank: {rank}")
    print(f"  World Size: {world_size}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Sequence Length: {seq_len}")
    if rescale_info:
        note = (
            f"  NOTE: MoE rescaled -> EP {rescale_info['ep_before']} -> {rescale_info['ep_after']}"
            f" (TP={rescale_info['tp']}, CP={rescale_info['cp']})"
        )
        if rescale_info["num_experts_before"] is not None:
            note += (
                f", num_experts {rescale_info['num_experts_before']}"
                f" -> {rescale_info['num_experts_after']}"
            )
        print(note)

    # Benchmark actual TP-AllReduce on real silicon BEFORE the layer
    # benchmark runs, so the analytical communication model can be anchored
    # to measured numbers.
    #
    # ORDERING MATTERS: this sub-bench creates several short-lived NCCL
    # subgroups via ``dist.new_group()`` and lets them go out of scope when
    # the function returns.  On ROCm/NCCL, ``ProcessGroupNCCL::~ProcessGroupNCCL``
    # calls ``abort() -> waitForFutureOrTimeout`` during destruction; if
    # there is any FP8/MLA stream work still in flight (always true for
    # DSv3 once ``run_layer_benchmark`` has touched the streams), that wait
    # blocks for the full ``TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC`` (hours).
    # By running the sub-bench HERE -- after Megatron init / setup but
    # before any per-layer fwd/bwd kernels -- the CUDA streams are
    # quiescent and the destructors drain immediately.
    #
    # Escape hatch: ``PRIMUS_BENCH_SKIP_TP_AR=1`` skips the sub-bench
    # entirely (e.g. for debugging, or for trials where the hang still
    # reproduces).  The projection then falls back to the pure analytical
    # collective model with no measured calibration anchor.
    if os.environ.get("PRIMUS_BENCH_SKIP_TP_AR", "0") == "1":
        if rank == 0:
            print(
                "[Primus:Performance Projection] Skipping TP-AllReduce sub-bench "
                "(PRIMUS_BENCH_SKIP_TP_AR=1)"
            )
        tp_ar_results = None
    elif bench_runner is not None:
        # The sub-bench times torch.distributed NCCL groups, which a JAX backend
        # has no counterpart for; its collectives are XLA's. The analytical
        # collective model runs uncalibrated instead.
        if rank == 0:
            print(
                f"[Primus:Performance Projection] Skipping TP-AllReduce sub-bench "
                f"({framework} does not use torch.distributed collectives)"
            )
        tp_ar_results = None
    else:
        if rank == 0:
            print("[Primus:Performance Projection] Benchmarking TP-AllReduce (pre-layer)...")
        tp_ar_results = _benchmark_tp_allreduce_on_gpu(training_config, rank, world_size)

    print("" + "=" * 100)
    print("[Primus:Performance Projection] Starting layer benchmarking...")
    print("=" * 100)

    if bench_runner is not None:
        profiling_results = bench_runner.run(
            trainer=trainer,
            training_config=training_config,
            batch_size=batch_size,
            seq_len=seq_len,
            profiler=model_profiler,
        )
    else:
        profiling_results = model_profiler.run_layer_benchmark(
            model=trainer.model,
            batch_size=batch_size,
            seq_len=seq_len,
        )
    # post_layer_benchmark captures: static state + per-layer activation
    # high-water mark + kernel workspaces (FA, GroupedGEMM, FP8 amax, etc.)
    # accumulated through the per-layer fwd/bwd loops.  This is the bench-
    # side proxy for "fwd+bwd peak" used by the OOM extrapolator.
    mem_recorder.snapshot("post_layer_benchmark")

    # Attach the (already-measured) TP-AllReduce calibration to the
    # profiling results dict so downstream extraction can pick it up.
    if tp_ar_results:
        profiling_results["_tp_allreduce_benchmark"] = tp_ar_results

    # Measure a real optimizer.step() on the built distributed optimizer instead
    # of relying on the bandwidth-only analytic model (which under-counts the
    # launch-bound multi_tensor Adam + grad-clip by ~19x for V4-scale MoE).
    if bench_runner is not None:
        # There is no ``optimizer.step()`` to time: a JAX optimizer is an optax
        # transformation applied inside the jitted step, not an object with a
        # method. The analytic bandwidth model stands in.
        optimizer_bench = None
    else:
        if rank == 0:
            print("[Primus:Performance Projection] Benchmarking optimizer.step()...")
        optimizer_bench = _benchmark_optimizer_step(trainer, rank)
    if optimizer_bench:
        profiling_results["_optimizer_benchmark"] = optimizer_bench
    if bench_runner is None:
        ddp_collectives = _benchmark_ddp_collectives(trainer, rank)
        if ddp_collectives:
            profiling_results["_dp_reduce_scatter_benchmark"] = ddp_collectives
    if hw_calibration is not None:
        profiling_results["_hardware_calibration"] = hw_calibration

    # Attach the memory benchmark payload to the profiling results dict so
    # _save_profiling_results / _load_profiling_results can persist it
    # alongside the timing data.  The key starts with "_" to avoid colliding
    # with integer layer indices and to be filtered out by extraction code
    # that iterates over layer entries.
    # A self-contained runner has already recorded memory through its own
    # backend's accounting (XLA's, for MaxText); the torch recorder would have
    # nothing to report there and must not overwrite it with zeros.
    mem_payload = profiling_results.get("_memory_benchmark") or mem_recorder.to_payload()
    if mem_payload:
        profiling_results["_memory_benchmark"] = mem_payload
        if rank == 0:
            print("")
            print("[Primus:Memory Benchmark] Per-rank phase snapshots (rank 0):")
            for snap in mem_payload["snapshots"]:
                print(
                    f"  {snap['label']:<28s} "
                    f"alloc={format_bytes(snap['allocated_bytes'])}, "
                    f"reserved={format_bytes(snap['reserved_bytes'])}, "
                    f"max_alloc={format_bytes(snap['max_allocated_bytes'])}, "
                    f"max_reserved={format_bytes(snap['max_reserved_bytes'])}"
                )
            print(
                f"  GLOBAL PEAK   alloc={format_bytes(mem_payload['global_peak_allocated_bytes'])}, "
                f"reserved={format_bytes(mem_payload['global_peak_reserved_bytes'])}"
            )

    return profiling_results


def _benchmark_ddp_collectives(trainer, rank, num_iters=5):
    """Time the benchmark model's own DDP gradient reduce and parameter all-gather.

    Drives Megatron's synchronous ``finish_grad_sync`` / ``start_param_sync``
    on the real grad/param buffers, so the measured bus bandwidth includes the
    actual process group, reduce op, dtype and bucket padding of training.
    """
    import torch

    model = getattr(trainer, "model", None)
    if model is None:
        return {}
    chunks = model if isinstance(model, (list, tuple)) else [model]
    if not all(hasattr(c, "finish_grad_sync") and hasattr(c, "start_param_sync") for c in chunks):
        return {}
    wire = 0.0
    for chunk in chunks:
        for buf in list(getattr(chunk, "buffers", [])) + list(getattr(chunk, "expert_parallel_buffers", [])):
            n = buf.data_parallel_world_size
            if n > 1:
                wire += (n - 1) / n * buf.grad_data.numel() * buf.grad_data.element_size()
    if wire <= 0:
        return {}

    def _time(op):
        for _ in range(2):
            op()
        torch.cuda.synchronize()
        times = []
        for _ in range(num_iters):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            op()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
        times.sort()
        return times[len(times) // 2]

    try:
        rs_ms = _time(lambda: [c.finish_grad_sync() for c in chunks])
        ag_ms = _time(lambda: [c.start_param_sync(force_sync=True) for c in chunks])
    except Exception as exc:  # noqa: BLE001
        if rank == 0:
            print(f"[Primus:Performance Projection] DDP collective benchmark failed: {exc}")
        return {}
    result = {
        "wire_bytes": wire,
        "reduce_scatter_ms": rs_ms,
        "all_gather_ms": ag_ms,
        "reduce_scatter_busbw_gbps": wire / (rs_ms * 1e6),
        "all_gather_busbw_gbps": wire / (ag_ms * 1e6),
    }
    if rank == 0:
        print(
            f"[Primus:Performance Projection] DDP grad reduce: {rs_ms:.2f} ms, "
            f"bus bandwidth {result['reduce_scatter_busbw_gbps']:.0f} GB/s; param all-gather: "
            f"{ag_ms:.2f} ms, {result['all_gather_busbw_gbps']:.0f} GB/s "
            f"({wire / 2**20:.0f} MB on the wire)"
        )
    return result


def _benchmark_tp_allreduce_on_gpu(training_config, rank, world_size):
    """
    Benchmark actual GPU allreduce operations for TP-relevant message sizes.

    Runs ``torch.distributed.all_reduce`` on real hardware using the same
    message sizes that TP would use (batch × seq_len × hidden_size × 2 bytes
    for BF16).  Tests all power-of-2 group sizes up to ``world_size``.

    This allows direct comparison between the analytical communication model
    (``collective_model.allreduce``) and actual silicon measurements.

    Args:
        training_config: Training configuration (provides hidden_size, batch, seq_len).
        rank: Current process rank.
        world_size: Total number of GPUs available.

    Returns:
        dict: Mapping ``tp_size → {"measured_ms": float, "msg_size_bytes": int}``,
              or empty dict if benchmarking fails.
    """
    import torch
    import torch.distributed as dist

    if not dist.is_initialized() or world_size < 2:
        return {}

    model_config = training_config.model_config
    runtime_config = training_config.runtime_config
    hidden_size = model_config.hidden_size
    batch_size = runtime_config.micro_batch_size
    seq_len = runtime_config.sequence_length

    # TP allreduce message: [batch * seq_len, hidden_size] in BF16
    msg_elements = batch_size * seq_len * hidden_size
    msg_size_bytes = msg_elements * 2  # BF16

    device = torch.device(f"cuda:{rank % torch.cuda.device_count()}")
    results = {}

    # Test TP group sizes: 2, 4, 8 (powers of 2 up to world_size)
    tp_sizes = [s for s in [2, 4, 8] if s <= world_size]

    num_warmup = 20
    num_iters = 100

    for tp_size in tp_sizes:
        # Only ranks within the first tp_size GPUs participate in timing
        # (all ranks must call into the subgroup though)
        # Create sub-groups of size tp_size across all ranks
        num_groups = world_size // tp_size
        subgroups = []
        my_group = None
        for g in range(num_groups):
            group_ranks = list(range(g * tp_size, (g + 1) * tp_size))
            sg = dist.new_group(group_ranks)
            subgroups.append(sg)
            if rank in group_ranks:
                my_group = sg

        if my_group is None:
            continue

        tensor = torch.randn(msg_elements, dtype=torch.bfloat16, device=device)

        # Warmup
        for _ in range(num_warmup):
            dist.all_reduce(tensor, group=my_group)
        torch.cuda.synchronize(device)

        # Benchmark with CUDA events
        times_ms = []
        for _ in range(num_iters):
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            start_event.record()
            dist.all_reduce(tensor, group=my_group)
            end_event.record()

            torch.cuda.synchronize(device)
            times_ms.append(start_event.elapsed_time(end_event))

        # Use median to avoid outlier influence
        times_ms.sort()
        median_ms = times_ms[len(times_ms) // 2]
        avg_ms = sum(times_ms) / len(times_ms)
        p10_ms = times_ms[int(len(times_ms) * 0.1)]
        p90_ms = times_ms[int(len(times_ms) * 0.9)]

        results[tp_size] = {
            "measured_median_ms": median_ms,
            "measured_avg_ms": avg_ms,
            "measured_p10_ms": p10_ms,
            "measured_p90_ms": p90_ms,
            "msg_size_bytes": msg_size_bytes,
        }

        del tensor

    # Barrier to sync all ranks before continuing
    dist.barrier()
    torch.cuda.synchronize(device)

    return results


def _run_layer_simulation(primus_config, args):
    """
    Run layer simulation using GEMM + SDPA simulation backends (no GPU required).

    This mirrors :func:`_run_layer_benchmark` but replaces actual GPU kernel
    benchmarks with analytical / model-based simulation.  It does *not*
    instantiate a trainer or model – only the profiler tree is built from the
    ``TrainingConfig``.

    Args:
        primus_config: Primus configuration (will be mutated – layer counts
            are reduced for consistency with the benchmark flow).
        args: CLI arguments (``--gemm-backend``, ``--gpu-arch``).

    Returns:
        dict: Profiling results in the same format as ``_run_layer_benchmark``.
    """
    module_config = primus_config.get_module_config("pre_trainer")
    _limit_layers_for_projection(module_config)
    _rescale_expert_parallelism(module_config)
    training_config = convert_primus_config_to_projection_config(primus_config)

    is_rank_0 = int(os.getenv("RANK", "0")) == 0

    # ---- Create simulation backends ----
    gemm_backend_name = getattr(args, "gemm_backend", None)
    gpu_arch = getattr(args, "gpu_arch", None)
    gpu_clock_mhz = getattr(args, "gpu_clock_mhz", None)

    gemm_backend = get_gemm_simulation_backend(
        backend_name=gemm_backend_name,
        gpu_arch=gpu_arch,
        gpu_clock_mhz=gpu_clock_mhz,
    )
    sdpa_backend = get_sdpa_simulation_backend(gpu_arch=gpu_arch, gpu_clock_mhz=gpu_clock_mhz)
    gemm_backend, sdpa_backend = kernel_report.wrap_backends(gemm_backend, sdpa_backend)

    # ---- Build profiler tree (no model needed) ----
    if is_rank_0:
        print("[Primus:Performance Projection] Building simulation profiler...")
    model_profiler_spec = get_language_model_profiler_spec(training_config)
    model_profiler = build_profiler(model_profiler_spec)

    # Wire simulation backends into the entire profiler hierarchy
    model_profiler.set_simulation_backends(gemm_backend, sdpa_backend)

    seq_len = training_config.runtime_config.sequence_length
    batch_size = training_config.runtime_config.micro_batch_size

    if is_rank_0:
        print("[Primus:Performance Projection] Simulating with:")
        print(f"  Batch Size: {batch_size}")
        print(f"  Sequence Length: {seq_len}")
        print(f"  GEMM backend: {gemm_backend.name()}")
        print(f"  SDPA backend: {sdpa_backend.name()}")
        print("" + "=" * 100)
        print("[Primus:Performance Projection] Starting layer simulation...")
        print("=" * 100)

    # Run simulation (model=None – no GPU required)
    profiling_results = model_profiler.run_layer_benchmark(
        model=None,
        batch_size=batch_size,
        seq_len=seq_len,
    )
    return profiling_results


def _run_pipeline_simulation_megatron_zb(training_config, profiling_results):
    """
    Run pipeline simulation using the actual Megatron zero-bubble scheduler.

    This uses the same ILP-based scheduler that Megatron uses during actual training,
    which includes bubble-filling with W operations and memory-aware scheduling.

    Args:
        training_config: Training configuration
        profiling_results: Layer profiling results

    Returns:
        float: Step time in ms from pipeline simulation
    """
    from primus.backends.megatron.core.pipeline_parallel.zerobubble.scheduler import zb
    from primus.backends.megatron.core.pipeline_parallel.zerobubble.scheduler.graph import (
        GraphConfig,
    )

    # Build chunk time matrix
    chunk_time_matrix = _build_chunk_time_matrix(training_config, profiling_results)
    if chunk_time_matrix is None:
        return None

    mp_cfg = training_config.model_parallel_config
    pp_size = getattr(mp_cfg, "pipeline_model_parallel_size", 1) or 1
    vpp_size = getattr(mp_cfg, "virtual_pipeline_model_parallel_size", 1) or 1
    micro_batches = _compute_micro_batches(training_config.runtime_config, mp_cfg)

    # Extract per-stage costs (F, B, W) from chunk_time_matrix.
    # The Megatron ZB ILP scheduler (zb.py) only supports VPP=1 (single chunk).
    # When VPP > 1, we aggregate all VPP chunks per rank into a single stage
    # so the total per-rank compute is correct. This gives a conservative
    # estimate (VPP interleaving would reduce bubbles further).
    cost_f = []
    cost_b = []
    cost_w = []
    mem_f = []
    mem_b = []
    mem_w = []

    print("[Primus:Performance Projection] Using Megatron zero-bubble scheduler (ILP-based)")
    print(f"  PP size: {pp_size}, VPP size: {vpp_size}, Microbatches: {micro_batches}")
    if vpp_size > 1:
        print(f"  NOTE: Aggregating {vpp_size} VPP chunks per rank for ZB scheduler (VPP>1)")

    for rank_idx, rank_chunks in enumerate(chunk_time_matrix):
        # Aggregate ALL VPP chunks for this rank to get correct total compute
        fwd = sum(chunk.get("fwd", 0.0) for chunk in rank_chunks)
        bwd = sum(chunk.get("bwd", 0.0) for chunk in rank_chunks)
        act_gb = sum(chunk.get("activation", 0.0) for chunk in rank_chunks)

        # Split backward into B and W (50/50 as approximation)
        # The Megatron scheduler expects B and W separately
        b_time = bwd * 0.5
        w_time = bwd * 0.5

        cost_f.append(float(fwd))
        cost_b.append(float(b_time))
        cost_w.append(float(w_time))

        # Memory: GraphConfig requires mem_f + mem_b + mem_w == 0 for each stage
        # F adds activation, B releases half, W releases remaining half
        mem_f.append(float(act_gb))
        mem_b.append(float(-act_gb * 0.5))  # B releases half
        mem_w.append(float(-act_gb * 0.5))  # W releases remaining half

        if vpp_size > 1:
            chunk_detail = " + ".join(f"{c.get('fwd', 0):.1f}" for c in rank_chunks)
            print(
                f"  Stage {rank_idx}: F={fwd:.2f}ms ({chunk_detail}), B={b_time:.2f}ms, W={w_time:.2f}ms, act={act_gb:.2f}GB"
            )
        else:
            print(
                f"  Stage {rank_idx}: F={fwd:.2f}ms, B={b_time:.2f}ms, W={w_time:.2f}ms, act={act_gb:.2f}GB"
            )

    # Estimate communication cost (P2P latency)
    # Use a small default value; actual value depends on hardware
    cost_comm = 0.1  # ms, placeholder

    # Create GraphConfig for Megatron ZB scheduler
    config = GraphConfig(
        mem_f=mem_f,
        mem_b=mem_b,
        mem_w=mem_w,
        cost_f=cost_f,
        cost_b=cost_b,
        cost_w=cost_w,
        cost_comm=float(cost_comm),
        n_stages=pp_size,
        n_micro=micro_batches,
    )

    # Run the Megatron ZB scheduler
    print("[Primus:Performance Projection] Running Megatron ZB schedule generation...")

    # Build graph and run initial_solution which explores multiple heuristics
    graph = zb.Graph.build_graph(pp_size, micro_batches, config)
    best_time, order, completion_time = zb.initial_solution(graph, print_result=False)

    step_time_ms = best_time

    # Calculate bubble time
    total_compute_per_mb = sum(cost_f) / pp_size + sum(cost_b) / pp_size + sum(cost_w) / pp_size
    ideal_time = total_compute_per_mb * micro_batches
    bubble_time = step_time_ms - ideal_time
    bubble_ratio = bubble_time / step_time_ms if step_time_ms > 0 else 0

    print("[Primus:Performance Projection] Megatron ZB Schedule Results:")
    print(f"  Step time: {step_time_ms:.2f} ms")
    print(f"  Ideal time (no bubble): {ideal_time:.2f} ms")
    print(f"  Bubble time: {bubble_time:.2f} ms ({bubble_ratio:.1%})")

    return step_time_ms


def _print_scheduler_comparison(all_results, training_config):
    """Print a comparison table of all scheduler results."""
    runtime_config = training_config.runtime_config
    seq_len = getattr(runtime_config, "sequence_length", None)
    micro_batch_size = getattr(runtime_config, "micro_batch_size", None)

    mp_cfg = training_config.model_parallel_config
    pp_size = getattr(mp_cfg, "pipeline_model_parallel_size", 1) or 1
    micro_batches = _compute_micro_batches(runtime_config, mp_cfg)
    tokens_per_step = (seq_len or 0) * (micro_batch_size or 0) * micro_batches

    print("\n" + "=" * 100)
    print("  PIPELINE SCHEDULER COMPARISON")
    print("=" * 100)
    print(f"  {'Scheduler':<35s} {'Step Time (ms)':>15s} {'Tokens/GPU/s':>15s} {'Max Bubble %':>14s}")
    print("  " + "-" * 79)

    best_name = None
    best_time = float("inf")
    for name, info in all_results.items():
        step_time = info.get("step_time_ms")
        bubble_ratio = info.get("max_bubble_ratio", 0.0)
        if step_time is None:
            print(f"  {name:<35s} {'FAILED':>15s} {'—':>15s} {'—':>14s}")
            continue
        tps = tokens_per_step * 1000 / step_time / pp_size if step_time > 0 else 0
        print(f"  {name:<35s} {step_time:>15.2f} {tps:>15,.0f} {bubble_ratio:>13.2%}")
        if step_time < best_time:
            best_time = step_time
            best_name = name

    print("  " + "-" * 79)
    if best_name:
        print(f"  Best scheduler: {best_name} ({best_time:.2f} ms)")
    print("=" * 100 + "\n")


def _bubble_free_step_time_ms(training_config, profiling_results) -> Optional[float]:
    """Pipeline step with zero bubbles: the busiest stage's compute over all microbatches.

    Stage imbalance is kept (it is a property of the layer split, not of the
    schedule), so this is what any schedule converges to as bubbles vanish.
    """
    chunk_time_matrix = _build_chunk_time_matrix(training_config, profiling_results)
    if not chunk_time_matrix:
        return None
    micro_batches = _compute_micro_batches(
        training_config.runtime_config, training_config.model_parallel_config
    )
    stage_ms = [
        sum(c.get("fwd", 0.0) + c.get("bwd", 0.0) + c.get("wgrad", 0.0) for c in rank_chunks)
        for rank_chunks in chunk_time_matrix
    ]
    step_ms = max(stage_ms) * micro_batches
    if int(os.getenv("RANK", "0")) == 0:
        print(
            f"[Primus:Performance Projection] Ceiling (launch): bubble-free pipeline step "
            f"{step_ms:.2f} ms (busiest stage {max(stage_ms):.2f} ms x {micro_batches} microbatches)"
        )
    return step_ms


def _run_pipeline_simulation(
    training_config,
    profiling_results,
    enable_zero_bubble=False,
    scheduler_algorithm="auto",
    p2p_time_ms=0.0,
):
    """
    Run pipeline simulation and return the step time.

    Supports multiple scheduler algorithms for comparison.

    Args:
        training_config: Training configuration
        profiling_results: Layer profiling results
        enable_zero_bubble: Whether to use zero-bubble scheduling (reduces pipeline bubbles).
        scheduler_algorithm: Which scheduler(s) to run:
            "auto"               - Default behavior (zerobubble if enabled, else 1f1b)
            "zerobubble"         - Primus basic zero-bubble
            "zerobubble-heuristic" - Primus heuristic (tries 8 combos)
            "seaailab-ilp"       - SeaAILab ILP-based scheduler
            "all"                - Run ALL schedulers and compare

    Returns:
        float: Step time in ms from pipeline simulation, or None if simulation failed
    """
    if at_ceiling("launch"):
        return _bubble_free_step_time_ms(training_config, profiling_results)

    is_compare_mode = scheduler_algorithm == "all"
    run_seaailab_ilp = scheduler_algorithm in ("seaailab-ilp", "all")

    if is_compare_mode:
        print("[Primus:Performance Projection] Compare-all mode: running multiple pipeline schedulers")
    elif enable_zero_bubble:
        print("[Primus:Performance Projection] Using Primus Pipeline scheduler with zero-bubble")
    else:
        print("[Primus:Performance Projection] Using Primus Pipeline scheduler (zero-bubble disabled)")

    # ── Run Primus schedulers ──
    all_results = {}
    primus_step_time_ms = None

    if scheduler_algorithm != "seaailab-ilp":
        sim_config = _build_scheduler_sim_config(
            training_config,
            profiling_results,
            enable_zero_bubble,
            scheduler_algorithm,
            p2p_time_ms=p2p_time_ms,
        )
        if sim_config is None:
            return None

        print("[Primus:Performance Projection] Running Primus Pipeline schedule simulator...")
        runner = SchedulerSimulationRunner(sim_config)
        simulation_runs = runner.run()

        # Collect results from each Primus scheduler
        for sim in simulation_runs:
            summary = (sim or {}).get("summary") or {}
            step_time = summary.get("step_time_ms")
            per_rank = sim.get("per_rank") or []

            # Compute max bubble ratio
            max_bubble_ratio = 0.0
            if step_time and per_rank:
                for rank_data in per_rank:
                    fwd_time = sum(
                        e - s for s, e in zip(rank_data.get("fwd_start", []), rank_data.get("fwd_end", []))
                    )
                    bwd_time = sum(
                        e - s for s, e in zip(rank_data.get("bwd_start", []), rank_data.get("bwd_end", []))
                    )
                    wgrad_time = sum(
                        e - s
                        for s, e in zip(
                            rank_data.get("wgrad_start", []),
                            rank_data.get("wgrad_end", []),
                        )
                    )
                    compute_time = fwd_time + bwd_time + wgrad_time
                    bubble = max(0.0, step_time - compute_time)
                    ratio = bubble / step_time if step_time > 0 else 0.0
                    max_bubble_ratio = max(max_bubble_ratio, ratio)

            all_results[sim.get("name", "unknown")] = {
                "step_time_ms": step_time,
                "max_bubble_ratio": max_bubble_ratio,
            }
            primus_step_time_ms = step_time  # use last Primus scheduler as default

        # Print per-scheduler detailed results
        _report_simulation_results(simulation_runs, training_config)

    # ── Run SeaAILab ILP scheduler (if requested or auto with zero-bubble) ──
    # SeaAILab ILP (zb.py) only supports VPP=1; skip when VPP>1.
    mp_cfg_check = training_config.model_parallel_config
    vpp_size_check = getattr(mp_cfg_check, "virtual_pipeline_model_parallel_size", 1) or 1
    should_run_seaailab = (
        run_seaailab_ilp or (scheduler_algorithm == "auto" and enable_zero_bubble)
    ) and vpp_size_check == 1
    if vpp_size_check > 1 and run_seaailab_ilp:
        print(
            f"[Primus:Performance Projection] Skipping SeaAILab ILP — does not natively support VPP={vpp_size_check}"
        )
    if should_run_seaailab:
        try:
            seaailab_time = _run_pipeline_simulation_megatron_zb(
                training_config, copy.deepcopy(profiling_results)
            )
            if seaailab_time is not None:
                # Compute approximate bubble ratio
                mp_cfg = training_config.model_parallel_config
                pp_size = getattr(mp_cfg, "pipeline_model_parallel_size", 1) or 1
                micro_batches = _compute_micro_batches(training_config.runtime_config, mp_cfg)
                chunk_time_matrix = _build_chunk_time_matrix(training_config, profiling_results)
                if chunk_time_matrix:
                    avg_compute = 0.0
                    for rank_chunks in chunk_time_matrix:
                        rank_total = sum(
                            c.get("fwd", 0) + c.get("bwd", 0) + c.get("wgrad", 0) for c in rank_chunks
                        )
                        avg_compute += rank_total
                    avg_compute /= pp_size
                    ideal_time = avg_compute * micro_batches
                    bubble_time = seaailab_time - ideal_time
                    seaailab_bubble_ratio = (
                        max(0.0, bubble_time / seaailab_time) if seaailab_time > 0 else 0.0
                    )
                else:
                    seaailab_bubble_ratio = 0.0
                all_results["seaailab-ilp"] = {
                    "step_time_ms": seaailab_time,
                    "max_bubble_ratio": seaailab_bubble_ratio,
                }
        except Exception as e:
            print(f"[WARNING] SeaAILab ILP scheduler failed: {e}")
            all_results["seaailab-ilp"] = {
                "step_time_ms": None,
                "max_bubble_ratio": 0.0,
            }

    # ── Print comparison table (if multiple schedulers) ──
    if len(all_results) > 1:
        _print_scheduler_comparison(all_results, training_config)

    # ── Return the best step time ──
    valid_times = [r["step_time_ms"] for r in all_results.values() if r.get("step_time_ms") is not None]
    if valid_times:
        best_time = min(valid_times)
        if is_compare_mode:
            best_name = [n for n, r in all_results.items() if r.get("step_time_ms") == best_time][0]
            print(
                f"[Primus:Performance Projection] Using best scheduler '{best_name}' step time: {best_time:.2f} ms"
            )
        return best_time
    elif primus_step_time_ms is not None:
        return primus_step_time_ms
    else:
        return None


def _get_parameter_memory(training_config, pp_rank: int) -> float:
    profiler_spec = get_language_model_profiler_spec(training_config)
    param_profiler = build_profiler(profiler_spec)
    bytes_per_param = param_profiler.get_num_bytes_per_param()

    mp_cfg = training_config.model_parallel_config
    tp_size = getattr(mp_cfg, "tensor_model_parallel_size", 1) or 1
    cp_size = getattr(mp_cfg, "context_model_parallel_size", 1) or 1
    ep_size = getattr(mp_cfg, "expert_model_parallel_size", 1) or 1
    vpp_size = getattr(mp_cfg, "virtual_pipeline_model_parallel_size", 1) or 1
    pp_size = getattr(mp_cfg, "pipeline_model_parallel_size", 1) or 1
    pipeline_layout = getattr(mp_cfg, "pipeline_model_parallel_layout", None)

    total_layers = getattr(training_config.model_config, "num_layers", 0) or 0
    mp_group = tp_size * cp_size * ep_size

    if pp_rank < 0 or pp_rank >= pp_size:
        raise ValueError(f"pp_rank {pp_rank} out of range (0-{pp_size-1})")

    layers = LanguageModelProfiler.get_layers_for_rank(
        None,
        global_rank=pp_rank * mp_group,
        n_layers=total_layers,
        pp_size=pp_size,
        tp_size=tp_size,
        cp_size=cp_size,
        ep_size=ep_size,
        num_virtual_pipeline_stages=vpp_size,
        pipeline_model_parallel_layout=pipeline_layout,
    )

    param_profiler.layers = layers
    num_params = param_profiler.estimated_num_params(pp_rank * mp_group)

    return num_params * bytes_per_param / _BYTES_PER_GB


# FSDP2 runs every layer slower in training than in the isolated layer benchmark,
# which runs without overlapping collectives. Per layer, as
# (x FSDP traffic time per microbatch, x layer compute per microbatch,
#  x FSDP traffic time once per iteration):
#
# Megatron, MI325X (8- and 16-layer training sweeps with and without FSDP2, kernel
# traces, and the full-depth runs):
#   - compute overlapping the all-gathers / reduce-scatters runs slower than the same
#     kernels alone, which grows with the layer's compute;
#   - all-gather copy-out, reduce-scatter copy-in and fp32 gradient foreach kernels,
#     and the FP8 GEMMs slowed by them, which grow with the layer's FSDP traffic;
#   - a per-iteration share that grows with the traffic: with one microbatch per
#     iteration the traffic-bound cost per layer is twice that at four microbatches.
#   Fitted on Llama 3.1 70B and Qwen 3 32B (BF16 and FP8); Llama 2 70B, Llama 3.3 70B
#   and Qwen 2.5 72B (BF16 and FP8) are held out.
#
# TorchTitan: overlapped compute runs 19-23% slower and 2-2.4% of the step is exposed
# collective time (Llama 3.1 8B / 70B, GPT-OSS 20B traces), 6-8% of the step in all;
# its FSDP copies are already in the benchmarked block.
_FSDP_INSITU_FACTORS = {"megatron": (0.7, 0.06, 1.0), "torchtitan": (0.0, 0.06, 0.0)}


def _fsdp_insitu_ms(training_config, message_info, microbatch_time_ms, num_microbatches: int = 1) -> float:
    """Per-microbatch FSDP2 cost the layer benchmark misses (0 without FSDP2).

    The per-iteration share is spread over the iteration's ``num_microbatches``.
    """
    factors = _FSDP_INSITU_FACTORS.get(getattr(training_config, "framework", None))
    if factors is None or not message_info.get("fsdp_enabled"):
        return 0.0
    num_layers = message_info.get("num_layers", 0)
    if num_layers <= 0 or microbatch_time_ms <= 0:
        return 0.0
    # Two all-gathers (forward, and backward including any recompute) and one
    # reduce-scatter per layer and microbatch, as traced. Priced within one node: the
    # copies and contention follow the bytes each GPU moves, and per-GPU throughput
    # of the FSDP configs is flat from 1 to 4 nodes.
    ag_ms = message_info.get("fsdp_node_ag_per_layer_ms", message_info.get("fsdp_ag_per_layer_ms", 0.0))
    rs_ms = message_info.get("fsdp_node_rs_per_layer_ms", message_info.get("fsdp_rs_per_layer_ms", 0.0))
    comm_ms = 2 * ag_ms + rs_ms
    comm_factor, compute_factor, per_iteration_factor = factors
    per_layer = (
        comm_factor * comm_ms
        + compute_factor * microbatch_time_ms / num_layers
        + per_iteration_factor * comm_ms / max(1, num_microbatches)
    )
    message_info["fsdp_insitu_per_layer_ms"] = per_layer
    return per_layer * num_layers


def _run_multinode_projection(
    training_config,
    single_node_time_ms,
    profiling_results,
    args,
    target_nodes: int,
    time_includes_all_microbatches: bool = False,
    benchmark_ep: int = None,
):
    """
    Run multinode projection to the specified target nodes.

    Args:
        training_config: Configuration object
        single_node_time_ms: Measured single-node time in ms
        profiling_results: Layer profiling results
        args: CLI arguments
        target_nodes: Target number of nodes for projection
        time_includes_all_microbatches: If True, single_node_time_ms already accounts for all microbatches
                                        (e.g., from pipeline simulation). If False, it's per-microbatch time.
    """
    import torch.distributed as dist

    # Only print from rank 0 to avoid duplicate output
    is_rank_0 = not dist.is_initialized() or dist.get_rank() == 0

    mp_config = training_config.model_parallel_config

    # Get parallelism config
    tp = mp_config.tensor_model_parallel_size
    pp = mp_config.pipeline_model_parallel_size
    ep = getattr(mp_config, "expert_model_parallel_size", 1)
    cp = getattr(mp_config, "context_model_parallel_size", 1)
    gpus_per_node = int(os.getenv("GPUS_PER_NODE", "8"))

    # Calculate minimum nodes required by parallelism config.
    # For MoE (EP > 1): CP is folded into EP via MoE Parallel Folding,
    # so min GPUs = TP × PP × EP.  For dense: min GPUs = TP × PP × CP.
    gpus_required = _calculate_min_gpus(tp, pp, ep, cp)
    min_nodes_required = (gpus_required + gpus_per_node - 1) // gpus_per_node

    # Validate target >= minimum required
    if target_nodes < min_nodes_required:
        raise ValueError(
            f"[Primus:Multinode] ERROR: Cannot project to {target_nodes} nodes."
            f"Minimum required by parallelism config is {min_nodes_required} nodes."
            f"--target-nodes must be >= {min_nodes_required}."
        )

    # Calculate DP for scaling.  EP is excluded from this divisor because, with
    # MoE Parallel Folding, EP borrows from the DP dimension (not from extra
    # GPUs).  Data-loading DP = world_size / (TP × PP × CP) for both dense and
    # MoE models.  Within each EP group the CP ranks share context-parallel
    # attention work while EP/CP ranks provide inner data-parallel streams.
    gpus_for_dp = tp * pp * cp  # EP excluded — it borrows from DP
    total_gpus_target = target_nodes * gpus_per_node
    dp_target = total_gpus_target // gpus_for_dp

    if is_rank_0:
        print("" + "=" * 100)
        print("Parallelism Configuration")
        print("=" * 100)
        print(f"  TP: {tp}, PP: {pp}, EP: {ep}, CP: {cp}")
        print(f"  GPUs per Node: {gpus_per_node}")
        print(f"  Minimum GPUs Required: {gpus_required}")
        print(f"  Minimum Nodes Required: {min_nodes_required}")
        print(f"  Target Nodes: {target_nodes}")

    # Load hardware config if provided
    hardware_config_dict = None
    if hasattr(args, "hardware_config") and args.hardware_config:
        hardware_config_dict = load_hardware_config(args.hardware_config)
        if is_rank_0:
            print(f"  Using custom hardware config from: {args.hardware_config}")
    else:
        if is_rank_0:
            print("  Using default hardware parameters from custom_hardware_example.yaml")

    # Calculate communication times
    total_comm_time_ms, breakdown, message_info, per_layer_info = calculate_collective_communication_time(
        training_config,
        target_nodes,
        gpus_per_node,
        tp,
        pp,
        ep,
        cp,
        dp_target,
        hardware_config_dict,
    )

    # Benchmarked time is for the minimum node configuration
    benchmarked_time_ms = single_node_time_ms

    # When scaling DP, we need to account for gradient all-reduce
    # Check if gradient all-reduce is overlapped
    overlap_grad_reduce = getattr(mp_config, "overlap_grad_reduce", True)

    # Calculate projected time
    # NOTE: Per-microbatch compute time does NOT change with DP scaling.
    # What changes is the number of microbatches per GPU (handled later).
    #
    # When time_includes_all_microbatches (pipeline simulation), the sim was
    # already run with target_dp microbatch count, so NO further DP scaling
    # is needed — the time already reflects the target configuration.
    #
    # When NOT time_includes_all_microbatches (no pipeline sim), the
    # per-microbatch compute time is constant; total iteration time is
    # computed later as: per_microbatch_time × target_microbatches.
    projected_compute_time_ms = benchmarked_time_ms

    # 2. Handle gradient all-reduce based on overlap setting
    # NOTE: Gradient allreduce happens ONCE per iteration (after the last
    # microbatch), not once per microbatch. We track the exposed (non-overlapped)
    # portion separately and add it as a per-iteration overhead.
    grad_ar_per_iteration_ms = 0.0  # Non-overlapped allreduce time (added once)
    param_ag_per_iteration_ms = 0.0  # Non-overlapped parameter all-gather (distributed optimizer)
    ddp_contention_ms = 0.0
    if dp_target > 1:
        # Calculate gradient all-reduce for target
        _, target_breakdown, target_message_info, _ = calculate_collective_communication_time(
            training_config,
            target_nodes,
            gpus_per_node,
            tp,
            pp,
            ep,
            cp,
            dp_target,
            hardware_config_dict,
        )
        target_grad_ar = target_breakdown.get("gradient_allreduce", 0)

        if overlap_grad_reduce or at_ceiling("overlap"):
            if at_ceiling("overlap"):
                # Ceiling: bucketed grad sync runs under the fwd+bwd compute of every
                # microbatch; only the part that does not fit the window stays exposed.
                rt_cfg = getattr(training_config, "runtime_config", None)
                gbs = getattr(rt_cfg, "global_batch_size", None) or 1
                mbs = getattr(rt_cfg, "micro_batch_size", None) or 1
                target_microbatches = max(1, gbs // (mbs * dp_target))
                if time_includes_all_microbatches:
                    overlap_window = projected_compute_time_ms
                else:
                    overlap_window = projected_compute_time_ms * target_microbatches
                use_dist_opt = getattr(mp_config, "use_distributed_optimizer", False)
                effective_ar = target_grad_ar * (0.5 if use_dist_opt else 1.0)
                grad_ar_per_iteration_ms = max(0.0, effective_ar - overlap_window)
            else:
                grad_ar_per_iteration_ms = _exposed_overlapped_grad_sync_ms(
                    training_config,
                    target_message_info,
                    dp_target,
                    profiling_results,
                    projected_compute_time_ms,
                    time_includes_all_microbatches,
                )
            ddp_contention_ms = (
                0.0
                if at_ceiling("overlap")
                else _megatron_ddp_overlap_contention_ms(
                    training_config, target_message_info, dp_target, profiling_results
                )
            )
            if ddp_contention_ms > 0 and is_rank_0:
                print(f"  [Grad sync] backward slowed by the overlapped reduce: +{ddp_contention_ms:.1f} ms")
        else:
            # Not overlapped: all-reduce runs sequentially after backward
            grad_ar_per_iteration_ms = target_grad_ar
        param_ag = target_message_info.get("param_allgather_ms", 0.0)
        if getattr(mp_config, "overlap_param_gather", False):
            # Overlaps the next forward, with the same imperfect hiding as the gradient reduce.
            param_ag_per_iteration_ms = 0.0 if at_ceiling("overlap") else 0.20 * param_ag
        else:
            param_ag_per_iteration_ms = param_ag

    # Per-microbatch projected time stays as compute only
    projected_time_ms = projected_compute_time_ms

    # For reporting, get full breakdown for target.
    # Pass compute time to enable physics-based FSDP overlap (compute/comm
    # ratio per layer) rather than a constant ceiling.
    total_comm_time_ms, breakdown, message_info, per_layer_info = calculate_collective_communication_time(
        training_config,
        target_nodes,
        gpus_per_node,
        tp,
        pp,
        ep,
        cp,
        dp_target,
        hardware_config_dict,
        compute_time_ms=projected_compute_time_ms,
    )

    # ── Override A2A time with measured/ratio-scaled values ──
    # When we have measured A2A, use it directly (if EP unchanged) or scale it by
    # analytical ratio (if EP changed). This is more accurate than pure analytical.
    if ep > 1:
        # Try to get measured A2A from profiling results
        measured_a2a_fwd = None
        for layer_idx, layer_data in profiling_results.items():
            if isinstance(layer_data, dict) and layer_data.get("type") == "moe":
                mlp_info = layer_data.get("mlp", {})
                measured_a2a_fwd = mlp_info.get("a2a_forward_time_ms", 0)
                if measured_a2a_fwd > 0:
                    break

        # If we have measured A2A, use subtract/add approach to get target A2A
        # This keeps other times (like permute) unchanged, only A2A time changes
        if measured_a2a_fwd and measured_a2a_fwd > 0:
            num_moe_layers = message_info.get("num_moe_layers", 0)
            if num_moe_layers > 0:
                analytical_target_a2a = message_info.get("moe_a2a_per_layer_fwd", 0)

                measured_a2a_per_layer = measured_a2a_fwd

                # Check if per-layer adjustment already corrected the A2A
                _a2a_already_adjusted = any(
                    isinstance(ld, dict)
                    and ld.get("type") == "moe"
                    and ld.get("mlp", {}).get("a2a_ep_adjusted", False)
                    for ld in profiling_results.values()
                )

                if _a2a_already_adjusted:
                    # Per-layer MoE adjustment already applied additive A2A
                    # correction and stored the target A2A. Use it directly.
                    target_a2a_per_layer = measured_a2a_per_layer
                    analytical_bench_a2a = None
                    a2a_source = "pre-adjusted by per-layer MoE correction"
                elif benchmark_ep is not None and benchmark_ep != ep and benchmark_ep > 0:
                    analytical_bench_a2a = _estimate_a2a_per_layer_ms(
                        training_config, benchmark_ep, hardware_config_dict
                    )
                    target_a2a_per_layer = (
                        measured_a2a_per_layer - analytical_bench_a2a + analytical_target_a2a
                    )
                    a2a_source = f"measured - analytical_bench({benchmark_ep}) + analytical_target({ep})"
                else:
                    target_a2a_per_layer = measured_a2a_per_layer
                    analytical_bench_a2a = None
                    a2a_source = "measured (benchmark EP not available or unchanged)"

                effective_a2a_per_layer = target_a2a_per_layer

                # When the pipeline simulation was used, A2A is already baked
                # into the per-layer wall-clock times (whether DeepEP overlapped
                # it or not). Showing it again as separate communication would
                # be misleading.  Zero it out in the breakdown so
                # "Total Communication" only reflects truly *additional* overhead.
                if time_includes_all_microbatches:
                    # A2A already inside pipeline sim — remove from breakdown
                    old_a2a_fwd = breakdown.get("moe_a2a_fwd", 0)
                    old_a2a_bwd = breakdown.get("moe_a2a_bwd", 0)
                    breakdown["moe_a2a_fwd"] = 0
                    breakdown["moe_a2a_bwd"] = 0
                    total_comm_time_ms = total_comm_time_ms - old_a2a_fwd - old_a2a_bwd
                    message_info["moe_a2a_per_layer_fwd"] = effective_a2a_per_layer
                    message_info["a2a_in_pipeline_sim"] = True
                else:
                    # No pipeline sim — A2A must be accounted for in the
                    # communication breakdown explicitly.
                    total_a2a_fwd = effective_a2a_per_layer * num_moe_layers
                    total_a2a_bwd = effective_a2a_per_layer * num_moe_layers
                    old_a2a_fwd = breakdown.get("moe_a2a_fwd", 0)
                    old_a2a_bwd = breakdown.get("moe_a2a_bwd", 0)
                    breakdown["moe_a2a_fwd"] = total_a2a_fwd
                    breakdown["moe_a2a_bwd"] = total_a2a_bwd
                    message_info["moe_a2a_per_layer_fwd"] = effective_a2a_per_layer
                    total_comm_time_ms = (
                        total_comm_time_ms - old_a2a_fwd - old_a2a_bwd + total_a2a_fwd + total_a2a_bwd
                    )

                use_deepep = getattr(training_config.model_config, "use_turbo_deepep", False)
                if is_rank_0:
                    print("  [INFO] A2A timing (measured/scaled):")
                    print(f"    Analytical target (EP={ep}): {analytical_target_a2a:.3f} ms/layer")
                    if analytical_bench_a2a is not None:
                        print(
                            f"    Analytical benchmark (EP={benchmark_ep}): {analytical_bench_a2a:.3f} ms/layer"
                        )
                    print(f"    Measured: {measured_a2a_per_layer:.3f} ms/layer")
                    print(f"    Using: {target_a2a_per_layer:.3f} ms/layer ({a2a_source})")
                    if time_includes_all_microbatches:
                        print(
                            "    → A2A already included in pipeline simulation layer times (not added to comm overhead)"
                        )
                    elif use_deepep:
                        print("    DeepEP ON: A2A overlap already baked into layer times")
                    total_a2a_display = effective_a2a_per_layer * num_moe_layers * 2
                    print(f"    Total A2A: {total_a2a_display:.3f} ms ({num_moe_layers} layers)")

    # Safety net: if the pipeline sim was used but no measured A2A was found
    # (e.g. ep > 1 but profiler didn't decompose A2A), still zero out the
    # analytical A2A in the breakdown — it's already inside the sim.
    if time_includes_all_microbatches and not message_info.get("a2a_in_pipeline_sim", False):
        old_fwd = breakdown.get("moe_a2a_fwd", 0)
        old_bwd = breakdown.get("moe_a2a_bwd", 0)
        if old_fwd > 0 or old_bwd > 0:
            breakdown["moe_a2a_fwd"] = 0
            breakdown["moe_a2a_bwd"] = 0
            total_comm_time_ms -= old_fwd + old_bwd
            message_info["a2a_in_pipeline_sim"] = True

    # Add exposed FSDP communication time to projected time
    # (total_comm_time_ms already has overlap accounted for - it's the critical path)
    fsdp_exposed = message_info.get("fsdp_exposed_ms", 0)
    if fsdp_exposed > 0:
        projected_time_ms += fsdp_exposed

    if not time_includes_all_microbatches:
        rc = training_config.runtime_config
        insitu_dp = target_nodes * gpus_per_node // max(1, tp * pp * cp)
        insitu_microbatches = max(
            1,
            getattr(rc, "global_batch_size", 1) // max(1, getattr(rc, "micro_batch_size", 1) * insitu_dp),
        )
        fsdp_insitu = _fsdp_insitu_ms(training_config, message_info, single_node_time_ms, insitu_microbatches)
        if fsdp_insitu > 0:
            projected_time_ms += fsdp_insitu
            if is_rank_0:
                print(
                    f"  [FSDP2 in-situ] +{fsdp_insitu:.1f} ms per microbatch "
                    f"({message_info['fsdp_insitu_per_layer_ms']:.2f} ms/layer the layer benchmark does not see)"
                )

    # Calculate values needed for both printing and return
    target_world_size = target_nodes * gpus_per_node
    target_dp_for_microbatch = target_world_size // (tp * pp * cp)

    # Get runtime config for tokens/s calculation
    runtime_config = training_config.runtime_config
    seq_len = getattr(runtime_config, "sequence_length", 4096)
    global_batch = getattr(runtime_config, "global_batch_size", 128)
    micro_batch = getattr(runtime_config, "micro_batch_size", 1)

    # Calculate number of microbatches per GPU for the target configuration
    target_microbatches_per_gpu = (
        global_batch // (micro_batch * target_dp_for_microbatch) if target_dp_for_microbatch > 0 else 1
    )

    # Handle edge case where global_batch is smaller than micro_batch * target_dp
    if target_microbatches_per_gpu == 0:
        if is_rank_0:
            required_batch = micro_batch * target_dp_for_microbatch
            print(
                f"⚠️  WARNING: global_batch_size ({global_batch}) < micro_batch ({micro_batch}) × target_DP ({target_dp_for_microbatch}) = {required_batch}"
            )
            print(
                f"   Consider increasing global_batch_size to at least {required_batch} for {target_nodes} nodes"
            )
            print(
                f"   Using 1 microbatch for projection (effective global_batch = {micro_batch * target_dp_for_microbatch})"
            )
        target_microbatches_per_gpu = 1

    # Estimate optimizer step time (once per iteration, after all microbatches)
    # Only hardware-profile metadata (HBM bandwidth) is needed here, not full
    # GEMM simulation, so require_simulation=False avoids a hard origami
    # dependency when running in benchmark mode.
    gpu_arch = getattr(args, "gpu_arch", None)
    gpu_clock_mhz = getattr(args, "gpu_clock_mhz", None)
    gemm_backend_for_optim = get_gemm_simulation_backend(
        backend_name=None,
        gpu_arch=gpu_arch,
        gpu_clock_mhz=gpu_clock_mhz,
        require_simulation=False,
    )
    optimizer_profiler = OptimizerProfiler(config=training_config, gemm_backend=gemm_backend_for_optim)
    optimizer_step_ms = optimizer_profiler.estimated_step_time_ms(dp_size=dp_target)

    # Prefer the on-silicon measured optimizer.step() (benchmark mode) over the
    # bandwidth-only analytic model.  The analytic estimate assumes the step is
    # HBM-bandwidth-bound, but for V4-scale distributed MoE it is launch-bound
    # (hundreds of small per-expert multi_tensor Adam shards + grad clip),
    # measured ~19x higher.  Only used when the optimizer was benchmarked at the
    # target EP/DP config (true when benchmark GPUs == target GPUs).
    _optimizer_bench = (
        profiling_results.get("_optimizer_benchmark") if isinstance(profiling_results, dict) else None
    )
    if _optimizer_bench and _optimizer_bench.get("step_time_ms"):
        _measured_opt_ms = float(_optimizer_bench["step_time_ms"])
        if _optimizer_bench.get("dense_params") is not None:
            # The step streams every element of this rank's optimizer shard, so
            # it scales with the shard size from the 1-node benchmark model to
            # the target pipeline stage and DP sharding.
            _mp = training_config.model_parallel_config
            _dist = bool(
                getattr(_mp, "use_distributed_optimizer", False)
                or getattr(_mp, "use_torch_fsdp2", False)
                or _optimizer_bench.get("sharded", False)
            )
            _bench_elems = _optimizer_step_elems(
                _optimizer_bench["dense_params"],
                _optimizer_bench["expert_params"],
                _optimizer_bench.get("dp", 1),
                _optimizer_bench.get("expert_dp", 1),
                _dist,
            )
            _, _, _tgt_info, _ = calculate_collective_communication_time(
                training_config, target_nodes, gpus_per_node, tp, pp, ep, cp, dp_target, hardware_config_dict
            )
            _tgt_elems = _optimizer_step_elems(
                _tgt_info["non_expert_params_per_rank"],
                _tgt_info["expert_params_per_rank"],
                dp_target,
                max(1, dp_target // max(ep, 1)),
                _dist,
            )
            _per_elem = _optimizer_bench.get("per_element_ms")
            if _bench_elems > 0 and _per_elem:
                # Split the measured step into per-element work (measured on a
                # dummy shard) and per-step work (launches, grad-norm
                # reduction); the benchmark's synchronous parameter all-gather
                # is removed since the target's is modelled with the grad sync.
                _bench_gather_ms = 0.0
                _coll = profiling_results.get("_dp_reduce_scatter_benchmark") or {}
                # Only Megatron's distributed optimizer gathers params inside step().
                if getattr(_mp, "use_distributed_optimizer", False) and not _optimizer_bench.get(
                    "overlap_param_gather"
                ):
                    _bench_gather_ms = float(_coll.get("all_gather_ms", 0.0))
                _fixed_ms = max(0.0, _measured_opt_ms - _bench_gather_ms - _per_elem * _bench_elems)
                if is_rank_0:
                    print(
                        f"[Primus:Performance Projection] Optimizer step: per-step {_fixed_ms:.2f} ms + "
                        f"{_per_elem * 1e9:.2f} ms/1e9 elems x {_tgt_elems / 1e6:.0f}M target elems "
                        f"(benchmark {_bench_elems / 1e6:.0f}M elems, param all-gather {_bench_gather_ms:.2f} ms)"
                    )
                _measured_opt_ms = _fixed_ms + _per_elem * _tgt_elems
        if is_rank_0:
            print(
                f"[Primus:Performance Projection] Optimizer step: using MEASURED "
                f"{_measured_opt_ms:.2f} ms (analytic estimate was {optimizer_step_ms:.2f} ms)"
            )
        optimizer_step_ms = _measured_opt_ms

    grad_ar_per_iteration_ms = kernel_report.term(
        "dp_grad_reduce", "step", grad_ar_per_iteration_ms, kind="comm", scope_name="iteration"
    )
    optimizer_step_ms = kernel_report.term(
        "optimizer", "step", optimizer_step_ms, kind="optimizer", scope_name="iteration"
    )
    if param_ag_per_iteration_ms > 0:
        param_ag_per_iteration_ms = kernel_report.term(
            "dp_param_gather", "step", param_ag_per_iteration_ms, kind="comm", scope_name="iteration"
        )
    grad_ar_per_iteration_ms += param_ag_per_iteration_ms
    if ddp_contention_ms > 0:
        ddp_contention_ms = kernel_report.term(
            "dp_reduce_contention", "step", ddp_contention_ms, kind="compute", scope_name="iteration"
        )
    engine_step_ms = kernel_report.extras("iteration", "step")

    # Build full iteration time:
    #   compute (per-microbatch) × num_microbatches + gradient allreduce + optimizer step
    if time_includes_all_microbatches:
        full_iteration_time_ms = (
            projected_time_ms
            + grad_ar_per_iteration_ms
            + optimizer_step_ms
            + engine_step_ms
            + ddp_contention_ms
        )
        time_breakdown_str = f"{full_iteration_time_ms:.3f} ms (from pipeline simulation"
        if grad_ar_per_iteration_ms > 0:
            time_breakdown_str += f" + {grad_ar_per_iteration_ms:.1f} ms grad AR"
        if ddp_contention_ms > 0:
            time_breakdown_str += f" + {ddp_contention_ms:.1f} ms reduce contention"
        time_breakdown_str += f" + {optimizer_step_ms:.1f} ms optimizer"
        if engine_step_ms > 0:
            time_breakdown_str += f" + {engine_step_ms:.1f} ms calibrated per-step engine work"
        time_breakdown_str += ")"
    else:
        compute_total = projected_time_ms * target_microbatches_per_gpu
        full_iteration_time_ms = (
            compute_total + grad_ar_per_iteration_ms + optimizer_step_ms + engine_step_ms + ddp_contention_ms
        )
        time_breakdown_str = f"{full_iteration_time_ms:.3f} ms ({target_microbatches_per_gpu} microbatches × {projected_time_ms:.3f} ms"
        if grad_ar_per_iteration_ms > 0:
            time_breakdown_str += f" + {grad_ar_per_iteration_ms:.1f} ms grad AR"
        if ddp_contention_ms > 0:
            time_breakdown_str += f" + {ddp_contention_ms:.1f} ms reduce contention"
        time_breakdown_str += f" + {optimizer_step_ms:.1f} ms optimizer"
        if engine_step_ms > 0:
            time_breakdown_str += f" + {engine_step_ms:.1f} ms calibrated per-step engine work"
        time_breakdown_str += ")"

    # Calculate tokens/s/GPU (tokens processed per second per GPU)
    tokens_per_iter = global_batch * seq_len
    target_tokens_per_sec_per_gpu = (
        tokens_per_iter * 1000 / full_iteration_time_ms / target_world_size
        if full_iteration_time_ms > 0
        else 0
    )

    # Print results (only from rank 0)
    if is_rank_0:
        print("" + "=" * 100)
        print("Multinode Scaling Projection Results")
        print("=" * 100)
        print(f"📊 Parallelism: TP={tp}, PP={pp}, EP={ep}, CP={cp}")

        # Communication Breakdown
        print("📡 Communication Breakdown:")
        for op_name, op_time in breakdown.items():
            if op_time > 0:
                print(f"   {op_name}: {op_time:.3f} ms", end="")
                if op_name == "gradient_allreduce" and "gradient_allreduce_size_mb" in message_info:
                    moe_no_overlap = message_info.get("moe_ar_no_overlap", False)
                    if moe_no_overlap:
                        detail = " [MoE: NOT overlapped]"
                        expert_ms = message_info.get("expert_ar_time_ms", 0)
                        non_expert_ms = message_info.get("non_expert_ar_time_ms", 0)
                        dp_reps = message_info.get("expert_ar_dp_replicas", 0)
                        detail += f"\n     Expert AR: {expert_ms:.1f} ms (across {dp_reps} nodes)"
                        detail += f" | Non-expert AR: {non_expert_ms:.1f} ms"
                    else:
                        overlapped_flag = message_info.get("gradient_allreduce_overlapped", False)
                        detail = " [OVERLAPPED]" if overlapped_flag else ""
                    print(f" (message: {message_info['gradient_allreduce_size_mb']:.2f} MB){detail}")
                elif op_name == "moe_a2a_fwd" and "moe_a2a_size_mb" in message_info:
                    print(
                        f" (message: {message_info['moe_a2a_size_mb']:.2f} MB, {message_info['num_moe_layers']} layers × {message_info['moe_a2a_per_layer_fwd']:.3f} ms/layer)"
                    )
                elif op_name == "moe_a2a_bwd" and "moe_a2a_size_mb" in message_info:
                    print(
                        f" (message: {message_info['moe_a2a_size_mb']:.2f} MB, {message_info['num_moe_layers']} layers × {message_info['moe_a2a_per_layer_fwd']:.3f} ms/layer)"
                    )
                else:
                    print("")
        if message_info.get("a2a_in_pipeline_sim", False):
            a2a_per_layer = message_info.get("moe_a2a_per_layer_fwd", 0)
            n_moe = message_info.get("num_moe_layers", 0)
            print(
                f"   moe_a2a: (included in pipeline simulation — {n_moe} layers × {a2a_per_layer:.3f} ms/layer)"
            )
        print(f"   Total Communication (critical path): {total_comm_time_ms:.3f} ms")

        # Target Configuration Summary (at the end for easy visibility)
        print(f"🎯 Target Configuration ({target_nodes} nodes):")
        print(f"   Nodes: {target_nodes}, GPUs: {target_world_size}")
        print(f"   TP={tp}, PP={pp}, EP={ep}, CP={cp}, DP={target_dp_for_microbatch}")
        print(f"   Iteration Time: {time_breakdown_str}")
        print(f"   Tokens/s/GPU: {target_tokens_per_sec_per_gpu:,.0f}")
        print("=" * 100)

    # Return results for final summary
    return {
        "target_nodes": target_nodes,
        "target_gpus": target_world_size,
        "tp": tp,
        "pp": pp,
        "ep": ep,
        "cp": cp,
        "dp": target_dp_for_microbatch,
        "iteration_time_ms": full_iteration_time_ms,
        "tokens_per_sec_per_gpu": target_tokens_per_sec_per_gpu,
    }


_KERNEL_ENV = {
    "kernel_report": "PRIMUS_KERNEL_REPORT",
    "kernel_calibration": "PRIMUS_KERNEL_CALIBRATION",
    "kernel_speedups": "PRIMUS_KERNEL_SPEEDUPS",
}


def _kernel_option(args, name: str) -> str:
    """A kernel-report path from the CLI, or else from its environment variable."""
    return getattr(args, name, None) or os.getenv(_KERNEL_ENV[name], "")


def _activate_kernel_ledger(args) -> Optional[kernel_report.Ledger]:
    """Start recording the simulated kernels when a report, calibration or speedups was asked for."""
    if not any(_kernel_option(args, name) for name in _KERNEL_ENV):
        return None
    ledger = kernel_report.Ledger.from_paths(
        _kernel_option(args, "kernel_calibration"), _kernel_option(args, "kernel_speedups")
    )
    kernel_report.activate(ledger)
    return ledger


def launch_projection_from_cli(args, overrides):
    """Entry point for ``projection performance``: expected or ceiling bound, plus optional headroom.

    ``--bound ceiling`` projects with ``--ceiling-levers`` at their physical
    best; ``--headroom`` additionally re-runs the projection per lever (quietly)
    and prints expected vs. ceiling with a per-lever waterfall.  Returns the
    multinode result dict (with ``"headroom"`` when requested), or None when no
    multinode projection ran.
    """
    bound = getattr(args, "projection_bound", None) or "expected"
    levers = parse_levers(getattr(args, "ceiling_levers", None))
    want_headroom = bool(getattr(args, "headroom", False))
    if bound == "ceiling" or want_headroom:
        check_simulate_only(args)

    shown = levers if bound == "ceiling" else ()
    pristine = (copy.deepcopy(args), list(overrides or [])) if want_headroom else None
    with ceiling_levers(shown):
        if bound == "ceiling" and int(os.getenv("RANK", "0")) == 0:
            print(f"[Primus:Performance Projection] Bound: ceiling ({', '.join(active_levers())})")
        result = _launch_projection(args, overrides)

    report = None
    if want_headroom:

        def _project(active):
            with ceiling_levers(active), contextlib.redirect_stdout(io.StringIO()):
                return _launch_projection(copy.deepcopy(pristine[0]), list(pristine[1]))

        report = headroom(
            _project, levers, getattr(args, "headroom_measured", None), known={tuple(shown): result}
        )

    if report is not None:
        if int(os.getenv("RANK", "0")) == 0:
            print(format_headroom(report))
        if result is not None:
            result["headroom"] = report
    return result


def _launch_projection(args, overrides):
    """
    Entry point for the 'performance_projection' subcommand.

    Benchmarks Megatron transformer layers and aggregates performance metrics.

    If --target-nodes is specified, also runs multinode scaling projection.
    If the parallelism configuration requires multiple nodes, automatically reduces
    to single-node for benchmarking and estimates performance with PP overhead.

    Sub-node benchmarking (--benchmark-gpus):
        When --benchmark-gpus is set lower than GPUS_PER_NODE, the tool reduces
        parallelism (PP, EP, and if necessary TP) to fit the benchmark GPU count,
        benchmarks on those GPUs, and then analytically upscales to the full
        node and multi-node configurations.

    Args:
        args: Command-line arguments
        overrides: Configuration overrides
    """
    cfg_path = Path(args.config)
    if not cfg_path.exists():
        raise FileNotFoundError(f"[Primus:Performance Projection] Config file '{cfg_path}' not found.")

    set_hbm_bandwidth_override(getattr(args, "hbm_bandwidth_gbps", None))
    set_calibrated_hbm_bandwidth(None)

    # Load Primus configuration
    primus_config, unknown_overrides = load_primus_config(args, overrides)
    # Translate the backend's own config spelling into the projection's before
    # anything below reads or edits parallel degrees on the namespace.
    normalize_primus_config(primus_config)

    # ── Apply projection-specific CLI overrides to the config ──
    # These args are registered in the projection CLI so they don't leak
    # to the Megatron trainer as unknown extra_args.
    module_cfg = primus_config.get_module_config("pre_trainer")
    is_rank_0 = int(os.getenv("RANK", "0")) == 0
    cli_overrides_applied = []

    cli_ep_size = getattr(args, "target_ep_size", None)
    if cli_ep_size is not None:
        module_cfg.expert_model_parallel_size = cli_ep_size
        cli_overrides_applied.append(f"expert_model_parallel_size={cli_ep_size}")

    cli_mbs = getattr(args, "micro_batch_size", None)
    if cli_mbs is not None:
        module_cfg.micro_batch_size = cli_mbs
        cli_overrides_applied.append(f"micro_batch_size={cli_mbs}")

    cli_gbs = getattr(args, "global_batch_size", None)
    if cli_gbs is not None:
        module_cfg.global_batch_size = cli_gbs
        cli_overrides_applied.append(f"global_batch_size={cli_gbs}")

    cli_vpp = getattr(args, "num_virtual_stages_per_pipeline_rank", None)
    if cli_vpp is not None:
        module_cfg.virtual_pipeline_model_parallel_size = cli_vpp
        module_cfg.num_virtual_stages_per_pipeline_rank = cli_vpp
        cli_overrides_applied.append(f"virtual_pipeline_model_parallel_size={cli_vpp}")

    cli_enable_zb = getattr(args, "enable_zero_bubble", False)
    if cli_enable_zb:
        module_cfg.enable_zero_bubble = True
        cli_overrides_applied.append("enable_zero_bubble=True")

    cli_enable_deepep = getattr(args, "enable_deepep", False)
    if cli_enable_deepep:
        if hasattr(module_cfg, "model") and hasattr(module_cfg.model, "moe"):
            module_cfg.model.moe.use_turbo_deepep = True
        else:
            module_cfg.use_turbo_deepep = True
        cli_overrides_applied.append("use_turbo_deepep=True")

    cli_sync_free_stage = getattr(args, "sync_free_stage", 0) or 0
    if cli_sync_free_stage > 0:
        module_cfg.turbo_sync_free_moe_stage = cli_sync_free_stage
        if not cli_enable_deepep:
            if hasattr(module_cfg, "model") and hasattr(module_cfg.model, "moe"):
                module_cfg.model.moe.use_turbo_deepep = True
            else:
                module_cfg.use_turbo_deepep = True
        cli_overrides_applied.append(f"turbo_sync_free_moe_stage={cli_sync_free_stage}")

    if cli_overrides_applied and is_rank_0:
        print("[Primus:Performance Projection] CLI overrides applied to config:")
        for ov in cli_overrides_applied:
            print(f"  {ov}")

    primus_config_original = copy.deepcopy(primus_config)
    assert_recompute_pipeline_compat(
        convert_primus_config_to_projection_config(primus_config_original),
        primus_config=primus_config_original,
        pipeline_schedule_algorithm=getattr(args, "pipeline_schedule_algorithm", None),
    )

    # Check if we need to reduce config for single-node benchmarking
    gpus_per_node = int(os.getenv("GPUS_PER_NODE", "8"))

    # Get benchmark GPU count from CLI (sub-node benchmarking support)
    benchmark_gpus = getattr(args, "benchmark_gpus", None)
    if benchmark_gpus is None:
        benchmark_gpus = gpus_per_node

    is_sub_node_benchmark = benchmark_gpus < gpus_per_node

    # Get target nodes from CLI flag (--target-nodes or --target-num-nodes)
    target_nodes = getattr(args, "target_nodes", None)
    if target_nodes is None:
        target_nodes = getattr(args, "target_num_nodes", None)

    # ── Optional: skip bench entirely and project from a saved artifact ──
    # ``--load-benchmark`` lets a user run the perf projection from a JSON
    # written by an earlier bench (e.g. one that fed the memory projection
    # too).  When set, we reconstruct ``reduction_info`` from the
    # artifact's metadata and load ``profiling_results`` from disk.
    load_benchmark_path = getattr(args, "load_benchmark", None)
    is_rank_0 = int(os.getenv("RANK", "0")) == 0

    # Store original parallelism before any modifications
    module_config = primus_config.get_module_config("pre_trainer")
    if load_benchmark_path:
        loaded_metadata = _load_artifact(load_benchmark_path).get("metadata", {}) or {}
        reduction_info = _reduction_info_from_artifact_metadata(loaded_metadata, gpus_per_node)
        if is_rank_0:
            print(f"[Primus:Performance Projection] Loading bench artifact: {load_benchmark_path}")
            print(
                f"  metadata: TP={reduction_info['benchmark_tp']}/{reduction_info['original_tp']} "
                f"PP={reduction_info['benchmark_pp']}/{reduction_info['original_pp']} "
                f"EP={reduction_info['benchmark_ep']}/{reduction_info['original_ep']} "
                f"(bench/target)"
            )
    else:
        reduction_info = _calculate_single_node_config(
            copy.deepcopy(module_config), gpus_per_node, benchmark_gpus=benchmark_gpus
        )

    # Calculate minimum nodes required
    min_nodes_required = reduction_info["original_nodes_required"]

    # If target_nodes not specified, default to minimum required.
    if target_nodes is None:
        target_nodes = min_nodes_required

    # ── Auto-hybrid: run bg=1 compute baseline when EP was reduced ──
    # When benchmark_ep != original_ep, measured compute at the reduced EP
    # includes artifacts (different token routing, contention) that don't
    # represent the target config.  We automatically run bg=1 profiling
    # for clean compute and merge it with the bg=N measured A2A later.
    # Skip when: bg==ep (no reduction), simulation mode, --profile-only,
    # or --load-benchmark (the artifact already has the merged compute).
    profiling_mode = getattr(args, "profiling_mode", "benchmark")
    kernel_ledger = _activate_kernel_ledger(args) if profiling_mode == "simulate" else None
    _auto_bg1_results = None
    _auto_bg1_meta = None
    need_auto_hybrid = (
        reduction_info["adjusted"]
        and reduction_info["original_ep"] != reduction_info["benchmark_ep"]
        and profiling_mode in ("benchmark", "both")
        and not getattr(args, "profile_only", False)
        and not getattr(args, "compute_baseline", None)
        and not load_benchmark_path
    )
    if need_auto_hybrid:
        if is_rank_0:
            print(
                f"\n[Primus:Performance Projection] EP reduced "
                f"({reduction_info['original_ep']} → {reduction_info['benchmark_ep']}): "
                f"auto-running bg=1 for clean compute baseline..."
            )
        _auto_bg1_results, _auto_bg1_meta = _run_automatic_bg1_baseline(args, reduction_info)

    if reduction_info["adjusted"] and not load_benchmark_path:
        benchmark_label = f"{benchmark_gpus}-GPU" if is_sub_node_benchmark else "single-node"
        print("" + "=" * 100)
        if is_sub_node_benchmark:
            print(f"[Primus:Performance Projection] Sub-node benchmarking: {benchmark_gpus} GPU(s)")
            gpus_per_tray = benchmark_gpus
            trays_per_node = gpus_per_node // gpus_per_tray if gpus_per_tray > 0 else 1
            print(
                f"  Topology: {gpus_per_tray} GPUs/tray × {trays_per_node} trays/node "
                f"= {gpus_per_node} GPUs/node"
            )
        else:
            print("[Primus:Performance Projection] Multi-node configuration detected")
        print("=" * 100)
        print(f"  Original configuration requires {min_nodes_required} nodes minimum:")
        print(
            f"    TP={reduction_info['original_tp']}, PP={reduction_info['original_pp']}, "
            f"EP={reduction_info['original_ep']}, CP={reduction_info['original_cp']}"
        )
        print(f"  Reducing to {benchmark_label} configuration for benchmarking:")
        print(
            f"    TP={reduction_info['benchmark_tp']}, PP={reduction_info['benchmark_pp']}, "
            f"EP={reduction_info['benchmark_ep']}, CP={reduction_info['original_cp']}"
        )

        # Show what was changed
        changes = []
        if reduction_info["original_tp"] != reduction_info["benchmark_tp"]:
            changes.append(f"TP {reduction_info['original_tp']} → {reduction_info['benchmark_tp']}")
        if reduction_info["original_pp"] != reduction_info["benchmark_pp"]:
            changes.append(f"PP {reduction_info['original_pp']} → {reduction_info['benchmark_pp']}")
        if reduction_info["original_ep"] != reduction_info["benchmark_ep"]:
            changes.append(f"EP {reduction_info['original_ep']} → {reduction_info['benchmark_ep']}")

        if changes:
            print(f"    ({', '.join(changes)})")

        print("  Will estimate performance by analytically adding communication overhead back.")
        print("=" * 100)

        # Apply the reduction to the config used for benchmarking
        primus_config.get_module_config("pre_trainer").pipeline_model_parallel_size = reduction_info[
            "benchmark_pp"
        ]
        if reduction_info["benchmark_pp"] <= 1:
            if hasattr(
                primus_config.get_module_config("pre_trainer"),
                "virtual_pipeline_model_parallel_size",
            ):
                primus_config.get_module_config("pre_trainer").virtual_pipeline_model_parallel_size = 1
            if hasattr(
                primus_config.get_module_config("pre_trainer"),
                "pipeline_model_parallel_layout",
            ):
                primus_config.get_module_config("pre_trainer").pipeline_model_parallel_layout = None
        primus_config.get_module_config("pre_trainer").expert_model_parallel_size = reduction_info[
            "benchmark_ep"
        ]
        if reduction_info["benchmark_tp"] != reduction_info["original_tp"]:
            primus_config.get_module_config("pre_trainer").tensor_model_parallel_size = reduction_info[
                "benchmark_tp"
            ]
        # Also propagate num_experts adjustment so that the profiler sees
        # the correct experts_per_rank (e.g. 128/4=32, not 256/4=64).
        if reduction_info.get("benchmark_num_experts") is not None:
            primus_config.get_module_config("pre_trainer").num_experts = reduction_info[
                "benchmark_num_experts"
            ]

        # When benchmark downscale leaves TP*EP==1, Primus Turbo's DeepEP Flex
        # token dispatcher asserts `TPxEP > 1` and its underlying DeepEP buffer
        # kernel configs are only defined for num_ranks >= 2, so the benchmark
        # subprocess cannot instantiate.  Auto-disable use_turbo_deepep for the
        # benchmark subprocess only; the target config (primus_config_original)
        # retains turbo-deepep, and the target A2A is recovered analytically
        # downstream.
        _bench_cfg = primus_config.get_module_config("pre_trainer")
        _bench_tp = reduction_info.get("benchmark_tp", 1) or 1
        _bench_ep = reduction_info.get("benchmark_ep", 1) or 1
        if _bench_tp * _bench_ep <= 1 and getattr(_bench_cfg, "use_turbo_deepep", False):
            if int(os.getenv("RANK", "0")) == 0:
                print(
                    "[Primus:Performance Projection] Benchmark TP*EP=1; "
                    "auto-disabling use_turbo_deepep for the benchmark subprocess "
                    "(target config retains turbo-deepep; A2A is reconstructed analytically)."
                )
            _bench_cfg.use_turbo_deepep = False
            if hasattr(_bench_cfg, "model") and hasattr(getattr(_bench_cfg, "model", None), "moe"):
                _bench_cfg.model.moe.use_turbo_deepep = False

    if load_benchmark_path:
        # Load pre-computed timing/memory from the artifact and skip the
        # bench entirely.  `_load_artifact` was already called above to
        # populate metadata; reload here so we get the keyed-by-int
        # profiling_results that downstream code expects.
        from_load_results, _ = _load_profiling_results(load_benchmark_path)
        profiling_results = from_load_results
        saved_calibration = profiling_results.get("_hardware_calibration")
        _apply_loaded_calibration(saved_calibration, args, is_rank_0)
        if is_rank_0:
            n_layers = sum(1 for k in profiling_results if isinstance(k, int))
            print(
                f"[Primus:Performance Projection] Loaded {n_layers} profiled layers "
                f"from artifact; bench step skipped."
            )
    elif profiling_mode == "simulate":
        # Pure simulation – no GPU / trainer required
        profiling_results = _run_layer_simulation(primus_config, args)
    elif profiling_mode == "both":
        # Run both benchmark and simulation, keep benchmark results for
        # downstream pipeline simulation / multinode projection, but print
        # a side-by-side comparison.
        sim_results = _run_layer_simulation(copy.deepcopy(primus_config), args)
        bench_results = _run_layer_benchmark_cached(
            primus_config, unknown_overrides, reduction_info, args=args
        )

        is_rank_0 = int(os.getenv("RANK", "0")) == 0
        if is_rank_0:
            print("\n" + "=" * 100)
            print("[Primus:Performance Projection] Benchmark vs Simulation Comparison")
            print("=" * 100)
            for key in bench_results:
                if key in ("embedding", "output"):
                    continue
                bd = bench_results[key]
                sd = sim_results.get(key, {})
                if not isinstance(bd, dict):
                    continue
                lt = bd.get("type", key)
                b_fwd = bd.get("forward_time_ms", 0)
                b_bwd = bd.get("backward_time_ms", 0)
                s_fwd = sd.get("forward_time_ms", 0)
                s_bwd = sd.get("backward_time_ms", 0)
                fwd_err = ((s_fwd - b_fwd) / b_fwd * 100) if b_fwd else 0
                bwd_err = ((s_bwd - b_bwd) / b_bwd * 100) if b_bwd else 0
                print(f"  Layer type: {lt}")
                print(f"    Forward:  bench={b_fwd:.2f} ms  sim={s_fwd:.2f} ms  (err={fwd_err:+.1f}%)")
                print(f"    Backward: bench={b_bwd:.2f} ms  sim={s_bwd:.2f} ms  (err={bwd_err:+.1f}%)")
            print("=" * 100)

        # Use benchmark results for the rest of the pipeline
        profiling_results = bench_results
    else:
        # Default: actual GPU benchmark
        profiling_results = _run_layer_benchmark_cached(
            primus_config, unknown_overrides, reduction_info, args=args
        )

    # ── Save bench artifact if requested ──
    # ``--save-benchmark`` (preferred) and ``--save-profiling`` (deprecated)
    # both land on the same artifact.  The new name is preferred so the
    # bench artifact can be shared cleanly with memory projection.
    save_benchmark_path = getattr(args, "save_benchmark", None)
    save_profiling_path = getattr(args, "save_profiling", None)
    save_path = save_benchmark_path or save_profiling_path
    is_rank_0 = int(os.getenv("RANK", "0")) == 0
    if save_path and is_rank_0:
        if save_profiling_path and not save_benchmark_path:
            print(
                "[Primus:Performance Projection] WARNING: --save-profiling is "
                "deprecated; use --save-benchmark instead. The artifact format "
                "is unchanged and shareable between perf and memory projections."
            )
        _save_profiling_results(profiling_results, reduction_info, save_path)
        print(f"[Primus:Performance Projection] Bench artifact saved to: {save_path}")

    # ── Early exit for --profile-only (used by bg=1 subprocess) ──
    if getattr(args, "profile_only", False):
        if is_rank_0:
            print("[Primus:Performance Projection] --profile-only: exiting after profiling.")
        return None

    # Use original config for projection calculations
    training_config = convert_primus_config_to_projection_config(primus_config_original)
    _mix_attention_window_variants(profiling_results, training_config)

    # Update data_parallel_size based on target_nodes
    # This ensures the pipeline simulation calculates the correct number of microbatches.
    # DP = world_size / (TP × PP × CP) for both dense and MoE.  With MoE Parallel
    # Folding, EP borrows from the DP dimension (CP is folded into EP), so EP
    # does not appear in the DP divisor.
    mp_config = training_config.model_parallel_config
    tp = mp_config.tensor_model_parallel_size
    pp = mp_config.pipeline_model_parallel_size
    cp = getattr(mp_config, "context_parallel_size", 1) or 1
    ep = getattr(mp_config, "expert_model_parallel_size", 1) or 1

    # Calculate DP for the TARGET configuration (what we're projecting to)
    # The pipeline simulator simulates the target config, so it needs target DP for microbatch calculation
    target_world_size = target_nodes * gpus_per_node

    # DP = world_size / (TP × PP × CP) — EP excluded (borrows from DP via folding)
    target_dp = target_world_size // (tp * pp * cp)

    # Also show benchmark config for reference
    benchmark_pp = reduction_info.get("benchmark_pp", pp)
    benchmark_ep = reduction_info.get("benchmark_ep", ep)
    benchmark_tp = reduction_info.get("benchmark_tp", tp)
    benchmark_world_size = benchmark_gpus
    benchmark_dp = max(1, benchmark_world_size // (benchmark_tp * benchmark_pp * cp))

    # Only print from rank 0
    is_rank_0 = int(os.getenv("RANK", "0")) == 0

    benchmark_label = f"{benchmark_gpus} GPUs" if is_sub_node_benchmark else "1 node"
    if is_rank_0:
        print("[Primus:Training Projection] Configuration Summary:")
        print(
            f"  Benchmark Config: TP={benchmark_tp}, PP={benchmark_pp}, EP={benchmark_ep}, "
            f"CP={cp}, DP={benchmark_dp} ({benchmark_label})"
        )
        print(f"  Target Config: TP={tp}, PP={pp}, EP={ep}, CP={cp}, DP={target_dp} ({target_nodes} nodes)")

    # =========================================================================
    # TRAINING MODE — full forward + backward + optimizer + gradient AllReduce
    # =========================================================================

    # Use BENCHMARK DP for pipeline simulation to get consistent baseline
    # The multinode projection will then scale from this baseline to target
    global_batch = training_config.runtime_config.global_batch_size
    micro_batch = training_config.runtime_config.micro_batch_size
    # Pipeline simulation must use the TARGET DP for microbatch count because it
    # simulates the target PP stages.  The multinode projection later will NOT
    # re-scale the pipeline time by DP when min_dp == target_dp (which is the
    # common case for configs that already require all target GPUs for their
    # parallelism dims).  Using benchmark_dp here would give 2× too many
    # microbatches when benchmark_dp < target_dp.
    target_microbatches = global_batch // (micro_batch * target_dp) if target_dp > 0 else 1
    target_microbatches = max(1, target_microbatches)
    benchmark_microbatches = global_batch // (micro_batch * benchmark_dp)
    if is_rank_0:
        print(
            f"  Benchmark Microbatches: {benchmark_microbatches} (global_batch={global_batch}, micro_batch={micro_batch}, benchmark_dp={benchmark_dp})"
        )
        print(
            f"  Target Microbatches: {target_microbatches} (global_batch={global_batch}, micro_batch={micro_batch}, target_dp={target_dp})"
        )

    # Set data_parallel_size to target_dp so the pipeline simulation and
    # _compute_micro_batches use the correct microbatch count.
    training_config.runtime_config.data_parallel_size = target_dp

    # ── Hybrid sourcing: merge clean compute baseline with measured A2A ──
    # Source: auto bg=1 results (computed above) or manual --compute-baseline.
    compute_baseline_path = getattr(args, "compute_baseline", None)
    baseline_results, baseline_meta = None, None
    if _auto_bg1_results is not None:
        baseline_results, baseline_meta = _auto_bg1_results, _auto_bg1_meta
    elif compute_baseline_path:
        baseline_results, baseline_meta = _load_profiling_results(compute_baseline_path)

    if baseline_results is not None and benchmark_ep != ep:
        merged_count, diag = _merge_hybrid_profiling(
            profiling_results,
            baseline_results,
            baseline_meta,
            current_benchmark_ep=benchmark_ep,
        )

        if is_rank_0:
            print("\n" + "=" * 100)
            print(
                "[Primus:Performance Projection] Hybrid Sourcing: bg=1 compute + "
                f"bg={benchmark_gpus} communication"
            )
            print("=" * 100)
            print(
                f"  Baseline config: bg={baseline_meta.get('benchmark_gpus', '?')}, "
                f"EP={baseline_meta.get('benchmark_ep', '?')}"
            )
            print(f"  Current config:  bg={benchmark_gpus}, EP={benchmark_ep}")
            print(f"  Merged {merged_count} layers")
            if diag:
                print(
                    f"  Attention fwd: current={diag['cur_attn_fwd']:.2f} ms → "
                    f"baseline={diag['base_attn_fwd']:.2f} ms "
                    f"(contention ratio: {diag['attn_contention_ratio']:.2f}x)"
                )
                print(
                    f"  MLP compute fwd: baseline={diag['base_mlp_compute_fwd']:.2f} ms "
                    f"× {diag['ep_compute_scale']:.3f} (EP scale) "
                    f"= {diag['scaled_compute_fwd']:.2f} ms"
                )
                print(
                    f"  Measured A2A fwd: {diag['cur_a2a_fwd']:.2f} ms " f"(from current bg={benchmark_gpus})"
                )
                print(f"  Layer fwd: {diag['old_layer_fwd']:.2f} → " f"{diag['new_layer_fwd']:.2f} ms")
            print("=" * 100)

    # If TP was reduced for sub-node benchmarking, apply TP scaling BEFORE pipeline simulation
    if reduction_info["adjusted"] and reduction_info.get("benchmark_tp", tp) != tp:
        hardware_config_dict = None
        if hasattr(args, "hardware_config") and args.hardware_config:
            hardware_config_dict = load_hardware_config(args.hardware_config)
        if is_rank_0:
            print("[Primus:Performance Projection] Adjusting profiling results for TP scaling:")
        _estimate_tp_scaling(
            training_config,
            profiling_results,
            benchmark_tp=reduction_info["benchmark_tp"],
            target_tp=tp,
            hardware_config_dict=hardware_config_dict,
        )

    # If EP was rescaled, adjust profiling_results to add EP overhead BEFORE pipeline simulation
    ep_overhead_applied = False
    if reduction_info["adjusted"] and reduction_info["original_ep"] != reduction_info["benchmark_ep"]:
        original_ep = reduction_info["original_ep"]
        benchmark_ep = reduction_info["benchmark_ep"]
        original_num_experts = reduction_info.get("original_num_experts")
        benchmark_num_experts = reduction_info.get("benchmark_num_experts")

        # Load hardware config if provided
        hardware_config_dict = None
        if hasattr(args, "hardware_config") and args.hardware_config:
            hardware_config_dict = load_hardware_config(args.hardware_config)

        # Check if decomposed A2A timings are available from benchmarking.
        # When available, we use the precise approach: strip measured A2A from
        # the MLP time and replace it with the analytical A2A for the target EP.
        # This avoids relying on the absolute accuracy of the analytical model;
        # only the ratio between EP sizes matters.
        has_decomposed_a2a = any(
            isinstance(ld, dict)
            and ld.get("type") == "moe"
            and ld.get("mlp", {}).get("a2a_forward_time_ms", 0) > 0
            for ld in profiling_results.values()
        )

        if has_decomposed_a2a:
            # ── Decomposed A2A approach with ratio-based scaling ──
            # Instead of using the raw analytical A2A for the target EP,
            # we anchor to the measured A2A and scale by the analytical
            # ratio:  target_A2A = measured_A2A × (analytical_target / analytical_bench)
            # This trusts the *relative* scaling of the analytical model
            # but preserves the measured absolute calibration.
            analytical_bench_a2a = _estimate_a2a_per_layer_ms(
                training_config,
                benchmark_ep,
                hardware_config_dict,
            )
            analytical_target_a2a = _estimate_a2a_per_layer_ms(
                training_config,
                original_ep,
                hardware_config_dict,
            )

            if is_rank_0:
                print(
                    "[Primus:Performance Projection] Adjusting profiling results for EP scaling (decomposed A2A):"
                )
                print(f"  EP rescaled: {benchmark_ep} → {original_ep}")
                if original_num_experts is not None and benchmark_num_experts is not None:
                    orig_epr = original_num_experts // original_ep
                    bench_epr = benchmark_num_experts // benchmark_ep
                    print(
                        f"  Experts per rank: benchmark={bench_epr} "
                        f"(E={benchmark_num_experts}, EP={benchmark_ep}), "
                        f"target={orig_epr} "
                        f"(E={original_num_experts}, EP={original_ep})"
                    )
                print(
                    f"  Analytical A2A: bench EP={benchmark_ep} → {analytical_bench_a2a:.3f} ms, "
                    f"target EP={original_ep} → {analytical_target_a2a:.3f} ms"
                )
                if analytical_bench_a2a > 0:
                    a2a_ratio = analytical_target_a2a / analytical_bench_a2a
                    print(f"  Analytical scaling ratio: {a2a_ratio:.3f}x")
                    # Check if we have measured A2A to compare
                    for layer_idx, layer_data in profiling_results.items():
                        if isinstance(layer_data, dict) and layer_data.get("type") == "moe":
                            mlp_info = layer_data.get("mlp", {})
                            measured_a2a_fwd = mlp_info.get("a2a_forward_time_ms", 0)
                            if measured_a2a_fwd > 0:
                                analytical_vs_measured_ratio = analytical_bench_a2a / measured_a2a_fwd
                                print(
                                    f"  Analytical vs measured A2A (bench EP): {analytical_bench_a2a:.3f} / {measured_a2a_fwd:.3f} = {analytical_vs_measured_ratio:.3f}x"
                                )
                                if analytical_vs_measured_ratio > 1.5 or analytical_vs_measured_ratio < 0.67:
                                    print(
                                        "  [WARNING] Analytical model differs significantly from measured A2A. "
                                        "Projection accuracy may be affected."
                                    )
                            break

            moe_layers_adjusted = 0
            for layer_idx, layer_data in profiling_results.items():
                if isinstance(layer_data, dict) and layer_data.get("type") == "moe":
                    old_fwd = layer_data.get("forward_time_ms", 0)
                    old_bwd = layer_data.get("backward_time_ms", 0)

                    mlp_info = layer_data.get("mlp", {})
                    mlp_fwd = mlp_info.get("forward_time_ms", 0)
                    mlp_bwd = mlp_info.get("backward_time_ms", 0)
                    measured_a2a_fwd = mlp_info.get("a2a_forward_time_ms", 0)
                    measured_a2a_bwd = mlp_info.get("a2a_backward_time_ms", 0)

                    if benchmark_ep == original_ep:
                        # No EP scaling — use measured A2A directly
                        a2a_delta = 0.0
                        target_a2a_fwd = measured_a2a_fwd
                        target_a2a_bwd = measured_a2a_bwd
                        if is_rank_0 and moe_layers_adjusted == 0:
                            print(
                                f"    [INFO] Benchmark EP ({benchmark_ep}) == target EP ({original_ep}), using measured A2A directly"
                            )

                    # ── Compute A2A delta (additive, not multiplicative) ──
                    # Multiplicative ratio-scaling amplifies fixed
                    # dispatch/combine overhead that is independent of EP.
                    # Additive correction adjusts only the communication
                    # portion via the analytical model:
                    #   target_a2a = measured_a2a + (analytical_target - analytical_bench)
                    elif benchmark_ep != original_ep and measured_a2a_fwd > 0:
                        a2a_delta = analytical_target_a2a - analytical_bench_a2a
                        target_a2a_fwd = measured_a2a_fwd + a2a_delta
                        target_a2a_bwd = measured_a2a_bwd + a2a_delta
                    elif benchmark_ep != original_ep:
                        a2a_delta = analytical_target_a2a
                        target_a2a_fwd = analytical_target_a2a
                        target_a2a_bwd = analytical_target_a2a
                        if is_rank_0 and moe_layers_adjusted == 0:
                            print(
                                f"    [INFO] No measured A2A (bench EP={benchmark_ep}), "
                                f"using analytical for target EP={original_ep}: "
                                f"{analytical_target_a2a:.3f} ms/layer"
                            )
                    else:
                        a2a_delta = 0.0
                        target_a2a_fwd = measured_a2a_fwd
                        target_a2a_bwd = measured_a2a_bwd

                    # ── Adjust total MLP time ──
                    # Because num_experts is reduced proportionally during
                    # benchmarking, experts_per_rank is preserved and the
                    # measured compute is already correct for the target.
                    # Only the A2A portion changes (via additive delta).
                    model_cfg = training_config.model_config
                    use_deepep = getattr(model_cfg, "use_turbo_deepep", False) or at_ceiling("overlap")

                    if use_deepep and benchmark_ep != original_ep:
                        DEEPEP_OVERLAP_EFFICIENCY = _get_deepep_overlap_efficiency(model_cfg)
                        effective_a2a_delta = a2a_delta * (1.0 - DEEPEP_OVERLAP_EFFICIENCY)
                        new_mlp_fwd = mlp_fwd + effective_a2a_delta
                        new_mlp_bwd = mlp_bwd + effective_a2a_delta
                    else:
                        new_mlp_fwd = mlp_fwd + a2a_delta
                        new_mlp_bwd = mlp_bwd + a2a_delta

                    new_mlp_fwd = max(new_mlp_fwd, 0.1)
                    new_mlp_bwd = max(new_mlp_bwd, 0.1)

                    new_fwd = (old_fwd - mlp_fwd) + new_mlp_fwd
                    new_bwd = (old_bwd - mlp_bwd) + new_mlp_bwd

                    if is_rank_0 and moe_layers_adjusted == 0:
                        print("  MoE layer adjustment (per layer):")
                        print(f"    MLP fwd: {mlp_fwd:.2f} ms (measured A2A: {measured_a2a_fwd:.2f})")
                        if benchmark_ep != original_ep:
                            print(
                                f"    A2A delta (additive): {a2a_delta:+.3f} ms "
                                f"(analytical {analytical_bench_a2a:.3f} → {analytical_target_a2a:.3f})"
                            )
                        print(f"    Target A2A fwd: {target_a2a_fwd:.2f} ms")
                        print(f"    → New MLP fwd: {new_mlp_fwd:.2f} ms")
                        print(f"    → New MLP bwd: {new_mlp_bwd:.2f} ms")
                        print(f"    Layer fwd: {old_fwd:.2f} → {new_fwd:.2f} ms")
                        print(f"    Layer bwd: {old_bwd:.2f} → {new_bwd:.2f} ms")

                    layer_data["forward_time_ms"] = new_fwd
                    layer_data["backward_time_ms"] = new_bwd
                    if mlp_info:
                        mlp_info["forward_time_ms"] = new_mlp_fwd
                        mlp_info["backward_time_ms"] = new_mlp_bwd
                        mlp_info["a2a_forward_time_ms"] = target_a2a_fwd
                        mlp_info["a2a_backward_time_ms"] = target_a2a_bwd
                        mlp_info["a2a_ep_adjusted"] = True
                    moe_layers_adjusted += 1

        else:
            # ── Fallback: legacy delta approach (simulation mode) ──
            fwd_overhead_per_layer, bwd_overhead_per_layer = _estimate_ep_communication_overhead(
                training_config,
                original_ep,
                benchmark_ep,
                hardware_config_dict,
            )

            ep_mlp_scale = _compute_ep_mlp_scale(
                training_config.model_config,
                benchmark_ep,
                original_ep,
                original_num_experts=original_num_experts,
                benchmark_num_experts=benchmark_num_experts,
            )

            # DeepEP / SyncFree overlap: hide part of the (target-EP) A2A behind
            # the layer compute stream.  In simulation mode the A2A is added
            # analytically here, so the overlap must also be applied here (the
            # benchmark-path overlap logic never runs).  The hidden amount is
            # bounded by the overlap efficiency AND by the compute window
            # (attention + expert-MLP) of the same layer — when the target-EP
            # A2A dwarfs the per-layer compute (scale-out-bound high EP) most of
            # it stays exposed.
            deepep_active = getattr(training_config.model_config, "use_turbo_deepep", False)
            deepep_eff = (
                _get_deepep_overlap_efficiency(training_config.model_config) if deepep_active else 0.0
            )
            a2a_target_per_layer = (
                _estimate_a2a_per_layer_ms(training_config, original_ep, hardware_config_dict)
                if deepep_active and deepep_eff > 0
                else 0.0
            )

            if is_rank_0:
                print(
                    "[Primus:Performance Projection] Adjusting profiling results for EP scaling (delta approach):"
                )
                print(f"  EP rescaled: {benchmark_ep} → {original_ep}")
                if original_num_experts is not None and benchmark_num_experts is not None:
                    orig_epr = original_num_experts // original_ep
                    bench_epr = benchmark_num_experts // benchmark_ep
                    print(
                        f"  Experts per rank: benchmark={bench_epr} "
                        f"(E={benchmark_num_experts}, EP={benchmark_ep}), "
                        f"target={orig_epr} "
                        f"(E={original_num_experts}, EP={original_ep})"
                    )
                print(f"  MLP time scale factor: {ep_mlp_scale:.3f}")
                if fwd_overhead_per_layer > 0 or bwd_overhead_per_layer > 0:
                    print("  Adding per-layer All-to-All overhead:")
                    print(f"    Forward:  +{fwd_overhead_per_layer:.3f} ms/layer")
                    print(f"    Backward: +{bwd_overhead_per_layer:.3f} ms/layer")

            moe_layers_adjusted = 0
            for layer_idx, layer_data in profiling_results.items():
                if isinstance(layer_data, dict) and layer_data.get("type") == "moe":
                    old_fwd = layer_data.get("forward_time_ms", 0)
                    old_bwd = layer_data.get("backward_time_ms", 0)

                    mlp_info = layer_data.get("mlp", {})
                    mlp_fwd = mlp_info.get("forward_time_ms", 0)
                    mlp_bwd = mlp_info.get("backward_time_ms", 0)

                    new_mlp_fwd = mlp_fwd * ep_mlp_scale
                    new_mlp_bwd = mlp_bwd * ep_mlp_scale
                    mlp_delta_fwd = new_mlp_fwd - mlp_fwd
                    mlp_delta_bwd = new_mlp_bwd - mlp_bwd

                    # DeepEP overlap: hide up to (efficiency × target A2A) behind
                    # the layer's compute window, capped by that window.
                    deepep_save_fwd = 0.0
                    deepep_save_bwd = 0.0
                    if deepep_active and deepep_eff > 0 and a2a_target_per_layer > 0:
                        attn_info = layer_data.get("attention", {})
                        attn_fwd = attn_info.get("forward_time_ms", 0)
                        attn_bwd = attn_info.get("backward_time_ms", 0)
                        deepep_save_fwd = min(deepep_eff * a2a_target_per_layer, attn_fwd + new_mlp_fwd)
                        deepep_save_bwd = min(deepep_eff * a2a_target_per_layer, attn_bwd + new_mlp_bwd)

                    new_fwd = old_fwd + mlp_delta_fwd + fwd_overhead_per_layer - deepep_save_fwd
                    new_bwd = old_bwd + mlp_delta_bwd + bwd_overhead_per_layer - deepep_save_bwd
                    new_fwd = max(new_fwd, 0.1)
                    new_bwd = max(new_bwd, 0.1)

                    if is_rank_0 and moe_layers_adjusted == 0:
                        print("  MoE layer adjustment (per layer):")
                        print(f"    MLP fwd: {mlp_fwd:.2f} → {new_mlp_fwd:.2f} ms (×{ep_mlp_scale:.3f})")
                        print(f"    MLP bwd: {mlp_bwd:.2f} → {new_mlp_bwd:.2f} ms (×{ep_mlp_scale:.3f})")
                        print(f"    A2A fwd delta: +{fwd_overhead_per_layer:.3f} ms")
                        print(f"    A2A bwd delta: +{bwd_overhead_per_layer:.3f} ms")
                        if deepep_active and deepep_eff > 0:
                            print(
                                f"    DeepEP overlap (eff={deepep_eff:.2f}, "
                                f"target A2A={a2a_target_per_layer:.3f} ms): "
                                f"hidden fwd -{deepep_save_fwd:.3f} ms, bwd -{deepep_save_bwd:.3f} ms"
                            )
                        print(f"    Layer fwd: {old_fwd:.2f} → {new_fwd:.2f} ms")
                        print(f"    Layer bwd: {old_bwd:.2f} → {new_bwd:.2f} ms")

                    layer_data["forward_time_ms"] = new_fwd
                    layer_data["backward_time_ms"] = new_bwd
                    if mlp_info:
                        mlp_info["forward_time_ms"] = new_mlp_fwd
                        mlp_info["backward_time_ms"] = new_mlp_bwd
                    moe_layers_adjusted += 1

            if is_rank_0:
                print(f"  Adjusted {moe_layers_adjusted} MoE layer(s) in profiling results")
        ep_overhead_applied = True

    # ── DeepEP overlap when EP doesn't change ──
    # When DeepEP is ON and EP is unchanged, the benchmark already ran with
    # DeepEP enabled, so the measured wall-clock layer times already include
    # the A2A-compute overlap benefit.  No additional overlap adjustment is
    # needed — applying it again would double-count the savings.
    use_deepep = getattr(training_config.model_config, "use_turbo_deepep", False)
    if use_deepep and not ep_overhead_applied:
        if is_rank_0:
            print(
                "[Primus:Performance Projection] DeepEP ON, EP unchanged: "
                "benchmark times already include A2A overlap — no adjustment needed."
            )

    # Check if zero-bubble scheduling is enabled in the original config
    original_module_config = primus_config_original.get_module_config("pre_trainer")
    enable_zero_bubble = getattr(original_module_config, "enable_zero_bubble", False)

    # Pipeline schedule algorithm from CLI (default: "auto")
    scheduler_algorithm = getattr(args, "pipeline_schedule_algorithm", "auto")
    # When "all" or specific ZB algorithm is requested, auto-enable zero bubble
    if scheduler_algorithm in (
        "all",
        "zerobubble",
        "zerobubble-heuristic",
        "seaailab-ilp",
    ):
        if not enable_zero_bubble:
            enable_zero_bubble = True
            if is_rank_0:
                print(
                    f"[Primus:Performance Projection] Auto-enabling zero-bubble scheduling "
                    f"for --pipeline-schedule-algorithm={scheduler_algorithm}"
                )

    # Activation recompute is incompatible with split-wgrad (zero-bubble)
    # schedules: ZB defers the weight-grad (W) pass and pins the recomputed
    # linear inputs until W runs, so BOTH the timing benefit and the memory
    # accounting become invalid (see config_validation.assert_recompute_pipeline_compat).
    # The explicit-config path is caught by that guard, but the simulator can
    # otherwise auto-select zero-bubble under "auto"; force a recompute-compatible
    # schedule (1f1b / interleaved-1f1b) whenever recompute is enabled.
    if enable_zero_bubble and recompute_is_enabled(
        training_config.model_parallel_config, module_cfg=original_module_config
    ):
        enable_zero_bubble = False
        if scheduler_algorithm in ("all", "zerobubble", "zerobubble-heuristic", "seaailab-ilp"):
            scheduler_algorithm = "auto"
        if is_rank_0:
            print(
                "[Primus:Performance Projection] Activation recompute is enabled; "
                "disabling zero-bubble/split-wgrad scheduling (incompatible: wgrad "
                "closures pin recomputed inputs) and using a 1f1b/interleaved schedule."
            )

    # Use ORIGINAL PP for pipeline simulation decision, not benchmark PP
    # If original PP > 1, we should run pipeline simulation even if we benchmarked with PP=1
    original_pp = reduction_info.get("original_pp", pp)

    # Temporarily set training_config PP to original_pp for pipeline simulation
    # (we'll restore it after if needed)
    original_training_pp = training_config.model_parallel_config.pipeline_model_parallel_size
    training_config.model_parallel_config.pipeline_model_parallel_size = original_pp

    # Skip pipeline simulation only if original PP=1 (no pipeline parallelism)
    if original_pp == 1:
        pipeline_simulation_time_ms = None
        if is_rank_0:
            print("[Primus:Performance Projection] Skipping pipeline simulation (original PP=1)")
    else:
        if is_rank_0 and pp != original_pp:
            print(
                f"[Primus:Performance Projection] Running pipeline simulation with original PP={original_pp} "
                f"(benchmarked with PP={pp})"
            )
        p2p_time_ms = _pp_p2p_transfer_ms(
            training_config,
            target_nodes * gpus_per_node,
            gpus_per_node,
            original_pp,
            load_hardware_config(args.hardware_config) if getattr(args, "hardware_config", None) else None,
            gpu_arch=getattr(args, "gpu_arch", None),
        )
        if is_rank_0:
            print(
                f"[Primus:Performance Projection] PP stage-to-stage transfer: {p2p_time_ms:.3f} ms per send"
            )
        pipeline_simulation_time_ms = _run_pipeline_simulation(
            training_config,
            profiling_results,
            enable_zero_bubble,
            scheduler_algorithm,
            p2p_time_ms=p2p_time_ms,
        )

    # Restore training_config PP to benchmark value for consistency
    training_config.model_parallel_config.pipeline_model_parallel_size = original_training_pp

    # Run multinode projection if target_nodes > min_nodes_required (scaling up)
    # or always run to show performance summary
    result = None
    if target_nodes >= min_nodes_required:
        if is_rank_0:
            print("" + "=" * 100)
            print("[Primus:Performance] Running multinode scaling projection")
            print("=" * 100)

        # Use pipeline simulation time if available, otherwise extract from profiling
        if pipeline_simulation_time_ms is not None:
            if is_rank_0:
                print(
                    f"[Primus:Performance Projection] Using pipeline simulation time: {pipeline_simulation_time_ms:.2f} ms"
                )
            # Pipeline simulation already accounts for PP communication and bubbles
            # No need to add additional PP overhead
            benchmarked_time_ms = pipeline_simulation_time_ms
            if is_rank_0:
                print(f"  (Pipeline simulation already includes PP={reduction_info['original_pp']} effects)")
        else:
            if is_rank_0:
                print(
                    "[Primus:Performance Projection] Pipeline simulation not available, using extrapolated time from profiling"
                )
            measured_time_ms = extract_single_node_time_from_profiling(profiling_results, training_config)

            # If we reduced PP for benchmarking, estimate the time with PP overhead
            if reduction_info["adjusted"]:
                # Load hardware config if provided
                hardware_config_dict = None
                if hasattr(args, "hardware_config") and args.hardware_config:
                    hardware_config_dict = load_hardware_config(args.hardware_config)

                # Estimate PP overhead for original configuration
                pp_overhead_ms = _estimate_pp_communication_overhead(
                    training_config, reduction_info["original_pp"], hardware_config_dict
                )

                benchmarked_time_ms = measured_time_ms + pp_overhead_ms

                if is_rank_0:
                    print("[Primus:Performance Projection] Time Adjustment:")
                    print(f"  Measured time (PP={reduction_info['benchmark_pp']}): {measured_time_ms:.2f} ms")
                    print(
                        f"  Estimated PP overhead (PP={reduction_info['original_pp']}): {pp_overhead_ms:.2f} ms"
                    )
                    print(f"  Estimated time: {benchmarked_time_ms:.2f} ms")
            else:
                benchmarked_time_ms = measured_time_ms

            # If EP was rescaled and pipeline simulation wasn't used, add EP overhead here
            # (If pipeline simulation was used, EP overhead was already applied to profiling_results
            # including both compute scaling and A2A comm overhead)
            if (
                not ep_overhead_applied
                and reduction_info["adjusted"]
                and reduction_info["original_ep"] != reduction_info["benchmark_ep"]
            ):
                original_ep = reduction_info["original_ep"]
                benchmark_ep_val = reduction_info["benchmark_ep"]

                # Get the number of MoE layers
                moe_pattern = getattr(training_config.model_config, "moe_layer_pattern", [])
                if not moe_pattern:
                    num_moe_layers = getattr(training_config.model_config, "num_moe_layers", 0)
                else:
                    num_moe_layers = sum(1 for x in moe_pattern if x == 1)

                if num_moe_layers > 0:
                    # Check if decomposed A2A timings are available
                    has_decomposed_a2a = any(
                        isinstance(ld, dict)
                        and ld.get("type") == "moe"
                        and ld.get("mlp", {}).get("a2a_forward_time_ms", 0) > 0
                        for ld in profiling_results.values()
                    )

                    if has_decomposed_a2a:
                        # ── Decomposed A2A approach with ratio-based scaling ──
                        analytical_bench_a2a = _estimate_a2a_per_layer_ms(
                            training_config,
                            benchmark_ep_val,
                            hardware_config_dict,
                        )
                        analytical_target_a2a = _estimate_a2a_per_layer_ms(
                            training_config,
                            original_ep,
                            hardware_config_dict,
                        )

                        net_change_total = 0.0
                        total_overlap_per_layer = 0.0
                        use_deepep = getattr(
                            training_config.model_config, "use_turbo_deepep", False
                        ) or at_ceiling("overlap")
                        for layer_idx, layer_data in profiling_results.items():
                            if isinstance(layer_data, dict) and layer_data.get("type") == "moe":
                                mlp_info = layer_data.get("mlp", {})
                                mlp_fwd = mlp_info.get("forward_time_ms", 0)
                                mlp_bwd = mlp_info.get("backward_time_ms", 0)
                                measured_a2a_fwd = mlp_info.get("a2a_forward_time_ms", 0)
                                measured_a2a_bwd = mlp_info.get("a2a_backward_time_ms", 0)

                                # Ratio-based target A2A
                                if analytical_bench_a2a > 0 and measured_a2a_fwd > 0:
                                    a2a_ratio = analytical_target_a2a / analytical_bench_a2a
                                    target_a2a_fwd = measured_a2a_fwd * a2a_ratio
                                    target_a2a_bwd = measured_a2a_bwd * a2a_ratio
                                else:
                                    target_a2a_fwd = analytical_target_a2a
                                    target_a2a_bwd = analytical_target_a2a

                                # Decompose MLP into compute + A2A (same logic as Path A)
                                if use_deepep:
                                    DEEPEP_OVERLAP_EFFICIENCY = _get_deepep_overlap_efficiency(model_cfg)
                                    residual = 1.0 - DEEPEP_OVERLAP_EFFICIENCY
                                    compute_fwd = mlp_fwd - measured_a2a_fwd * residual
                                    compute_bwd = mlp_bwd - measured_a2a_bwd * residual
                                    if compute_fwd < measured_a2a_fwd:
                                        compute_fwd = max(0, (mlp_fwd - measured_a2a_fwd) / residual)
                                    if compute_bwd < measured_a2a_bwd:
                                        compute_bwd = max(0, (mlp_bwd - measured_a2a_bwd) / residual)
                                    overlap_fwd = min(target_a2a_fwd, compute_fwd) * DEEPEP_OVERLAP_EFFICIENCY
                                    overlap_bwd = min(target_a2a_bwd, compute_bwd) * DEEPEP_OVERLAP_EFFICIENCY
                                    total_overlap_per_layer = overlap_fwd + overlap_bwd
                                    new_mlp_fwd = compute_fwd + target_a2a_fwd - overlap_fwd
                                    new_mlp_bwd = compute_bwd + target_a2a_bwd - overlap_bwd
                                else:
                                    compute_fwd = mlp_fwd - measured_a2a_fwd
                                    compute_bwd = mlp_bwd - measured_a2a_bwd
                                    new_mlp_fwd = compute_fwd + target_a2a_fwd
                                    new_mlp_bwd = compute_bwd + target_a2a_bwd

                                delta_fwd = new_mlp_fwd - mlp_fwd
                                delta_bwd = new_mlp_bwd - mlp_bwd
                                net_change_total = (delta_fwd + delta_bwd) * num_moe_layers
                                break  # All MoE layers have same profiled time

                        if is_rank_0:
                            print(
                                "[Primus:Performance Projection] EP Adjustment (decomposed A2A, ratio-based):"
                            )
                            print(f"  EP rescaled: {benchmark_ep_val} → {original_ep}")
                            print(
                                f"  Analytical ratio: {analytical_target_a2a:.3f}/{analytical_bench_a2a:.3f}"
                            )
                            print(f"  Number of MoE layers: {num_moe_layers}")
                            if use_deepep and total_overlap_per_layer > 0:
                                total_overlap = total_overlap_per_layer * num_moe_layers
                                print(
                                    f"  DeepEP overlap benefit: {total_overlap:.3f} ms (hidden behind compute)"
                                )
                            print(f"  Net adjustment: {net_change_total:+.3f} ms")

                        benchmarked_time_ms += net_change_total
                    else:
                        # ── Fallback: legacy delta approach ──
                        fwd_overhead_per_layer, bwd_overhead_per_layer = _estimate_ep_communication_overhead(
                            training_config,
                            original_ep,
                            benchmark_ep_val,
                            hardware_config_dict,
                        )
                        total_ep_overhead_ms = (
                            fwd_overhead_per_layer + bwd_overhead_per_layer
                        ) * num_moe_layers

                        original_num_experts = reduction_info.get("original_num_experts")
                        benchmark_num_experts = reduction_info.get("benchmark_num_experts")
                        ep_mlp_scale = _compute_ep_mlp_scale(
                            training_config.model_config,
                            benchmark_ep_val,
                            original_ep,
                            original_num_experts=original_num_experts,
                            benchmark_num_experts=benchmark_num_experts,
                        )
                        mlp_time_reduction = 0.0
                        for layer_idx, layer_data in profiling_results.items():
                            if isinstance(layer_data, dict) and layer_data.get("type") == "moe":
                                mlp_info = layer_data.get("mlp", {})
                                mlp_total = mlp_info.get("forward_time_ms", 0) + mlp_info.get(
                                    "backward_time_ms", 0
                                )
                                mlp_time_reduction = mlp_total * (1 - ep_mlp_scale)
                                break

                        total_mlp_reduction_ms = mlp_time_reduction * num_moe_layers

                        if is_rank_0:
                            print("[Primus:Performance Projection] EP Compute + Communication Adjustment:")
                            print(f"  EP rescaled: {benchmark_ep_val} → {original_ep}")
                            print(f"  Number of MoE layers: {num_moe_layers}")
                            print(f"  MLP time scale factor: {ep_mlp_scale:.3f}")
                            print(f"  Total MLP compute reduction: -{total_mlp_reduction_ms:.3f} ms")
                            print(f"  Total A2A comm overhead:     +{total_ep_overhead_ms:.3f} ms")
                            net_change = total_ep_overhead_ms - total_mlp_reduction_ms
                            print(f"  Net adjustment: {net_change:+.3f} ms")

                        benchmarked_time_ms += total_ep_overhead_ms - total_mlp_reduction_ms

                    if is_rank_0:
                        print(f"  Adjusted time: {benchmarked_time_ms:.3f} ms")

        # Determine if time already includes all microbatches (from pipeline simulation)
        time_includes_all_microbatches = pipeline_simulation_time_ms is not None

        # ─── Sub-node projection summary ──────────────────────────────────
        # When benchmarking on fewer GPUs than a full node, show intermediate
        # projections at compute-tray and single-node granularities before
        # the final multi-node result.
        if is_sub_node_benchmark and is_rank_0:
            hardware_config_dict = None
            if hasattr(args, "hardware_config") and args.hardware_config:
                hardware_config_dict = load_hardware_config(args.hardware_config)

            gpus_per_tray = benchmark_gpus
            if hardware_config_dict and "gpus_per_tray" in hardware_config_dict:
                gpus_per_tray = hardware_config_dict["gpus_per_tray"]

            trays_per_node = gpus_per_node // gpus_per_tray if gpus_per_tray > 0 else 1

            print("\n" + "=" * 100)
            print("Sub-Node Projection Summary (Intermediate Scales)")
            print("=" * 100)

            # Per-microbatch compute time for the target parallelism
            if time_includes_all_microbatches:
                per_mb_label = "pipeline-simulated (includes all microbatches)"
                per_mb_time = benchmarked_time_ms
            else:
                per_mb_label = "per-microbatch"
                per_mb_time = benchmarked_time_ms

            print(f"  Benchmarked on: {benchmark_gpus} GPUs")
            print(f"  Compute time ({per_mb_label}): {per_mb_time:.3f} ms")
            print("")

            # Compute tray level (if benchmarked on 1 GPU, show tray projection)
            if benchmark_gpus == 1 and gpus_per_tray > 1:
                print(f"  📊 Compute Tray ({gpus_per_tray} GPUs):")
                print(
                    f"     TP={min(tp, gpus_per_tray)}, PP=1, EP={min(ep, gpus_per_tray // min(tp, gpus_per_tray))}"
                )
                print("     Per-microbatch compute: included in node-level projection")
                print("")

            # Node level
            print(
                f"  📊 Full Node ({gpus_per_node} GPUs = {trays_per_node} trays × {gpus_per_tray} GPUs/tray):"
            )
            print(f"     TP={tp}, PP={pp}, EP={ep}, CP={cp}")
            print(f"     Per-microbatch compute: {per_mb_time:.3f} ms")
            print(
                f"     (All intra-node communication modeled at {hardware_config_dict.get('node_bw', 'N/A')} GB/s)"
                if hardware_config_dict
                else "     (Using default intra-node communication model)"
            )
            print("")
            print(f"  📊 Multi-Node ({target_nodes} nodes = {target_nodes * gpus_per_node} GPUs):")
            print("     → See detailed projection below")
            print("=" * 100)

        # Run multinode projection
        benchmark_ep = reduction_info.get("benchmark_ep", reduction_info.get("original_ep", None))
        result = _run_multinode_projection(
            training_config,
            benchmarked_time_ms,
            profiling_results,
            args,
            target_nodes,
            time_includes_all_microbatches,
            benchmark_ep=benchmark_ep,
        )

    if kernel_ledger is not None:
        kernel_report.activate(None)
        kernel_ledger.result.update(result or {})
        report_path = _kernel_option(args, "kernel_report")
        if report_path:
            kernel_report.write_report(
                kernel_ledger,
                convert_primus_config_to_projection_config(primus_config_original),
                target_world_size,
                report_path,
                provenance={
                    "config": getattr(args, "config", None),
                    "gpu_arch": getattr(args, "gpu_arch", None),
                    "profiling_mode": profiling_mode,
                    "simulated_parallelism": {
                        k: v for k, v in reduction_info.items() if k.startswith("benchmark_")
                    },
                    "calibration": _kernel_option(args, "kernel_calibration") or None,
                    "speedups": _kernel_option(args, "kernel_speedups") or None,
                },
            )
            if is_rank_0:
                print(f"[Primus:Performance Projection] Kernel report written to: {report_path}")
    return result
