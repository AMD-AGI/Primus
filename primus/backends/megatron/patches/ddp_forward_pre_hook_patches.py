###############################################################################
# Copyright (c) 2026, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

"""
Leaner DDP forward pre-hooks for ``overlap_param_gather``.

Megatron registers its param all-gather wait on every module of the model, and each call walks the
module's own parameters, hashing each one (``Tensor.__hash__`` runs in Python) to find its bucket group.
Most modules (layers, attention / MoE containers, identity ops) own no bucketed parameter: their hook does
nothing, but each call still runs it and keeps ``nn.Module.__call__`` off its no-hook fast path. A grouped
expert linear owns its stacked weight plus one view of it per expert, all walked on every call.

Here the hooks go only on the modules that own a bucketed parameter, and a hook calls
``finish_param_sync`` once per bucket group of its module, the groups looked up on the module's first
call. Megatron's hook makes the same calls in the same order: a group's later calls in one hook find its
all-gather finished and do nothing. The torch.compile two-tier hooks (``ddp_overlap_compile_patches``)
keep their own registration.
"""

from primus.core.patches import PatchContext, get_args, register_patch
from primus.core.utils.module_utils import log_rank_0

# The DistributedDataParallel methods this patch mirrors, and their fingerprints in the Megatrons it was checked
# against (megatron-core 0.19, Primus's third_party pin). Where they differ the patch keeps Megatron's hooks rather than
# silently dropping the change.
_MIRRORED = ("_make_forward_pre_hook", "enable_forward_pre_hook", "disable_forward_pre_hook")
_MIRRORED_FINGERPRINTS = frozenset({"c42f9efe021df681"})


def _hooks_fingerprint(ddp_cls):
    """The mirrored methods' code as written in ``ddp_cls``'s source file (monkeypatching leaves it as it is),
    docstrings, comments and layout aside; None where it cannot be read."""
    import ast
    import hashlib
    import inspect
    import textwrap

    try:
        cls = ast.parse(textwrap.dedent(inspect.getsource(ddp_cls))).body[0]
    except (OSError, TypeError, SyntaxError, IndexError):
        return None
    funcs = {node.name: node for node in getattr(cls, "body", []) if isinstance(node, ast.FunctionDef)}
    sha = hashlib.sha256()
    for name in _MIRRORED:
        func = funcs.get(name)
        if func is None:
            return None
        body = func.body
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(getattr(body[0], "value", None), ast.Constant)
        ):
            body = body[1:]
        sha.update(name.encode())
        sha.update(ast.dump(ast.Module(body=body, type_ignores=[])).encode())
    return sha.hexdigest()[:16]


def _compile_hooks(args) -> bool:
    """Whether ``megatron.ddp.overlap_param_gather_compile`` owns the hooks (its condition)."""
    return bool(
        getattr(args, "use_distributed_optimizer", False)
        and getattr(getattr(args, "torch_compile", None), "enable", False)
        and not getattr(args, "disable_ddp_compile_patches", False)
    )


@register_patch(
    "megatron.ddp.lean_forward_pre_hooks",
    backend="megatron",
    phase="before_train",
    description="DDP param-gather forward pre-hooks only on modules owning bucketed params, per bucket group",
    condition=lambda ctx: (
        getattr(get_args(ctx), "overlap_param_gather", False) and not _compile_hooks(get_args(ctx))
    ),
)
def patch_ddp_lean_forward_pre_hooks(ctx: PatchContext) -> None:
    import torch
    from megatron.core.distributed.distributed_data_parallel import (
        DistributedDataParallel as DDP,
    )
    from megatron.core.transformer.cuda_graphs import is_graph_capturing

    if getattr(DDP, "_primus_lean_forward_pre_hooks", False):
        return
    fingerprint = _hooks_fingerprint(DDP)
    if fingerprint not in _MIRRORED_FINGERPRINTS:
        log_rank_0(
            "[Patch:megatron.ddp.lean_forward_pre_hooks] skipped: Megatron's DDP forward pre-hooks differ from the "
            f"ones this patch mirrors (fingerprint {fingerprint}); Megatron's hooks stay"
        )
        return
    original_make = DDP._make_forward_pre_hook

    def _bucket_groups(self, module):
        groups = []
        for param in module.parameters(recurse=False):
            group = self.param_to_bucket_group.get(param)
            if group is None:
                continue
            assert param.requires_grad
            if group not in groups:
                groups.append(group)
        return tuple(groups)

    def _make_forward_pre_hook(self):
        # Megatron's hook, built only for the attributes other patches tag it with
        tagged = original_make(self)
        groups_of = {}

        def hook(module, *unused):
            assert self.use_forward_hook, "Should use pre-hook only when overlap_param_gather is True"
            if is_graph_capturing():
                return
            groups = groups_of.get(module)
            if groups is None:
                groups = groups_of[module] = _bucket_groups(self, module)
            skip_next_bucket_dispatch = (
                self.ddp_config.align_param_gather or self.overlap_param_gather_with_optimizer_step
            )
            for group in groups:
                group.finish_param_sync(skip_next_bucket_dispatch=skip_next_bucket_dispatch)

        hook.__dict__.update(getattr(tagged, "__dict__", {}))
        return hook

    def enable_forward_pre_hook(self):
        assert self.use_forward_hook
        assert len(self.remove_forward_pre_hook_handles) == 0
        hook = self._make_forward_pre_hook()
        for module in self.module.modules():
            if _bucket_groups(self, module):
                self.remove_forward_pre_hook_handles[module] = module.register_forward_pre_hook(hook)

    def disable_forward_pre_hook(self, param_sync: bool = True):
        assert self.use_forward_hook
        for handle in self.remove_forward_pre_hook_handles.values():
            handle.remove()
        self.remove_forward_pre_hook_handles.clear()
        if param_sync:
            with torch.no_grad():
                self.start_param_sync(force_sync=True)

    DDP._make_forward_pre_hook = _make_forward_pre_hook
    DDP.enable_forward_pre_hook = enable_forward_pre_hook
    DDP.disable_forward_pre_hook = disable_forward_pre_hook
    DDP._primus_lean_forward_pre_hooks = True
    log_rank_0(
        "[Patch:megatron.ddp.lean_forward_pre_hooks] DDP param-gather pre-hooks on bucketed modules only"
    )
