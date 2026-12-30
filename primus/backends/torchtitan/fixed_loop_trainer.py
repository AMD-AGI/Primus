"""Checkpoint contract for the fixed-loop training path."""

from functools import wraps

import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint import DefaultLoadPlanner
from torchtitan.components.checkpoint import DATALOADER, LR_SCHEDULER, MODEL, OPTIMIZER
from torchtitan.train import Trainer


class LoopResumePlanner(DefaultLoadPlanner):
    """Check the saved schedule marker using metadata DCP already loaded."""

    def __init__(self, *, expect_loop):
        super().__init__()
        self.expect_loop = expect_loop

    def set_up_planner(self, state_dict, metadata=None, is_coordinator=False):
        if metadata is not None:
            saved_loop = "train_state.fixed_loop.backbone" in metadata.state_dict_metadata
            if saved_loop and not self.expect_loop:
                raise ValueError(
                    "Cannot resume a fixed-loop checkpoint without its loop configuration. "
                    "Use the saved loop configuration to resume, or load only the model weights."
                )
            if self.expect_loop and not saved_loop:
                raise ValueError(
                    "Cannot resume fixed-loop training from a checkpoint without a loop configuration. "
                    "Start a new run and load only the model weights."
                )
        super().set_up_planner(state_dict, metadata, is_coordinator)


def guard_checkpoint_load(checkpointer, *, expect_loop):
    """Validate full DCP resumes without a separate metadata read."""

    original_load = checkpointer.dcp_load
    training_states = {"train_state", OPTIMIZER, LR_SCHEDULER, DATALOADER}

    @wraps(original_load)
    def checked_load(state_dict, checkpoint_id, from_hf, from_quantized):
        if from_hf or not training_states.intersection(state_dict):
            return original_load(state_dict, checkpoint_id, from_hf, from_quantized)

        # Mirror the pinned CheckpointManager's native DCP path, supplying only the planner.
        # DCP retains its usual storage selection and reads the metadata once.
        dcp.load(state_dict, checkpoint_id=checkpoint_id, planner=LoopResumePlanner(expect_loop=expect_loop))
        if MODEL in checkpointer.states:
            checkpointer.states[MODEL].load_state_dict(state_dict)
        return None

    checkpointer.dcp_load = checked_load


class FixedLoopTrainer(Trainer):
    def __init__(self, job_config, loop_contract):
        self.loop_contract = loop_contract
        super().__init__(job_config)

    def state_dict(self):
        # DCP updates the nested destination mapping in place during a load.
        return {**super().state_dict(), "fixed_loop": self.loop_contract.copy()}

    def load_state_dict(self, state_dict):
        saved_contract = state_dict.get("fixed_loop")
        if saved_contract != self.loop_contract:
            raise ValueError(
                f"Incompatible fixed-loop checkpoint: expected {self.loop_contract}, found {saved_contract}"
            )
        super().load_state_dict(state_dict)
