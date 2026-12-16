"""Checkpoint contract for the fixed-loop training path."""

from functools import wraps

from torch.distributed.checkpoint import FileSystemReader
from torchtitan.components.checkpoint import DATALOADER, LR_SCHEDULER, OPTIMIZER
from torchtitan.train import Trainer


def guard_stock_checkpoint_load(checkpointer):
    """Reject fixed-loop training state on this stock trainer's checkpointer."""
    original_load = checkpointer.dcp_load
    training_states = {"train_state", OPTIMIZER, LR_SCHEDULER, DATALOADER}

    @wraps(original_load)
    def checked_load(state_dict, checkpoint_id, from_hf, from_quantized):
        # The pinned checkpointer already resolves the source and projects model-only loads.
        if not from_hf and training_states.intersection(state_dict):
            metadata = FileSystemReader(checkpoint_id).read_metadata()
            if "train_state.fixed_loop.backbone" in metadata.state_dict_metadata:
                raise ValueError(
                    "Cannot resume a fixed-loop checkpoint without its loop configuration. "
                    "Use the saved loop configuration to resume, or load only the model weights."
                )
        return original_load(state_dict, checkpoint_id, from_hf, from_quantized)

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
