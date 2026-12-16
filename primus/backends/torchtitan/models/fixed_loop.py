"""Model variants that execute shared physical blocks on each core visit."""

from torchtitan.models.llama3.model.model import Transformer as Llama3Transformer
from torchtitan.models.qwen3.model.model import Qwen3Model


class FixedLoopForward:
    def __init__(self, model_args):
        super().__init__(model_args)
        self.loop_order = tuple(model_args.fixed_loop.layer_order(len(self.layers)))

    def forward(self, tokens, attention_masks=None, positions=None):
        hidden = self.tok_embeddings(tokens)
        rope = getattr(self, self._rope_buffer_name)
        for index in self.loop_order:
            # Resolve the module at call time, including any checkpoint wrapper.
            hidden = self.layers[str(index)](
                hidden, rope, attention_masks=attention_masks, positions=positions
            )
        return self.output(self.norm(hidden))


class LoopedLlama3(FixedLoopForward, Llama3Transformer):
    _rope_buffer_name = "freqs_cis"


class LoopedQwen3(FixedLoopForward, Qwen3Model):
    _rope_buffer_name = "rope_cache"
