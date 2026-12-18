"""Model variants that execute shared physical blocks on each core visit."""

from torchtitan.models.attention import FlexAttentionWrapper
from torchtitan.models.deepseek_v3.model.model import DeepSeekV3Model
from torchtitan.models.gpt_oss.model.model import GptOssModel
from torchtitan.models.llama3.model.model import Transformer as Llama3Transformer
from torchtitan.models.llama4.model.model import Transformer as Llama4Transformer
from torchtitan.models.qwen3.model.model import Qwen3Model


class FixedLoopLayers:
    def __init__(self, model_args):
        super().__init__(model_args)
        self.loop_order = tuple(model_args.fixed_loop.layer_order(len(self.layers)))

    def _forward_visits(self, tokens, *layer_inputs):
        hidden = self.tok_embeddings(tokens)
        for index in self.loop_order:
            # Resolve the module at call time, including any checkpoint wrapper.
            hidden = self.layers[str(index)](hidden, *layer_inputs)
        return self.output(self.norm(hidden))


class FixedLoopForward(FixedLoopLayers):
    def forward(self, tokens, attention_masks=None, positions=None):
        return self._forward_visits(tokens, getattr(self, self._rope_buffer_name), attention_masks, positions)


class LoopedLlama3(FixedLoopForward, Llama3Transformer):
    _rope_buffer_name = "freqs_cis"


class LoopedQwen3(FixedLoopForward, Qwen3Model):
    _rope_buffer_name = "rope_cache"


class Llama4FlexAttention(FlexAttentionWrapper):
    def __init__(self, use_rope):
        super().__init__()
        self.mask_name = "rope" if use_rope else "nope"

    def forward(self, q, k, v, *, block_mask=None, **kwargs):
        # TorchTitan 0.2.2 passes its mask dict through instead of the selected mask.
        if isinstance(block_mask, dict):
            block_mask = block_mask[self.mask_name]
        return super().forward(q, k, v, block_mask=block_mask, **kwargs)


class LoopedLlama4(FixedLoopForward, Llama4Transformer):
    _rope_buffer_name = "freqs_cis"

    def __init__(self, model_args):
        super().__init__(model_args)
        for layer in self.layers.values():
            attention = layer.attention
            if isinstance(attention.inner_attention, FlexAttentionWrapper):
                attention.inner_attention = Llama4FlexAttention(attention.use_rope)


class LoopedDeepSeekV3(FixedLoopForward, DeepSeekV3Model):
    _rope_buffer_name = "freqs_cis"


class LoopedGptOss(FixedLoopLayers, GptOssModel):
    def forward(self, tokens, attention_masks):
        return self._forward_visits(tokens, self.rope_cache, attention_masks)
