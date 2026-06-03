import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten
import mlx.nn as nn
import math
from config import GPTConfig
from components import Block


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.n_ctx, config.n_embd)
        self.blocks = [Block(config) for _ in range(config.n_layer)]
        self.ln_f = nn.LayerNorm(dims=config.n_embd, eps=config.eps)
        self._init_weights()

    def _init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                module.weight = mx.random.normal(module.weight.shape) * 0.02
                if module.bias is not None:
                    module.bias = mx.zeros(module.bias.shape)
            elif isinstance(module, nn.Embedding):
                module.weight = mx.random.normal(module.weight.shape) * 0.02
        residual_scale = (2 * self.config.n_layer) ** -0.5
        for name, param in tree_flatten(self.parameters()):
            if name.endswith("c_proj.weight"):
                keys = name.split(".")
                self.update(tree_unflatten([(name, param * residual_scale)]))

    def __call__(self, token_ids: mx.array) -> mx.array:
        seq = token_ids.shape[0]

        assert seq <= self.config.n_ctx, (
            f"Sequence length {seq} melebihi context window {self.config.n_ctx}. "
            f"Potong input atau naikkan n_ctx."
        )

        positions = mx.arange(seq, dtype=mx.int32)
        tok_vec = self.tok_emb(token_ids)
        pos_vec = self.pos_emb(positions)
        x = tok_vec + pos_vec

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)

        logits = x @ self.tok_emb.weight.T
        return logits

    def count_params(self) -> int:
        total = 0
        for _, param in tree_flatten(self.parameters()):
            if isinstance(param, mx.array):
                total += math.prod(param.shape)
        return total
