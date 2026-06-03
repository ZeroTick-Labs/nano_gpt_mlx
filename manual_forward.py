import mlx.core as mx
import mlx.nn as nn
import math
from mlx.utils import tree_flatten, tree_unflatten
from config import GPTConfig


def manual_layernorm(
    x: mx.array, weight: mx.array, bias: mx.array, eps: float = 1e-5
) -> mx.array:
    mean = mx.mean(x, axis=-1, keepdims=True)
    var = mx.mean(mx.square(x - mean), axis=-1, keepdims=True)
    x_norm = (x - mean) / mx.sqrt(var + eps)
    return weight * x_norm + bias


def manual_attention_naive(
    q: mx.array, k: mx.array, v: mx.array, scale: float
) -> mx.array:
    scores = (q @ k.transpose(0, 1, 3, 2)) * scale
    seq = scores.shape[-1]
    mask = mx.tril(mx.ones((seq, seq)))
    scores = mx.where(mask == 0, -1e9, scores)
    attn = mx.softmax(scores, axis=-1)
    return attn @ v


class ManualCausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.scale = self.head_dim ** -0.5

    def __call__(self, x: mx.array) -> mx.array:
        seq, n_embd = x.shape
        qkv = self.c_attn(x)
        q, k, v = mx.split(qkv, 3, axis=-1)

        def split_heads(t: mx.array) -> mx.array:
            return t.reshape(seq, self.n_head, self.head_dim).transpose(1, 0, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        # manual attention: tambah batch dim karena fungsi expect (B, H, S, D)
        out = manual_attention_naive(q[None], k[None], v[None], self.scale)

        out = out[0]  # hapus batch dim
        out = out.transpose(1, 0, 2).reshape(seq, self.n_embd)
        return self.c_proj(out)


class ManualMLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.c_fc(x)
        x = nn.gelu(x)
        return self.c_proj(x)


class ManualBlock(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1_weight = mx.ones((config.n_embd,))
        self.ln_1_bias = mx.zeros((config.n_embd,))
        self.attn = ManualCausalSelfAttention(config)
        self.ln_2_weight = mx.ones((config.n_embd,))
        self.ln_2_bias = mx.zeros((config.n_embd,))
        self.mlp = ManualMLP(config)
        self.eps = config.eps

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attn(manual_layernorm(x, self.ln_1_weight, self.ln_1_bias, self.eps))
        x = x + self.mlp(manual_layernorm(x, self.ln_2_weight, self.ln_2_bias, self.eps))
        return x


class ManualGPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.n_ctx, config.n_embd)
        self.blocks = [ManualBlock(config) for _ in range(config.n_layer)]
        self.ln_f_weight = mx.ones((config.n_embd,))
        self.ln_f_bias = mx.zeros((config.n_embd,))
        self.eps = config.eps

    def __call__(self, token_ids: mx.array) -> mx.array:
        seq = token_ids.shape[0]
        positions = mx.arange(seq, dtype=mx.int32)
        x = self.tok_emb(token_ids) + self.pos_emb(positions)

        for block in self.blocks:
            x = block(x)

        x = manual_layernorm(x, self.ln_f_weight, self.ln_f_bias, self.eps)
        logits = x @ self.tok_emb.weight.T
        return logits


if __name__ == "__main__":
    config = GPTConfig.small()
    model = ManualGPT(config)
    tokens = mx.array([1, 2, 3, 4, 5])
    logits = model(tokens)
    print(f"Input shape:  {tokens.shape}")
    print(f"Output shape: {logits.shape}")
    print(f"Expected:     (5, {config.vocab_size})")
