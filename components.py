import mlx.core as mx
import mlx.nn as nn
import math
from config import GPTConfig


def make_layer_norm(dims: int, eps: float = 1e-5, bias: bool = True) -> nn.LayerNorm:
    """
    layer norm
    """
    return nn.LayerNorm(dims=dims, eps=eps, affine=True)


class CausalSelfAttention(nn.Module):
    """
    Multi-head causal self-attention with Flash Attention
    reference: NanoGPT nya Karpathy
    """

    def __init__(self, config: GPTConfig):
        super().__init__()

        assert config.n_embd % config.n_head == 0

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head

        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.scale = self.head_dim**-0.5

    def __call__(self, x: mx.array) -> mx.array:
        seq, n_embd = x.shape
        qkv = self.c_attn(x)
        q, k, v = mx.split(qkv, 3, axis=-1)

        def split_heads(t: mx.array) -> mx.array:
            t = t.reshape(seq, self.n_head, self.head_dim)
            t = t.transpose(1, 0, 2)
            return t

        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        out = mx.fast.scaled_dot_product_attention(
            q[None],
            k[None],
            v[None],
            scale=self.scale,
            mask="causal",
        )

        out = out[0]
        out = out.transpose(1, 0, 2)
        out = out.reshape(seq, self.n_embd)
        out = self.c_proj(out)
        return out


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.c_fc(x)
        x = nn.gelu(x)
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(dims=config.n_embd, eps=config.eps)
        self.attn = CausalSelfAttention(config)

        self.ln_2 = nn.LayerNorm(dims=config.n_embd, eps=config.eps)
        self.mlp = MLP(config)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x
