from dataclasses import dataclass


@dataclass
class GPTConfig:
    """
    All hyperparam model
    """

    vocab_size: int = 50257
    n_ctx: int = 1024
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    bias: bool = True
    eps: float = 1e-5

    @classmethod
    def gpt2(cls):
        return cls()

    @classmethod
    def gpt2_medium(cls):
        return cls(n_layer=24, n_head=16, n_embd=1024)

    @classmethod
    def gpt2_large(cls):
        return cls(n_layer=36, n_head=20, n_embd=1280)

    @classmethod
    def gpt2_xl(cls):
        return cls(n_layer=48, n_head=25, n_embd=1600)

    @classmethod
    def small(cls):
        return cls(vocab_size=50257, n_ctx=256, n_embd=128, n_layer=4, n_head=4)
