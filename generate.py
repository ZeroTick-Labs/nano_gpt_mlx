import mlx.core as mx
from model import GPT
from tokenizer import Tokenizer


def generate(
    model: GPT,
    tok: Tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: int = 40,
) -> str:
    model.eval()  # matikan dropout kalau ada

    ids = tok.encode(prompt)
    tokens = mx.array(ids, dtype=mx.int32)

    for _ in range(max_new_tokens):
        # Potong kalau melebihi context window
        ctx = tokens[-model.config.n_ctx :]

        logits = model(ctx)          # (seq, vocab_size)
        logits = logits[-1]          # ambil posisi terakhir: (vocab_size,)

        # Temperature: makin kecil → makin deterministic
        logits = logits / temperature

        # Top-k: hanya pertimbangkan k token teratas
        if top_k is not None:
            top_vals = mx.topk(logits, top_k)              # nilai k terbesar
            min_val = top_vals[-1]                          # nilai terkecil dari top-k
            logits = mx.where(logits < min_val, mx.array(-1e9), logits)

        # Sample dari distribusi
        probs = mx.softmax(logits)
        next_id = mx.random.categorical(mx.log(probs))     # sample 1 token

        tokens = mx.concatenate([tokens, next_id[None]])   # append token baru
        mx.eval(tokens)

        # Stop kalau ketemu end-of-text
        if int(next_id) == tok.eot_id:
            break

    return tok.decode(tokens.tolist())
