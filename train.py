import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import math
import time
from mlx.utils import tree_flatten, tree_map
from config import GPTConfig
from model import GPT
from tokenizer import Tokenizer


def load_dataset(path: str, tok: Tokenizer) -> mx.array:
    print(f"Loading {path}...")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    ids = tok.encode(text)
    data = mx.array(ids, dtype=mx.int32)

    print(f"  {len(text):,} chars → {len(ids):,} tokens")
    return data


def get_batch(
    data: mx.array, batch_size: int, seq_len: int
) -> tuple[mx.array, mx.array]:
    n = len(data) - seq_len - 1
    starts = np.random.randint(0, n, size=(batch_size,))
    inputs = mx.stack([data[s : s + seq_len] for s in starts])
    targets = mx.stack([data[s + 1 : s + seq_len + 1] for s in starts])
    return inputs, targets


def loss_fn(model: GPT, inputs: mx.array, targets: mx.array) -> mx.array:

    batch, seq = inputs.shape
    all_logits = []
    for i in range(batch):
        logits_i = model(inputs[i])
        all_logits.append(logits_i)
    logits = mx.stack(all_logits)

    batch_size, seq_len, vocab = logits.shape
    logits_flat = logits.reshape(batch_size * seq_len, vocab)
    targets_flat = targets.reshape(batch_size * seq_len)
    loss = nn.losses.cross_entropy(logits_flat, targets_flat, reduction="mean")
    return loss


def get_lr(
    step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float
) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def train(data_path: str = "shakespeare.txt", out_path: str = "model.npz"):

    config = GPTConfig.small()  # ubah ke GPTConfig.gpt2() untuk model besar
    BATCH_SIZE = 8
    SEQ_LEN = config.n_ctx  # pakai full context
    MAX_LR = 3e-4  # learning rate puncak
    MIN_LR = MAX_LR / 10  # learning rate minimum
    WARMUP = 100  # langkah warmup
    MAX_STEPS = 5000  # total langkah training
    GRAD_ACCUM = 4  # gradient accumulation steps

    tok = Tokenizer()
    data = load_dataset(data_path, tok)
    model = GPT(config)
    print("\nModel config:", config)
    print(f"Parameters: {model.count_params():,}\n")

    optimizer = optim.AdamW(learning_rate=MAX_LR, betas=[0.9, 0.95], weight_decay=0.1)

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    print("Training...\n")
    t_start = time.perf_counter()

    for step in range(MAX_STEPS):
        # Update learning rate
        lr = get_lr(step, WARMUP, MAX_STEPS, MAX_LR, MIN_LR)
        optimizer.learning_rate = lr

        # Gradient accumulation: kumpulkan gradient dari beberapa batch
        # sebelum update, untuk simulate batch size lebih besar
        total_loss = 0.0
        accum_grads = None

        for micro_step in range(GRAD_ACCUM):
            inputs, targets = get_batch(data, BATCH_SIZE, SEQ_LEN)

            loss, grads = loss_and_grad(model, inputs, targets)
            # loss: scalar mx.array
            # grads: dict {param_name: gradient_array}

            loss = loss / GRAD_ACCUM
            # Bagi dengan GRAD_ACCUM supaya average loss setara dengan
            # satu batch penuh (bukan sum dari GRAD_ACCUM batch)

            if accum_grads is None:
                accum_grads = grads
            else:
                # Jumlahkan gradient tiap parameter
                accum_grads = tree_map(lambda a, b: a + b, accum_grads, grads)

            total_loss += float(loss)
            # float(loss): paksa evaluasi loss ke Python float

        # Update model dengan accumulated gradient
        optimizer.update(model, accum_grads)
        # Untuk AdamW, update rule (simplified):
        # weight = weight - lr × (adam_step(grad) + weight_decay × weight)

        mx.eval(model.parameters())
        # Paksa evaluasi semua parameter — penting!
        # Tanpa ini, parameter belum benar-benar diupdate di memory.

        # ── Logging ───────────────────────────────────────────────────────
        if step % 50 == 0:
            elapsed = time.perf_counter() - t_start
            ms_per_step = elapsed / max(1, step + 1) * 1000
            print(
                f"step {step:5d}/{MAX_STEPS} | "
                f"loss {total_loss:.4f} | "
                f"lr {lr:.2e} | "
                f"{ms_per_step:.0f}ms/step"
            )

    # ── Simpan model ──────────────────────────────────────────────────────
    print(f"\nSaving model to {out_path}...")
    weights = {k: np.array(v) for k, v in tree_flatten(model.parameters())}
    np.savez(out_path, **weights)
    # np.savez: simpan banyak numpy array ke satu file .npz (format zip)
    # Ini cara simpel — untuk produksi pakai format yang lebih proper (safetensors, gguf)

    print("Done!")
    return model, tok

