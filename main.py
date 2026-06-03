import typer
from typing import Optional

app = typer.Typer()


@app.command()
def train(
    data: str = typer.Argument("shakespeare.txt", help="Path ke file teks training"),
    out: str = typer.Option("model.npz", help="Path simpan model"),
):
    """Train GPT dari scratch."""
    from train import train as run_train
    run_train(data_path=data, out_path=out)


@app.command()
def chat(
    prompt: str = typer.Argument(..., help="Teks awal untuk generate"),
    model_path: str = typer.Option("model.npz", help="Path model .npz"),
    max_tokens: int = typer.Option(100, help="Jumlah token yang digenerate"),
    temperature: float = typer.Option(0.8, help="Temperature sampling (0.1-2.0)"),
    top_k: int = typer.Option(40, help="Top-k sampling"),
):
    """Generate teks dari model yang sudah ditraining."""
    import numpy as np
    from mlx.utils import tree_unflatten
    import mlx.core as mx
    from config import GPTConfig
    from model import GPT
    from tokenizer import Tokenizer
    from generate import generate

    tok = Tokenizer()
    config = GPTConfig.small()
    model = GPT(config)

    print(f"Loading model dari {model_path}...")
    weights = np.load(model_path)
    flat = [(k, mx.array(v)) for k, v in weights.items()]
    model.update(tree_unflatten(flat))
    mx.eval(model.parameters())

    print(f"Prompt: {prompt!r}\n")
    output = generate(model, tok, prompt, max_tokens, temperature, top_k)
    print(output)


if __name__ == "__main__":
    app()
