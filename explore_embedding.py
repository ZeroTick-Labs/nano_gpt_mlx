import mlx.core as mx
import mlx.nn as nn
import tiktoken

# ── Tokenizer ────────────────────────────────────────────────────────────────
enc = tiktoken.get_encoding("gpt2")

text = "Hello world"
ids = enc.encode(text)

print(f"Text  : '{text}'")
print(f"IDs   : {ids}")
print(f"Tokens: {[enc.decode([i]) for i in ids]}")
print()

# ── Embedding table ───────────────────────────────────────────────────────────
# Tabel ini shape (50257, 768) — satu row per token
tok_emb = nn.Embedding(50257, 768)
mx.eval(tok_emb.parameters())

# ── Lookup vector untuk tiap token ───────────────────────────────────────────
token_ids = mx.array(ids, dtype=mx.int32)
vectors = tok_emb(token_ids)   # (2, 768)
mx.eval(vectors)

print(f"Shape hasil embedding: {vectors.shape}")
print(f"  → {len(ids)} token, tiap token 768 angka\n")

for i, token_id in enumerate(ids):
    word = enc.decode([token_id])
    vec  = vectors[i]
    print(f"Token '{word}' (id={token_id}):")
    print(f"  5 angka pertama : {[round(float(vec[j]), 4) for j in range(5)]}")
    print(f"  5 angka terakhir: {[round(float(vec[j]), 4) for j in range(763, 768)]}")
    print()

# ── Dua token berbeda → vector berbeda ───────────────────────────────────────
id_hello = enc.encode("Hello")[0]
id_world = enc.encode(" world")[0]
id_king  = enc.encode(" king")[0]
id_queen = enc.encode(" queen")[0]

v_hello = tok_emb(mx.array([id_hello]))[0]
v_world = tok_emb(mx.array([id_world]))[0]
v_king  = tok_emb(mx.array([id_king]))[0]
v_queen = tok_emb(mx.array([id_queen]))[0]
mx.eval(v_hello, v_world, v_king, v_queen)

# Cosine similarity: makin dekat ke 1.0 → makin mirip
def cosine_sim(a, b):
    return float((a * b).sum() / (mx.sqrt((a*a).sum()) * mx.sqrt((b*b).sum())))

print("── Cosine similarity ────────────────────────────────")
print(f"  'Hello' vs ' world' : {cosine_sim(v_hello, v_world):.4f}  (tidak mirip)")
print(f"  ' king' vs ' queen' : {cosine_sim(v_king,  v_queen):.4f}  (mirip — royalty)")
print(f"  'Hello' vs ' king'  : {cosine_sim(v_hello, v_king):.4f}")
