import tiktoken


class Tokenizer:
    def __init__(self):
        self.vocab_size = self.enc.eot_token
    def encode(self, text: str)-> list[int]:
        return self.enc.encode(text, allowed_special="all")
    def decode(self, ids: list[int]) -> str:
        return self.enc.decode(ids)
    def encode_file(self, path:str) -> list[int]:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        return self.encode(text) + [self.eot_id]
