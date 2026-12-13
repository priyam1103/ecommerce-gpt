"""Tokenizer: convert text to token IDs and token IDs back to text.

Uses the GPT-2 byte-pair encoding (BPE) tokenizer from tiktoken.
"""

import tiktoken
import torch


def get_tokenizer():
    """Return the GPT-2 BPE tokenizer (vocabulary of 50,257 tokens)."""
    return tiktoken.get_encoding("gpt2")


def text_to_token_ids(text, tokenizer):
    """Text -> tensor of token IDs with shape (1, num_tokens).

    The extra leading dimension is the batch dimension the model expects.
    """
    token_ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(token_ids).unsqueeze(0)  # (num_tokens,) -> (1, num_tokens)


def token_ids_to_text(token_ids, tokenizer):
    """Tensor of token IDs with shape (1, num_tokens) -> text."""
    flat = token_ids.squeeze(0)  # (1, num_tokens) -> (num_tokens,)
    return tokenizer.decode(flat.tolist())


if __name__ == "__main__":
    tokenizer = get_tokenizer()
    text = "Handmade silver ring with a moonstone"

    ids = text_to_token_ids(text, tokenizer)
    print("Text:     ", text)
    print("Token IDs:", ids)
    print("Shape:    ", ids.shape)
    print("Tokens:   ", [tokenizer.decode([i]) for i in ids[0].tolist()])
    print("Back:     ", token_ids_to_text(ids, tokenizer))
