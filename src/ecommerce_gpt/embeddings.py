"""Embeddings: turn token IDs into vectors the model can work with.

Two learnable lookup tables:
    token embedding:    one vector per vocabulary token  (what the token is)
    position embedding: one vector per position          (where the token is)
The output is their sum, so each vector carries both meaning and position.
"""

import torch
import torch.nn as nn


class Embeddings(nn.Module):
    def __init__(self, vocab_size, emb_dim, context_length):
        """
        vocab_size:     number of different tokens (50,257 for GPT-2)
        emb_dim:        size of each vector (768 for GPT-2 small)
        context_length: the longest sequence the model accepts (1024 for GPT-2)
        """
        super().__init__()
        self.context_length = context_length
        self.tok_emb = nn.Embedding(vocab_size, emb_dim)      # (vocab_size, emb_dim) table
        self.pos_emb = nn.Embedding(context_length, emb_dim)  # (context_length, emb_dim) table

    def forward(self, token_ids):
        """token_ids (batch, num_tokens) -> vectors (batch, num_tokens, emb_dim)."""
        batch_size, num_tokens = token_ids.shape
        assert num_tokens <= self.context_length, (
            f"sequence has {num_tokens} tokens, but context_length is {self.context_length}"
        )

        tok_embeds = self.tok_emb(token_ids)                  # (batch, num_tokens, emb_dim)
        positions = torch.arange(num_tokens, device=token_ids.device)  # 0, 1, ..., num_tokens-1
        pos_embeds = self.pos_emb(positions)                  # (num_tokens, emb_dim)

        return tok_embeds + pos_embeds  # pos_embeds is added to every row of the batch


if __name__ == "__main__":
    from ecommerce_gpt.tokenizer import get_tokenizer, text_to_token_ids

    torch.manual_seed(123)
    tokenizer = get_tokenizer()
    emb = Embeddings(vocab_size=50257, emb_dim=768, context_length=1024)

    ids = text_to_token_ids("silver ring silver ring", tokenizer)
    out = emb(ids)

    print("Token IDs:   ", ids.tolist())
    print("Input shape: ", tuple(ids.shape), "  (batch, num_tokens)")
    print("Output shape:", tuple(out.shape), "  (batch, num_tokens, emb_dim)")
    print("First 5 numbers of each vector:")
    for pos, tid in enumerate(ids[0].tolist()):
        print(f"  pos {pos}  {tokenizer.decode([tid])!r:10} {out[0, pos, :5].tolist()}")

    # ' ring' (token 5858) appears at positions 1 and 3
    same_token = torch.equal(emb.tok_emb(ids)[0, 1], emb.tok_emb(ids)[0, 3])
    same_output = torch.equal(out[0, 1], out[0, 3])
    print("\n' ring' at pos 1 vs pos 3:")
    print("  token embedding identical:", same_token)
    print("  final vector identical:   ", same_output, "(position makes them differ)")

    n_params = sum(p.numel() for p in emb.parameters())
    print(f"\nLearnable parameters: {n_params:,}")
