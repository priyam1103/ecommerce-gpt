"""The full GPT model.

    token IDs
      -> token embedding + position embedding
      -> dropout
      -> 12 x transformer block (layer norm, attention, dropout, shortcut,
                                 layer norm, feed-forward, dropout, shortcut)
      -> final layer norm
      -> output head: a score (logit) for every token in the vocabulary
"""

import torch
import torch.nn as nn

from ecommerce_gpt.embeddings import Embeddings
from ecommerce_gpt.layer_norm import LayerNorm
from ecommerce_gpt.transformer_block import TransformerBlock


GPT_CONFIG_124M = {
    "vocab_size": 50257,     # tokens in the GPT-2 vocabulary
    "context_length": 1024,  # longest sequence the model accepts
    "emb_dim": 768,          # size of each token vector
    "n_heads": 12,           # attention heads per block
    "n_layers": 12,          # transformer blocks
    "drop_rate": 0.1,        # dropout probability
    "qkv_bias": False,       # bias in the query/key/value projections
}


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embeddings = Embeddings(cfg["vocab_size"], cfg["emb_dim"], cfg["context_length"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(*[
            TransformerBlock(
                emb_dim=cfg["emb_dim"],
                context_length=cfg["context_length"],
                num_heads=cfg["n_heads"],
                drop_rate=cfg["drop_rate"],
                qkv_bias=cfg["qkv_bias"],
            )
            for _ in range(cfg["n_layers"])
        ])

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        """in_idx (batch, num_tokens) token IDs -> logits (batch, num_tokens, vocab_size)."""
        x = self.embeddings(in_idx)  # (batch, num_tokens, emb_dim)
        x = self.drop_emb(x)
        x = self.trf_blocks(x)       # (batch, num_tokens, emb_dim)
        x = self.final_norm(x)
        logits = self.out_head(x)    # (batch, num_tokens, vocab_size)
        return logits


if __name__ == "__main__":
    from ecommerce_gpt.tokenizer import get_tokenizer, text_to_token_ids

    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    model.eval()

    tokenizer = get_tokenizer()
    ids = text_to_token_ids("Handmade silver ring with", tokenizer)
    with torch.no_grad():
        logits = model(ids)

    print("Input IDs:   ", ids.tolist(), tuple(ids.shape))
    print("Logits shape:", tuple(logits.shape), " (batch, num_tokens, vocab_size)")

    next_id = logits[0, -1].argmax().item()
    print("Untrained model's next-token guess:", repr(tokenizer.decode([next_id])))

    total = sum(p.numel() for p in model.parameters())
    emb = sum(p.numel() for p in model.embeddings.parameters())
    blocks = sum(p.numel() for p in model.trf_blocks.parameters())
    head = model.out_head.weight.numel()
    print(f"\nParameters  embeddings: {emb:,}  12 blocks: {blocks:,}  "
          f"final norm: {2 * GPT_CONFIG_124M['emb_dim']:,}  output head: {head:,}")
    print(f"Total: {total:,}")
    print(f"Size in memory (float32): {total * 4 / 1024**2:,.0f} MB")
