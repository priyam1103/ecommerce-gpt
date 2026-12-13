"""One transformer block (one layer of the model).

Two sub-layers, each wrapped in a shortcut (residual) connection:
    part 1: layer norm 1 -> multi-head attention -> dropout -> + shortcut
    part 2: layer norm 2 -> feed-forward         -> dropout -> + shortcut
The shortcuts add each part's input back to its output, so information and
gradients can flow straight through many stacked blocks.
"""

import torch
import torch.nn as nn

from ecommerce_gpt.attention import MultiHeadAttention
from ecommerce_gpt.feed_forward import FeedForward
from ecommerce_gpt.layer_norm import LayerNorm


class TransformerBlock(nn.Module):
    def __init__(self, emb_dim, context_length, num_heads, drop_rate, qkv_bias=False):
        """
        emb_dim:        size of each token vector
        context_length: longest sequence supported
        num_heads:      attention heads
        drop_rate:      dropout probability (attention weights and both sub-layer outputs)
        qkv_bias:       bias in the query/key/value projections
        """
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=emb_dim,
            d_out=emb_dim,
            context_length=context_length,
            num_heads=num_heads,
            dropout=drop_rate,
            qkv_bias=qkv_bias,
        )
        self.ff = FeedForward(emb_dim)
        self.norm1 = LayerNorm(emb_dim)
        self.norm2 = LayerNorm(emb_dim)
        self.drop_shortcut = nn.Dropout(drop_rate)

    def forward(self, x):
        """x (batch, num_tokens, emb_dim) -> same shape."""
        # Part 1: attention
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # add the input of part 1 back

        # Part 2: feed-forward
        shortcut = x      # the new input of part 2 (attention's result included)
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut  # add the input of part 2 back

        return x


if __name__ == "__main__":
    torch.manual_seed(123)
    block = TransformerBlock(emb_dim=768, context_length=1024, num_heads=12, drop_rate=0.1)
    block.eval()

    x = torch.rand(2, 4, 768)
    out = block(x)
    print("Input shape: ", tuple(x.shape))
    print("Output shape:", tuple(out.shape), " (same shape, so blocks can be stacked)")

    n_att = sum(p.numel() for p in block.att.parameters())
    n_ff = sum(p.numel() for p in block.ff.parameters())
    n_norm = sum(p.numel() for p in block.norm1.parameters()) * 2
    print(f"\nParameters  attention: {n_att:,}  feed-forward: {n_ff:,}  layer norms: {n_norm:,}")
    print(f"Total per block: {sum(p.numel() for p in block.parameters()):,}")
