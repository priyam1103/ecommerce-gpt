"""Feed-forward network.

Applied to each token on its own, after attention: expand the vector to
4x its size, apply GELU, then shrink it back to the original size.
"""

import torch
import torch.nn as nn

from ecommerce_gpt.activations import GELU


class FeedForward(nn.Module):
    def __init__(self, emb_dim):
        """emb_dim: size of each token vector (768 for GPT-2 small)."""
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),  # expand: (..., emb_dim) -> (..., 4*emb_dim)
            GELU(),                           # non-linearity
            nn.Linear(4 * emb_dim, emb_dim),  # shrink: (..., 4*emb_dim) -> (..., emb_dim)
        )

    def forward(self, x):
        """x (batch, num_tokens, emb_dim) -> same shape."""
        return self.layers(x)


if __name__ == "__main__":
    torch.manual_seed(123)
    ff = FeedForward(emb_dim=768)
    x = torch.rand(2, 3, 768)

    hidden = ff.layers[0](x)
    out = ff(x)
    print("Input shape:  ", tuple(x.shape))
    print("Hidden shape: ", tuple(hidden.shape), " (expanded 4x)")
    print("Output shape: ", tuple(out.shape), " (back to the input size)")
    print(f"Learnable parameters: {sum(p.numel() for p in ff.parameters()):,}")
