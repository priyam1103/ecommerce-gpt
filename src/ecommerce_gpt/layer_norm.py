"""Layer normalization.

Rescales each token's vector to mean 0 and variance 1, then applies a
learnable scale and shift. Keeps values in a stable range as they flow
through many layers.
"""

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    def __init__(self, emb_dim, eps=1e-5):
        """
        emb_dim: size of each vector being normalized
        eps:     small number added to the variance to avoid dividing by zero
        """
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))   # starts as "multiply by 1"
        self.shift = nn.Parameter(torch.zeros(emb_dim))  # starts as "add 0"

    def forward(self, x):
        """x (..., emb_dim) -> same shape, normalized over the last dimension."""
        mean = x.mean(dim=-1, keepdim=True)                 # one mean per token
        var = x.var(dim=-1, keepdim=True, unbiased=False)   # one variance per token
        norm_x = (x - mean) / torch.sqrt(var + self.eps)    # mean 0, variance 1
        return self.scale * norm_x + self.shift


if __name__ == "__main__":
    torch.set_printoptions(precision=4, sci_mode=False)

    # 2 tokens with 5 features each, on very different scales
    x = torch.tensor([[2.0, 4.0, 6.0, 8.0, 10.0],
                      [100.0, 300.0, 200.0, 500.0, 400.0]])
    ln = LayerNorm(emb_dim=5)
    out = ln(x)

    print("Input:\n", x)
    print("mean per token:    ", x.mean(dim=-1))
    print("variance per token:", x.var(dim=-1, unbiased=False))

    print("\nOutput:\n", out)
    print("mean per token:    ", out.mean(dim=-1))
    print("variance per token:", out.var(dim=-1, unbiased=False))
    print("\nBoth tokens are now on the same scale (mean 0, variance 1), each keeping its own pattern.")
    print("Learnable parameters:", sum(p.numel() for p in ln.parameters()), "(scale 5 + shift 5)")
