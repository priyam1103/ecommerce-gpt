"""Activation functions.

GELU (Gaussian Error Linear Unit): a smooth non-linearity. Large positive
inputs pass through almost unchanged, large negative inputs become ~0, and
values near 0 are scaled smoothly in between. Uses the tanh approximation.
"""

import torch
import torch.nn as nn


class GELU(nn.Module):
    def forward(self, x):
        # 0.5 * (1 + tanh(...)) is a smooth "how much to keep" fraction between 0 and 1
        return 0.5 * x * (1 + torch.tanh(
            torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))
        ))


if __name__ == "__main__":
    gelu = GELU()
    x = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0])
    print("x:      ", x.tolist())
    print("GELU(x):", [round(v, 4) for v in gelu(x).tolist()])
    print("ReLU(x):", torch.relu(x).tolist())
