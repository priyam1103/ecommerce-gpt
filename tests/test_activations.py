import torch
import torch.nn as nn

from ecommerce_gpt.activations import GELU


def test_matches_pytorch_tanh_gelu():
    x = torch.linspace(-6, 6, 200)
    assert torch.allclose(GELU()(x), nn.GELU(approximate="tanh")(x), atol=1e-6)


def test_known_values():
    out = GELU()(torch.tensor([0.0, 1.0, -1.0]))
    assert torch.allclose(out, torch.tensor([0.0, 0.8412, -0.1588]), atol=1e-4)


def test_large_values():
    out = GELU()(torch.tensor([10.0, -10.0]))
    assert torch.allclose(out, torch.tensor([10.0, 0.0]), atol=1e-4)


def test_shape_kept_and_no_parameters():
    gelu = GELU()
    assert gelu(torch.rand(2, 3, 4)).shape == (2, 3, 4)
    assert sum(p.numel() for p in gelu.parameters()) == 0
