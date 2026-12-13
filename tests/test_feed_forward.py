import torch
import torch.nn as nn

from ecommerce_gpt.activations import GELU
from ecommerce_gpt.feed_forward import FeedForward


def test_output_shape():
    ff = FeedForward(768)
    assert ff(torch.rand(2, 3, 768)).shape == (2, 3, 768)


def test_hidden_layer_is_four_times_wider():
    ff = FeedForward(768)
    assert ff.layers[0].out_features == 4 * 768
    assert ff.layers[2].in_features == 4 * 768


def test_parameter_count_gpt2_small():
    n = sum(p.numel() for p in FeedForward(768).parameters())
    assert n == (768 * 3072 + 3072) + (3072 * 768 + 768)
    assert n == 4_722_432


def test_same_as_linear_gelu_linear():
    torch.manual_seed(123)
    ff = FeedForward(8)
    torch.manual_seed(123)
    ref = nn.Sequential(nn.Linear(8, 32), GELU(), nn.Linear(32, 8))
    x = torch.rand(2, 3, 8)
    assert torch.allclose(ff(x), ref(x))


def test_each_token_processed_independently():
    torch.manual_seed(123)
    ff = FeedForward(8)
    x = torch.rand(1, 3, 8)
    x2 = x.clone()
    x2[0, 2] = torch.rand(8)  # change one token
    out1, out2 = ff(x), ff(x2)
    assert torch.allclose(out1[0, :2], out2[0, :2])
