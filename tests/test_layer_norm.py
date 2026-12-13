import torch
import torch.nn as nn

from ecommerce_gpt.layer_norm import LayerNorm


def test_output_shape():
    ln = LayerNorm(768)
    x = torch.rand(2, 4, 768)
    assert ln(x).shape == (2, 4, 768)


def test_mean_zero_variance_one():
    torch.manual_seed(123)
    x = torch.randn(2, 4, 768) * 7 + 3
    out = LayerNorm(768)(x)
    assert torch.allclose(out.mean(dim=-1), torch.zeros(2, 4), atol=1e-5)
    assert torch.allclose(out.var(dim=-1, unbiased=False), torch.ones(2, 4), atol=1e-3)


def test_each_token_normalized_separately():
    x = torch.tensor([[2.0, 4.0, 6.0, 8.0, 10.0],
                      [20.0, 40.0, 60.0, 80.0, 100.0]])
    out = LayerNorm(5)(x)
    assert torch.allclose(out[0], out[1], atol=1e-4)  # same pattern, different scale


def test_matches_pytorch_layernorm():
    torch.manual_seed(123)
    x = torch.randn(3, 5, 16)
    ours = LayerNorm(16)
    ref = nn.LayerNorm(16, eps=1e-5)
    with torch.no_grad():
        ours.scale.copy_(torch.randn(16))
        ours.shift.copy_(torch.randn(16))
        ref.weight.copy_(ours.scale)
        ref.bias.copy_(ours.shift)
    assert torch.allclose(ours(x), ref(x), atol=1e-5)


def test_scale_and_shift_are_applied():
    ln = LayerNorm(4)
    with torch.no_grad():
        ln.scale.fill_(2.0)
        ln.shift.fill_(1.0)
    out = ln(torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
    assert torch.allclose(out.mean(dim=-1), torch.tensor([1.0]), atol=1e-5)
    assert torch.allclose(out.var(dim=-1, unbiased=False), torch.tensor([4.0]), atol=1e-3)


def test_constant_input_does_not_divide_by_zero():
    out = LayerNorm(4)(torch.full((1, 4), 5.0))
    assert torch.isfinite(out).all()


def test_parameters_and_gradients():
    ln = LayerNorm(768)
    assert sum(p.numel() for p in ln.parameters()) == 2 * 768
    ln(torch.randn(2, 3, 768)).pow(2).sum().backward()
    assert ln.scale.grad is not None
    assert ln.shift.grad is not None
