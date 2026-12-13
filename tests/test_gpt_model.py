import pytest
import torch

from ecommerce_gpt.gpt_model import GPT_CONFIG_124M, GPTModel

SMALL = {**GPT_CONFIG_124M, "vocab_size": 100, "context_length": 16,
         "emb_dim": 8, "n_heads": 2, "n_layers": 2}


@pytest.fixture(scope="module")
def gpt124m():
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    model.eval()
    return model


def test_logits_shape(gpt124m):
    ids = torch.randint(0, 50257, (2, 4))
    with torch.no_grad():
        assert gpt124m(ids).shape == (2, 4, 50257)


def test_parameter_count(gpt124m):
    assert sum(p.numel() for p in gpt124m.parameters()) == 163_009_536


def test_has_12_blocks(gpt124m):
    assert len(gpt124m.trf_blocks) == 12


def test_matches_known_reference_values(gpt124m):
    """Seed 123, input "Hello, I am": must reproduce a verified reference implementation."""
    ids = torch.tensor([[15496, 11, 314, 716]])
    with torch.no_grad():
        logits = gpt124m(ids)
    assert torch.allclose(logits[0, -1, :4],
                          torch.tensor([-0.64297, -0.14658, -0.14046, 0.11049]), atol=1e-4)
    assert logits[0, -1].argmax().item() == 27018


def test_causal():
    torch.manual_seed(123)
    model = GPTModel(SMALL)
    model.eval()
    a = torch.tensor([[1, 2, 3, 4]])
    b = torch.tensor([[1, 2, 3, 99]])
    assert torch.allclose(model(a)[0, :3], model(b)[0, :3], atol=1e-6)


def test_gradients_reach_every_parameter():
    torch.manual_seed(123)
    model = GPTModel({**SMALL, "drop_rate": 0.0})
    model(torch.tensor([[1, 2, 3, 4]])).sum().backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert missing == []
