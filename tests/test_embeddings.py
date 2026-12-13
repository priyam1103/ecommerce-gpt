import pytest
import torch
import torch.nn as nn

from ecommerce_gpt.embeddings import Embeddings


def make(vocab=50257, dim=768, ctx=1024):
    torch.manual_seed(123)
    return Embeddings(vocab_size=vocab, emb_dim=dim, context_length=ctx)


def test_output_shape():
    emb = make()
    ids = torch.randint(0, 50257, (2, 5))
    assert emb(ids).shape == (2, 5, 768)


def test_parameter_count():
    emb = make()
    n = sum(p.numel() for p in emb.parameters())
    assert n == 50257 * 768 + 1024 * 768


def test_same_token_different_position_differs():
    emb = make()
    ids = torch.tensor([[5858, 5858]])  # same token twice
    out = emb(ids)
    assert not torch.equal(out[0, 0], out[0, 1])


def test_same_input_same_output_across_batch():
    emb = make()
    ids = torch.tensor([[12885, 9727], [12885, 9727]])
    out = emb(ids)
    assert torch.equal(out[0], out[1])


def test_output_is_token_plus_position():
    emb = make()
    ids = torch.tensor([[12885, 9727, 8465]])
    expected = emb.tok_emb.weight[ids[0]] + emb.pos_emb.weight[:3]
    assert torch.allclose(emb(ids)[0], expected)


def test_same_init_as_plain_embeddings_with_same_seed():
    """Creation order (token table, then position table) keeps seeded runs reproducible."""
    emb = make(vocab=100, dim=8, ctx=16)
    torch.manual_seed(123)
    tok = nn.Embedding(100, 8)
    pos = nn.Embedding(16, 8)
    assert torch.equal(emb.tok_emb.weight, tok.weight)
    assert torch.equal(emb.pos_emb.weight, pos.weight)


def test_too_long_sequence_raises():
    emb = make(ctx=4)
    with pytest.raises(AssertionError):
        emb(torch.zeros((1, 5), dtype=torch.long))


def test_gradients_reach_both_tables():
    emb = make(vocab=100, dim=8, ctx=16)
    emb(torch.tensor([[1, 2, 3]])).sum().backward()
    assert emb.tok_emb.weight.grad is not None
    assert emb.pos_emb.weight.grad is not None
