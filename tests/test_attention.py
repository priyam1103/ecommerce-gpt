import pytest
import torch

from ecommerce_gpt.attention import MultiHeadAttention


def make(d_in=6, d_out=6, ctx=8, heads=2, dropout=0.0):
    torch.manual_seed(123)
    mha = MultiHeadAttention(d_in=d_in, d_out=d_out, context_length=ctx,
                             num_heads=heads, dropout=dropout)
    mha.eval()
    return mha


def test_output_shape():
    mha = make(d_in=6, d_out=8, heads=2)
    assert mha(torch.rand(3, 5, 6)).shape == (3, 5, 8)


def test_head_dim():
    assert make(d_out=12, heads=4).head_dim == 3


def test_d_out_must_divide_by_heads():
    with pytest.raises(AssertionError):
        MultiHeadAttention(d_in=6, d_out=7, context_length=8, num_heads=2, dropout=0.0)


def test_matches_known_reference_values():
    """Seed 123, fixed input: must reproduce a verified reference implementation."""
    torch.manual_seed(123)
    x = torch.rand(2, 4, 6)
    mha = MultiHeadAttention(d_in=6, d_out=6, context_length=8, num_heads=2, dropout=0.0)
    mha.eval()
    out = mha(x)
    expected_first_token = torch.tensor(
        [0.467874, 0.576871, -0.239139, -0.287073, 0.063234, -0.309100])
    expected_last_token = torch.tensor(
        [0.247835, 0.325993, -0.119473, -0.400450, 0.156627, -0.276410])
    assert torch.allclose(out[0, 0], expected_first_token, atol=1e-5)
    assert torch.allclose(out[1, 3], expected_last_token, atol=1e-5)


def test_changing_a_later_token_does_not_change_earlier_outputs():
    mha = make()
    x = torch.rand(1, 5, 6)
    x2 = x.clone()
    x2[0, 4] = torch.rand(6)  # change only the last token
    out1, out2 = mha(x), mha(x2)
    assert torch.allclose(out1[0, :4], out2[0, :4])
    assert not torch.allclose(out1[0, 4], out2[0, 4])


def test_first_token_output_depends_only_on_itself():
    mha = make()
    x = torch.rand(1, 5, 6)
    alone = mha(x[:, :1])
    in_sequence = mha(x)
    assert torch.allclose(alone[0, 0], in_sequence[0, 0], atol=1e-6)


def test_batch_rows_are_independent():
    mha = make()
    a, b = torch.rand(1, 5, 6), torch.rand(1, 5, 6)
    together = mha(torch.cat([a, b]))
    assert torch.allclose(together[0], mha(a)[0], atol=1e-6)
    assert torch.allclose(together[1], mha(b)[0], atol=1e-6)


def test_mask_is_a_buffer_not_a_parameter():
    mha = make()
    assert "mask" in dict(mha.named_buffers())
    assert "mask" not in dict(mha.named_parameters())


def test_dropout_only_in_training_mode():
    mha = make(dropout=0.5)
    x = torch.rand(1, 5, 6)
    assert torch.equal(mha(x), mha(x))  # eval mode: deterministic
    mha.train()
    torch.manual_seed(0)
    train_out = mha(x)
    mha.eval()
    assert not torch.allclose(train_out, mha(x))


def test_parameter_count_gpt2_small():
    mha = make(d_in=768, d_out=768, ctx=1024, heads=12)
    n = sum(p.numel() for p in mha.parameters())
    # query, key, value weights (no bias) + output projection weight and bias
    assert n == 3 * 768 * 768 + (768 * 768 + 768)
    assert n == 2_360_064
