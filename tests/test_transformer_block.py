import torch

from ecommerce_gpt.transformer_block import TransformerBlock


def make(emb=768, ctx=1024, heads=12, drop=0.1):
    torch.manual_seed(123)
    block = TransformerBlock(emb_dim=emb, context_length=ctx, num_heads=heads, drop_rate=drop)
    block.eval()
    return block


def test_output_shape_matches_input():
    block = make()
    assert block(torch.rand(2, 4, 768)).shape == (2, 4, 768)


def test_matches_known_reference_values():
    """Seed 123, fixed input: must reproduce a verified reference implementation."""
    block = make()
    out = block(torch.rand(2, 4, 768))
    assert torch.allclose(out[0, 0, :4],
                          torch.tensor([0.036839, 0.668597, 0.588052, 1.253302]), atol=1e-5)
    assert torch.allclose(out[1, 3, -4:],
                          torch.tensor([0.679058, 0.662953, 0.313402, 0.310438]), atol=1e-5)


def test_parameter_count_gpt2_small():
    n = sum(p.numel() for p in make().parameters())
    assert n == 2_360_064 + 4_722_432 + 2 * 2 * 768  # attention + feed-forward + 2 layer norms
    assert n == 7_085_568


def test_both_shortcuts_carry_the_input():
    """With every sub-layer output forced to zero, both shortcuts pass x through unchanged."""
    block = make(emb=8, ctx=16, heads=2)
    with torch.no_grad():
        block.att.out_proj.weight.zero_()
        block.att.out_proj.bias.zero_()
        block.ff.layers[2].weight.zero_()
        block.ff.layers[2].bias.zero_()
    x = torch.rand(1, 5, 8)
    assert torch.allclose(block(x), x)


def test_second_shortcut_keeps_attention_result():
    """Zeroing only the feed-forward output leaves x + attention(norm1(x))."""
    block = make(emb=8, ctx=16, heads=2)
    with torch.no_grad():
        block.ff.layers[2].weight.zero_()
        block.ff.layers[2].bias.zero_()
    x = torch.rand(1, 5, 8)
    expected = x + block.att(block.norm1(x))
    assert torch.allclose(block(x), expected, atol=1e-6)


def test_causal():
    block = make(emb=8, ctx=16, heads=2)
    x = torch.rand(1, 5, 8)
    x2 = x.clone()
    x2[0, 4] = torch.rand(8)
    assert torch.allclose(block(x)[0, :4], block(x2)[0, :4], atol=1e-6)


def test_dropout_only_in_training_mode():
    block = make(emb=8, ctx=16, heads=2, drop=0.5)
    x = torch.rand(1, 5, 8)
    eval_out = block(x)
    block.train()
    torch.manual_seed(0)
    assert not torch.allclose(block(x), eval_out)
