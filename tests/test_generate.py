import torch

from ecommerce_gpt.generate import generate_text_simple
from ecommerce_gpt.gpt_model import GPT_CONFIG_124M, GPTModel
from ecommerce_gpt.tokenizer import get_tokenizer, text_to_token_ids, token_ids_to_text

SMALL = {**GPT_CONFIG_124M, "vocab_size": 100, "context_length": 8,
         "emb_dim": 8, "n_heads": 2, "n_layers": 2}


def small_model():
    torch.manual_seed(123)
    model = GPTModel(SMALL)
    model.eval()
    return model


def test_matches_known_reference_text():
    """Untrained 124M model, seed 123: must reproduce a verified reference output."""
    torch.manual_seed(123)
    model = GPTModel(GPT_CONFIG_124M)
    model.eval()
    tokenizer = get_tokenizer()

    out = generate_text_simple(model, text_to_token_ids("Hello, I am", tokenizer),
                               max_new_tokens=10, context_size=1024)
    assert out[0].tolist() == [15496, 11, 314, 716, 27018, 24086, 47843,
                               30961, 42348, 7267, 49706, 43231, 47062, 34657]
    assert token_ids_to_text(out, tokenizer) == (
        "Hello, I am Featureiman Byeswickattribute argue logger Normandy Compton analogous")


def test_adds_the_requested_number_of_tokens():
    out = generate_text_simple(small_model(), torch.tensor([[1, 2, 3]]),
                               max_new_tokens=5, context_size=8)
    assert out.shape == (1, 8)


def test_keeps_the_start_tokens():
    start = torch.tensor([[1, 2, 3]])
    out = generate_text_simple(small_model(), start, max_new_tokens=4, context_size=8)
    assert torch.equal(out[:, :3], start)


def test_each_new_token_is_the_argmax():
    model = small_model()
    start = torch.tensor([[5, 6, 7]])
    out = generate_text_simple(model, start, max_new_tokens=1, context_size=8)
    with torch.no_grad():
        expected = model(start)[0, -1].argmax().item()
    assert out[0, -1].item() == expected


def test_works_past_the_context_size():
    """Sequence grows beyond context_size: input is cropped, generation keeps going."""
    out = generate_text_simple(small_model(), torch.tensor([[1, 2, 3]]),
                               max_new_tokens=12, context_size=8)
    assert out.shape == (1, 15)


def test_batch_of_two():
    out = generate_text_simple(small_model(), torch.tensor([[1, 2], [3, 4]]),
                               max_new_tokens=3, context_size=8)
    assert out.shape == (2, 5)


def test_greedy_is_deterministic():
    model = small_model()
    start = torch.tensor([[1, 2, 3]])
    a = generate_text_simple(model, start, max_new_tokens=5, context_size=8)
    b = generate_text_simple(model, start, max_new_tokens=5, context_size=8)
    assert torch.equal(a, b)
