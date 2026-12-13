import torch

from ecommerce_gpt.tokenizer import get_tokenizer, text_to_token_ids, token_ids_to_text


def test_vocab_size():
    assert get_tokenizer().n_vocab == 50257


def test_text_to_token_ids_known_values():
    ids = text_to_token_ids("Hello, I am", get_tokenizer())
    assert ids.tolist() == [[15496, 11, 314, 716]]


def test_output_has_batch_dimension():
    ids = text_to_token_ids("Every effort moves you", get_tokenizer())
    assert ids.dim() == 2
    assert ids.shape[0] == 1
    assert ids.dtype == torch.long


def test_round_trip():
    tokenizer = get_tokenizer()
    text = "Handmade silver ring with a moonstone, 20% off!"
    assert token_ids_to_text(text_to_token_ids(text, tokenizer), tokenizer) == text


def test_end_of_text_token():
    ids = text_to_token_ids("<|endoftext|>", get_tokenizer())
    assert ids.tolist() == [[50256]]
