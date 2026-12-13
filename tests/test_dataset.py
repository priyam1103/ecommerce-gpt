import torch

from ecommerce_gpt.dataset import GPTDataset, create_dataloader
from ecommerce_gpt.tokenizer import get_tokenizer

TEXT = (
    "Handmade silver ring with a natural moonstone. "
    "Perfect gift for her, birthday or anniversary. "
    "Each ring is made to order in our small studio."
)


def test_targets_are_inputs_shifted_by_one():
    dataset = GPTDataset(TEXT, get_tokenizer(), max_length=4, stride=1)
    x, y = dataset[0]
    assert torch.equal(x[1:], y[:-1])


def test_example_shapes():
    dataset = GPTDataset(TEXT, get_tokenizer(), max_length=6, stride=3)
    x, y = dataset[0]
    assert x.shape == (6,)
    assert y.shape == (6,)


def test_stride_moves_the_window():
    dataset = GPTDataset(TEXT, get_tokenizer(), max_length=4, stride=2)
    first, _ = dataset[0]
    second, _ = dataset[1]
    assert torch.equal(first[2:], second[:2])


def test_number_of_examples():
    tokenizer = get_tokenizer()
    n_tokens = len(tokenizer.encode(TEXT))
    dataset = GPTDataset(TEXT, tokenizer, max_length=4, stride=4)
    assert len(dataset) == len(range(0, n_tokens - 4, 4))


def test_dataloader_batch_shapes():
    loader = create_dataloader(TEXT, batch_size=2, max_length=4, stride=4, shuffle=False)
    inputs, targets = next(iter(loader))
    assert inputs.shape == (2, 4)
    assert targets.shape == (2, 4)


def test_drop_last_keeps_only_full_batches():
    loader = create_dataloader(TEXT, batch_size=3, max_length=4, stride=4, shuffle=False)
    for inputs, _ in loader:
        assert inputs.shape[0] == 3
