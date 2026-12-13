"""Dataset and DataLoader for next-token prediction.

A long text is tokenized once, then cut into overlapping windows with a
sliding window. For each window, the target is the same window shifted
one token to the right, so the model learns to predict the next token
at every position.
"""

import torch
from torch.utils.data import DataLoader, Dataset

from ecommerce_gpt.tokenizer import get_tokenizer


class GPTDataset(Dataset):
    def __init__(self, text, tokenizer, max_length, stride):
        """
        text:       the raw training text
        tokenizer:  converts text to token IDs
        max_length: tokens per training example (the context size)
        stride:     how far the window moves between examples
                    (stride == max_length -> no overlap)
        """
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})

        # Slide a window of max_length tokens over the whole text
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]  # shifted by one
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        """Number of (input, target) examples."""
        return len(self.input_ids)

    def __getitem__(self, idx):
        """One example: (input token IDs, target token IDs), each of shape (max_length,)."""
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader(text, batch_size=4, max_length=256, stride=128,
                      shuffle=True, drop_last=True, num_workers=0):
    """Build a GPTDataset from text and wrap it in a DataLoader.

    Each batch is (inputs, targets), both of shape (batch_size, max_length).
    shuffle:   mix up the order of examples every epoch
    drop_last: drop the final batch if it is smaller than batch_size
    """
    tokenizer = get_tokenizer()
    dataset = GPTDataset(text, tokenizer, max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )


if __name__ == "__main__":
    text = (
        "Handmade silver ring with a natural moonstone. "
        "Perfect gift for her, birthday or anniversary. "
        "Each ring is made to order in our small studio."
    )
    tokenizer = get_tokenizer()

    dataset = GPTDataset(text, tokenizer, max_length=4, stride=4)
    print("Total tokens:", len(tokenizer.encode(text)))
    print("Examples:    ", len(dataset))

    x, y = dataset[0]
    print("\nFirst example")
    print("  input: ", x.tolist(), "->", repr(tokenizer.decode(x.tolist())))
    print("  target:", y.tolist(), "->", repr(tokenizer.decode(y.tolist())))

    loader = create_dataloader(text, batch_size=2, max_length=4, stride=4, shuffle=False)
    inputs, targets = next(iter(loader))
    print("\nFirst batch")
    print("  inputs: ", inputs.shape, "\n", inputs)
    print("  targets:", targets.shape, "\n", targets)
    print("Batches per epoch:", len(loader))
