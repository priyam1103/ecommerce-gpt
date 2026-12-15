"""Fine-tuning batches for title -> category path.

Each example is   prompt tokens + category tokens + <|endoftext|>.
Inputs and targets are the same sequence shifted by one position.

Which target positions count toward the loss (the rest are set to -100,
which cross-entropy ignores):
    mask_prompt=True   (V2)  only the category tokens and the end token
    mask_prompt=False  (V1)  every non-padding position, prompt included
Padding after the end token is always ignored.
"""

import torch
from torch.utils.data import Dataset

from ecommerce_gpt.categorize import EOS_ID, format_prompt

IGNORE_INDEX = -100


class CategoryDataset(Dataset):
    def __init__(self, examples, tokenizer):
        self.encoded = []
        self.prompt_lengths = []
        for example in examples:
            prompt = tokenizer.encode(format_prompt(example["input"]))
            output = tokenizer.encode(example["output"])
            self.encoded.append(prompt + output)
            self.prompt_lengths.append(len(prompt))

    def __getitem__(self, index):
        return self.encoded[index], self.prompt_lengths[index]

    def __len__(self):
        return len(self.encoded)


def collate(batch, pad_token_id=EOS_ID, ignore_index=IGNORE_INDEX,
            allowed_max_length=256, mask_prompt=True, device="cpu"):
    """List of (token_ids, prompt_length) -> (inputs, targets), padded to the batch max."""
    batch_max_length = max(len(item) for item, _ in batch) + 1
    inputs_lst, targets_lst = [], []
    for item, prompt_length in batch:
        if allowed_max_length is not None and len(item) > allowed_max_length:
            raise ValueError(f"Sequence length {len(item)} exceeds {allowed_max_length}")
        new_item = item + [pad_token_id]                      # end-of-text token
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
        inputs = torch.tensor(padded[:-1], dtype=torch.long)
        targets = torch.tensor(padded[1:], dtype=torch.long)
        if mask_prompt:
            targets[:prompt_length - 1] = ignore_index        # keep first category token
        targets[len(item):] = ignore_index                    # keep the end token only
        inputs_lst.append(inputs)
        targets_lst.append(targets)
    return torch.stack(inputs_lst).to(device), torch.stack(targets_lst).to(device)
