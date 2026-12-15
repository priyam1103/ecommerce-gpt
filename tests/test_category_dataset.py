import torch

from ecommerce_gpt.category_dataset import collate

BATCH = [([1, 2, 3, 4, 5, 10], 3), ([6, 7, 8, 6], 2), ([9, 10], 1)]


def test_masked_collate_matches_fine_tuning_targets():
    inputs, targets = collate(BATCH)
    assert inputs.tolist() == [[1, 2, 3, 4, 5, 10], [6, 7, 8, 6, 50256, 50256],
                               [9, 10, 50256, 50256, 50256, 50256]]
    assert targets.tolist() == [[-100, -100, 4, 5, 10, 50256], [-100, 8, 6, 50256, -100, -100],
                                [10, 50256, -100, -100, -100, -100]]


def test_unmasked_collate_keeps_every_non_padding_target():
    _, targets = collate(BATCH, mask_prompt=False)
    assert ((targets != -100).sum(dim=1)).tolist() == [6, 4, 2]
