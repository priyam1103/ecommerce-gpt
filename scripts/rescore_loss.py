"""Score checkpoints on the full validation split with one shared loss definition.

    uv run python scripts/rescore_loss.py notebooks/commerce_gpt_v1.pth notebooks/commerce_gpt_v2.pth

V1's logged loss averaged over prompt + category tokens and V2's over category
tokens only, so the training logs cannot be compared directly. This scores every
checkpoint on both definitions, in fp32 with dropout off, token-weighted.
"""

import argparse
import json
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ecommerce_gpt.categories import split_examples
from ecommerce_gpt.category_dataset import CategoryDataset, collate
from ecommerce_gpt.categorize import load_from_checkpoint
from ecommerce_gpt.tokenizer import get_tokenizer


@torch.no_grad()
def token_weighted_loss(model, loader, device):
    total, tokens = 0.0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        logits = model(inputs)
        loss = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="sum")
        total += loss.item()
        tokens += int((targets != -100).sum())
    return total / tokens, tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--dataset", default="data/processed/commerce_gpt_categories.json")
    parser.add_argument("--out", default="docs/metrics/validation_loss_rescored.json")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, val = split_examples(json.loads(Path(args.dataset).read_text()))
    dataset = CategoryDataset(val, get_tokenizer())
    results = {"split": "validation", "examples": len(dataset), "precision": "fp32", "runs": {}}
    for path in args.checkpoints:
        model, _ = load_from_checkpoint(path, device)
        row = {}
        for name, mask in [("response_only", True), ("prompt_and_response", False)]:
            loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                                collate_fn=partial(collate, mask_prompt=mask))
            loss, tokens = token_weighted_loss(model, loader, device)
            row[name] = {"loss": loss, "target_tokens": tokens}
            print(f"{path} | {name}: {loss:.6f} over {tokens:,} tokens", flush=True)
        results["runs"][path] = row
        del model
        torch.cuda.empty_cache()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
