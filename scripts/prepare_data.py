"""Build the title -> category dataset, the splits and the 5,000-product evaluation manifest.

    uv run python scripts/prepare_data.py
    uv run python scripts/prepare_data.py --check notebooks/commerce_gpt_categories.json

Outputs (all under data/processed/, which is git-ignored because it holds product data):
    commerce_gpt_categories.json   every example: task, input, output
    eval_manifest.jsonl            the evaluation sample with stable IDs and parent_asin
    split_audit.json               sizes, duplicate titles and parent_asin overlap across splits
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from ecommerce_gpt.categories import (EVAL_SAMPLE_SEED, EVAL_SAMPLE_SIZE, build_examples,
                                      evaluation_sample, split_examples)

RAW_URL = ("https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/"
           "meta_categories/meta_Handmade_Products.jsonl.gz")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default="data/raw/meta_Handmade_Products.jsonl.gz")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--check", help="existing dataset JSON to compare against (task/input/output)")
    args = parser.parse_args()

    raw = Path(args.raw)
    if not raw.exists():
        raise SystemExit(f"{raw} not found. Download it first:\n  curl -L -o {raw} {RAW_URL}")

    examples = build_examples(raw)
    train, test, val = split_examples(examples)
    sample = evaluation_sample(test)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = out_dir / "commerce_gpt_categories.json"
    plain = [{"task": e["task"], "input": e["input"], "output": e["output"]} for e in examples]
    dataset_path.write_text(json.dumps(plain, indent=4, ensure_ascii=False))

    test_position = {id(e): i for i, e in enumerate(test)}
    manifest_path = out_dir / "eval_manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for eval_id, e in enumerate(sample):
            f.write(json.dumps({
                "eval_id": eval_id,
                "test_index": test_position[id(e)],
                "parent_asin": e["parent_asin"],
                "input": e["input"],
                "expected": e["output"],
            }, ensure_ascii=False) + "\n")

    def asins(split):
        return {e["parent_asin"] for e in split}

    def titles(split):
        return {e["input"] for e in split}

    title_counts = Counter(e["input"] for e in examples)
    labels_per_title = {}
    for e in examples:
        labels_per_title.setdefault(e["input"], set()).add(e["output"])

    train_titles, train_asins = titles(train), asins(train)
    audit = {
        "raw_file": str(raw),
        "raw_sha256": sha256(raw),
        "examples": len(examples),
        "train": len(train), "test": len(test), "validation": len(val),
        "eval_sample": {"size": EVAL_SAMPLE_SIZE, "seed": EVAL_SAMPLE_SEED, "drawn_from": "test"},
        "duplicate_titles_extra_rows": sum(c - 1 for c in title_counts.values() if c > 1),
        "titles_with_more_than_one_label": sum(len(v) > 1 for v in labels_per_title.values()),
        "title_overlap": {
            "test_in_train": sum(e["input"] in train_titles for e in test),
            "validation_in_train": sum(e["input"] in train_titles for e in val),
            "eval_sample_in_train": sum(e["input"] in train_titles for e in sample),
        },
        "parent_asin_overlap": {
            "train_test": len(train_asins & asins(test)),
            "train_validation": len(train_asins & asins(val)),
            "eval_sample_in_train": sum(e["parent_asin"] in train_asins for e in sample),
        },
        "dataset_sha256": sha256(dataset_path),
    }

    if args.check:
        reference = json.loads(Path(args.check).read_text())
        audit["check"] = {
            "reference": args.check,
            "reference_examples": len(reference),
            "identical_task_input_output": reference == plain,
        }

    (out_dir / "split_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
