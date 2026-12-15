"""Product-title -> category-path dataset.

Builds the fine-tuning examples from the Amazon Reviews 2023 "Handmade Products"
metadata file, splits them, and draws the fixed evaluation sample.

Every step reproduces what the data-preparation notebook did, in the same order,
so the examples, splits and evaluation sample come out identical:

    1. input  = product title (missing -> "")
    2. output = first MAX_LEVEL category names joined with " > " (missing -> "")
    3. drop rows whose input or output is empty
    4. drop exact duplicate (input, output) pairs, keeping the first
    5. split in file order: first 85% train, next 10% test, last 5% validation
    6. evaluation sample: 5,000 test examples drawn with random.Random(123)
"""

import gzip
import json
import random

MAX_LEVEL = 4
TASK = "categorize_product"
TRAIN_FRACTION = 0.85
TEST_FRACTION = 0.10
EVAL_SAMPLE_SIZE = 5000
EVAL_SAMPLE_SEED = 123


def category_path(categories, max_level=MAX_LEVEL):
    """["A", "B", "C", "D", "E"] -> "A > B > C > D". Not a list -> ""."""
    if not isinstance(categories, list):
        return ""
    return " > ".join(categories[:max_level])


def build_examples(raw_path, max_level=MAX_LEVEL):
    """Read the gzipped JSON-lines metadata file and return the example list.

    Each example is {"task", "input", "output", "parent_asin"}. parent_asin is
    kept so splits can be audited by product ID; training only uses input/output.
    """
    examples = []
    seen = set()
    with gzip.open(raw_path, "rt", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            title = record.get("title") or ""
            output = category_path(record.get("categories"), max_level)
            if title.strip() == "" or output.strip() == "":
                continue
            key = (title, output)
            if key in seen:
                continue
            seen.add(key)
            examples.append({
                "task": TASK,
                "input": title,
                "output": output,
                "parent_asin": record.get("parent_asin"),
            })
    return examples


def split_examples(examples, train_fraction=TRAIN_FRACTION, test_fraction=TEST_FRACTION):
    """Split in file order (no shuffling) -> (train, test, validation)."""
    n_train = int(len(examples) * train_fraction)
    n_test = int(len(examples) * test_fraction)
    train = examples[:n_train]
    test = examples[n_train:n_train + n_test]
    val = examples[n_train + n_test:]
    return train, test, val


def evaluation_sample(test_examples, size=EVAL_SAMPLE_SIZE, seed=EVAL_SAMPLE_SEED):
    """The fixed evaluation sample used for every reported run."""
    return random.Random(seed).sample(test_examples, size)
