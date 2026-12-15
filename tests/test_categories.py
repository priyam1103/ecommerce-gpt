import gzip
import json

from ecommerce_gpt.categories import (build_examples, category_path, evaluation_sample,
                                      split_examples)


def test_category_path_keeps_four_levels():
    assert category_path(["A", "B", "C", "D", "E"]) == "A > B > C > D"
    assert category_path(["A", "B"]) == "A > B"
    assert category_path(None) == ""


def test_build_drops_empty_and_duplicate_pairs(tmp_path):
    rows = [
        {"title": "Ring", "categories": ["H", "Jewelry", "Rings"], "parent_asin": "A1"},
        {"title": "Ring", "categories": ["H", "Jewelry", "Rings"], "parent_asin": "A2"},  # duplicate pair
        {"title": "Ring", "categories": ["H", "Gifts"], "parent_asin": "A3"},             # same title, new label
        {"title": "", "categories": ["H"], "parent_asin": "A4"},                          # empty title
        {"title": "Mug", "categories": [], "parent_asin": "A5"},                          # empty path
        {"title": None, "categories": ["H"], "parent_asin": "A6"},                        # missing title
    ]
    path = tmp_path / "meta.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    examples = build_examples(path)
    assert [(e["input"], e["output"], e["parent_asin"]) for e in examples] == [
        ("Ring", "H > Jewelry > Rings", "A1"),
        ("Ring", "H > Gifts", "A3"),
    ]


def test_split_sizes_match_reported_run():
    train, test, val = split_examples(list(range(160642)))
    assert (len(train), len(test), len(val)) == (136545, 16064, 8033)
    assert train[-1] + 1 == test[0] and test[-1] + 1 == val[0]


def test_evaluation_sample_is_deterministic():
    pool = list(range(16064))
    assert evaluation_sample(pool) == evaluation_sample(pool)
    assert len(set(evaluation_sample(pool))) == 5000
