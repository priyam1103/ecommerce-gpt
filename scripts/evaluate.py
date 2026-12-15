"""Evaluate a model on the fixed 5,000-product evaluation manifest.

Generate predictions (greedy, stop at end-of-text, at most 60 new tokens, fp32):
    uv run python scripts/evaluate.py predict --model release/v2 --out results/v2/predictions_export.csv

Compute metrics from a predictions CSV (columns: input, expected, predicted):
    uv run python scripts/evaluate.py metrics --predictions results/v2/predictions_5000.csv --run v2

Compare two prediction files row by row (e.g. exported model vs notebook):
    uv run python scripts/evaluate.py compare --a results/v2/predictions_5000.csv --b results/v2/predictions_export.csv
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import torch

from ecommerce_gpt import category_metrics as cm
from ecommerce_gpt.categories import split_examples
from ecommerce_gpt.categorize import load_model, predict_category
from ecommerce_gpt.tokenizer import get_tokenizer

MANIFEST = "data/processed/eval_manifest.jsonl"
DATASET = "data/processed/commerce_gpt_categories.json"


def read_predictions(path):
    return pd.read_csv(path, keep_default_na=False)


def cmd_predict(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _ = load_model(args.model, device)
    tokenizer = get_tokenizer()
    rows = [json.loads(line) for line in open(args.manifest, encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    start = time.perf_counter()
    for i, row in enumerate(rows, 1):
        predicted = predict_category(model, row["input"], tokenizer, device)
        results.append({
            "eval_id": row["eval_id"],
            "input": row["input"],
            "expected": row["expected"],
            "predicted": predicted,
            "correct": predicted == row["expected"].strip(),
        })
        if i % 250 == 0 or i == len(rows):
            acc = sum(r["correct"] for r in results) / len(results)
            print(f"{i}/{len(rows)} | exact {acc:.2%} | {time.perf_counter() - start:.0f}s", flush=True)
    pd.DataFrame(results).to_csv(out, index=False)
    print(f"Saved {out}")


def cmd_metrics(args):
    df = read_predictions(args.predictions)
    data = json.loads(Path(args.dataset).read_text())
    train, _, _ = split_examples(data)
    train_counts = Counter(e["output"].strip() for e in train)
    taxonomy = set(train_counts)

    expected, predicted = df["expected"], df["predicted"]
    per_cat = cm.per_category(expected, predicted, train_counts)
    frequency = cm.f1_by_training_frequency(per_cat)
    types = Counter(cm.prediction_type(e, p) for e, p in zip(expected, predicted))
    out_of_taxonomy = [p for p in predicted.str.strip() if p not in taxonomy]

    metrics = {
        "run": args.run,
        "predictions_file": str(args.predictions),
        "products": len(df),
        "exact_matches": int(cm.exact_matches(expected, predicted).sum()),
        **cm.classification_metrics(expected, predicted),
        "levels": cm.level_accuracy(expected, predicted),
        "prediction_types": dict(types),
        "out_of_taxonomy_predictions": len(out_of_taxonomy),
        "out_of_taxonomy_examples": sorted(set(out_of_taxonomy))[:10],
        "zero_recall_paths": int((per_cat["recall"] == 0).sum()),
        "never_predicted_paths": int((per_cat["predicted_examples"] == 0).sum()),
        "paths_absent_from_training": int((per_cat["training_examples"] == 0).sum()),
        "paths_f1_below_50": int((per_cat["f1"] < 50).sum()),
        "paths_f1_above_90": int((per_cat["f1"] > 90).sum()),
        "f1_by_training_frequency": frequency.astype({"frequency_group": str}).to_dict("records"),
        "one_vs_rest": [cm.one_vs_rest(expected, predicted, c) for c in args.category],
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.run}_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    per_cat.round(4).to_csv(out_dir / f"{args.run}_per_category.csv", index=False)
    print(json.dumps({k: v for k, v in metrics.items()
                      if k not in ("f1_by_training_frequency", "levels")}, indent=2))
    for row in metrics["levels"]:
        print(row)


def cmd_compare(args):
    a, b = read_predictions(args.a), read_predictions(args.b)
    if len(a) != len(b) or not (a["input"].values == b["input"].values).all():
        raise SystemExit("The two files do not contain the same products in the same order.")
    same = a["predicted"].values == b["predicted"].values
    result = {
        "a": str(args.a), "b": str(args.b), "products": len(a),
        "identical_predictions": int(same.sum()),
        "different_predictions": int((~same).sum()),
        **cm.paired_comparison(cm.exact_matches(a["expected"], a["predicted"]),
                               cm.exact_matches(b["expected"], b["predicted"])),
    }
    if (~same).any():
        result["first_differences"] = (a.loc[~same, ["input", "predicted"]]
                                       .assign(predicted_b=b.loc[~same, "predicted"].values)
                                       .head(10).to_dict("records"))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "first_differences"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("predict")
    p.add_argument("--model", required=True, help="release folder or .pth checkpoint")
    p.add_argument("--manifest", default=MANIFEST)
    p.add_argument("--out", required=True)
    p.add_argument("--device")
    p.add_argument("--limit", type=int)
    p.set_defaults(func=cmd_predict)

    m = sub.add_parser("metrics")
    m.add_argument("--predictions", required=True)
    m.add_argument("--run", required=True)
    m.add_argument("--dataset", default=DATASET)
    m.add_argument("--out-dir", default="docs/metrics")
    m.add_argument("--category", action="append",
                   default=["Handmade Products > Home & Kitchen > Artwork > Prints"])
    m.set_defaults(func=cmd_metrics)

    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--out")
    c.set_defaults(func=cmd_compare)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
