"""Summarise the local LLM review of V2's non-exact predictions.

    uv run python scripts/summarize_judge.py

The judge only saw mismatches; exact matches were accepted automatically.
These numbers are an automated opinion, not human-verified accuracy.
"""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

JUDGE = {
    "model": "llama3:latest (Ollama, 8.0B, Q4_0)",
    "model_digest_prefix": "365c0bd3c000",
    "options": {"temperature": 0, "seed": 123, "num_ctx": 2048, "num_predict": 200},
    "verdicts": ["correct", "acceptable", "partially_correct", "incorrect", "uncertain"],
    "input_fields": ["product_title", "reference_category", "predicted_category"],
    "rubric_location": "notebooks/commerce-gpt-v2.ipynb (JUDGE_SYSTEM_PROMPT cell)",
}


def main(path="results/v2/llama3_judgments.jsonl", predictions="results/v2/predictions_5000.csv",
         out="docs/metrics/v2_llama3_judge.json"):
    records = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    df = pd.DataFrame(records)
    preds = pd.read_csv(predictions, keep_default_na=False)
    total, exact = len(preds), int(preds["correct"].sum())
    counts = Counter(df["verdict"])
    accepted = counts["correct"] + counts["acceptable"]
    reasons = Counter(df["reason"])
    crosstab = pd.crosstab(df["prediction_type"], df["verdict"])

    summary = {
        "judge": JUDGE,
        "products": total,
        "exact_matches_auto_accepted": exact,
        "judged_mismatches": len(df),
        "verdict_counts": dict(counts),
        "hybrid_acceptance_percent": 100 * (exact + accepted) / total,
        "hybrid_acceptance_with_half_partial_percent":
            100 * (exact + accepted + 0.5 * counts["partially_correct"]) / total,
        "acceptance_rate_among_mismatches_percent": 100 * accepted / len(df),
        "by_prediction_type": crosstab.to_dict("index"),
        "total_judge_seconds": float(df["time_sec"].sum()),
        "distinct_reasons": len(reasons),
        "most_repeated_reason": {"text": reasons.most_common(1)[0][0],
                                 "count": reasons.most_common(1)[0][1]},
        "caveats": [
            "Only mismatches were judged; exact matches were never shown to the judge.",
            "The judge saw the reference category, so its verdicts are not blind.",
            "No calibration on deliberately wrong labels or human audit has been run.",
        ],
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
