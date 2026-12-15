"""Evaluation metrics for predicted category paths.

Definitions (identical to the analysis notebook):
    exact match   predicted.strip() == expected.strip()
    path          the string split on ">" with each part stripped
    cumulative    level k is correct when the first k parts match; only products
                  whose expected path has at least k parts are counted
    conditional   level k accuracy among products whose first k-1 parts matched
    first error   products that were right up to level k-1 and wrong at level k
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


def split_path(category):
    return [part.strip() for part in str(category).split(">")]


def exact_matches(expected, predicted):
    return pd.Series(predicted).str.strip().values == pd.Series(expected).str.strip().values


def level_accuracy(expected, predicted, max_level=4):
    """Cumulative and conditional accuracy per level, with denominators."""
    exp = [split_path(e) for e in expected]
    pred = [split_path(p) for p in predicted]
    rows = []
    for level in range(1, max_level + 1):
        eligible = [i for i, e in enumerate(exp) if len(e) >= level]
        if not eligible:
            continue
        correct = [exp[i][:level] == pred[i][:level] for i in eligible]
        prev_ok = [i for i in eligible if exp[i][:level - 1] == pred[i][:level - 1]]
        cond = [exp[i][:level] == pred[i][:level] for i in prev_ok]
        rows.append({
            "level": level,
            "cumulative_accuracy": 100 * float(np.mean(correct)),
            "cumulative_denominator": len(eligible),
            "conditional_accuracy": 100 * float(np.mean(cond)) if cond else None,
            "conditional_denominator": len(prev_ok),
            "first_errors": int(len(cond) - sum(cond)),
        })
    return rows


def classification_metrics(expected, predicted):
    """Accuracy, macro P/R/F1 over expected full paths, support-weighted F1."""
    y_true = pd.Series(expected).str.strip()
    y_pred = pd.Series(predicted).str.strip()
    labels = sorted(y_true.unique())
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)
    return {
        "accuracy": 100 * accuracy_score(y_true, y_pred),
        "macro_precision": 100 * p,
        "macro_recall": 100 * r,
        "macro_f1": 100 * f,
        "weighted_f1": 100 * f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "evaluated_paths": len(labels),
    }


def per_category(expected, predicted, train_counts):
    """One row per expected path: precision, recall, F1, support, training count."""
    y_true = pd.Series(expected).str.strip()
    y_pred = pd.Series(predicted).str.strip()
    labels = sorted(y_true.unique())
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    df = pd.DataFrame({
        "category": labels,
        "precision": p * 100,
        "recall": r * 100,
        "f1": f * 100,
        "evaluation_examples": support,
    })
    df["training_examples"] = df["category"].map(train_counts).fillna(0).astype(int)
    df["predicted_examples"] = df["category"].map(y_pred.value_counts()).fillna(0).astype(int)
    return df


FREQUENCY_BINS = [-1, 0, 10, 25, 50, 100, 250, 500, 1000, 5000, float("inf")]
FREQUENCY_LABELS = ["Unseen", "1-10", "11-25", "26-50", "51-100", "101-250",
                    "251-500", "501-1000", "1001-5000", "5000+"]


def f1_by_training_frequency(category_df):
    df = category_df.copy()
    df["frequency_group"] = pd.cut(df["training_examples"], bins=FREQUENCY_BINS,
                                   labels=FREQUENCY_LABELS)
    return (df.groupby("frequency_group", observed=True)
              .agg(categories=("category", "count"),
                   training_products=("training_examples", "sum"),
                   evaluation_products=("evaluation_examples", "sum"),
                   macro_precision=("precision", "mean"),
                   macro_recall=("recall", "mean"),
                   macro_f1=("f1", "mean"))
              .reset_index())


def prediction_type(expected, predicted):
    """exact_match / over_specific / under_specific / same_parent_error / different_branch_error."""
    e, p = split_path(expected), split_path(predicted)
    if e == p:
        return "exact_match"
    if len(p) > len(e) and p[:len(e)] == e:
        return "over_specific"
    if len(p) < len(e) and e[:len(p)] == p:
        return "under_specific"
    if len(e) == len(p) and e[:-1] == p[:-1]:
        return "same_parent_error"
    return "different_branch_error"


def one_vs_rest(expected, predicted, category):
    """TP/FP/FN/TN and precision/recall/F1 for a single path."""
    y_true = pd.Series(expected).str.strip() == category
    y_pred = pd.Series(predicted).str.strip() == category
    tp = int((y_true & y_pred).sum()); fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum()); tn = int((~y_true & ~y_pred).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"category": category, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": 100 * precision, "recall": 100 * recall, "f1": 100 * f1}


def paired_comparison(correct_a, correct_b, n_boot=10_000, seed=123):
    """Paired exact-match comparison of run B against run A on the same products."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    diffs = (b[idx].mean(axis=1) - a[idx].mean(axis=1)) * 100
    return {
        "n": int(len(a)),
        "accuracy_a": 100 * a.mean(),
        "accuracy_b": 100 * b.mean(),
        "difference_points": 100 * (b.mean() - a.mean()),
        "bootstrap_95ci_points": [float(np.percentile(diffs, 2.5)),
                                  float(np.percentile(diffs, 97.5))],
        "bootstrap_resamples": n_boot,
        "both_correct": int((a & b).sum()),
        "b_only_correct_wins": int((~a & b).sum()),
        "a_only_correct_regressions": int((a & ~b).sum()),
        "both_wrong": int((~a & ~b).sum()),
    }
