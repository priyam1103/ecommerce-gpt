"""Generate every training and evaluation figure under docs/figures/.

    uv run python scripts/plot_training.py

Inputs: results/<run>/training_steps.csv, training_epochs.csv, predictions_5000.csv,
results/v2/llama3_judgments.jsonl, docs/metrics/<run>_metrics.json.
V1 and V2 losses are drawn on separate charts: V1 averaged its loss over prompt and
category tokens, V2 over category tokens only, so the two numbers are not comparable.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecommerce_gpt.category_metrics import prediction_type

OUT = Path("docs/figures")
COLORS = {"v1": "#7f7f7f", "v2": "#1f77b4"}


def steps(run):
    return pd.read_csv(f"results/{run}/training_steps.csv")


def epochs(run):
    return pd.read_csv(f"results/{run}/training_epochs.csv")


def weighted_mean(df, window=100):
    """Moving mean of step loss weighted by each step's supervised-token count."""
    num = (df["train_loss"] * df["valid_tokens"]).rolling(window).sum()
    return num / df["valid_tokens"].rolling(window).sum()


def mark_epochs(ax, ep):
    for _, row in ep.iloc[:-1].iterrows():
        ax.axvline(row["global_step"], color="black", ls="--", lw=1, alpha=0.6)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)
    print("wrote", OUT / name)


def plot_loss(run, title_note):
    st, ep = steps(run), epochs(run)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(st["global_step"], st["train_loss"], color=COLORS[run], alpha=0.12, lw=0.6, label="Step loss")
    ax.plot(st["global_step"], weighted_mean(st), color=COLORS[run], lw=1.8,
            label="100-step token-weighted mean")
    probes = st.dropna(subset=["val_loss"])
    ax.plot(probes["global_step"], probes["val_loss"], color="#d62728", lw=1, alpha=0.8,
            label="Validation probe (5 batches, every 100 steps)")
    ax.scatter(ep["global_step"], ep["val_loss"], color="black", zorder=5, s=50,
               label="Full validation (end of epoch)")
    mark_epochs(ax, ep)
    ax.set_yscale("log")
    ax.set_xlabel("Update step")
    ax.set_ylabel("Cross-entropy loss (log scale)")
    ax.set_title(f"{run.upper()} training loss — {title_note}")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    save(fig, f"{run}_loss.png")


def plot_v2_dynamics():
    st, ep = steps("v2"), epochs("v2")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    ax = axes[0, 0]
    ax.plot(st["global_step"], st["grad_norm"], alpha=0.15, lw=0.5, color=COLORS["v2"])
    ax.plot(st["global_step"], st["grad_norm"].rolling(100).mean(), color=COLORS["v2"])
    ax.set_yscale("log"); ax.set_title("Gradient norm (before any clipping; none applied)")
    ax = axes[0, 1]
    ax.plot(st["global_step"], st["learning_rate"], color="#2ca02c")
    ax.set_title("Learning rate (constant, no schedule)")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax = axes[1, 0]
    ax.plot(st["global_step"], st["examples_per_sec"].rolling(100).mean(), color="#9467bd")
    ax.set_title("Examples per second (100-step mean)")
    ax = axes[1, 1]
    ax.plot(st["global_step"], st["peak_gpu_memory_gb"], color="#8c564b", label="Peak allocated")
    ax.plot(st["global_step"], st["gpu_memory_gb"], color="#c49c94", label="Allocated")
    ax.set_title("GPU memory (GiB)"); ax.legend()
    for ax in axes.flat:
        mark_epochs(ax, ep); ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("Update step")
    fig.suptitle("V2 training dynamics (RTX 3060, BF16 autocast)")
    save(fig, "v2_dynamics.png")


def plot_supervision():
    fig, ax = plt.subplots(figsize=(12, 4))
    for run in ("v1", "v2"):
        st = steps(run)
        frac = st["valid_tokens"] / st["batch_tokens"]
        ax.plot(st["global_step"], frac.rolling(100).mean() * 100, color=COLORS[run],
                label=f"{run.upper()}: {st['valid_tokens'].sum() / st['batch_tokens'].sum():.1%} overall")
    ax.set_ylabel("% of positions in the loss")
    ax.set_xlabel("Update step")
    ax.set_title("Supervised-token fraction (100-step mean): V1 trains on prompt + category, V2 on category only")
    ax.set_ylim(0, 100); ax.legend(); ax.grid(alpha=0.3)
    save(fig, "supervised_fraction.png")


def plot_levels():
    m = {run: json.loads(Path(f"docs/metrics/{run}_metrics.json").read_text()) for run in ("v1", "v2")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    width = 0.38
    for ax, key, title in [(axes[0], "cumulative_accuracy", "Cumulative accuracy by level"),
                           (axes[1], "conditional_accuracy", "Conditional accuracy (given earlier levels right)")]:
        levels = [r["level"] for r in m["v1"]["levels"]][1:]  # level 1 is always "Handmade Products"
        for i, run in enumerate(("v1", "v2")):
            vals = [r[key] for r in m[run]["levels"]][1:]
            bars = ax.bar(np.arange(len(levels)) + (i - 0.5) * width, vals, width,
                          color=COLORS[run], label=run.upper())
            ax.bar_label(bars, fmt="%.1f", fontsize=8)
        ax.set_xticks(np.arange(len(levels)), [f"Level {l}" for l in levels])
        ax.set_title(title); ax.set_ylim(60, 100); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("% of products"); axes[0].legend()
    fig.suptitle("Same 5,000 test products, both runs (level 1 omitted: always correct)")
    save(fig, "accuracy_by_level.png")


def plot_frequency():
    fig, ax = plt.subplots(figsize=(11, 4.5))
    groups = None
    for i, run in enumerate(("v1", "v2")):
        rows = json.loads(Path(f"docs/metrics/{run}_metrics.json").read_text())["f1_by_training_frequency"]
        df = pd.DataFrame(rows)
        groups = df["frequency_group"].tolist()
        bars = ax.bar(np.arange(len(df)) + (i - 0.5) * 0.38, df["macro_f1"], 0.38,
                      color=COLORS[run], label=run.upper())
        ax.bar_label(bars, fmt="%.0f", fontsize=8)
    ax.set_xticks(np.arange(len(groups)), groups)
    ax.set_xlabel("Training examples per category path")
    ax.set_ylabel("Macro F1 (%)")
    ax.set_title("F1 rises with training frequency (few evaluation products in the rarest groups)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    save(fig, "f1_by_training_frequency.png")


def plot_confusion(top=12):
    df = pd.read_csv("results/v2/predictions_5000.csv", keep_default_na=False)
    exp, pred = df["expected"].str.strip(), df["predicted"].str.strip()
    common = exp.value_counts().head(top).index.tolist()
    short = lambda c: " > ".join(c.split(" > ")[2:]) or c.split(" > ")[-1]
    names = [short(c) for c in common] + ["Other"]
    e = exp.where(exp.isin(common), "Other").map(lambda c: c if c == "Other" else short(c))
    p = pred.where(pred.isin(common), "Other").map(lambda c: c if c == "Other" else short(c))
    cm = pd.crosstab(e, p).reindex(index=names, columns=names, fill_value=0)
    norm = cm.div(cm.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            if cm.values[i, j]:
                ax.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=7,
                        color="white" if norm.values[i, j] > 50 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Expected")
    ax.set_title(f"V2 confusion matrix: {top} most common expected paths + Other (row %, counts shown)")
    fig.colorbar(im, ax=ax, fraction=0.03, label="% of expected row")
    save(fig, "v2_confusion_matrix.png")


def plot_error_types():
    order = ["exact_match", "same_parent_error", "different_branch_error", "over_specific", "under_specific"]
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, run in enumerate(("v1", "v2")):
        df = pd.read_csv(f"results/{run}/predictions_5000.csv", keep_default_na=False)
        counts = pd.Series([prediction_type(e, p) for e, p in zip(df["expected"], df["predicted"])]).value_counts()
        vals = [counts.get(k, 0) for k in order]
        bars = ax.bar(np.arange(len(order)) + (i - 0.5) * 0.38, vals, 0.38, color=COLORS[run], label=run.upper())
        ax.bar_label(bars, fontsize=8)
    ax.set_xticks(np.arange(len(order)), [o.replace("_", " ") for o in order])
    ax.set_ylabel("Products (of 5,000)"); ax.set_title("Prediction types")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    save(fig, "prediction_types.png")


def plot_judge():
    df = pd.DataFrame([json.loads(l) for l in open("results/v2/llama3_judgments.jsonl")])
    ct = pd.crosstab(df["prediction_type"], df["verdict"])
    cols = [c for c in ["correct", "acceptable", "partially_correct", "incorrect"] if c in ct]
    colors = {"correct": "#2ca02c", "acceptable": "#98df8a", "partially_correct": "#ffbb78", "incorrect": "#d62728"}
    fig, ax = plt.subplots(figsize=(10, 4))
    left = np.zeros(len(ct))
    for c in cols:
        ax.barh(ct.index, ct[c], left=left, color=colors[c], label=c.replace("_", " "))
        left += ct[c].values
    ax.set_xlabel("Mismatched predictions")
    ax.set_title("Local llama3 review of V2 mismatches (automated, not human-verified)")
    ax.legend(loc="lower right"); ax.grid(axis="x", alpha=0.3)
    save(fig, "v2_llama3_judge.png")


def main():
    plot_loss("v1", "loss over prompt + category + end token")
    plot_loss("v2", "loss over category + end token only")
    plot_v2_dynamics()
    plot_supervision()
    plot_levels()
    plot_frequency()
    plot_error_types()
    plot_confusion()
    plot_judge()


if __name__ == "__main__":
    main()
