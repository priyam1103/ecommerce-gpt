# CommerceGPT

A GPT-2 Small–sized language model **written from scratch in PyTorch** (tokenizer
wrapper, attention, transformer blocks, generation), loaded with OpenAI's GPT-2 124M
weights and fine-tuned to predict a **handmade product's category path from its title**.

```
Handmade Sterling Silver Butterfly Earrings
  -> Handmade Products > Jewelry > Earrings > Drop & Dangle
```

On 5,000 held-out products the best run (V2) predicts the **exact four-level path for
72.42%** of products and the correct second level for 89.74%.

- 📊 Full experiment report: [docs/experiments.md](docs/experiments.md)
- 🤗 Model: `priyam-ai1103/commerce-gpt-handmade`, folders `v1/` and `v2/` (private release candidate, pending upload)
- 🕹️ Demo: Gradio Space (pending), source in [hf/space/](hf/space/)

## Results

Both runs were scored on the **same 5,000 test products** with greedy decoding.

| | V1 | V2 |
|---|---:|---:|
| Tokens in the loss | prompt + category + end | **category + end only** |
| Training precision / optimiser | fp32 (reported) / AdamW | BF16 autocast / fused AdamW |
| Exact path match | 69.24% | **72.42%** |
| Level 2 / 3 / 4 (cumulative) | 89.18 / 81.28 / 72.79% | **89.74 / 83.22 / 76.07%** |
| Macro F1 / weighted F1 | 41.61 / 66.59% | **46.93 / 70.32%** |
| Training time (2 epochs, RTX 3060) | 92.62 min | **56.12 min** |

V2 − V1 = **+3.18 points** exact match (paired bootstrap 95% CI +2.14 to +4.22).
On a common scale (full validation, loss on category tokens only) V2 scores 0.0739 vs
V1's 0.0807. V2 changed three things at once, so the gain cannot be credited to loss
masking alone. The exported V2 weights reproduce all 5,000 notebook predictions exactly.
Details, every metric definition and all caveats are in the
[experiment report](docs/experiments.md).

![Accuracy by level](docs/figures/accuracy_by_level.png)
![V2 training loss](docs/figures/v2_loss.png)

## What is built from scratch

Each concept is its own module in [`src/ecommerce_gpt/`](src/ecommerce_gpt/) with tests in
[`tests/`](tests/):

| Module | Concept |
|---|---|
| `tokenizer.py` | GPT-2 BPE (tiktoken) text ↔ token-ID tensors |
| `dataset.py` | Sliding-window next-token dataset and loader |
| `embeddings.py` | Token + learned position embeddings |
| `attention.py` | Causal multi-head self-attention |
| `layer_norm.py`, `activations.py`, `feed_forward.py` | LayerNorm, GELU, 4× MLP |
| `transformer_block.py` | Pre-norm block with two residual connections |
| `gpt_model.py` | The full model (12 blocks, final norm, output head) |
| `generate.py` | Greedy text generation |
| `categories.py` | Raw metadata → title/category examples, splits, evaluation sample |
| `category_dataset.py` | Fine-tuning batches with prompt masking |
| `categorize.py` | Prompt template, stop-at-EOS decoding, model loading |
| `category_metrics.py` | Path-level, macro and paired metrics |

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/priyam1103/ecommerce-gpt.git
cd ecommerce-gpt
uv sync
uv run pytest
```

### 1. Data

The raw data is not redistributed here. Download it (≈94 MB) and rebuild the dataset,
splits and evaluation manifest:

```bash
mkdir -p data/raw
curl -L -o data/raw/meta_Handmade_Products.jsonl.gz \
  https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Handmade_Products.jsonl.gz
uv run python scripts/prepare_data.py
```

This writes `data/processed/` (git-ignored): 160,642 examples, a 136,545 / 16,064 / 8,033
train / test / validation split, `eval_manifest.jsonl` with the 5,000 evaluation products,
and `split_audit.json`.

### 2. Predict

With the released weights (a folder holding `model.safetensors` + `gpt_config.json`):

```bash
uv run python -m ecommerce_gpt.categorize release/v2 "Handmade Sterling Silver Butterfly Earrings"
```

### 3. Evaluate

```bash
uv run python scripts/evaluate.py predict --model release/v2 --out results/v2/predictions_export.csv
uv run python scripts/evaluate.py metrics --predictions results/v2/predictions_export.csv --run v2
```

### Reproduce the report from the original run outputs

```bash
uv run python scripts/collect_artifacts.py      # copy notebook outputs into results/<run>/
uv run python scripts/evaluate.py metrics --predictions results/v1/predictions_5000.csv --run v1
uv run python scripts/evaluate.py metrics --predictions results/v2/predictions_5000.csv --run v2
uv run python scripts/evaluate.py compare --a results/v1/predictions_5000.csv \
    --b results/v2/predictions_5000.csv --out docs/metrics/v1_vs_v2_paired.json
uv run python scripts/summarize_judge.py
uv run python scripts/rescore_loss.py notebooks/commerce_gpt_v1.pth notebooks/commerce_gpt_v2.pth \
    models/ecommerce-model-124M/model_and_optimizer.pth
uv run python scripts/plot_training.py
```

### Export and demo

```bash
uv run python scripts/export_hf.py --checkpoint notebooks/experiments/v2/best_model.pth --out release/v2
uv sync --group demo
MODEL_DIR=release/v2 uv run python hf/space/app.py
```

## Training

Fine-tuning was run interactively in
[`notebooks/commerce-gpt-v2.ipynb`](notebooks/commerce-gpt-v2.ipynb) and is **not yet a
standalone script**. The batching code is mirrored in
[`category_dataset.py`](src/ecommerce_gpt/category_dataset.py) and tested against the
notebook's output. V2: 2 epochs, batch 8, AdamW lr 5e-5 (constant) with weight decay 0.1,
BF16 autocast, loss on the category tokens and end token only.

## Evaluation definitions

- **Exact match:** `predicted.strip() == expected.strip()`.
- **Cumulative level k:** the first k parts of the path match; only products whose path
  has at least k levels count (denominators 5,000 / 5,000 / 4,963 / 4,535).
- **Conditional level k:** accuracy at level k among products correct up to k−1.
- **Macro P/R/F1:** over the 261 expected full paths, `zero_division=0`.
- **Weighted F1:** per-path F1 weighted by support.

## Limitations

- Answers only with the 359 Amazon Handmade category paths seen in training.
- Rare paths are poorly learned; 73 of 261 evaluated paths were never recalled.
- Some labels ("Last minute gifts", "Handmade Gift Shop") are store sections, not product
  types, and cannot be read from a title.
- Error analysis was done on the test sample, so reported scores are not a fresh hold-out.
- A local llama3 review accepted 82% of V2's mismatches; it is uncalibrated and not
  human-verified, so it is **not** reported as accuracy.

## Repository layout

```
src/ecommerce_gpt/   model and pipeline modules
tests/               one test file per module
scripts/             data prep, evaluation, plots, export, demo build
notebooks/           exploration, fine-tuning and analysis notebooks
docs/                experiment report, figures, aggregate metrics (JSON/CSV)
hf/model/            Hugging Face model card
hf/space/            Gradio demo
data/, results/, release/, build/   local only (git-ignored)
```

## Credits

- Data: Amazon Reviews 2023, McAuley Lab, UC San Diego — Hou et al., 2024. Published for
  research use; not redistributed here.
- Base weights: OpenAI GPT-2 124M (Radford et al., 2019).
- The architecture follows Sebastian Raschka's *Build a Large Language Model (From
  Scratch)*, used as a learning reference.

## License

Not yet assigned; pending review of the data, base-weight and reference-code terms.
