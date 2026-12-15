---
license: other
license_name: pending-review
language:
  - en
library_name: pytorch
pipeline_tag: text-generation
base_model: openai-community/gpt2
tags:
  - product-categorization
  - e-commerce
  - gpt2
  - from-scratch
  - pytorch
  - safetensors
---

# CommerceGPT (handmade) — V1 and V2

A GPT-2 Small–sized decoder written from scratch in PyTorch, initialised from OpenAI's
GPT-2 124M weights and fine-tuned to turn a **handmade product title** into its
**category path**, up to four levels deep.

This repository holds **two fine-tuning runs** of the same model, each in its own folder:
`v1/` and `v2/`. **V2 is the recommended model.** Each folder has inference weights
(`model.safetensors`) and the full training checkpoint with optimizer state
(`training_checkpoint.pth`) for resuming or studying training.

```
Input:  Handmade Sterling Silver Butterfly Earrings
Output: Handmade Products > Jewelry > Earrings > Drop & Dangle
```

> **Release status:** private release candidate. The license is not yet assigned; see
> [License and attribution](#license-and-attribution).

## Results (5,000 held-out test products)

| Metric | V1 | **V2 (recommended)** |
|---|---:|---:|
| Exact path match | 69.24% (3,462) | **72.42% (3,621)** |
| Level 2 / 3 / 4 cumulative accuracy | 89.18 / 81.28 / 72.79% | **89.74 / 83.22 / 76.07%** |
| Macro precision / recall / F1 | 46.08 / 42.08 / 41.61% | **54.31 / 46.16 / 46.93%** |
| Support-weighted F1 | 66.59% | **70.32%** |
| Predictions outside the training taxonomy | 3 | **1** |

Full-validation loss on category tokens only: V1 0.0807, **V2 0.0739**.
The V2 safetensors weights reproduce all 5,000 evaluation predictions of the training
notebook exactly. Both exports reload to bit-identical logits.

Both runs were scored on the same 5,000 products. V2 − V1 exact match: **+3.18 points**
(paired bootstrap 95% interval +2.14 to +4.22; 438 products fixed, 279 broken).
Level 1 is always "Handmade Products", so it is not reported as a result.
Macro scores are averaged over the 261 category paths present in the sample; rare paths
score much lower (macro F1 7% for paths with ≤10 training examples, 83% for >5,000).

## Use

The model is a custom PyTorch module, **not** a `transformers` checkpoint;
`AutoModelForCausalLM` cannot load it. Install the code from the GitHub repository
(`pip install git+https://github.com/priyam1103/ecommerce-gpt@0652487`), then:

```python
from huggingface_hub import snapshot_download
import torch
from ecommerce_gpt.categorize import load_from_release, predict_category
from ecommerce_gpt.tokenizer import get_tokenizer

folder = snapshot_download("priyam-ai1103/commerce-gpt-handmade",
                           allow_patterns=["v2/*.json", "v2/*.safetensors"])
model, config = load_from_release(f"{folder}/v2", device="cpu")   # or v1
print(predict_category(model, "Handmade Sterling Silver Butterfly Earrings", get_tokenizer(), "cpu"))
```

### Prompt (exact, whitespace matters)

```
Below is an instruction that describes a task.\n\n### Instruction:\n Categorize product\n\n### Input:\n{title}\n\n### Output:\n
```

Note the single space before `Categorize product` and the trailing newline.

### Generation settings

Greedy decoding (argmax), at most 60 new tokens, stop at `<|endoftext|>` (ID 50256),
decode the new tokens and strip whitespace. fp32 on CPU or GPU. The prompt plus title must
fit in 256 tokens (the prompt itself is 30), the length used in fine-tuning; longer titles
are rejected rather than silently cut.

## Files

Each of `v1/` and `v2/` contains:

| File | Size | Contents |
|---|---:|---|
| `model.safetensors` | 702 MB | Inference weights only, 163,037,184 parameters, fp32 |
| `gpt_config.json` | — | `vocab_size` 50257, `context_length` 1024, `emb_dim` 768, `n_heads` 12, `n_layers` 12, `drop_rate` 0.1, `qkv_bias` true |
| `export_info.json` | — | Source checkpoint hash, export check |
| `training_checkpoint.pth` | ~2.0 GB | Full checkpoint: `model_state_dict`, AdamW `optimizer_state_dict`, `config`, the complete step/epoch training `history`, `num_epochs` |

`training_checkpoint.pth` is a PyTorch pickle. It holds only tensors and plain Python
data, so load it with `torch.load(path, map_location="cpu", weights_only=True)`, which
refuses to run any code. Use it to resume training:

```python
ckpt = torch.load("v2/training_checkpoint.pth", map_location="cpu", weights_only=True)
model = GPTModel(ckpt["config"]); model.load_state_dict(ckpt["model_state_dict"])
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
optimizer.load_state_dict(ckpt["optimizer_state_dict"])
```

SHA-256: V1 checkpoint `6716165a…2379`, V2 checkpoint `392fadc6…e669`.

The output projection is **not** tied to the token embedding: it started as a copy of
GPT-2's embedding and the two were trained independently, so the parameter count is
163.0M rather than 124M. The file also contains the 12 causal-mask buffers.

## Model

- Pre-norm transformer: 12 blocks, 12 heads, 768 dimensions, GELU (tanh form) feed-forward
  of 3,072, LayerNorm (eps 1e-5), learned position embeddings, bias in Q/K/V.
- Tokenizer: GPT-2 BPE via `tiktoken.get_encoding("gpt2")`.
- Initialised from OpenAI GPT-2 124M weights, then fully fine-tuned (no adapters).

## Training (V2)

| Setting | Value |
|---|---|
| Data | 136,545 training examples (title → path), 2 epochs, 34,136 updates |
| Loss | Cross-entropy on the category tokens and the end token only (prompt and padding masked) |
| Optimiser | AdamW (fused), lr 5e-5 constant, weight decay 0.1, no warmup, no clipping |
| Batch | 8, dynamic padding, max 256 tokens |
| Precision | BF16 autocast for training, fp32 weights |
| Hardware | 1 × RTX 3060 12 GB, 56.12 min across both epochs, peak 5.36 GiB allocated |
| Final losses | train 0.0666, full validation 0.0739 (category tokens only) |

## Training (V1)

Same data, epochs, batch size, learning rate and weight decay as V2, with three
differences: loss over the **whole sequence** (prompt, category and end token), fp32
training (as reported; not recorded in the checkpoint) and non-fused AdamW. 92.62 min
across both epochs; final full-validation loss 1.1510 on the whole sequence, 0.0807 on
category tokens only.

V2 changed all three at once, so the V1→V2 gain cannot be attributed to loss masking alone.

## Data

[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab, UC San Diego),
"Handmade Products" item metadata, file `meta_Handmade_Products.jsonl.gz`
(SHA-256 `787d1312…d0`). Titles and the first four levels of each product's category list;
rows with an empty title or path and exact duplicate (title, path) pairs removed →
160,642 examples. Split in file order: 85% train / 10% test / 5% validation. The
evaluation sample is 5,000 test products drawn with `random.Random(123)`. No `parent_asin`
appears in both train and test; 6 of the 5,000 evaluated titles also occur in training
under a different product ID.

## Limitations

- **Taxonomy-bound.** It only knows the 359 category paths seen in training and always
  answers with one, even for non-handmade or nonsensical inputs.
- **Rare categories are weak.** 73 of 261 evaluated paths were never recalled.
- **Some labels are merchandising, not product type.** "Last minute gifts > …" and
  "Handmade Gift Shop" cannot be inferred from a title and score about 21% exact match.
- **Label noise.** 149 titles carry more than one category in the source data; general
  vs. specific paths (e.g. "Necklaces" vs. "Necklaces > Pendant") are inconsistent.
- **English titles from one marketplace.** Not evaluated on other stores or languages.
- **Test set used for analysis.** Error analysis was run on the test sample; treat the
  scores as indicative, not as a fresh held-out result.
- An automated llama3 review judged 82% of V2's mismatches acceptable. That review saw the
  reference label, was not calibrated against deliberately wrong labels and is not
  human-verified, so it is not reported as accuracy.

## Intended use

Research and portfolio demonstration of fine-tuning a from-scratch GPT on structured
prediction. Suggesting a category for a human to confirm is reasonable; automatic
listing decisions without review are not.

## License and attribution

Not yet assigned. Before choosing one, confirm the terms of:
- the Amazon Reviews 2023 data (published for research use);
- OpenAI GPT-2 weights (modified MIT license);
- the reference implementation the architecture follows (Apache 2.0).

Data: Hou et al., *Bridging Language and Items for Retrieval and Recommendation*, 2024.
Base weights: Radford et al., *Language Models are Unsupervised Multitask Learners*, 2019.

## Links

- Code: https://github.com/priyam1103/ecommerce-gpt (pinned commit `0652487`)
- Experiment report: https://github.com/priyam1103/ecommerce-gpt/blob/main/docs/experiments.md
- Demo: `priyam-ai1103/commerce-gpt-handmade-demo` (Space, pending)
