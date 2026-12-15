# CommerceGPT experiment report: V1 and V2

Two full fine-tuning runs of the same 163M-parameter GPT model on the same data, scored on
the same 5,000 held-out products. Every number here was recomputed from local files by the
scripts in [`scripts/`](../scripts/). Where evidence is missing, it says so.

## 1. Task

Input: a product title. Output: its category path, up to four levels, e.g.
`Handmade Products > Jewelry > Earrings > Drop & Dangle`. The model generates the path
token by token after a fixed instruction prompt and stops at `<|endoftext|>`.

## 2. Evidence

| Item | Value |
|---|---|
| Code commit at the time of the runs | `84ea012` (training ran in a notebook that was not yet committed) |
| V1 training + analysis | Not preserved as a notebook. The V2 notebook was edited in place after V1. V1 evidence: its checkpoint, the history stored inside it, its predictions CSV |
| V2 training + analysis | `notebooks/commerce-gpt-v2.ipynb` (training cell `train_model`, batching `custom_collate_fn`, data `CommerceDataset`) |
| Data preparation | `notebooks/handmade_data.ipynb`, reproduced exactly by `scripts/prepare_data.py` (identical 160,642 examples) |
| Raw data | `meta_Handmade_Products.jsonl.gz`, SHA-256 `787d1312c03e912b44e5528ab7920ecafcc04fc391634662e043f8f70e8fcfd0` |
| Start weights | OpenAI GPT-2 124M, loaded into this architecture and saved as `models/ecommerce-model-124M/model_and_optimizer.pth` (SHA-256 `860171f0…4b24`) |
| V1 checkpoint | `notebooks/commerce_gpt_v1.pth`, SHA-256 `6716165a7416827cc2ea2a63feed3033939deaf6cbdcacd7127ca70627232379` |
| V2 checkpoint | `notebooks/commerce_gpt_v2.pth`, SHA-256 `392fadc6a5383134b582f152880bfe5620287450199b57285948fd2469a7e669`; weights identical to `experiments/v2/epoch_2.pth` and `best_model.pth` |
| Hardware | 1 × NVIDIA RTX 3060 12 GB (compute 8.6, BF16 supported) |
| Software | Python 3.12.16, PyTorch 2.15.0+cu132, tiktoken 0.14.0 |
| Seeds | `torch.manual_seed(123)` before building loaders and training; evaluation sample `random.Random(123)`. The two runs saw batches in different orders (first batch lengths 98 vs 83 tokens), so RNG state was not identical |

All file hashes are in `results/MANIFEST.json` (local).

### Prompt (exact)

```
"Below is an instruction that describes a task.\n\n### Instruction:\n Categorize product\n\n### Input:\n{title}\n\n### Output:\n"
```

30 tokens before the title. Note the space before `Categorize`.

## 3. Data

| Step | Count |
|---|---:|
| Raw products | 164,817 |
| After dropping empty titles/paths and duplicate (title, path) pairs | 160,642 |
| Train (first 85%, file order) | 136,545 |
| Test (next 10%) | 16,064 |
| Validation (last 5%) | 8,033 |
| Evaluation sample (from test, `random.Random(123)`) | 5,000 |
| Category paths in training | 359 |

Split audit (`data/processed/split_audit.json`):

- No `parent_asin` appears in both train and test, or train and validation.
- 18 test titles and 14 validation titles also occur in training (as different
  products); 6 of them are in the 5,000-product sample.
- 149 titles carry more than one category path in the source data (label noise).
- The split is in file order, not shuffled; the top-level category mix is similar across
  splits (e.g. Home & Kitchen 39.4% / 36.7% / 35.7%).
- Longest example: 123 tokens, well inside the 256-token limit.

Each epoch used 136,544 examples (`drop_last=True` drops one per epoch), so 2 epochs are
273,088 exposures of 136,545 unique products.

## 4. Runs

| | V1 | V2 |
|---|---|---|
| Tokens in the loss | Prompt, category, end token (all non-padding) | Category and end token only |
| Supervised targets (2 epochs) | 19,421,704 of 24,662,064 positions (78.8%) | 4,211,070 of 24,659,360 (17.1%) |
| Precision | fp32 — **reported by the developer, not recorded in the checkpoint** | BF16 autocast (`use_bf16: True` in checkpoint) |
| Optimiser | AdamW, `fused=None` (from checkpoint) | AdamW, `fused=True` (from checkpoint) |
| lr / weight decay / betas | 5e-5 / 0.1 / (0.9, 0.999) | same |
| Scheduler / clipping | none / none | none / none (gradient norm logged, not clipped) |
| Epochs / updates / batch | 2 / 34,136 / 8 | same |
| Sequence cap | 256 | 256 |
| Timed epochs | 2,773.5 s + 2,783.6 s = **92.62 min** | 1,684.2 s + 1,683.1 s = **56.12 min** |
| Throughput (epoch average) | 4,446 / 4,430 positions/s | 7,321 / 7,325 positions/s; 81.1 examples/s |
| GPU memory | 3.16 GiB allocated (snapshot only; peak not logged → **unknown**) | 5.36 GiB peak allocated, 7.31 GiB reserved |

The masking rule for each run was verified from the logged counts, not just from code:
recounting the training split gives 9,710,919 non-padding targets per epoch versus 9,710,843
and 9,710,861 logged for V1, and 2,105,550 category-only targets versus 2,105,537 and 2,105,533
logged for V2. The small gaps are the one example dropped per epoch.

**V2 changed three things at once** (loss masking, BF16, fused AdamW). The accuracy gain
cannot be attributed to masking alone; the speed gain is most likely BF16 + fused AdamW.

## 5. Training curves

V1 and V2 losses are on **different scales**: V1 averages over prompt tokens, which are
easy to predict after the first epoch but hard at the start; V2 averages over category
tokens only. Do not compare the two curves directly; see section 6 for a common scale.

![V1 loss](figures/v1_loss.png)
![V2 loss](figures/v2_loss.png)

| Run | Epoch | Train loss (token-weighted) | Full validation loss | Seconds | Mean grad norm |
|---|---:|---:|---:|---:|---:|
| V1 | 1 | 1.345551 | 1.232230 | 2,773.53 | not logged |
| V1 | 2 | 1.115299 | 1.150998 | 2,783.56 | not logged |
| V2 | 1 | 0.114182 | 0.084450 | 1,684.24 | 3.9577 |
| V2 | 2 | 0.066627 | 0.073878 | 1,683.07 | 3.1196 |

- Before fine-tuning, the GPT-2 start weights scored 5.2436 (train) and 5.3508
  (validation) on 10 sampled batches with V2's masking.
- Validation probes (every 100 steps) use only 5 batches and are noisy; the black dots
  are full validation passes.
- V2 validation loss still fell in epoch 2 (0.0845 → 0.0739) and stayed close to the
  training loss: no sign of overfitting in two epochs.
- The learning rate was constant, so these logs say nothing about the best rate or
  schedule.
- Logs are complete: 34,136 unique steps per run, no gaps, no duplicates, no
  non-finite losses.

![V2 dynamics](figures/v2_dynamics.png)

Gradient norm started at 49.2 and settled near 3; no clipping was needed for stability.
Peak memory steps up as longer batches appear. Step-level throughput (~85.7 examples/s
median) is higher than the epoch average (81.1) because the epoch time includes the
validation passes.

![Supervised fraction](figures/supervised_fraction.png)

## 6. Validation loss on a common scale

`scripts/rescore_loss.py` scores each checkpoint on the **full validation split** (8,033
examples) in fp32 with dropout off, under both loss definitions, token-weighted:

| Checkpoint | Category + end tokens only (123,594 targets) | Prompt + category + end (566,919 targets) |
|---|---:|---:|
| GPT-2 start weights | 5.3601 | 4.9811 |
| V1 | 0.0807 | **1.1510** (matches V1's logged 1.150998) |
| V2 | **0.0739** (matches V2's logged 0.073878) | 12.3784 |

- On the task tokens, V2 is lower than V1 (0.0739 vs 0.0807), consistent with its higher
  exact-match accuracy.
- Each run reproduces its own logged validation loss exactly, which confirms the rescoring
  matches the training-time definition.
- V2 never trained on prompt tokens and has lost the ability to predict them (12.4). This
  does not affect categorisation, but it means V2 is no longer a general text model.

## 7. Evaluation (5,000 test products)

V1 and V2 predictions cover the **same products in the same order** (checked row by row
against the regenerated evaluation manifest). Greedy decoding, ≤60 new tokens, stop at
end-of-text, fp32.

| Metric | V1 | V2 |
|---|---:|---:|
| Exact path match | 3,462 (69.24%) | **3,621 (72.42%)** |
| Cumulative level 2 / 3 / 4 | 89.18 / 81.28 / 72.79% | **89.74 / 83.22 / 76.07%** |
| Conditional level 2 / 3 / 4 | 89.18 / 90.55 / 86.53% | **89.74 / 92.21 / 88.21%** |
| First errors at level 2 / 3 / 4 | 541 / 421 / 514 | **513 / 349 / 461** |
| Macro precision / recall / F1 | 46.08 / 42.08 / 41.61% | **54.31 / 46.16 / 46.93%** |
| Weighted F1 | 66.59% | **70.32%** |
| Paths with zero recall / never predicted | 90 / 71 | **73 / 59** |
| Predictions outside the training taxonomy | 3 | **1** |

Cumulative denominators: 5,000 / 5,000 / 4,963 / 4,535. Conditional denominators: V1
5,000 / 5,000 / 4,455 / 3,815; V2 5,000 / 5,000 / 4,479 / 3,911. Level 1 is always
"Handmade Products" and is omitted from charts. Macro scores average over the 261 paths
present in the sample; all 261 occur in training.

![Accuracy by level](figures/accuracy_by_level.png)

### Paired comparison

| | Count |
|---|---:|
| Both correct | 3,183 |
| Fixed by V2 (V1 wrong) | 438 |
| Broken by V2 (V1 right) | 279 |
| Both wrong | 1,100 |

Difference **+3.18 points**, paired bootstrap 95% interval **+2.14 to +4.22**
(10,000 resamples). The two runs disagree on 1,112 products.

### Error types

![Prediction types](figures/prediction_types.png)

V2 errors: 848 in a different branch, 471 with the right parent but wrong leaf, 56 more
specific than the label, 4 less specific.

### Frequency

| Training examples per path | Paths | Eval products | V2 macro F1 |
|---|---:|---:|---:|
| 1–10 | 14 | 18 | 7.14% |
| 11–25 | 22 | 28 | 23.55% |
| 26–50 | 33 | 70 | 26.57% |
| 51–100 | 46 | 160 | 46.43% |
| 101–250 | 58 | 390 | 48.70% |
| 251–500 | 29 | 383 | 59.46% |
| 501–1,000 | 27 | 720 | 63.85% |
| 1,001–5,000 | 28 | 1,863 | 71.86% |
| > 5,000 | 4 | 1,368 | 83.19% |

![F1 by frequency](figures/f1_by_training_frequency.png)

Performance rises with training frequency. Only 18 evaluation products cover the 14
rarest paths, so individual rare-path scores are not reliable. Frequency is not the only
factor: rare paths may also be harder or noisier.

### Selected categories

| Path | Run | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Artwork > Prints | V1 | 477 | 108 | 22 | 81.54% | 95.59% | 88.01% |
| Artwork > Prints | V2 | 471 | 89 | 28 | 84.11% | 94.39% | 88.95% |
| Jewelry > Necklaces | V2 | 17 | 2 | 45 | 89.47% | 27.42% | 41.98% |
| Nursery > Nursery Décor | V2 | 2 | 0 | 14 | 100% | 12.50% | 22.22% |

- Of 62 products labelled with the general path `Jewelry > Necklaces`, V2 got 17 exact
  and predicted `Necklaces > Pendant` for 34. The model prefers the specific subtype; the
  labels themselves are inconsistent about when a subtype is given.
- `Nursery Décor` is confused with `Home Décor > Children's Room Décor` (5 of 16): two
  store sections for the same kind of product.
- Store sections that are not product types ("Last minute gifts > …", "Handmade Gift
  Shop") are 2.6% of the sample and only 20.6% exact for V2, vs 73.8% for everything else.

![Confusion matrix](figures/v2_confusion_matrix.png)

## 8. Local LLM review of V2 mismatches

llama3:latest (8.0B, Q4_0, Ollama digest `365c0bd3c000`) reviewed only the 1,379
mismatches; exact matches were accepted automatically. Settings: temperature 0, seed 123,
context 2,048, at most 200 output tokens, JSON schema with verdicts correct / acceptable /
partially_correct / incorrect / uncertain. The rubric is in the V2 notebook. 86.2 minutes.

| Type | Correct | Acceptable | Partial | Incorrect | Total |
|---|---:|---:|---:|---:|---:|
| Different branch | 304 | 333 | 18 | 193 | 848 |
| Same parent | 206 | 230 | 10 | 25 | 471 |
| Over-specific | 54 | 1 | 0 | 1 | 56 |
| Under-specific | 1 | 3 | 0 | 0 | 4 |
| **Total** | **565** | **567** | **28** | **219** | **1,379** |

![Judge](figures/v2_llama3_judge.png)

Hybrid acceptance (exact + correct + acceptable) = (3,621 + 565 + 567) / 5,000 = 95.06%;
95.34% with half credit for partial. **This is not accuracy.** Reasons for caution:

- The judge accepted 75% of different-branch errors, which is unusually lenient.
- 118 of its 1,379 explanations are the same sentence copied from the rubric.
- It saw the reference label, so its verdicts are not blind.
- It has not been checked against deliberately wrong labels or against human judgment.

Before using it to compare models: audit a blinded, stratified sample (including exact
matches), measure agreement with a human, and measure its false-acceptance rate on
shuffled labels.

## 9. Export check

`scripts/export_hf.py` read `experiments/v2/best_model.pth` (epoch 2, weights identical to
`commerce_gpt_v2.pth`) and wrote `release/v2/model.safetensors` (702 MB, weights only, no
optimizer state; SHA-256 `7c33980943b94a60e70c67c7e5211ff738d706f19dbac0209a85e05b0af0cceb`)
and `gpt_config.json` (`qkv_bias: true`, `context_length: 1024`).

- 163,037,184 parameters. The output head does **not** share storage with, and is not
  equal to, the token embedding: they were trained independently, and are saved as two
  tensors.
- Reloading the file gives bit-identical logits.
- `scripts/evaluate.py predict` with the exported weights, on a freshly rebuilt evaluation
  manifest, produced **5,000 of 5,000 predictions identical** to the notebook's
  (`docs/metrics/v2_export_vs_notebook.json`).
- The Gradio app loads the same folder on CPU (~1.1 s per title) and rejects empty and
  over-long titles.

Verified CPU predictions from the exported model (titles written for the demo, not from
the dataset):

| Title | Prediction |
|---|---|
| Handmade Sterling Silver Butterfly Earrings | Handmade Products > Jewelry > Earrings > Drop & Dangle |
| Personalized Wooden Cutting Board with Family Name | Handmade Products > Home & Kitchen > Home Décor > Signs & Plaques |
| Hand Knitted Wool Baby Blanket in Cream | Handmade Products > Baby > Nursery > Nursery Bedding |
| Custom Pet Portrait Watercolor Print 8x10 | Handmade Products > Home & Kitchen > Artwork > Prints |
| Leather Dog Collar with Engraved Brass Name Plate | Handmade Products > Pet Supplies > Dogs > Collars, Harnesses & Leashes |

The cutting board result shows a typical error: a personalised wooden item pulled toward
the common "Signs & Plaques" path rather than kitchen goods.

## 10. Lessons and next steps

1. **One change per run.** V3 should vary a single factor (e.g. V1 settings + masking
   only) so the effect can be measured.
2. **Score on a common loss.** Use response-only validation loss (section 6) for every run.
3. **Keep the test set clean.** Make decisions on validation; report test once.
4. **Fix the labels before the model.** Merge or drop store-section paths; decide how to
   treat general vs specific paths.
5. **Rare paths** need more data, class-balanced sampling or a hierarchical approach.
6. **Calibrate the judge** before relying on it.
7. **Move training into a script** with a config file so runs are reproducible without
   the notebook.
