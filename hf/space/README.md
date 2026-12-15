---
title: CommerceGPT
emoji: 🏷️
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# CommerceGPT demo

Predicts a handmade product's category path (up to four levels) from its title.

- Model: `MODEL_REPO` at the commit in `MODEL_REVISION` (set as Space variables)
- Code: the `ecommerce_gpt` folder in this Space is copied from the GitHub repository at the commit in `SOURCE_COMMIT`
- Runs on CPU; greedy decoding, at most 60 new tokens, stops at the end-of-text token

Space variables: `MODEL_REPO=priyam-ai1103/commerce-gpt-handmade`, `MODEL_REVISION` (pinned model
commit), `MODEL_VERSION=v2`. While the model repository is private, add a **read-only** token as
the Space secret `HF_TOKEN`.
