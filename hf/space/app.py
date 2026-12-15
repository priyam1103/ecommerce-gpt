"""CommerceGPT demo: product title -> category path.

Weights come from the Hugging Face model repo at a pinned revision, or from a
local folder when MODEL_DIR is set (for testing before upload).

Environment variables:
    MODEL_REPO      e.g. "your-username/commerce-gpt-handmade"
    MODEL_REVISION  commit hash of the model repo to load (pin it)
    MODEL_VERSION   folder inside the model repo: "v2" (default) or "v1"
    HF_TOKEN        read-only token, only needed while the model repo is private
    MODEL_DIR       local folder with gpt_config.json + model.safetensors (overrides the above)
"""

import os
from pathlib import Path

import gradio as gr
import torch

from ecommerce_gpt.categorize import load_from_release, predict_category
from ecommerce_gpt.tokenizer import get_tokenizer

FILES = ("gpt_config.json", "model.safetensors")


def model_folder():
    if os.environ.get("MODEL_DIR"):
        return Path(os.environ["MODEL_DIR"])
    from huggingface_hub import hf_hub_download

    repo = os.environ["MODEL_REPO"]
    revision = os.environ.get("MODEL_REVISION")
    version = os.environ.get("MODEL_VERSION", "v2")
    paths = [hf_hub_download(repo, f"{version}/{f}", revision=revision,
                             token=os.environ.get("HF_TOKEN"))
             for f in FILES]
    return Path(paths[0]).parent


torch.set_grad_enabled(False)
DEVICE = torch.device("cpu")
MODEL, CONFIG = load_from_release(model_folder(), DEVICE)
TOKENIZER = get_tokenizer()


def categorize(title):
    title = (title or "").strip()
    if not title:
        return "Enter a product title."
    try:
        with torch.inference_mode():
            return predict_category(MODEL, title, TOKENIZER, DEVICE)
    except ValueError:
        return "This title is too long for the model (about 220 tokens maximum). Shorten it and try again."


EXAMPLES = [
    "Handmade Sterling Silver Butterfly Earrings",
    "Personalized Wooden Cutting Board with Family Name",
    "Hand Knitted Wool Baby Blanket in Cream",
    "Custom Pet Portrait Watercolor Print 8x10",
    "Leather Dog Collar with Engraved Brass Name Plate",
]

with gr.Blocks(title="CommerceGPT") as demo:
    gr.Markdown(
        "# CommerceGPT\n"
        "A GPT-2-sized model built from scratch and fine-tuned to map a **handmade product "
        "title** to a category path, up to four levels deep.\n\n"
        "It only knows the Amazon Handmade category tree it was trained on. Titles from "
        "other domains, other languages or without a product description will still get "
        "a handmade category, which may be wrong.")
    title = gr.Textbox(label="Product title", placeholder="e.g. Handmade ceramic coffee mug", lines=1)
    button = gr.Button("Predict category", variant="primary")
    output = gr.Textbox(label="Predicted category path")
    gr.Examples(EXAMPLES, inputs=title)
    button.click(categorize, inputs=title, outputs=output)
    title.submit(categorize, inputs=title, outputs=output)

if __name__ == "__main__":
    demo.launch()
