"""Category prediction with a fine-tuned model.

The prompt below is byte-for-byte the one used in fine-tuning, including the
space before "Categorize product" and the trailing newline after "### Output:".
Changing any whitespace changes the token IDs and lowers accuracy.

Decoding is greedy: at each step take the highest-scoring token, stop at the
end-of-text token (ID 50256) or after max_new_tokens.
"""

import json
from pathlib import Path

import torch

from ecommerce_gpt.gpt_model import GPTModel
from ecommerce_gpt.tokenizer import get_tokenizer, text_to_token_ids

EOS_ID = 50256
PROMPT_CONTEXT = 256      # longest sequence used in fine-tuning
MAX_NEW_TOKENS = 60

INSTRUCTION = "Below is an instruction that describes a task.\n\n### Instruction:\n Categorize product"


def format_prompt(title):
    """Product title -> the exact prompt the model was fine-tuned on."""
    return INSTRUCTION + f"\n\n### Input:\n{title}" + "\n\n### Output:\n"


@torch.no_grad()
def generate_until_eos(model, idx, max_new_tokens, context_size, eos_id=EOS_ID):
    """Greedy decoding for a single sequence; stops before appending eos_id."""
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        logits = model(idx_cond)[:, -1, :]
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        if idx_next.item() == eos_id:
            break
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


@torch.no_grad()
def predict_category(model, title, tokenizer, device, max_new_tokens=MAX_NEW_TOKENS,
                     context_size=PROMPT_CONTEXT):
    """Product title -> predicted category path (string, whitespace-stripped)."""
    model.eval()
    input_ids = text_to_token_ids(format_prompt(title), tokenizer).to(device)
    if input_ids.shape[1] > context_size:
        raise ValueError(
            f"Prompt is {input_ids.shape[1]} tokens; the limit is {context_size}. "
            "Shorten the title."
        )
    token_ids = generate_until_eos(model, input_ids, max_new_tokens, context_size)
    generated = token_ids[0, input_ids.shape[1]:]
    return tokenizer.decode(generated.tolist()).strip()


def load_from_checkpoint(path, device="cpu"):
    """Training checkpoint (.pth with model_state_dict + config) -> (model, config)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    config = ckpt["config"]
    model = GPTModel(config)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model.to(device).eval(), config


def load_from_release(directory, device="cpu"):
    """Release folder (gpt_config.json + model.safetensors) -> (model, config)."""
    from safetensors.torch import load_model

    directory = Path(directory)
    config = json.loads((directory / "gpt_config.json").read_text())
    model = GPTModel(config)
    load_model(model, str(directory / "model.safetensors"), strict=True)
    return model.to(device).eval(), config


def load_model(source, device="cpu"):
    """A release folder or a .pth checkpoint -> (model, config)."""
    source = Path(source)
    if source.is_dir():
        return load_from_release(source, device)
    return load_from_checkpoint(source, device)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("usage: python -m ecommerce_gpt.categorize <release-dir-or-.pth> <title> [...]")
        raise SystemExit(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(sys.argv[1], device)
    tokenizer = get_tokenizer()
    for title in sys.argv[2:]:
        print(f"{title}\n  -> {predict_category(model, title, tokenizer, device)}")
