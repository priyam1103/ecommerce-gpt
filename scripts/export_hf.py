"""Export a training checkpoint to a weights-only release folder.

    uv run python scripts/export_hf.py --checkpoint notebooks/experiments/v2/best_model.pth --out release/v2

Writes model.safetensors (weights only, no optimizer state) and gpt_config.json,
then reloads the file into a fresh model and checks the logits match exactly.
The checkpoint itself is only read, never modified.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_model, save_model

from ecommerce_gpt.gpt_model import GPTModel


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="release/v2")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = ckpt["config"]
    model = GPTModel(config)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    tied = model.out_head.weight.data_ptr() == model.embeddings.tok_emb.weight.data_ptr()
    equal = torch.equal(model.out_head.weight, model.embeddings.tok_emb.weight)
    n_params = sum(p.numel() for p in model.parameters())

    (out / "gpt_config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_model(model, str(out / "model.safetensors"))

    restored = GPTModel(config).eval()
    load_model(restored, str(out / "model.safetensors"), strict=True)
    x = torch.tensor([[42, 123, 456, 50256]])
    with torch.inference_mode():
        torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)

    info = {
        "source_checkpoint": args.checkpoint,
        "source_sha256": sha256(args.checkpoint),
        "source_epoch": ckpt.get("epoch"),
        "source_global_step": ckpt.get("global_step"),
        "source_val_loss": ckpt.get("val_loss"),
        "parameters": n_params,
        "output_head_shares_storage_with_token_embedding": tied,
        "output_head_equals_token_embedding": equal,
        "config": config,
        "model_safetensors_sha256": sha256(out / "model.safetensors"),
        "logits_match_after_reload": True,
    }
    (out / "export_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
