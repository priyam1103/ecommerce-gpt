"""Copy each run's notebook outputs into results/<run>/ and record their hashes.

    uv run python scripts/collect_artifacts.py

V1 has no CSV logs on disk; its step and epoch history is stored inside its
checkpoint, so it is extracted from there. Source files are only read.
Everything under results/ holds product titles or large logs and is git-ignored.
"""

import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import torch

NB = Path("notebooks")
RUNS = {
    "v1": {
        "checkpoint": NB / "commerce_gpt_v1.pth",
        "copy": {NB / "commerce_gpt_v1_predictions_5000.csv": "predictions_5000.csv"},
    },
    "v2": {
        "checkpoint": NB / "commerce_gpt_v2.pth",
        "copy": {
            NB / "experiments/v2/training_steps.csv": "training_steps.csv",
            NB / "experiments/v2/training_epochs.csv": "training_epochs.csv",
            NB / "commerce_gpt_v2_predictions_5000.csv": "predictions_5000.csv",
            NB / "commerce_gpt_v2_llama3_judgments.jsonl": "llama3_judgments.jsonl",
        },
        "extra_checkpoints": [NB / "experiments/v2/epoch_1.pth", NB / "experiments/v2/epoch_2.pth",
                              NB / "experiments/v2/best_model.pth"],
    },
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest = {}
    for run, spec in RUNS.items():
        out = Path("results") / run
        out.mkdir(parents=True, exist_ok=True)
        entry = {"files": {}, "checkpoints": {}}
        for src, name in spec["copy"].items():
            shutil.copy2(src, out / name)
            entry["files"][name] = {"source": str(src), "sha256": sha256(out / name)}
        ckpt = torch.load(spec["checkpoint"], map_location="cpu", weights_only=True, mmap=True)
        if run == "v1":
            pd.DataFrame(ckpt["history"]["steps"]).to_csv(out / "training_steps.csv", index=False)
            pd.DataFrame(ckpt["history"]["epochs"]).to_csv(out / "training_epochs.csv", index=False)
            for name in ("training_steps.csv", "training_epochs.csv"):
                entry["files"][name] = {"source": f"{spec['checkpoint']}['history']",
                                        "sha256": sha256(out / name)}
        for path in [spec["checkpoint"], *spec.get("extra_checkpoints", [])]:
            entry["checkpoints"][str(path)] = sha256(path)
        manifest[run] = entry
    Path("results/MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
