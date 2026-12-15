"""Assemble the Gradio Space upload folder in build/space/.

    uv run python scripts/build_space.py

Copies hf/space/* plus the inference modules of ecommerce_gpt (model, tokenizer,
categorize) so the Space does not need the full project dependencies.
SOURCE_COMMIT records the Git commit the code came from; commit first so it is
a real, reviewable revision.
"""

import shutil
import subprocess
from pathlib import Path

MODULES = ["__init__.py", "activations.py", "attention.py", "categorize.py", "embeddings.py",
           "feed_forward.py", "gpt_model.py", "layer_norm.py", "tokenizer.py", "transformer_block.py"]


def main(out=Path("build/space")):
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree("hf/space", out)
    pkg = out / "ecommerce_gpt"
    pkg.mkdir()
    for name in MODULES:
        shutil.copy2(Path("src/ecommerce_gpt") / name, pkg / name)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "src/ecommerce_gpt", "hf/space"],
                           capture_output=True, text=True).stdout.strip()
    (out / "SOURCE_COMMIT").write_text(commit + (" (uncommitted changes present)" if dirty else "") + "\n")
    print(f"Built {out} from {commit}{' with uncommitted changes' if dirty else ''}")
    for p in sorted(out.rglob("*")):
        print("  ", p.relative_to(out))


if __name__ == "__main__":
    main()
