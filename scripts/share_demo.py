"""Run the Gradio demo on this computer with a temporary public share link.

    uv run --group demo python scripts/share_demo.py              # V2
    uv run --group demo python scripts/share_demo.py --version v1

Loads weights from release/<version>/. Gradio prints a https://....gradio.live link
that anyone can open while this process runs (the link expires after about a week).
Stop it with Ctrl+C.
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--version", default="v2", choices=["v1", "v2"])
args = parser.parse_args()

os.environ["MODEL_DIR"] = str(Path("release") / args.version)
sys.argv = [sys.argv[0]]

spec = importlib.util.spec_from_file_location("app", "hf/space/app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)

print(f"Serving {args.version} from {os.environ['MODEL_DIR']}")
app.demo.launch(share=True)
