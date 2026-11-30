"""Upload the model bundle + model card (and optionally the static web-app Space) to Hugging Face.

Log in once with your own token (the script never asks for or stores it):

    pip install huggingface_hub
    hf auth login                     # huggingface-cli login on older versions
    python scripts/upload_to_hf.py --user <your-hf-username>            # model repo
    python scripts/upload_to_hf.py --user <your-hf-username> --space    # + web-app Space

Only the trained weights, the model card, and the web-app files are uploaded.
The Kaggle recipes and the Gemini embedding cache are *not* redistributed.

The Space is a free *static* Space (web/: index.html + model.json +
examples.json): the TF-IDF model runs in the browser, and the held-out tab shows
precomputed predictions of all three models.  Hugging Face now requires a PRO
plan for Gradio Spaces, so the Gradio app (app/) is for local use only.
Rebuild the web files first with `python scripts/export_web_model.py`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--user", required=True)
    parser.add_argument("--model-repo", default="comp345-cuisine-linear-probes")
    parser.add_argument("--space", action="store_true", help="also create/update the Gradio Space")
    args = parser.parse_args()
    api = HfApi()
    model_id = f"{args.user}/{args.model_repo}"
    api.create_repo(model_id, repo_type="model", exist_ok=True)
    api.upload_file(path_or_fileobj=ROOT / "models" / "cuisine_linear_probes.npz",
                    path_in_repo="cuisine_linear_probes.npz", repo_id=model_id)
    api.upload_file(path_or_fileobj=ROOT / "models" / "README.md", path_in_repo="README.md", repo_id=model_id)
    api.upload_file(path_or_fileobj=ROOT / "src" / "comp345" / "inference.py", path_in_repo="inference.py",
                    repo_id=model_id)
    print(f"model: https://huggingface.co/{model_id}")

    if args.space:
        space_id = f"{args.user}/whats-cooking-cuisine"
        api.create_repo(space_id, repo_type="space", space_sdk="static", exist_ok=True)
        web = ROOT / "web"
        with tempfile.TemporaryDirectory() as tmp:
            stage = Path(tmp)
            for name in ("index.html", "model.json", "examples.json"):
                shutil.copy(web / name, stage / name)
            shutil.copy(web / "SPACE_README.md", stage / "README.md")
            api.upload_folder(folder_path=stage, repo_id=space_id, repo_type="space")
        print(f"space: https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
