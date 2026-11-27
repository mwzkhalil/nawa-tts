"""Upload the prepared model folder and Gradio Space to a Hugging Face organisation.

python scripts/upload_hf.py --org mahwizzzz --model exports/hf_Nawa-TTS --space exports/hf_space_Nawa-TTS
Requires a token with repo.write on the organisation (`hf auth login`).
"""

from __future__ import annotations

import argparse

from huggingface_hub import HfApi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--org", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--space", required=True)
    ap.add_argument("--name", default="Nawa-TTS")
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()
    api = HfApi()
    model_id, space_id = f"{a.org}/{a.name}", f"{a.org}/{a.name}-demo"
    api.create_repo(model_id, repo_type="model", private=a.private, exist_ok=True)
    api.upload_folder(repo_id=model_id, repo_type="model", folder_path=a.model, commit_message="init",
                      ignore_patterns=["__pycache__/*", "*.pyc"])
    api.create_repo(space_id, repo_type="space", space_sdk="gradio", private=a.private, exist_ok=True)
    api.upload_folder(repo_id=space_id, repo_type="space", folder_path=a.space, commit_message="init",
                      ignore_patterns=["__pycache__/*", "*.pyc"])
    print("model:", f"https://huggingface.co/{model_id}")
    print("space:", f"https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    main()
