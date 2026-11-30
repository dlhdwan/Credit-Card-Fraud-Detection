"""Assemble the Hugging Face Space files and push them to the Space repo.

Alternative to the Streamlit Community Cloud demo (docs/deploy_demo.md): Hugging Face
now requires a PRO subscription to host Docker Spaces on free CPU hardware.

    hf auth login                         # once; stores your token locally
    python scripts/deploy_space.py        # -> https://huggingface.co/spaces/dlhdwan/credit-card-fraud-detection-demo

    python scripts/deploy_space.py --stage-dir build/space --dry-run   # assemble only, e.g. to `docker build` locally

The Space is a Docker Space built from this staging folder:

    README.md, Dockerfile, requirements.txt      (from deploy/hf_space/)
    app/app.py                                   (the Streamlit app)
    src/fraud/                                   (the package; features are computed by the training code)
    data/sample/fraud_demo_sample.csv            (the demo sample)

The model itself is not part of the Space: the app downloads it from the model repo
(see scripts/upload_model.py) at start-up. The token comes from ``hf auth login``;
this script never asks for one.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stage(dest: Path) -> list[str]:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for name in ("README.md", "Dockerfile", "requirements.txt"):
        shutil.copy(ROOT / "deploy" / "hf_space" / name, dest / name)
    (dest / "app").mkdir()
    shutil.copy(ROOT / "app" / "app.py", dest / "app" / "app.py")
    shutil.copytree(ROOT / "src" / "fraud", dest / "src" / "fraud",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    sample = ROOT / "data" / "sample" / "fraud_demo_sample.csv"
    (dest / "data" / "sample").mkdir(parents=True)
    shutil.copy(sample, dest / "data" / "sample" / sample.name)
    return sorted(str(p.relative_to(dest)).replace("\\", "/") for p in dest.rglob("*") if p.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--space-id", default="dlhdwan/credit-card-fraud-detection-demo")
    parser.add_argument("--stage-dir", default=None, help="keep the assembled files here (default: temp dir)")
    parser.add_argument("--dry-run", action="store_true", help="assemble the files but do not upload")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(args.stage_dir) if args.stage_dir else Path(tmp) / "space"
        files = stage(dest)
        print(f"staged {len(files)} files in {dest}:")
        for f in files:
            print("  ", f)
        if args.dry_run:
            return

        from huggingface_hub import HfApi

        api = HfApi()
        try:
            user = api.whoami()["name"]
        except Exception:
            sys.exit("Not logged in to Hugging Face. Run `hf auth login` first.")
        print(f"logged in as {user}")
        api.create_repo(args.space_id, repo_type="space", space_sdk="docker", exist_ok=True)
        info = api.upload_folder(
            repo_id=args.space_id, repo_type="space", folder_path=dest,
            # remove files from earlier deploys that no longer exist locally
            delete_patterns=["app/**", "src/**", "data/**"],
            commit_message="Deploy demo app",
        )
        print(f"done: {info.commit_url}")
        print(f"Space: https://huggingface.co/spaces/{args.space_id} (the first build takes a few minutes)")


if __name__ == "__main__":
    main()
