"""Upload the final model artifact and its model card to a Hugging Face model repo.

    hf auth login                       # once; stores your token locally
    python scripts/upload_model.py      # -> https://huggingface.co/dlhdwan/credit-card-fraud-detection-v2

Uploads ``reports/final/model.joblib`` with the run's metrics, report, config and
feature importance, plus ``deploy/hf_model/README.md`` as the model card. The token
comes from ``hf auth login``; this script never asks for one.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_FILES = ["model.joblib", "metrics.json", "report.md", "config.yaml", "feature_importance.csv", "pr_curve.png"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-id", default="dlhdwan/credit-card-fraud-detection-v2")
    parser.add_argument("--run-dir", default=str(ROOT / "reports" / "final"))
    parser.add_argument("--card", default=str(ROOT / "deploy" / "hf_model" / "README.md"))
    parser.add_argument("--private", action="store_true", help="create the repo as private")
    parser.add_argument("--dry-run", action="store_true", help="only list what would be uploaded")
    parser.add_argument("--card-only", action="store_true", help="upload only the model card (README.md)")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    run_files = [] if args.card_only else RUN_FILES
    missing = [f for f in run_files if not (run_dir / f).exists()]
    if missing:
        sys.exit(f"Missing {missing} in {run_dir}. Train first: python -m fraud.train --set output.dir=reports/final")

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        shutil.copy(args.card, stage / "README.md")
        for f in run_files:
            shutil.copy(run_dir / f, stage / f)
        files = sorted(p.name for p in stage.iterdir())
        print(f"{args.repo_id}: {files}")
        if args.dry_run:
            return

        from huggingface_hub import HfApi

        api = HfApi()
        try:
            user = api.whoami()["name"]
        except Exception:
            sys.exit("Not logged in to Hugging Face. Run `hf auth login` first.")
        print(f"logged in as {user}")
        api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
        info = api.upload_folder(repo_id=args.repo_id, repo_type="model", folder_path=stage,
                                 commit_message="Update model card" if args.card_only
                                 else "Upload v2 model (LightGBM + SMOTE) and model card")
        print(f"done: {info.commit_url}")
        print(f"model page: https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
