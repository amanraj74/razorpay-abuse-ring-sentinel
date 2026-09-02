"""Copy trained model artifacts from a Kaggle output directory to the repo.

Usage:
    python -m scripts.copy_kaggle_artifacts --src ./kaggle_results --dst .

The Kaggle training script (kaggle_train.py) bundles all artifacts into a
single zip. After unzipping into ./kaggle_results/, run this to copy
each artifact to its proper place in the repo.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def copy_artifacts(src: Path, dst: Path) -> None:
    src = src.resolve()
    dst = dst.resolve()
    if not src.exists():
        raise SystemExit(f"Source directory not found: {src}")

    plan = [
        ("docs/metrics_report.md", "docs/metrics_report.md"),
        ("docs/ablation.md", "docs/ablation.md"),
        ("docs/bias_audit.md", "docs/bias_audit.md"),
        ("docs/drift_report.md", "docs/drift_report.md"),
        ("data/models/lgbm_risk_scorer.pkl", "data/models/lgbm_risk_scorer.pkl"),
        ("data/models/shap_explainer.pkl", "data/models/shap_explainer.pkl"),
        ("data/models/model_metadata.json", "data/models/model_metadata.json"),
        ("data/models/feature_importance.csv", "data/models/feature_importance.csv"),
        ("data/models/drift_report.csv", "data/models/drift_report.csv"),
        ("data/processed/detected_rings.json", "data/processed/detected_rings.json"),
        ("data/processed/per_ring_detection.json", "data/processed/per_ring_detection.json"),
        ("data/processed/contamination.parquet", "data/processed/contamination.parquet"),
        ("data/processed/graph_nodes.parquet", "data/processed/graph_nodes.parquet"),
        ("data/processed/train_transactions.parquet", "data/processed/train_transactions.parquet"),
        ("data/test_set/test_transactions.parquet", "data/test_set/test_transactions.parquet"),
        ("data/raw/transactions.csv", "data/raw/transactions.csv"),
    ]

    missing = []
    for src_rel, dst_rel in plan:
        src_path = src / src_rel
        dst_path = dst / dst_rel
        if not src_path.exists():
            missing.append(src_rel)
            continue
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)
        size_kb = src_path.stat().st_size / 1024
        print(f"  copied: {src_rel:55s} ({size_kb:.0f} KB)")

    if missing:
        print(f"\n[WARNING] {len(missing)} files not found in source:")
        for m in missing:
            print(f"   - {m}")
    print(f"\nDone. {len(plan) - len(missing)}/{len(plan)} artifacts copied to repo.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy Kaggle artifacts to repo")
    parser.add_argument("--src", default="./kaggle_results", help="Source directory (unzipped Kaggle output)")
    parser.add_argument("--dst", default=".", help="Destination repo root")
    args = parser.parse_args()
    copy_artifacts(Path(args.src), Path(args.dst))


if __name__ == "__main__":
    main()
