"""Train the LightGBM fraud risk scorer on engineered features.

Usage:
    python -m pipelines.train_model --input data/processed/train_transactions.parquet
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import typer
from loguru import logger
from rich.console import Console
from rich.table import Table

from src.data.loader import load_transactions, save_parquet
from src.ml.explainer import build_shap_explainer, save_shap_explainer
from src.ml.features import (
    FEATURE_NAMES,
    engineer_features,
    split_features_target,
)
from src.ml.trainer import (
    TrainingConfig,
    compute_feature_importance,
    cross_validate_model,
    save_model,
    train_model,
)


app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    input_path: Path = typer.Option(Path("data/processed/train_transactions.parquet"), "--input"),
    graph_dir: Path = typer.Option(Path("data/processed"), "--graph-dir"),
    output_dir: Path = typer.Option(Path("data/models"), "--output-dir"),
    cv_splits: int = typer.Option(5, "--cv-splits"),
) -> None:
    logger.info("Loading training transactions from {}", input_path)
    train_df = load_transactions(input_path)
    logger.info("Loaded {} training transactions", len(train_df))

    logger.info("Engineering features (graph_dir={})", graph_dir)
    pipeline = engineer_features(train_df, train_df, graph_dir)
    X_train, y_train, _ = split_features_target(pipeline.train_features)

    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)

    logger.info("Training set: {} rows, {:.2%} fraud", len(X_train), float(y_train.mean()))

    config = TrainingConfig(cv_n_splits=cv_splits)

    logger.info("Running {}-fold time-series cross-validation", cv_splits)
    cv_scores = cross_validate_model(X_train, y_train, config)

    cv_summary = {
        "auc_mean": float(np.mean(cv_scores.auc)),
        "auc_std": float(np.std(cv_scores.auc)),
        "auc_pr_mean": float(np.mean(cv_scores.average_precision)),
        "auc_pr_std": float(np.std(cv_scores.average_precision)),
        "precision_mean": float(np.mean(cv_scores.precision)),
        "recall_mean": float(np.mean(cv_scores.recall)),
    }
    logger.success(
        "CV: AUC={:.4f}±{:.4f}, AUC-PR={:.4f}±{:.4f}",
        cv_summary["auc_mean"], cv_summary["auc_std"],
        cv_summary["auc_pr_mean"], cv_summary["auc_pr_std"],
    )

    logger.info("Training final model on full training set with holdout validation")
    val_size = max(50, int(len(X_train) * 0.1))
    X_fit = X_train.iloc[:-val_size]
    X_holdout = X_train.iloc[-val_size:]
    y_fit = y_train.iloc[:-val_size]
    y_holdout = y_train.iloc[-val_size:]

    model = train_model(X_fit, y_fit, X_holdout, y_holdout, config)
    logger.success("Final model trained, best_iteration={}", model.best_iteration_)

    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "model_version": "v0.1.0",
        "training_set_size": int(len(X_train)),
        "fraud_rate": float(y_train.mean()),
        "metrics": {
            "cv_auc_mean": cv_summary["auc_mean"],
            "cv_auc_std": cv_summary["auc_std"],
            "cv_auc_pr_mean": cv_summary["auc_pr_mean"],
            "cv_auc_pr_std": cv_summary["auc_pr_std"],
        },
    }
    paths = save_model(model, output_dir, FEATURE_NAMES, metadata)
    logger.success("Saved model to {}", paths["model"])

    importance = compute_feature_importance(model)
    importance.to_csv(output_dir / "feature_importance.csv", index=False)
    logger.success("Saved feature importance to feature_importance.csv")

    logger.info("Building SHAP explainer")
    explainer = build_shap_explainer(model, X_train)
    save_shap_explainer(explainer, output_dir / "shap_explainer.pkl")
    logger.success("Saved SHAP explainer")

    table = Table(title="Top 10 Most Important Features", show_lines=False)
    table.add_column("Feature", style="cyan")
    table.add_column("Importance", justify="right", style="green")
    for _, row in importance.head(10).iterrows():
        table.add_row(row["feature"], str(int(row["importance"])))
    console.print(table)


if __name__ == "__main__":
    app()