"""Run full evaluation on the held-out test set, generate ablation report.

Usage:
    python -m pipelines.run_evaluation --model data/models/lgbm_risk_scorer.pkl \
        --test-dir data/test_set/ --output docs/metrics_report.md
    python -m pipelines.run_evaluation --ablation --output docs/ablation.md
"""

from __future__ import annotations

import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import typer
from loguru import logger
from rich.console import Console
from rich.table import Table

from src.data.loader import load_transactions
from src.ml.evaluator import (
    EvaluationReport,
    generate_ablation_report,
    generate_full_evaluation_report,
)
from src.ml.features import (
    FEATURE_NAMES,
    engineer_features,
    split_features_target,
)
from src.ml.heuristics_baseline import evaluate_rules_only
from src.ml.trainer import TrainingConfig, cross_validate_model


app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    model_path: Path = typer.Option(
        Path("data/models/lgbm_risk_scorer.pkl"), "--model",
    ),
    test_dir: Path = typer.Option(Path("data/test_set"), "--test-dir"),
    graph_dir: Path = typer.Option(Path("data/processed"), "--graph-dir"),
    output: Path = typer.Option(Path("docs/metrics_report.md"), "--output"),
    ablation: bool = typer.Option(False, "--ablation", help="Run ablation study instead"),
) -> None:
    if ablation:
        logger.info("Running ablation study across 5 model variants")
        results = run_ablation_study(graph_dir)
        generate_ablation_report(results, output)
        logger.success("Wrote ablation report to {}", output)
        _print_ablation_table(results)
        return

    logger.info("Loading test transactions from {}", test_dir / "test_transactions.parquet")
    test_df = load_transactions(test_dir / "test_transactions.parquet")
    logger.info("Loaded {} test transactions", len(test_df))

    logger.info("Engineering test features")
    placeholder_train = test_df.head(100)
    pipeline = engineer_features(placeholder_train, test_df, graph_dir)
    X_test, y_test, _ = split_features_target(pipeline.test_features)
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    logger.info("Loading model from {}", model_path)
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    logger.info("Generating full evaluation report")
    report = generate_full_evaluation_report(
        model=model,
        X_test=X_test,
        y_test=y_test,
        test_df=test_df.reset_index(drop=True),
        output_path=output,
    )
    _print_report_table(report)


def _print_report_table(report: EvaluationReport) -> None:
    table = Table(title="Evaluation Results", show_lines=False)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")

    rows = [
        ("AUC-ROC", f"{report.auc_roc:.4f}"),
        ("AUC-PR", f"{report.auc_pr:.4f}"),
        ("Optimal threshold", f"{report.optimal_threshold:.3f}"),
        ("Precision @ optimal F1", f"{report.precision:.4f}"),
        ("Recall @ optimal F1", f"{report.recall:.4f}"),
        ("F1", f"{report.f1:.4f}"),
        ("FP cost", f"₹{report.fp_cost_inr:,.0f}"),
        ("FN cost", f"₹{report.fn_cost_inr:,.0f}"),
        ("Fraud prevented", f"₹{report.fraud_prevented_inr:,.0f}"),
        ("Net savings", f"₹{report.net_savings_inr:,.0f}"),
        ("Ring detection rate", f"{report.rings_fully_detected}/{report.total_planted_rings} = {report.ring_detection_rate:.1%}"),
    ]
    for label, value in rows:
        table.add_row(label, value)
    console.print(table)


def _print_ablation_table(results: dict[str, dict[str, float]]) -> None:
    table = Table(title="Ablation Study", show_lines=False)
    table.add_column("Variant", style="cyan")
    table.add_column("F1", justify="right", style="green")
    table.add_column("AUC-PR", justify="right", style="green")
    table.add_column("Net Savings", justify="right", style="yellow")
    for name, metrics in results.items():
        table.add_row(
            name,
            f"{metrics.get('f1', 0):.3f}",
            f"{metrics.get('auc_pr', 0):.3f}",
            f"₹{metrics.get('net_savings', 0):,.0f}",
        )
    console.print(table)


def run_ablation_study(graph_dir: Path) -> dict[str, dict[str, float]]:
    """Run all 5 ablation variants. Returns metrics dict per variant."""
    train_df = pd.read_parquet(graph_dir.parent / "train_transactions.parquet")
    test_df = pd.read_parquet(graph_dir.parent.parent / "test_set" / "test_transactions.parquet")

    placeholder_train = train_df.head(100)
    pipeline_train = engineer_features(placeholder_train, train_df, graph_dir)
    pipeline_test = engineer_features(placeholder_train, test_df, graph_dir)

    X_train, y_train, _ = split_features_target(pipeline_train.train_features)
    X_test, y_test, _ = split_features_target(pipeline_test.test_features)
    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    config = TrainingConfig(cv_n_splits=3)

    last_hour = train_df["timestamp"].max() - pd.Timedelta(hours=1)
    recent_1h = train_df[train_df["timestamp"] >= last_hour]
    device_velocity_lookup = recent_1h.groupby("device_id").size().to_dict()

    results: dict[str, dict[str, float]] = {}

    logger.info("[A] Running rules-only baseline")
    results["A. Rules only"] = evaluate_rules_only(
        test_df.reset_index(drop=True),
        y_test.to_numpy(),
        device_velocity_lookup,
    )

    logger.info("[B] Running behavioural-only ML")
    behavioural_cols = [f for f in FEATURE_NAMES if f in {
        "customer_tx_count_7d", "customer_tx_count_30d", "customer_avg_amount_30d",
        "customer_amount_zscore", "customer_failed_ratio_30d", "customer_unique_devices_30d",
        "customer_unique_ips_30d", "customer_hour_anomaly",
        "amount_velocity_1h", "tx_velocity_1h", "amount_velocity_24h", "tx_velocity_24h",
        "sub_threshold_ratio_30d",
        "device_tx_count_1h", "device_unique_customers_30d", "ip_subnet_tx_count_1h", "is_new_device",
    }]
    model_b = _train_simple(X_train[behavioural_cols], y_train, X_test[behavioural_cols], y_test, config)
    results["B. ML — behavioural only"] = _evaluate_model(model_b, X_test[behavioural_cols], y_test, test_df)

    logger.info("[C] Running graph-only ML")
    graph_cols = [f for f in FEATURE_NAMES if f in {
        "node_degree", "node_betweenness_centrality", "node_clustering_coefficient",
        "node_pagerank", "ring_risk_score", "ring_size", "device_sharing_count",
        "ip_subnet_sharing_count", "contamination_score",
    }]
    model_c = _train_simple(X_train[graph_cols], y_train, X_test[graph_cols], y_test, config)
    results["C. ML — graph only"] = _evaluate_model(model_c, X_test[graph_cols], y_test, test_df)

    logger.info("[D] Running full ML model (ours)")
    val_size = max(50, int(len(X_train) * 0.1))
    model_d = _train_simple(
        X_train[FEATURE_NAMES].iloc[:-val_size], y_train.iloc[:-val_size],
        X_train[FEATURE_NAMES].iloc[-val_size:], y_train.iloc[-val_size:],
        config,
    )
    results["D. ML — full (ours)"] = _evaluate_model(model_d, X_test[FEATURE_NAMES], y_test, test_df)

    return results


def _train_simple(X_train, y_train, X_val, y_val, config):
    from src.ml.trainer import train_model
    return train_model(X_train, y_train, X_val, y_val, config)


def _evaluate_model(model, X_test, y_test, test_df):
    from src.ml.evaluator import generate_full_evaluation_report
    from io import StringIO

    tmp_output = StringIO()
    report = generate_full_evaluation_report(
        model=model,
        X_test=X_test,
        y_test=y_test,
        test_df=test_df.reset_index(drop=True),
        output_path=Path(tmp_output),
    )
    return {
        "auc_roc": report.auc_roc,
        "auc_pr": report.auc_pr,
        "precision": report.precision,
        "recall": report.recall,
        "f1": report.f1,
        "fpr": report.false_positive_rate,
        "net_savings": report.net_savings_inr,
    }


if __name__ == "__main__":
    app()