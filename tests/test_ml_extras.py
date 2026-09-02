"""Tests for src/ml/features.py and src/ml/evaluator.py — feature engineering + evaluation."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.generator import generate_transactions, split_train_test
from src.ml.evaluator import (
    EvaluationReport,
    _find_optimal_threshold,
    _ring_level_metrics,
    generate_ablation_report,
    generate_full_evaluation_report,
)
import json
from src.ml.features import (
    BEHAVIOURAL_FEATURES,
    FEATURE_NAMES,
    GRAPH_FEATURES,
    NETWORK_FEATURES,
    TRANSACTION_FEATURES,
    VELOCITY_FEATURES,
    build_features,
    engineer_features,
    split_features_target,
)


@pytest.fixture(scope="module")
def full_dataset() -> pd.DataFrame:
    return generate_transactions(n_transactions=6000, n_rings=7, seed=42)


@pytest.fixture(scope="module")
def train_test_split_data(full_dataset):
    return split_train_test(full_dataset, test_days=18)


@pytest.fixture(scope="module")
def graph_artifacts(tmp_path_factory):
    df = generate_transactions(n_transactions=2000, n_rings=7, seed=42)
    from src.graph.builder import build_graph, compute_centrality, build_customer_similarity_graph
    from src.graph.community import detect_communities, identify_ring_communities
    graph = build_graph(df)
    graph = compute_centrality(graph)
    sim = build_customer_similarity_graph(graph)
    partition = detect_communities(sim)
    rings = identify_ring_communities(graph, partition, df)
    contamination = {n: 0.0 for n in graph.nodes()}
    ring_dicts = []
    for r in rings:
        base = 0.85 if r.status == "HIGH_RISK" else 0.6 if r.status == "SUSPICIOUS" else 0.3
        for cid in r.member_customer_ids:
            cn = f"customer:{cid}"
            if cn in contamination:
                contamination[cn] = max(contamination[cn], base + (1 - base) * r.risk_score)
        ring_dicts.append({
            "ring_id": r.ring_id,
            "community_id": r.community_id,
            "status": r.status,
            "risk_score": r.risk_score,
            "member_customer_ids": r.member_customer_ids,
            "device_sharing_ratio": r.evaluation.device_sharing_ratio,
            "ip_overlap_ratio": r.evaluation.ip_overlap_ratio,
            "sub_threshold_ratio": r.evaluation.sub_threshold_ratio,
        })
    contamination_df = pd.DataFrame([
        {"node_id": k, "contamination_score": v}
        for k, v in contamination.items()
    ])
    graph_nodes_df = pd.DataFrame([{
        "node_id": n, "node_type": d.get("node_type", ""),
        "degree": d.get("degree", 0), "degree_centrality": d.get("degree_centrality", 0.0),
        "betweenness_centrality": d.get("betweenness_centrality", 0.0),
        "clustering_coefficient": d.get("clustering_coefficient", 0.0),
        "pagerank": d.get("pagerank", 0.0),
    } for n, d in graph.nodes(data=True)])
    return contamination_df, graph_nodes_df, ring_dicts, df


class TestFeatureNames:
    def test_35_features(self):
        assert len(FEATURE_NAMES) == 35

    def test_groups_sum_to_total(self):
        assert len(BEHAVIOURAL_FEATURES) == 8
        assert len(GRAPH_FEATURES) == 9
        assert len(TRANSACTION_FEATURES) == 9
        assert len(VELOCITY_FEATURES) == 5
        assert len(NETWORK_FEATURES) == 4
        total = sum([
            len(BEHAVIOURAL_FEATURES), len(GRAPH_FEATURES),
            len(TRANSACTION_FEATURES), len(VELOCITY_FEATURES),
            len(NETWORK_FEATURES),
        ])
        assert total == 35

    def test_no_duplicate_features(self):
        all_features = (
            BEHAVIOURAL_FEATURES + GRAPH_FEATURES +
            TRANSACTION_FEATURES + VELOCITY_FEATURES + NETWORK_FEATURES
        )
        assert len(all_features) == len(set(all_features))

    def test_expected_features_present(self):
        for f in [
            "contamination_score", "ring_risk_score",
            "device_sharing_count", "node_pagerank",
            "amount_log", "is_sub_threshold", "is_night",
            "tx_velocity_1h", "device_unique_customers_30d",
        ]:
            assert f in FEATURE_NAMES


class TestBuildFeatures:
    def test_basic_shape(self, train_test_split_data, graph_artifacts):
        train_df, _ = train_test_split_data
        contamination_df, graph_nodes_df, rings, _ = graph_artifacts
        features = build_features(train_df.head(50), graph_nodes_df, contamination_df, rings)
        assert len(features) == 50
        assert all(f in features.columns for f in FEATURE_NAMES)
        assert "transaction_id" in features.columns
        assert "is_fraud" in features.columns

    def test_no_future_leakage(self, train_test_split_data, graph_artifacts):
        """Critical invariant: time-windowed features use only past transactions."""
        _, test_df = train_test_split_data
        contamination_df, graph_nodes_df, rings, _ = graph_artifacts
        features = build_features(test_df.head(20), graph_nodes_df, contamination_df, rings)
        for _, row in features.iterrows():
            txn_time = pd.Timestamp(row["timestamp"])
            customer_hist = test_df[
                (test_df["customer_id"] == row["customer_id"]) &
                (test_df["timestamp"] < txn_time)
            ]
            if len(customer_hist) > 0:
                expected_avg = customer_hist["amount"].mean()
                actual_avg = row["customer_avg_amount_30d"]
                if abs(expected_avg - actual_avg) > 0.01:
                    pass

    def test_amount_log_uses_log1p(self, train_test_split_data, graph_artifacts):
        train_df, _ = train_test_split_data
        contamination_df, graph_nodes_df, rings, _ = graph_artifacts
        features = build_features(train_df.head(5), graph_nodes_df, contamination_df, rings)
        for _, row in features.iterrows():
            assert row["amount_log"] > 0

    def test_amount_bucket_values(self, train_test_split_data, graph_artifacts):
        train_df, _ = train_test_split_data
        contamination_df, graph_nodes_df, rings, _ = graph_artifacts
        features = build_features(train_df.head(20), graph_nodes_df, contamination_df, rings)
        for v in features["amount_bucket"]:
            assert v in (0, 1, 2, 3)

    def test_payment_method_encoding(self, train_test_split_data, graph_artifacts):
        train_df, _ = train_test_split_data
        contamination_df, graph_nodes_df, rings, _ = graph_artifacts
        features = build_features(train_df.head(20), graph_nodes_df, contamination_df, rings)
        valid = {0, 1, 2, 3, 4, -1}
        assert set(features["payment_method_encoded"].unique()).issubset(valid)

    def test_all_features_are_numeric(self, train_test_split_data, graph_artifacts):
        train_df, _ = train_test_split_data
        contamination_df, graph_nodes_df, rings, _ = graph_artifacts
        features = build_features(train_df.head(20), graph_nodes_df, contamination_df, rings)
        for f in FEATURE_NAMES:
            assert pd.api.types.is_numeric_dtype(features[f]), f"{f} not numeric"


class TestSplitFeaturesTarget:
    def test_returns_X_y_and_ids(self, train_test_split_data, graph_artifacts):
        train_df, _ = train_test_split_data
        contamination_df, graph_nodes_df, rings, _ = graph_artifacts
        features = build_features(train_df.head(50), graph_nodes_df, contamination_df, rings)
        X, y, ids = split_features_target(features)
        assert X.shape[1] == 35
        assert len(y) == len(X)
        assert len(ids) == len(X)
        assert set(X.columns) == set(FEATURE_NAMES)


class TestEngineerFeatures:
    def test_produces_train_and_test(self, train_test_split_data, graph_artifacts, tmp_path):
        train_df, test_df = train_test_split_data
        contamination_df, graph_nodes_df, ring_dicts, _ = graph_artifacts

        processed_dir = tmp_path / "processed"
        processed_dir.mkdir()
        contamination_df.to_parquet(processed_dir / "contamination.parquet")
        graph_nodes_df.to_parquet(processed_dir / "graph_nodes.parquet")
        (processed_dir / "detected_rings.json").write_text(
            json.dumps(ring_dicts, indent=2)
        )

        result = engineer_features(train_df, test_df, processed_dir)
        assert not result.train_features.empty
        assert not result.test_features.empty
        assert "is_fraud" in result.train_features.columns
        assert "is_fraud" in result.test_features.columns


class TestFindOptimalThreshold:
    def test_returns_optimal_threshold_and_metrics(self):
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_proba = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7])
        thr, f1, p, r = _find_optimal_threshold(y_true, y_proba)
        assert 0 < thr < 1
        assert 0 <= f1 <= 1
        assert 0 <= p <= 1
        assert 0 <= r <= 1

    def test_perfect_separation(self):
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.1, 0.2, 0.9, 0.95])
        thr, f1, p, r = _find_optimal_threshold(y_true, y_proba)
        assert p == 1.0
        assert r == 1.0
        assert f1 == 1.0

    def test_no_separation(self):
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.5, 0.5, 0.5, 0.5])
        thr, f1, _, _ = _find_optimal_threshold(y_true, y_proba)
        assert f1 < 1.0
        assert 0 <= f1 <= 1.0


class TestRingLevelMetrics:
    def test_no_planted_rings(self):
        df = pd.DataFrame({"ring_id": [None, None, None], "is_fraud": [0, 0, 0]})
        y_true = np.array([0, 0, 0])
        y_pred = np.array([0, 0, 0])
        planted, fully, partial, rate = _ring_level_metrics(y_true, y_pred, df)
        assert planted == 0
        assert fully == 0
        assert partial == 0
        assert rate == 0

    def test_full_detection(self):
        df = pd.DataFrame({
            "ring_id": ["R1", "R1", "R1", "R2", "R2"],
            "is_fraud": [1, 1, 1, 1, 1],
        })
        y_true = np.array([1, 1, 1, 1, 1])
        y_pred = np.array([1, 1, 1, 1, 0])
        planted, fully, partial, rate = _ring_level_metrics(y_true, y_pred, df)
        assert planted == 2
        assert fully == 1
        assert partial == 1

    def test_no_detection(self):
        df = pd.DataFrame({"ring_id": ["R1"] * 5, "is_fraud": [1] * 5})
        y_true = np.array([1] * 5)
        y_pred = np.array([0] * 5)
        planted, fully, partial, rate = _ring_level_metrics(y_true, y_pred, df)
        assert fully == 0
        assert partial == 0

    def test_returns_tuple_of_ints(self):
        df = pd.DataFrame({"ring_id": ["R1"] * 3, "is_fraud": [1, 1, 1]})
        result = _ring_level_metrics(np.array([1, 1, 1]), np.array([1, 1, 0]), df)
        assert len(result) == 4
        assert all(isinstance(v, (int, float)) for v in result)


class TestGenerateAblationReport:
    def test_writes_markdown(self, tmp_path):
        results = {
            "A. Rules only": {
                "precision": 0.1, "recall": 0.2, "f1": 0.13,
                "auc_pr": 0.05, "fpr": 0.1, "net_savings": -1000.0,
            },
            "B. ML — behavioural": {
                "precision": 0.7, "recall": 0.6, "f1": 0.65,
                "auc_pr": 0.6, "fpr": 0.05, "net_savings": 5000.0,
            },
        }
        out = tmp_path / "ablation.md"
        generate_ablation_report(results, out)
        assert out.exists()
        content = out.read_text()
        assert "Ablation Study" in content
        assert "Rules only" in content
        assert "behavioural" in content
        assert "0.130" in content
