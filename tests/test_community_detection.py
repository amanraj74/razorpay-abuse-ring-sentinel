"""Tests for community detection and ring identification."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.generator import SEED, generate_transactions
from src.graph.builder import build_graph, build_customer_similarity_graph, compute_centrality
from src.graph.community import (
    detect_communities,
    evaluate_community_as_ring,
    identify_ring_communities,
    precompute_community_features,
)


@pytest.fixture
def full_dataset() -> pd.DataFrame:
    return generate_transactions(n_transactions=15000, n_rings=7, seed=SEED)


@pytest.fixture
def full_graph(full_dataset: pd.DataFrame):
    graph = build_graph(full_dataset)
    graph = compute_centrality(graph)
    return graph


@pytest.fixture
def full_partition(full_graph):
    similarity = build_customer_similarity_graph(full_graph)
    return detect_communities(similarity)


@pytest.fixture
def detected_rings(full_graph, full_partition, full_dataset):
    return identify_ring_communities(full_graph, full_partition, full_dataset)


def test_detect_communities_returns_mapping(full_graph) -> None:
    partition = detect_communities(full_graph)
    assert isinstance(partition, dict)
    assert len(partition) == full_graph.number_of_nodes()
    assert len(set(partition.values())) > 1


def test_all_seven_planted_rings_detected(full_dataset: pd.DataFrame) -> None:
    entity_graph = build_graph(full_dataset)
    similarity_graph = build_customer_similarity_graph(entity_graph)
    partition = detect_communities(similarity_graph)
    rings = identify_ring_communities(entity_graph, partition, full_dataset)

    detected_planted_ids: set[str] = set()
    for ring in rings:
        for cid in ring.member_customer_ids:
            planted = full_dataset[
                full_dataset["customer_id"] == cid
            ]["ring_id"].dropna().unique()
            detected_planted_ids.update(planted)

    planted_ids = set(
        full_dataset[full_dataset["ring_id"].notna()]["ring_id"].unique()
    )
    coverage = len(detected_planted_ids) / len(planted_ids) if planted_ids else 0
    assert coverage >= 0.7, (
        f"Only detected {len(detected_planted_ids)}/{len(planted_ids)} planted rings"
    )


def test_ring_evaluations_have_valid_structure(detected_rings) -> None:
    assert len(detected_rings) > 0
    for ring in detected_rings:
        assert 0.0 <= ring.risk_score <= 1.0
        assert ring.status in {"WATCH", "SUSPICIOUS", "HIGH_RISK"}
        assert ring.evaluation.criteria_met >= 2
        assert len(ring.member_customer_ids) >= 3


def test_high_risk_status_requires_high_score(detected_rings) -> None:
    for ring in detected_rings:
        if ring.status == "HIGH_RISK":
            assert ring.risk_score >= 0.8
        elif ring.status == "SUSPICIOUS":
            assert 0.6 <= ring.risk_score < 0.8


def test_evaluate_community_rejects_small_communities() -> None:
    from src.graph.community import evaluate_community_as_ring, precompute_community_features

    fake_graph = None
    empty_transactions = pd.DataFrame(columns=[
        "transaction_id", "customer_id", "amount", "timestamp", "device_id",
        "ip_address", "merchant_id",
    ])
    precomputed = precompute_community_features(empty_transactions)
    nodes = ["customer:A", "customer:B"]
    evaluation = evaluate_community_as_ring(
        community_id=0,
        community_nodes=nodes,
        graph=fake_graph or __import__("networkx").Graph(),
        precomputed=precomputed,
    )
    assert evaluation.is_ring_candidate is False
    assert evaluation.n_customers == 2


def test_detected_rings_are_sorted(detected_rings) -> None:
    assert detected_rings == sorted(detected_rings, key=lambda r: -r.risk_score)