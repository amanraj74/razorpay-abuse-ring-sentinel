"""Tests for the node contamination scorer."""

from __future__ import annotations

import networkx as nx
import pytest

from src.graph.scorer import (
    DECAY_FACTOR,
    NodeContaminationScorer,
)


@pytest.fixture
def small_ring_graph() -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from([
        "customer:A", "customer:B", "customer:C",
        "device:DEV-X", "ip_subnet:10.0.0.0/24",
    ])
    graph.add_edges_from([
        ("customer:A", "device:DEV-X"),
        ("customer:B", "device:DEV-X"),
        ("customer:C", "device:DEV-X"),
        ("customer:A", "ip_subnet:10.0.0.0/24"),
        ("customer:B", "ip_subnet:10.0.0.0/24"),
        ("customer:C", "ip_subnet:10.0.0.0/24"),
    ])
    return graph


def test_score_all_nodes_assigns_high_to_ring_members(small_ring_graph) -> None:
    scorer = NodeContaminationScorer()
    contamination = scorer.score_all_nodes(
        small_ring_graph,
        ring_members={"R001": ["customer:A", "customer:B", "customer:C"]},
        ring_status={"R001": "HIGH_RISK"},
        ring_risk_scores={"R001": 1.0},
    )

    for node in ["customer:A", "customer:B", "customer:C"]:
        assert contamination.get(node) >= 0.8


def test_score_all_nodes_propagates_with_decay(small_ring_graph) -> None:
    scorer = NodeContaminationScorer()
    contamination = scorer.score_all_nodes(
        small_ring_graph,
        ring_members={"R001": ["customer:A"]},
        ring_status={"R001": "HIGH_RISK"},
        ring_risk_scores={"R001": 1.0},
    )

    a_score = contamination.get("customer:A")
    neighbour_score = max(
        contamination.get(n) for n in small_ring_graph.neighbors("customer:A")
    )
    assert abs(neighbour_score - a_score * DECAY_FACTOR) < 1e-6


def test_lower_status_yields_lower_contamination(small_ring_graph) -> None:
    scorer = NodeContaminationScorer()
    high = scorer.score_all_nodes(
        small_ring_graph,
        ring_members={"R001": ["customer:A"]},
        ring_status={"R001": "HIGH_RISK"},
        ring_risk_scores={"R001": 1.0},
    )
    watch = scorer.score_all_nodes(
        small_ring_graph,
        ring_members={"R002": ["customer:A"]},
        ring_status={"R002": "WATCH"},
        ring_risk_scores={"R002": 1.0},
    )
    assert high.get("customer:A") > watch.get("customer:A")


def test_transaction_network_risk_returns_max(small_ring_graph) -> None:
    scorer = NodeContaminationScorer()
    contamination = scorer.score_all_nodes(
        small_ring_graph,
        ring_members={"R001": ["customer:A"]},
        ring_status={"R001": "HIGH_RISK"},
        ring_risk_scores={"R001": 1.0},
    )
    risk = scorer.get_transaction_network_risk(
        small_ring_graph,
        contamination,
        ["customer:A", "customer:Z", "device:DEV-X"],
    )
    assert 0.0 <= risk <= 1.0
    assert risk == contamination.get("customer:A")


def test_transaction_network_risk_handles_missing_nodes(small_ring_graph) -> None:
    scorer = NodeContaminationScorer()
    contamination = scorer.score_all_nodes(
        small_ring_graph,
        ring_members={"R001": ["customer:A"]},
        ring_status={"R001": "HIGH_RISK"},
        ring_risk_scores={"R001": 1.0},
    )
    risk = scorer.get_transaction_network_risk(
        small_ring_graph,
        contamination,
        ["customer:UNKNOWN", "device:DEV-UNKNOWN"],
    )
    assert risk == 0.0