"""Tests for the entity graph builder."""

from __future__ import annotations

import pandas as pd
import pytest

from src.graph.builder import (
    NODE_TYPES,
    build_graph,
    compute_centrality,
    compute_stats,
    edges_to_dataframe,
    nodes_to_dataframe,
)


def test_build_graph_returns_networkx_graph(sample_transactions: pd.DataFrame) -> None:
    import networkx as nx

    graph = build_graph(sample_transactions)
    assert isinstance(graph, nx.Graph)
    assert graph.number_of_nodes() > 0
    assert graph.number_of_edges() > 0


def test_graph_has_all_entity_node_types(sample_transactions: pd.DataFrame) -> None:
    graph = build_graph(sample_transactions)
    present_types = {data.get("node_type") for _, data in graph.nodes(data=True)}
    for expected in NODE_TYPES:
        assert expected in present_types, f"Missing node type: {expected}"


def test_edge_weights_are_positive(sample_transactions: pd.DataFrame) -> None:
    graph = build_graph(sample_transactions)
    for _, _, data in graph.edges(data=True):
        assert data["weight"] >= 1


def test_edge_attributes_include_type(sample_transactions: pd.DataFrame) -> None:
    graph = build_graph(sample_transactions)
    for _, _, data in graph.edges(data=True):
        assert "edge_type" in data
        assert data["edge_type"] in NODE_TYPES


def test_compute_centrality_populates_node_attributes(sample_transactions: pd.DataFrame) -> None:
    graph = build_graph(sample_transactions)
    graph = compute_centrality(graph)
    required_metrics = [
        "degree_centrality",
        "betweenness_centrality",
        "clustering_coefficient",
        "pagerank",
        "degree",
    ]
    bounded_metrics = {
        "degree_centrality",
        "betweenness_centrality",
        "clustering_coefficient",
        "pagerank",
    }
    for node in graph.nodes():
        for metric in required_metrics:
            assert metric in graph.nodes[node], (
                f"Node {node} missing {metric}"
            )
            value = graph.nodes[node][metric]
            if metric in bounded_metrics:
                assert 0.0 <= value <= 1.0, f"{metric} out of [0, 1] for {node}"
            else:
                assert value >= 0, f"{metric} negative for {node}"


def test_compute_stats_returns_sensible_metrics(sample_transactions: pd.DataFrame) -> None:
    graph = build_graph(sample_transactions)
    graph = compute_centrality(graph)
    stats = compute_stats(graph)
    assert stats.n_nodes == graph.number_of_nodes()
    assert stats.n_edges == graph.number_of_edges()
    assert stats.n_customers == 5
    assert stats.avg_degree > 0
    assert 0.0 <= stats.density <= 1.0


def test_edges_dataframe_round_trip(sample_transactions: pd.DataFrame) -> None:
    graph = build_graph(sample_transactions)
    df = edges_to_dataframe(graph)
    assert len(df) == graph.number_of_edges()
    assert {"source", "target", "weight", "edge_type"}.issubset(set(df.columns))


def test_nodes_dataframe_round_trip(sample_transactions: pd.DataFrame) -> None:
    graph = build_graph(sample_transactions)
    graph = compute_centrality(graph)
    df = nodes_to_dataframe(graph)
    assert len(df) == graph.number_of_nodes()
    assert {"node_id", "node_type", "degree", "pagerank"}.issubset(set(df.columns))


def test_build_graph_with_empty_dataframe() -> None:
    empty_df = pd.DataFrame(columns=[
        "transaction_id", "customer_id", "merchant_id", "amount", "timestamp",
        "payment_method", "status", "device_id", "ip_address", "phone_number",
        "email_domain", "billing_pincode", "bank_account_hash",
        "is_fraud", "ring_id", "ring_type",
    ])
    graph = build_graph(empty_df)
    assert graph.number_of_nodes() == 0
    assert graph.number_of_edges() == 0


def test_build_graph_does_not_mutate_input(sample_transactions: pd.DataFrame) -> None:
    before = sample_transactions.copy(deep=True)
    build_graph(sample_transactions)
    pd.testing.assert_frame_equal(sample_transactions, before)