"""Build the entity graph and run community detection on transactions."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from src.data.loader import load_transactions, save_parquet
from src.graph.builder import (
    build_customer_similarity_graph,
    build_graph,
    compute_centrality,
    compute_stats,
    edges_to_dataframe,
    nodes_to_dataframe,
)
from src.graph.community import detect_communities, identify_ring_communities
from src.graph.scorer import NodeContaminationScorer


app = typer.Typer(add_completion=False)


@app.command()
def main(
    input_path: Path = typer.Option(Path("data/raw/transactions.csv"), "--input"),
    output_dir: Path = typer.Option(Path("data/processed"), "--output-dir"),
) -> None:
    logger.info("Loading transactions from {}", input_path)
    df = load_transactions(input_path)
    logger.info("Loaded {} transactions", len(df))

    logger.info("Building entity graph")
    graph = build_graph(df)
    logger.info("Computing centrality measures")
    graph = compute_centrality(graph)
    stats = compute_stats(graph)
    logger.info(
        "Graph: {} nodes, {} edges, {} components (largest={})",
        stats.n_nodes, stats.n_edges, stats.components, stats.largest_component_size,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    save_parquet(edges_to_dataframe(graph), output_dir / "graph_edges.parquet")
    save_parquet(nodes_to_dataframe(graph), output_dir / "graph_nodes.parquet")
    logger.success("Wrote graph edges + nodes to {}", output_dir)

    logger.info("Building customer similarity graph for ring detection")
    similarity_graph = build_customer_similarity_graph(graph)
    logger.info(
        "Similarity graph: {} nodes, {} edges",
        similarity_graph.number_of_nodes(),
        similarity_graph.number_of_edges(),
    )

    logger.info("Running community detection (Louvain)")
    partition = detect_communities(similarity_graph, resolution=1.0)
    n_communities = len(set(partition.values())) if partition else 0
    logger.info("Found {} communities", n_communities)

    logger.info("Identifying ring candidates")
    rings = identify_ring_communities(graph, partition, df)
    logger.success("Found {} ring candidates:", len(rings))
    for ring in rings[:20]:
        logger.info(
            "  {} status={} risk={:.3f} members={} criteria={}",
            ring.ring_id, ring.status, ring.risk_score,
            len(ring.member_customer_ids), ring.evaluation.criteria_met,
        )

    logger.info("Computing node contamination scores from detected rings")
    scorer = NodeContaminationScorer()
    ring_members_map = {ring.ring_id: ring.member_nodes for ring in rings}
    ring_status_map = {ring.ring_id: ring.status for ring in rings}
    ring_risk_map = {ring.ring_id: ring.risk_score for ring in rings}
    contamination_map = scorer.score_all_nodes(
        graph,
        ring_members=ring_members_map,
        ring_status=ring_status_map,
        ring_risk_scores=ring_risk_map,
    )
    contamination_df = pd.DataFrame([
        {"node_id": node, "contamination_score": score}
        for node, score in contamination_map.scores.items()
    ])
    save_parquet(contamination_df, output_dir / "contamination.parquet")
    logger.success("Wrote contamination scores for {} nodes", len(contamination_df))

    rings_records = [
        {
            "ring_id": ring.ring_id,
            "community_id": ring.community_id,
            "status": ring.status,
            "risk_score": ring.risk_score,
            "member_customer_ids": ring.member_customer_ids,
            "shared_devices": ring.shared_devices,
            "shared_ip_subnets": ring.shared_ip_subnets,
            "criteria_met": ring.evaluation.criteria_met,
            "device_sharing_ratio": ring.evaluation.device_sharing_ratio,
            "ip_overlap_ratio": ring.evaluation.ip_overlap_ratio,
            "velocity_score": ring.evaluation.velocity_score,
            "sub_threshold_ratio": ring.evaluation.sub_threshold_ratio,
        }
        for ring in rings
    ]
    rings_path = output_dir / "detected_rings.json"
    rings_path.write_text(json.dumps(rings_records, indent=2, default=str), encoding="utf-8")
    logger.success("Wrote {} detected rings to {}", len(rings_records), rings_path)


if __name__ == "__main__":
    app()