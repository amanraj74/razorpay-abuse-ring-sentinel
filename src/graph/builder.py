"""Entity graph construction from transaction DataFrame.

Nodes are 6 entity types (customer, device, ip_subnet, phone, email_domain,
bank_account). Edges connect the customer to every other entity that
co-occurs in a transaction. Edge weight is the co-occurrence count.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import pandas as pd

from src.config import get_subnet, mask_phone


NODE_TYPES = ("customer", "device", "ip_subnet", "phone", "email_domain", "bank_account", "merchant")


@dataclass
class GraphStats:
    n_nodes: int = 0
    n_edges: int = 0
    n_customers: int = 0
    n_devices: int = 0
    n_ip_subnets: int = 0
    avg_degree: float = 0.0
    density: float = 0.0
    components: int = 0
    largest_component_size: int = 0


def _entity_nodes(row: pd.Series) -> dict[str, str]:
    return {
        "device": f"device:{row['device_id']}",
        "ip_subnet": f"ip_subnet:{get_subnet(row['ip_address'])}",
        "phone": f"phone:{mask_phone(row['phone_number'])}",
        "email_domain": f"email_domain:{row['email_domain']}",
        "bank_account": f"bank_account:{row['bank_account_hash'][:8]}",
        "merchant": f"merchant:{row['merchant_id']}",
    }


def build_graph(df: pd.DataFrame) -> nx.Graph:
    """Build an undirected weighted graph from a transaction DataFrame.

    Customer node ↔ every other entity node, edge weight = co-occurrence count.
    After building entity edges, add customer↔customer edges weighted by the
    number of shared entities. Customer-customer edges give Louvain a
    direct signal to cluster fraud rings together.

    Returns the entity graph. Customer↔customer edges live in a separate
    graph returned by build_customer_similarity_graph for ring detection.
    """
    graph = nx.Graph()

    for _, row in df.iterrows():
        customer_node = f"customer:{row['customer_id']}"
        entities = _entity_nodes(row)

        if not graph.has_node(customer_node):
            graph.add_node(customer_node, node_type="customer")
        graph.nodes[customer_node]["transaction_count"] = (
            graph.nodes[customer_node].get("transaction_count", 0) + 1
        )
        graph.nodes[customer_node]["total_amount"] = (
            graph.nodes[customer_node].get("total_amount", 0.0) + float(row["amount"])
        )
        graph.nodes[customer_node]["ring_id"] = row.get("ring_id")

        for entity_type, entity_node in entities.items():
            if not graph.has_node(entity_node):
                graph.add_node(entity_node, node_type=entity_type)

            if graph.has_edge(customer_node, entity_node):
                graph[customer_node][entity_node]["weight"] += 1
                txns = graph[customer_node][entity_node].get("transaction_ids", [])
                txns.append(row["transaction_id"])
                graph[customer_node][entity_node]["transaction_ids"] = txns
            else:
                graph.add_edge(
                    customer_node,
                    entity_node,
                    weight=1,
                    edge_type=entity_type,
                    transaction_ids=[row["transaction_id"]],
                )

    return graph


def build_customer_similarity_graph(graph: nx.Graph) -> nx.Graph:
    """Build a customer↔customer graph weighted by shared rare entities.

    Only entities shared by 2–20 customers contribute. This filters out:
    - Generic email domains like gmail.com (shared by hundreds)
    - IP subnets that cover a whole ISP (shared by hundreds)

    What remains is the signal: shared burner devices, bank accounts,
    and small phone-prefix clusters — the things fraud rings actually share.
    """
    customer_nodes = [n for n in graph.nodes() if n.startswith("customer:")]
    similarity = nx.Graph()

    for customer_node in customer_nodes:
        similarity.add_node(customer_node, node_type="customer")

    ENTITY_LIMITS = {
        "device": (2, 10),
        "bank_account": (2, 10),
        "ip_subnet": (2, 10),
    }

    for entity_node in graph.nodes():
        if entity_node.startswith("customer:"):
            continue
        entity_type = entity_node.split(":", 1)[0]

        if entity_type not in ENTITY_LIMITS:
            continue

        lo, hi = ENTITY_LIMITS[entity_type]
        customer_neighbours = [n for n in graph.neighbors(entity_node) if n.startswith("customer:")]
        if not (lo <= len(customer_neighbours) <= hi):
            continue

        for i, cust_a in enumerate(customer_neighbours):
            for cust_b in customer_neighbours[i + 1:]:
                if similarity.has_edge(cust_a, cust_b):
                    similarity[cust_a][cust_b]["weight"] += 1
                    shared = similarity[cust_a][cust_b].get("shared_entities", [])
                    shared.append(entity_node)
                    similarity[cust_a][cust_b]["shared_entities"] = shared
                else:
                    similarity.add_edge(
                        cust_a, cust_b,
                        weight=1,
                        via_entity=entity_node,
                        entity_type=entity_type,
                        shared_entities=[entity_node],
                    )

    for merchant_node in graph.nodes():
        if not merchant_node.startswith("merchant:"):
            continue
        customer_neighbours = [n for n in graph.neighbors(merchant_node) if n.startswith("customer:")]
        if not (3 <= len(customer_neighbours) <= 15):
            continue
        for i, cust_a in enumerate(customer_neighbours):
            for cust_b in customer_neighbours[i + 1:]:
                if similarity.has_edge(cust_a, cust_b):
                    similarity[cust_a][cust_b]["weight"] += 2
                    shared = similarity[cust_a][cust_b].get("shared_entities", [])
                    shared.append(merchant_node)
                    similarity[cust_a][cust_b]["shared_entities"] = shared
                else:
                    similarity.add_edge(
                        cust_a, cust_b,
                        weight=2,
                        via_entity=merchant_node,
                        entity_type="merchant",
                        shared_entities=[merchant_node],
                    )

    return similarity


def compute_centrality(graph: nx.Graph) -> nx.Graph:
    """Compute degree, betweenness, clustering, and PageRank for every node."""
    if graph.number_of_nodes() == 0:
        return graph

    degree_centrality = nx.degree_centrality(graph)
    clustering = nx.clustering(graph)
    pagerank = nx.pagerank(graph, alpha=0.85, max_iter=100)

    sample_k = min(100, graph.number_of_nodes())
    betweenness = nx.betweenness_centrality(
        graph, normalized=True, k=sample_k, seed=42
    )

    for node in graph.nodes():
        graph.nodes[node]["degree_centrality"] = degree_centrality.get(node, 0.0)
        graph.nodes[node]["betweenness_centrality"] = betweenness.get(node, 0.0)
        graph.nodes[node]["clustering_coefficient"] = clustering.get(node, 0.0)
        graph.nodes[node]["pagerank"] = pagerank.get(node, 0.0)
        graph.nodes[node]["degree"] = graph.degree(node)

    return graph


def compute_stats(graph: nx.Graph) -> GraphStats:
    """Compute aggregate statistics for the graph."""
    stats = GraphStats()
    stats.n_nodes = graph.number_of_nodes()
    stats.n_edges = graph.number_of_edges()
    stats.n_customers = sum(
        1 for _, d in graph.nodes(data=True) if d.get("node_type") == "customer"
    )
    stats.n_devices = sum(
        1 for _, d in graph.nodes(data=True) if d.get("node_type") == "device"
    )
    stats.n_ip_subnets = sum(
        1 for _, d in graph.nodes(data=True) if d.get("node_type") == "ip_subnet"
    )
    if stats.n_nodes > 0:
        stats.avg_degree = 2.0 * stats.n_edges / stats.n_nodes
        max_edges = stats.n_nodes * (stats.n_nodes - 1) / 2
        stats.density = stats.n_edges / max_edges if max_edges > 0 else 0.0
    components = list(nx.connected_components(graph))
    stats.components = len(components)
    stats.largest_component_size = max((len(c) for c in components), default=0)
    return stats


def edges_to_dataframe(graph: nx.Graph) -> pd.DataFrame:
    """Convert graph edges to a tidy DataFrame for Parquet storage."""
    rows = []
    for u, v, data in graph.edges(data=True):
        rows.append({
            "source": u,
            "target": v,
            "weight": data.get("weight", 1),
            "edge_type": data.get("edge_type", ""),
            "transaction_count": len(data.get("transaction_ids", [])),
        })
    return pd.DataFrame(rows)


def nodes_to_dataframe(graph: nx.Graph) -> pd.DataFrame:
    """Convert graph nodes to a tidy DataFrame for Parquet storage."""
    rows = []
    for node, data in graph.nodes(data=True):
        rows.append({
            "node_id": node,
            "node_type": data.get("node_type", "unknown"),
            "transaction_count": data.get("transaction_count", 0),
            "total_amount": data.get("total_amount", 0.0),
            "degree": data.get("degree", graph.degree(node)),
            "degree_centrality": data.get("degree_centrality", 0.0),
            "betweenness_centrality": data.get("betweenness_centrality", 0.0),
            "clustering_coefficient": data.get("clustering_coefficient", 0.0),
            "pagerank": data.get("pagerank", 0.0),
            "ring_id": data.get("ring_id"),
        })
    return pd.DataFrame(rows)