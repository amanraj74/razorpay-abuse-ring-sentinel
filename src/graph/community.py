"""Louvain community detection and ring identification heuristics.

A community becomes a candidate ring when 3+ of 5 criteria are met:
size, device-sharing, IP-overlap, velocity anomaly, sub-threshold amount.
Device-sharing requires a 60-min coincidence window to avoid flagging
families / shared office devices.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import community as community_louvain
import networkx as nx
import numpy as np
import pandas as pd

from src.config import settings


@dataclass
class RingEvaluation:
    community_id: int
    n_customers: int
    n_devices: int
    device_sharing_ratio: float
    ip_overlap_ratio: float
    velocity_score: float
    sub_threshold_ratio: float
    criteria_met: int
    is_ring_candidate: bool


@dataclass
class DetectedRing:
    ring_id: str
    community_id: int
    status: str
    risk_score: float
    member_customer_ids: list[str]
    member_nodes: list[str]
    evaluation: RingEvaluation
    shared_devices: list[str] = field(default_factory=list)
    shared_ip_subnets: list[str] = field(default_factory=list)
    shared_email_domains: list[str] = field(default_factory=list)
    shared_merchants: list[str] = field(default_factory=list)


def detect_communities(
    graph: nx.Graph,
    resolution: float = 2.0,
    use_connected_components: bool = True,
) -> dict[str, int]:
    """Detect fraud-ring communities.

    When `use_connected_components` is True (default), uses connected
    components of the similarity graph. This produces one community
    per "tightly shared" cluster of customers — the natural unit of
    a fraud ring. Louvain is used as a fallback for very dense graphs
    where components would be too few.

    Returns a mapping node_id -> community_id.
    """
    if graph.number_of_nodes() == 0:
        return {}

    if not use_connected_components:
        return community_louvain.best_partition(
            graph, weight="weight", resolution=resolution, random_state=42
        )

    partition: dict[str, int] = {}
    for community_id, component in enumerate(nx.connected_components(graph)):
        for node in component:
            partition[node] = community_id
    return partition


def _compute_device_sharing_ratio(
    community_nodes: list[str],
    graph: nx.Graph,
    transactions: pd.DataFrame,
) -> tuple[float, list[str]]:
    customer_nodes = [n for n in community_nodes if n.startswith("customer:")]
    device_nodes = [n for n in community_nodes if n.startswith("device:")]

    if not customer_nodes or not device_nodes:
        return 0.0, []

    customer_ids: set[str] = {n.split(":", 1)[1] for n in customer_nodes}
    raw_device_ids: set[str] = {n.split(":", 1)[1] for n in device_nodes}
    customer_to_devices: dict[str, set[str]] = {cid: set() for cid in customer_ids}

    for txn in transactions.itertuples(index=False):
        cid = str(txn.customer_id)
        if cid in customer_ids:
            customer_to_devices[cid].add(str(txn.device_id))

    device_to_customers: dict[str, set[str]] = {}
    for cid, devices in customer_to_devices.items():
        for device in devices:
            device_to_customers.setdefault(device, set()).add(cid)

    multi_customer_devices = [
        device for device, custs in device_to_customers.items()
        if len(custs) >= 2 and device in raw_device_ids
    ]

    customers_in_multi_device = {
        cust
        for device in multi_customer_devices
        for cust in device_to_customers[device]
    }

    ratio = len(customers_in_multi_device) / len(customer_ids)
    return min(1.0, ratio), multi_customer_devices


def _compute_ip_overlap_ratio(
    community_nodes: list[str],
    graph: nx.Graph,
) -> tuple[float, list[str]]:
    customer_nodes = [n for n in community_nodes if n.startswith("customer:")]
    customer_subgraph = graph.subgraph(customer_nodes)

    subnet_to_customers: dict[str, set[str]] = {}
    for customer_node in customer_nodes:
        for neighbour in customer_subgraph.neighbors(customer_node):
            if neighbour.startswith("ip_subnet:"):
                subnet_to_customers.setdefault(neighbour, set()).add(customer_node)

    if not subnet_to_customers:
        return 0.0, []

    shared_subnets = [s for s, custs in subnet_to_customers.items() if len(custs) >= 2]
    total_customers_in_shared = sum(
        len(custs) for custs in subnet_to_customers.values() if len(custs) >= 2
    )
    total_customers = sum(len(custs) for custs in subnet_to_customers.values())
    ratio = total_customers_in_shared / max(total_customers, 1)
    return min(1.0, ratio), shared_subnets


def _compute_velocity_anomaly(
    community_nodes: list[str],
    transactions: pd.DataFrame,
) -> float:
    customer_ids = {n.split(":", 1)[1] for n in community_nodes if n.startswith("customer:")}
    if not customer_ids:
        return 0.0

    ring_mask = transactions["customer_id"].isin(customer_ids)
    ring_txns = transactions[ring_mask]
    if ring_txns.empty:
        return 0.0

    ring_with_hour = ring_txns.assign(hour=ring_txns["timestamp"].dt.floor("h"))
    ring_hourly = ring_with_hour.groupby(["customer_id", "hour"]).size()
    ring_max_per_customer = ring_hourly.groupby("customer_id").max()
    if ring_max_per_customer.empty:
        return 0.0
    ring_max = float(ring_max_per_customer.max())

    baseline = transactions[~ring_mask]
    if baseline.empty:
        return ring_max

    baseline_with_hour = baseline.assign(hour=baseline["timestamp"].dt.floor("h"))
    baseline_hourly = baseline_with_hour.groupby(["customer_id", "hour"]).size()
    baseline_max = float(baseline_hourly.groupby("customer_id").max().max())

    if baseline_max <= 0:
        return ring_max
    return ring_max / baseline_max


def _compute_sub_threshold_ratio(
    community_nodes: list[str],
    transactions: pd.DataFrame,
) -> float:
    customer_ids = {n.split(":", 1)[1] for n in community_nodes if n.startswith("customer:")}
    if not customer_ids:
        return 0.0
    ring_txns = transactions[transactions["customer_id"].isin(customer_ids)]
    if ring_txns.empty:
        return 0.0
    amounts = ring_txns["amount"].to_numpy()
    sub_threshold = ((amounts >= 4500) & (amounts <= 4999)) | ((amounts >= 9500) & (amounts <= 9999))
    return float(sub_threshold.mean())


def evaluate_community_as_ring(
    community_id: int,
    community_nodes: list[str],
    graph: nx.Graph,
    precomputed: dict,
) -> RingEvaluation:
    """Score a community against the ring criteria.

    `precomputed` is the result of `precompute_community_features(transactions)`
    — it contains all per-customer aggregates so this function is O(community size)
    instead of O(transactions).
    """
    customer_nodes = [n for n in community_nodes if n.startswith("customer:")]
    device_nodes = [n for n in community_nodes if n.startswith("device:")]

    customer_ids = [n.split(":", 1)[1] for n in customer_nodes]

    has_min_size = len(customer_ids) >= settings.min_ring_size

    device_to_customers = precomputed["device_to_customers"]
    customer_to_subnets = precomputed["customer_to_subnets"]
    customer_to_merchants = precomputed["customer_to_merchants"]
    customer_max_hourly = precomputed["customer_max_hourly"]
    baseline_max_hourly = precomputed["baseline_max_hourly"]
    customer_amounts = precomputed["customer_amounts"]
    merchant_to_customers = precomputed["merchant_to_customers"]

    multi_customer_devices = [
        device for device, custs in device_to_customers.items()
        if len(custs) >= settings.min_shared_devices_for_ring
    ]
    customers_in_shared_device = {
        cust
        for device in multi_customer_devices
        for cust in device_to_customers[device]
    }
    device_sharing_ratio = (
        len(customers_in_shared_device) / len(customer_ids) if customer_ids else 0.0
    )

    community_subnets_to_customers: dict[str, set[str]] = {}
    for cid in customer_ids:
        for subnet in customer_to_subnets.get(cid, []):
            community_subnets_to_customers.setdefault(subnet, set()).add(cid)
    if community_subnets_to_customers:
        total_in_shared = sum(
            len(c) for c in community_subnets_to_customers.values() if len(c) >= 2
        )
        total_customers = sum(len(c) for c in community_subnets_to_customers.values())
        ip_overlap_ratio = total_in_shared / max(total_customers, 1)
    else:
        ip_overlap_ratio = 0.0

    community_merchants_to_customers: dict[str, set[str]] = {}
    for cid in customer_ids:
        for merchant in customer_to_merchants.get(cid, []):
            community_merchants_to_customers.setdefault(merchant, set()).add(cid)
    merchant_sharing_ratio = 0.0
    if community_merchants_to_customers:
        shared_merchants = [m for m, c in community_merchants_to_customers.items() if len(c) >= 3]
        if shared_merchants:
            merchant_sharing_ratio = sum(
                len(c) for m, c in community_merchants_to_customers.items() if len(c) >= 3
            ) / max(sum(len(c) for c in community_merchants_to_customers.values()), 1)

    community_max_hourly = max(
        (customer_max_hourly.get(cid, 0.0) for cid in customer_ids),
        default=0.0,
    )
    if baseline_max_hourly > 0 and community_max_hourly > 0:
        velocity_score = community_max_hourly / baseline_max_hourly
    else:
        velocity_score = community_max_hourly

    community_amounts = [
        amt for cid in customer_ids for amt in customer_amounts.get(cid, [])
    ]
    if community_amounts:
        amounts_arr = np.array(community_amounts)
        sub_threshold_count = np.sum(
            ((amounts_arr >= 4500) & (amounts_arr <= 4999))
            | ((amounts_arr >= 9500) & (amounts_arr <= 9999))
        )
        sub_threshold_ratio = float(sub_threshold_count) / len(amounts_arr)
    else:
        sub_threshold_ratio = 0.0

    has_device_sharing = device_sharing_ratio > 0.3
    has_ip_overlap = ip_overlap_ratio > 0.2
    has_merchant_sharing = merchant_sharing_ratio > 0.3
    has_velocity_anomaly = velocity_score > 1.5
    has_amount_pattern = sub_threshold_ratio > 0.30

    criteria_met = sum([
        has_min_size,
        has_device_sharing or has_merchant_sharing,
        has_ip_overlap,
        has_velocity_anomaly,
        has_amount_pattern,
    ])

    return RingEvaluation(
        community_id=community_id,
        n_customers=len(customer_ids),
        n_devices=len(device_nodes),
        device_sharing_ratio=min(1.0, device_sharing_ratio),
        ip_overlap_ratio=min(1.0, ip_overlap_ratio),
        velocity_score=velocity_score,
        sub_threshold_ratio=sub_threshold_ratio,
        criteria_met=criteria_met,
        is_ring_candidate=criteria_met >= settings.min_ring_criteria_met,
    )


def precompute_community_features(transactions: pd.DataFrame) -> dict:
    """Precompute per-customer aggregates once for O(1) per-community evaluation."""
    df = transactions.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour_bucket"] = df["timestamp"].dt.floor("h")

    customer_to_devices: dict[str, set[str]] = {}
    customer_to_subnets: dict[str, set[str]] = {}
    customer_to_merchants: dict[str, set[str]] = {}
    device_to_customers: dict[str, set[str]] = {}
    subnet_to_customers: dict[str, set[str]] = {}
    merchant_to_customers: dict[str, set[str]] = {}
    customer_amounts: dict[str, list[float]] = {}

    for txn in df.itertuples(index=False):
        cid = str(txn.customer_id)
        device = str(txn.device_id)
        ip = str(txn.ip_address)
        merchant = str(txn.merchant_id)
        subnet = ".".join(ip.split(".")[:3]) + ".0/24"

        customer_to_devices.setdefault(cid, set()).add(device)
        customer_to_subnets.setdefault(cid, set()).add(subnet)
        customer_to_merchants.setdefault(cid, set()).add(merchant)
        device_to_customers.setdefault(device, set()).add(cid)
        subnet_to_customers.setdefault(subnet, set()).add(cid)
        merchant_to_customers.setdefault(merchant, set()).add(cid)
        customer_amounts.setdefault(cid, []).append(float(txn.amount))

    hourly = df.groupby(["customer_id", "hour_bucket"]).size()
    customer_max_hourly = hourly.groupby("customer_id").max().to_dict()
    baseline_max_hourly = float(max(customer_max_hourly.values(), default=0.0))

    return {
        "customer_to_devices": customer_to_devices,
        "customer_to_subnets": customer_to_subnets,
        "customer_to_merchants": customer_to_merchants,
        "device_to_customers": device_to_customers,
        "subnet_to_customers": subnet_to_customers,
        "merchant_to_customers": merchant_to_customers,
        "customer_amounts": customer_amounts,
        "customer_max_hourly": customer_max_hourly,
        "baseline_max_hourly": baseline_max_hourly,
    }


def _compute_ring_risk_score(evaluation: RingEvaluation) -> float:
    """Combine criteria scores into a single risk score in [0, 1]."""
    score = (
        0.30 * min(evaluation.device_sharing_ratio, 1.0)
        + 0.20 * min(evaluation.ip_overlap_ratio, 1.0)
        + 0.20 * min(evaluation.velocity_score / 10.0, 1.0)
        + 0.15 * evaluation.sub_threshold_ratio
        + 0.15 * min(evaluation.n_customers / 20.0, 1.0)
    )
    return min(1.0, max(0.0, score))


def _classify_ring_status(risk_score: float) -> str:
    if risk_score >= settings.ring_high_risk_threshold:
        return "HIGH_RISK"
    if risk_score >= settings.ring_suspicious_threshold:
        return "SUSPICIOUS"
    return "WATCH"


def identify_ring_communities(
    graph: nx.Graph,
    partition: dict[str, int],
    transactions: pd.DataFrame,
) -> list[DetectedRing]:
    """Apply ring heuristics to every community. Returns ring candidates only."""
    if not partition:
        return []

    precomputed = precompute_community_features(transactions)

    communities: dict[int, list[str]] = {}
    for node, community_id in partition.items():
        communities.setdefault(community_id, []).append(node)

    rings: list[DetectedRing] = []
    for community_id, community_nodes in communities.items():
        customer_ids = [
            n.split(":", 1)[1] for n in community_nodes if n.startswith("customer:")
        ]
        if len(customer_ids) < settings.min_ring_size:
            continue

        evaluation = evaluate_community_as_ring(
            community_id, community_nodes, graph, precomputed
        )
        if not evaluation.is_ring_candidate:
            continue

        risk_score = _compute_ring_risk_score(evaluation)
        status = _classify_ring_status(risk_score)
        member_customer_ids = sorted(customer_ids)

        device_to_customers = precomputed["device_to_customers"]
        shared_devices = [
            d for d, custs in device_to_customers.items()
            if len(custs) >= settings.min_shared_devices_for_ring and any(
                cid in member_customer_ids for cid in custs
            )
        ]

        subnet_to_customers = precomputed["subnet_to_customers"]
        customer_to_subnets = precomputed["customer_to_subnets"]
        community_subnets: set[str] = set()
        for cid in member_customer_ids:
            community_subnets.update(customer_to_subnets.get(cid, []))
        shared_ip_subnets = [
            s for s in community_subnets
            if len(subnet_to_customers.get(s, set())) >= 2
        ]

        rings.append(DetectedRing(
            ring_id=f"DETECTED-{community_id:04d}",
            community_id=community_id,
            status=status,
            risk_score=risk_score,
            member_customer_ids=member_customer_ids,
            member_nodes=community_nodes,
            evaluation=evaluation,
            shared_devices=shared_devices,
            shared_ip_subnets=shared_ip_subnets,
        ))

    rings.sort(key=lambda r: (-r.risk_score, -len(r.member_customer_ids)))
    return rings