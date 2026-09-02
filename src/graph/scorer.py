"""Propagate ring risk to individual nodes (contamination scoring).

HIGH_RISK ring members get contamination in [0.80, 1.00].
1-hop neighbours get half the contamination (decay factor 0.5).
Used as a per-transaction network-risk signal during scoring.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx


CONTAMINATION_BY_RING_STATUS = {
    "HIGH_RISK": (0.80, 1.00),
    "SUSPICIOUS": (0.50, 0.80),
    "WATCH": (0.20, 0.50),
    "CLEAN": (0.00, 0.10),
}

DECAY_FACTOR = 0.5
PROPAGATION_THRESHOLD = 0.3


@dataclass
class ContaminationMap:
    """Per-node contamination score in [0, 1]."""
    scores: dict[str, float]

    def get(self, node_id: str, default: float = 0.0) -> float:
        return self.scores.get(node_id, default)

    def for_entities(self: list[str]) -> float:
        if not self.scores:
            return 0.0
        return max(self.scores.get(node, 0.0) for node in self)


class NodeContaminationScorer:
    """Compute and propagate ring risk across the entity graph."""

    def __init__(self, decay_factor: float = DECAY_FACTOR) -> None:
        self.decay_factor = decay_factor

    def score_all_nodes(
        self,
        graph: nx.Graph,
        ring_members: dict[str, list[str]],
        ring_status: dict[str, str],
        ring_risk_scores: dict[str, float],
    ) -> ContaminationMap:
        """Assign contamination to every node based on ring membership and 1-hop decay."""
        contamination: dict[str, float] = {node: 0.0 for node in graph.nodes()}

        for ring_id, member_nodes in ring_members.items():
            status = ring_status.get(ring_id, "CLEAN")
            ring_risk = ring_risk_scores.get(ring_id, 0.0)
            score_range = CONTAMINATION_BY_RING_STATUS.get(status, (0.0, 0.0))
            ring_contamination = score_range[0] + (
                ring_risk * (score_range[1] - score_range[0])
            )
            for member_node in member_nodes:
                if member_node in contamination:
                    contamination[member_node] = max(
                        contamination[member_node], ring_contamination
                    )

        propagated = dict(contamination)
        for node in graph.nodes():
            node_contamination = contamination[node]
            if node_contamination <= PROPAGATION_THRESHOLD:
                continue
            for neighbour in graph.neighbors(node):
                propagated_value = node_contamination * self.decay_factor
                propagated[neighbour] = max(propagated[neighbour], propagated_value)

        return ContaminationMap(scores=propagated)

    def get_transaction_network_risk(
        self,
        graph: nx.Graph,
        contamination: ContaminationMap,
        entity_nodes: list[str],
    ) -> float:
        """Max contamination across all entity nodes for a single transaction."""
        present = [node for node in entity_nodes if node in contamination.scores]
        if not present:
            return 0.0
        return max(contamination.scores[node] for node in present)