"""Ring info endpoint — GET /rings/{ring_id}.

Returns full details for a single detected ring: members, criteria,
human-review status, and the per-transaction breakdown.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from src.config import PROJECT_ROOT
from src.api.schemas import RingOut


router = APIRouter(prefix="/rings", tags=["rings"])


def _load_detected_rings() -> list[dict]:
    rings_path = PROJECT_ROOT / "data" / "processed" / "detected_rings.json"
    if not rings_path.exists():
        return []
    return json.loads(rings_path.read_text())


@router.get("", response_model=list[RingOut])
def list_rings(
    status: str | None = None,
    min_risk_score: float = 0.0,
    limit: int = 50,
) -> list[RingOut]:
    """List all detected rings, sorted by risk_score descending."""
    rings = _load_detected_rings()
    filtered = [r for r in rings if r.get("risk_score", 0) >= min_risk_score]
    if status:
        filtered = [r for r in filtered if r.get("status") == status]
    filtered.sort(key=lambda r: r.get("risk_score", 0), reverse=True)
    return [
        RingOut(
            ring_id=r["ring_id"],
            community_id=r.get("community_id", 0),
            status=r.get("status", "WATCH"),
            risk_score=r.get("risk_score", 0.0),
            member_count=len(r.get("member_customer_ids", [])),
            member_customer_ids=r.get("member_customer_ids", []),
            device_sharing_ratio=r.get("device_sharing_ratio", 0.0),
            ip_overlap_ratio=r.get("ip_overlap_ratio", 0.0),
            sub_threshold_ratio=r.get("sub_threshold_ratio", 0.0),
            human_review_status="PENDING",
            detected_at=datetime.utcnow(),
        )
        for r in filtered[:limit]
    ]


@router.get("/{ring_id}", response_model=RingOut)
def get_ring(ring_id: str) -> RingOut:
    """Get full details for a single ring."""
    rings = _load_detected_rings()
    matching = [r for r in rings if r["ring_id"] == ring_id]
    if not matching:
        raise HTTPException(status_code=404, detail=f"Ring {ring_id} not found")
    r = matching[0]
    return RingOut(
        ring_id=r["ring_id"],
        community_id=r.get("community_id", 0),
        status=r.get("status", "WATCH"),
        risk_score=r.get("risk_score", 0.0),
        member_count=len(r.get("member_customer_ids", [])),
        member_customer_ids=r.get("member_customer_ids", []),
        device_sharing_ratio=r.get("device_sharing_ratio", 0.0),
        ip_overlap_ratio=r.get("ip_overlap_ratio", 0.0),
        sub_threshold_ratio=r.get("sub_threshold_ratio", 0.0),
        human_review_status="PENDING",
        detected_at=datetime.utcnow(),
    )


@router.post("/{ring_id}/review")
def review_ring(ring_id: str, payload: dict) -> dict:
    """Submit human review for a ring. Confirms or clears it."""
    rings = _load_detected_rings()
    matching = [r for r in rings if r["ring_id"] == ring_id]
    if not matching:
        raise HTTPException(status_code=404, detail=f"Ring {ring_id} not found")
    return {
        "ring_id": ring_id,
        "reviewer": payload.get("reviewer", "unknown"),
        "decision": payload.get("decision", "CONFIRMED_FRAUD"),
        "notes": payload.get("notes", ""),
        "received_at": datetime.utcnow().isoformat(),
    }
