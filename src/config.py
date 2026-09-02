"""Central application configuration loaded from environment variables.

Single source of truth for every tunable threshold and path.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """All runtime configuration in one place."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        protected_namespaces=(),
    )

    database_url: str = "sqlite:///./abuse_ring_sentinel.db"

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_secret_key: str = "change-me-in-production"

    rzp_webhook_secret: str = "rzp_test_webhook_secret_change_me"
    rzp_key_id: str = "rzp_test_xxxxxxxxxxxxxxx"
    rzp_key_secret: str = "xxxxxxxxxxxxxxxxxxxxxxx"

    model_path: Path = PROJECT_ROOT / "data" / "models" / "lgbm_risk_scorer.pkl"
    shap_explainer_path: Path = PROJECT_ROOT / "data" / "models" / "shap_explainer.pkl"
    graph_edges_path: Path = PROJECT_ROOT / "data" / "processed" / "graph_edges.parquet"
    graph_nodes_path: Path = PROJECT_ROOT / "data" / "processed" / "graph_nodes.parquet"

    risk_flag_threshold: float = Field(0.50, ge=0.0, le=1.0)
    risk_escalate_threshold: float = Field(0.75, ge=0.0, le=1.0)
    confidence_min_threshold: float = Field(0.55, ge=0.0, le=1.0)

    ring_suspicious_threshold: float = Field(0.60, ge=0.0, le=1.0)
    ring_high_risk_threshold: float = Field(0.80, ge=0.0, le=1.0)
    min_ring_size: int = Field(3, ge=2)
    min_ring_criteria_met: int = Field(2, ge=1, le=5)
    min_shared_devices_for_ring: int = Field(2, ge=2)
    device_coincidence_window_minutes: int = Field(60, ge=1)

    fp_cost_per_transaction: float = 500.0
    fn_fraud_recovery_rate: float = 0.30

    n_customers: int = 2000
    n_merchants: int = 100
    n_transactions: int = 15000
    n_rings: int = 7
    test_set_days: int = 18
    seed: int = 42

    pii_hash_salt: str = "change-me-in-production-per-tenant-salt"
    log_level: str = "INFO"
    drift_psi_threshold: float = 0.25
    drift_ks_p_threshold: float = 0.01
    bias_fpr_gap_threshold: float = 0.05


settings = Settings()


def get_subnet(ip_address: str) -> str:
    """Convert an IPv4 address into its /24 subnet string.

    Deterministic and side-effect-free. Used as the graph key for IP entities.
    """
    parts = ip_address.split(".")
    if len(parts) != 4:
        return f"ip_subnet:invalid/{ip_address}"
    return f"{parts[0]}.{parts[1]}.{parts[2]}.0/24"


def mask_phone(phone: str) -> str:
    """Mask a 10-digit Indian phone number for graph keying.

    Keeps the first 5 digits (carrier + circle prefix) for pattern detection
    while removing the subscriber number. Two phones sharing the first 5
    digits are likely the same recycled SIM batch.
    """
    digits = "".join(c for c in phone if c.isdigit())
    if len(digits) < 10:
        return f"phone:{digits}XXXXX"
    return f"phone:{digits[:5]}XXXXX"