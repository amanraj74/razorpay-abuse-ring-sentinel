"""Tests for src.config helpers."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.config import get_subnet, mask_phone, settings


def test_settings_loads_defaults() -> None:
    assert settings.seed == 42
    assert settings.n_rings == 7
    assert settings.risk_escalate_threshold == 0.75


def test_get_subnet_extracts_24_prefix() -> None:
    assert get_subnet("103.45.12.87") == "103.45.12.0/24"
    assert get_subnet("10.0.0.1") == "10.0.0.0/24"


def test_get_subnet_handles_invalid() -> None:
    result = get_subnet("not-an-ip")
    assert result.startswith("ip_subnet:invalid/")


def test_mask_phone_keeps_first_five_digits() -> None:
    assert mask_phone("9876543210") == "phone:98765XXXXX"


def test_mask_phone_handles_short_input() -> None:
    result = mask_phone("12345")
    assert result.startswith("phone:")


def test_threshold_validation() -> None:
    from src.config import Settings

    with pytest.raises(ValidationError):
        Settings(risk_flag_threshold=1.5)
    with pytest.raises(ValidationError):
        Settings(min_ring_size=1)