"""Tests for the Ring Explorer page data logic.

The Ring Explorer now shows PLANTED rings (RING001-VELO etc.) with
their detection status, not just the auto-detected ones (DETECTED-XXXX).
This file tests the underlying data-loading logic.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_ring_explorer():
    """Load the ring_explorer module directly to avoid namespace package issues."""
    path = PROJECT_ROOT / "dashboard" / "pages" / "2_ring_explorer.py"
    spec = importlib.util.spec_from_file_location("_ring_explorer_test_module", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["_ring_explorer_test_module"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def ring_explorer():
    return _load_ring_explorer()


@pytest.fixture(scope="module")
def rings_df(ring_explorer):
    return ring_explorer.get_planted_rings_with_detection.__wrapped__()


class TestGetPlantedRings:
    def test_returns_dataframe(self, rings_df):
        assert isinstance(rings_df, pd.DataFrame)
        assert not rings_df.empty

    def test_returns_seven_rings(self, rings_df):
        # We planted 7 rings in the synthetic data
        assert len(rings_df) == 7

    def test_has_required_columns(self, rings_df):
        required = {
            "ring_id", "ring_type", "n_test_txns", "n_flagged",
            "flag_rate", "mean_risk", "max_risk",
            "mean_contamination", "signals_fired", "detected",
        }
        assert required.issubset(set(rings_df.columns))

    def test_all_rings_detected(self, rings_df):
        """Per the Kaggle run: 7/7 rings detected by combined signal."""
        assert rings_df["detected"].all(), (
            f"Rings missed: "
            f"{rings_df[~rings_df['detected']]['ring_id'].tolist()}"
        )

    def test_signals_fired_are_nonempty(self, rings_df):
        # Each caught ring has at least one signal letter
        for _, row in rings_df.iterrows():
            assert row["signals_fired"] != "-", (
                f"{row['ring_id']} has no signals fired"
            )

    def test_max_risk_positive_for_caught_rings(self, rings_df):
        for _, row in rings_df.iterrows():
            assert row["max_risk"] >= 0
            assert row["max_risk"] <= 1.0

    def test_n_test_txns_positive(self, rings_df):
        for _, row in rings_df.iterrows():
            assert row["n_test_txns"] > 0

    def test_flag_rate_bounded(self, rings_df):
        for _, row in rings_df.iterrows():
            assert 0.0 <= row["flag_rate"] <= 1.0


class TestRingIdFormat:
    def test_uses_planted_ring_ids(self, rings_df):
        """Ring IDs should be planted format like RING001-VELO, not DETECTED-XXXX."""
        for rid in rings_df["ring_id"]:
            assert rid.startswith("RING"), f"Unexpected ID format: {rid}"
            assert "DETECTED" not in rid

    def test_specific_planted_rings_present(self, rings_df):
        ids = set(rings_df["ring_id"])
        expected = {
            "RING001-VELO", "RING002-MULE", "RING003-DIST",
            "RING004-COD_", "RING005-STEA", "RING006-POLY",
            "RING007-ACCO",
        }
        assert expected.issubset(ids)


class TestSignalsGlossary:
    def test_signals_use_mhgo_codes(self, rings_df):
        # Each signal letter should be from {M, H, G, O}
        valid_signals = {"M", "H", "G", "O"}
        for sig_str in rings_df["signals_fired"]:
            for ch in sig_str.split(","):
                assert ch in valid_signals, f"Invalid signal code: {ch}"
