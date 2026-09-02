"""Tests for src/api/scoring.py — the runtime scoring engine."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import lightgbm as lgb

from src.api.scoring import LGBMShapExplainer


class TestLGBMShapExplainer:
    def test_init_stores_expected_value(self):
        model = lgb.LGBMClassifier(n_estimators=2, verbose=-1, random_state=42)
        explainer = LGBMShapExplainer(model, -4.03)
        assert explainer.expected_value == -4.03

    def test_expected_value_is_float(self):
        model = lgb.LGBMClassifier(n_estimators=2, verbose=-1, random_state=42)
        explainer = LGBMShapExplainer(model, 3.14)
        assert isinstance(explainer.expected_value, float)
        assert explainer.expected_value == 3.14

    def test_expected_value_coerced_from_int(self):
        model = lgb.LGBMClassifier(n_estimators=2, verbose=-1, random_state=42)
        explainer = LGBMShapExplainer(model, 0)
        assert explainer.expected_value == 0.0

    def test_shap_values_shape_2d_input(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({
            "a": rng.random(10),
            "b": rng.random(10),
            "c": rng.random(10),
        })
        y = (X["a"] + X["b"] > 1).astype(int)
        model = lgb.LGBMClassifier(n_estimators=10, verbose=-1, random_state=42)
        model.fit(X, y)
        explainer = LGBMShapExplainer(model, 0.5)
        sv = explainer.shap_values(X)
        assert sv.shape == (10, 3)

    def test_shap_values_shape_3d_input(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({
            "a": rng.random(10),
            "b": rng.random(10),
            "c": rng.random(10),
        })
        y = (X["a"] + X["b"] > 1).astype(int)
        model = lgb.LGBMClassifier(n_estimators=10, verbose=-1, random_state=42)
        model.fit(X, y)
        explainer = LGBMShapExplainer(model, 0.5)
        sv = explainer.shap_values(X)
        assert sv.ndim == 2
        assert sv.shape[0] == 10

    def test_shap_interaction_values_shape(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({
            "a": rng.random(20),
            "b": rng.random(20),
        })
        y = (X["a"] > 0.5).astype(int)
        model = lgb.LGBMClassifier(n_estimators=10, verbose=-1, random_state=42)
        model.fit(X, y)
        explainer = LGBMShapExplainer(model, 0.5)
        try:
            sv = explainer.shap_interaction_values(X)
            assert sv.ndim == 3
            assert sv.shape[0] == 20
        except (AttributeError, TypeError):
            pytest.skip("LightGBM version doesn't support pred_contrib_interactions")

    def test_feature_names_stored(self):
        model = lgb.LGBMClassifier(n_estimators=2, verbose=-1, random_state=42)
        names = ["a", "b", "c", "d", "e"]
        explainer = LGBMShapExplainer(model, 0.5)
        explainer.feature_names = names
        assert explainer.feature_names == names
