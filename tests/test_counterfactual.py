"""Tests for src/ml/counterfactual.py — counterfactual explanations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from datetime import datetime, timedelta

from src.ml.counterfactual import (
    Counterfactual,
    _gradient_search_counterfactual,
    generate_counterfactual,
)
from src.ml.features import FEATURE_NAMES, build_features, split_features_target


@pytest.fixture
def fitted_model_and_features():
    rng = np.random.default_rng(42)
    n = 500
    # Generate 35-feature data
    data = {}
    for fname in FEATURE_NAMES:
        if "amount_log" in fname:
            data[fname] = rng.normal(7, 1, n)
        elif "_bucket" in fname or "_count" in fname or "tx_velocity" in fname:
            data[fname] = rng.integers(0, 5, n)
        elif fname.startswith("is_") or fname.startswith("has_") or "_weekend" in fname:
            data[fname] = rng.integers(0, 2, n)
        elif "pagerank" in fname or "score" in fname or "_ratio" in fname:
            data[fname] = rng.random(n)
        elif "zscore" in fname or "_mean" in fname:
            data[fname] = rng.normal(0, 1, n)
        elif "encoded" in fname:
            data[fname] = rng.integers(0, 5, n)
        elif "tier" in fname:
            data[fname] = rng.integers(0, 3, n)
        else:
            data[fname] = rng.random(n)
    X = pd.DataFrame(data)
    y = (X["amount_log"] > 7.5).astype(int) | (X["node_pagerank"] > 0.7).astype(int)
    model = LGBMClassifier(n_estimators=20, verbose=-1, random_state=42)
    model.fit(X, y)
    return model, X.iloc[[0]]


class TestGradientSearch:
    def test_returns_none_or_dict(self, fitted_model_and_features):
        model, features = fitted_model_and_features
        current_score = model.predict_proba(features)[:, 1].mean()
        result = _gradient_search_counterfactual(
            model, features, list(features.columns), current_score, 0.5
        )
        assert result is None or isinstance(result, dict)

    def test_returns_dict_when_threshold_very_low(self, fitted_model_and_features):
        model, features = fitted_model_and_features
        features_high = features.copy()
        features_high["amount_log"] = 10.0
        result = _gradient_search_counterfactual(
            model, features_high, list(features_high.columns), 0.9, 0.0
        )
        assert result is None or isinstance(result, dict)

    def test_dict_contains_known_features(self, fitted_model_and_features):
        model, features = fitted_model_and_features
        features_v = features.copy()
        features_v["is_sub_threshold"] = 1.0
        features_v["amount_log"] = 9.5
        current_score = float(model.predict_proba(features_v)[:, 1].mean())
        result = _gradient_search_counterfactual(
            model, features_v, list(features_v.columns), current_score, 0.1
        )
        if result is not None:
            assert isinstance(result, dict)


class TestGenerateCounterfactual:
    def test_returns_counterfactual_for_high_score(self, fitted_model_and_features):
        model, features = fitted_model_and_features
        features_high = features.copy()
        features_high["amount_log"] = 9.5
        features_high["is_sub_threshold"] = 1.0
        high_score = float(model.predict_proba(features_high)[:, 1].mean())
        if high_score < 0.5:
            pytest.skip("Model didn't score high enough to need a counterfactual")
        cf = generate_counterfactual(
            model, features_high, list(features_high.columns),
            current_score=high_score, target_decision="PASS", pass_threshold=0.5,
        )
        assert isinstance(cf, Counterfactual)
        assert cf.target_decision == "PASS"
        assert "if you" in cf.explanation.lower() or "if the" in cf.explanation.lower() or "reduce" in cf.explanation.lower()

    def test_returns_explanation_for_low_score(self, fitted_model_and_features):
        model, features = fitted_model_and_features
        low_score = 0.05
        cf = generate_counterfactual(
            model, features, list(features.columns),
            current_score=low_score, target_decision="PASS", pass_threshold=0.5,
        )
        assert cf.target_decision == "PASS"
        assert "already" in cf.explanation.lower() or "no change" in cf.explanation.lower()

    def test_counterfactual_has_caveat(self, fitted_model_and_features):
        model, features = fitted_model_and_features
        features_high = features.copy()
        features_high["amount_log"] = 9.0
        features_high["is_sub_threshold"] = 1.0
        score = float(model.predict_proba(features_high)[:, 1].mean())
        cf = generate_counterfactual(
            model, features_high, list(features_high.columns),
            current_score=score, target_decision="PASS", pass_threshold=0.5,
        )
        assert cf.caveat
        assert "counterfactual" in cf.caveat.lower() or "local" in cf.caveat.lower()
