"""Tests for src/ml/trainer.py — LightGBM training, CV, save/load."""

from __future__ import annotations

import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src.ml.trainer import (
    TrainingConfig,
    _apply_smote,
    compute_feature_importance,
    cross_validate_model,
    save_model,
    train_model as train_lgbm,
)


@pytest.fixture
def sample_training_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    n = 500
    X = pd.DataFrame({
        "f1": rng.normal(0, 1, n),
        "f2": rng.normal(0, 1, n),
        "f3": rng.normal(0, 1, n),
    })
    y = (X["f1"] + X["f2"] > 0.5).astype(int)
    split = int(n * 0.8)
    return X.iloc[:split], y.iloc[:split], X.iloc[split:], y.iloc[split:]


class TestTrainingConfig:
    def test_default_values(self):
        c = TrainingConfig()
        assert c.n_estimators == 500
        assert c.learning_rate == 0.05
        assert c.num_leaves == 31
        # scale_pos_weight is computed at training time, not stored on the config

    def test_custom_values(self):
        c = TrainingConfig(n_estimators=100, learning_rate=0.1, num_leaves=15)
        assert c.n_estimators == 100
        assert c.learning_rate == 0.1
        assert c.num_leaves == 15


class TestSmote:
    def test_no_op_when_fraud_already_sufficient(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"a": rng.random(100), "b": rng.random(100)})
        y = pd.Series([0] * 50 + [1] * 50)
        Xr, yr = _apply_smote(X, y, target_ratio=0.15)
        assert len(Xr) == len(X)
        assert len(yr) == len(y)

    def test_oversamples_when_fraud_rare(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame({"a": rng.random(200), "b": rng.random(200)})
        y = pd.Series([0] * 195 + [1] * 5)
        Xr, yr = _apply_smote(X, y, target_ratio=0.15)
        assert yr.sum() > 5
        assert len(yr) > len(y)

    def test_handles_zero_fraud(self):
        X = pd.DataFrame({"a": [1, 2, 3]})
        y = pd.Series([0, 0, 0])
        Xr, yr = _apply_smote(X, y, target_ratio=0.15)
        assert len(Xr) == 3
        assert yr.sum() == 0


class TestTrainLgbm:
    def test_returns_trained_model(self, sample_training_data):
        X_tr, y_tr, X_val, y_val = sample_training_data
        model = train_lgbm(X_tr, y_tr, X_val, y_val)
        assert isinstance(model, lgb.LGBMClassifier)
        assert model.predict_proba(X_val).shape == (len(X_val), 2)

    def test_handles_imbalanced_classes(self, sample_training_data):
        X_tr, y_tr, X_val, y_val = sample_training_data
        y_tr_imbalanced = y_tr.copy()
        y_tr_imbalanced.iloc[:5] = 0
        model = train_lgbm(X_tr, y_tr_imbalanced, X_val, y_val)
        proba = model.predict_proba(X_val)[:, 1]
        assert (proba >= 0).all() and (proba <= 1).all()

    def test_uses_smote_when_minority_low(self, sample_training_data):
        X_tr, y_tr, X_val, y_val = sample_training_data
        y_tr_rare = pd.Series([0] * (len(y_tr) - 3) + [1] * 3)
        y_tr_rare.index = y_tr.index
        model = train_lgbm(X_tr, y_tr_rare, X_val, y_val)
        assert model is not None


class TestCrossValidate:
    def test_runs_n_splits(self, sample_training_data):
        X_tr, y_tr, _, _ = sample_training_data
        scores = cross_validate_model(X_tr, y_tr, TrainingConfig(cv_n_splits=3))
        assert len(scores.auc) == 3
        assert len(scores.average_precision) == 3
        assert len(scores.precision) == 3
        assert len(scores.recall) == 3

    def test_scores_in_valid_range(self, sample_training_data):
        X_tr, y_tr, _, _ = sample_training_data
        scores = cross_validate_model(X_tr, y_tr, TrainingConfig(cv_n_splits=3))
        for auc in scores.auc:
            assert 0.0 <= auc <= 1.0
        for ap in scores.average_precision:
            assert 0.0 <= ap <= 1.0


class TestSaveModel:
    def test_saves_model_and_metadata(self, tmp_path, sample_training_data):
        X_tr, y_tr, X_val, y_val = sample_training_data
        model = train_lgbm(X_tr, y_tr, X_val, y_val)

        paths = save_model(
            model, tmp_path, ["f1", "f2", "f3"],
            {"model_version": "v9.9.9-test", "training_set_size": 100,
             "fraud_rate": 0.5, "metrics": {}},
        )

        assert paths["model"].exists()
        assert paths["metadata"].exists()

        with open(paths["model"], "rb") as f:
            loaded = pickle.load(f)
        assert isinstance(loaded, lgb.LGBMClassifier)

        import json
        meta = json.loads(paths["metadata"].read_text())
        assert meta["model_version"] == "v9.9.9-test"
        assert meta["feature_count"] == 3
        assert meta["feature_names"] == ["f1", "f2", "f3"]
        assert "trained_at" in meta

    def test_creates_output_dir(self, tmp_path, sample_training_data):
        X_tr, y_tr, X_val, y_val = sample_training_data
        model = train_lgbm(X_tr, y_tr, X_val, y_val)

        nested = tmp_path / "nested" / "models"
        save_model(model, nested, ["f1", "f2", "f3"], {"model_version": "v1"})
        assert nested.exists()


class TestComputeFeatureImportance:
    def test_returns_dataframe(self, sample_training_data):
        X_tr, y_tr, X_val, y_val = sample_training_data
        model = train_lgbm(X_tr, y_tr, X_val, y_val)
        df = compute_feature_importance(model)
        assert isinstance(df, pd.DataFrame)
        assert "feature" in df.columns
        assert "importance" in df.columns
        assert len(df) == 3

    def test_sorted_descending(self, sample_training_data):
        X_tr, y_tr, X_val, y_val = sample_training_data
        model = train_lgbm(X_tr, y_tr, X_val, y_val)
        df = compute_feature_importance(model)
        importances = df["importance"].tolist()
        assert importances == sorted(importances, reverse=True)
