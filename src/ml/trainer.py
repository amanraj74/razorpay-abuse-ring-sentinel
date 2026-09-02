"""LightGBM training pipeline with SMOTE-on-train-only and time-series CV."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import TimeSeriesSplit

from src.ml.features import FEATURE_NAMES


@dataclass
class TrainingConfig:
    objective: str = "binary"
    n_estimators: int = 500
    learning_rate: float = 0.05
    num_leaves: int = 31
    max_depth: int = 6
    min_child_samples: int = 20
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.1
    reg_lambda: float = 0.1
    random_state: int = 42
    n_jobs: int = -1
    verbose: int = -1
    early_stopping_rounds: int = 50
    smote_target_ratio: float = 0.15
    cv_n_splits: int = 5
    metric: tuple[str, ...] = ("binary_logloss", "auc")


@dataclass
class CVScores:
    auc: list[float] = field(default_factory=list)
    precision: list[float] = field(default_factory=list)
    recall: list[float] = field(default_factory=list)
    average_precision: list[float] = field(default_factory=list)


def _apply_smote(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    target_ratio: float,
) -> tuple[pd.DataFrame, pd.Series]:
    """Apply SMOTE oversampling to the training set.

    SMOTE only on training data — never on validation or test sets.
    """
    fraud_count = int(y_train.sum())
    non_fraud_count = int((y_train == 0).sum())
    if fraud_count == 0:
        return X_train, y_train

    target_minority = max(1, int(non_fraud_count * target_ratio))
    if target_minority <= fraud_count:
        return X_train, y_train

    smote = SMOTE(
        sampling_strategy={1: target_minority},
        random_state=42,
        k_neighbors=min(5, fraud_count - 1),
    )
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    return pd.DataFrame(X_resampled, columns=X_train.columns), pd.Series(y_resampled)


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    config: TrainingConfig | None = None,
) -> lgb.LGBMClassifier:
    """Train a LightGBM classifier with SMOTE + early stopping."""
    config = config or TrainingConfig()

    X_resampled, y_resampled = _apply_smote(X_train, y_train, config.smote_target_ratio)

    fraud_count = int(y_train.sum())
    non_fraud_count = int((y_train == 0).sum())
    scale_pos_weight = non_fraud_count / max(fraud_count, 1)

    model = lgb.LGBMClassifier(
        objective=config.objective,
        metric=list(config.metric),
        n_estimators=config.n_estimators,
        learning_rate=config.learning_rate,
        num_leaves=config.num_leaves,
        max_depth=config.max_depth,
        min_child_samples=config.min_child_samples,
        subsample=config.subsample,
        colsample_bytree=config.colsample_bytree,
        reg_alpha=config.reg_alpha,
        reg_lambda=config.reg_lambda,
        scale_pos_weight=scale_pos_weight,
        random_state=config.random_state,
        n_jobs=config.n_jobs,
        verbose=config.verbose,
    )

    model.fit(
        X_resampled,
        y_resampled,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=config.early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )
    return model


def cross_validate_model(
    X: pd.DataFrame,
    y: pd.Series,
    config: TrainingConfig | None = None,
) -> CVScores:
    """5-fold time-series cross-validation. Returns per-fold AUC/P/R scores."""
    config = config or TrainingConfig()
    scores = CVScores()
    tscv = TimeSeriesSplit(n_splits=config.cv_n_splits)

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        X_fold_train = X.iloc[train_idx]
        X_fold_val = X.iloc[val_idx]
        y_fold_train = y.iloc[train_idx]
        y_fold_val = y.iloc[val_idx]

        model = train_model(X_fold_train, y_fold_train, X_fold_val, y_fold_val, config)
        y_pred_proba = model.predict_proba(X_fold_val)[:, 1]

        from sklearn.metrics import (
            average_precision_score,
            precision_score,
            recall_score,
            roc_auc_score,
        )

        scores.auc.append(float(roc_auc_score(y_fold_val, y_pred_proba)))
        scores.average_precision.append(float(average_precision_score(y_fold_val, y_pred_proba)))

        y_pred = (y_pred_proba >= 0.5).astype(int)
        scores.precision.append(float(precision_score(y_fold_val, y_pred, zero_division=0)))
        scores.recall.append(float(recall_score(y_fold_val, y_pred, zero_division=0)))

    return scores


def save_model(
    model: lgb.LGBMClassifier,
    output_dir: Path,
    feature_names: list[str],
    training_metadata: dict,
) -> dict[str, Path]:
    """Persist model, feature list, and metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "lgbm_risk_scorer.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    metadata_path = output_dir / "model_metadata.json"
    metadata = {
        "model_version": training_metadata.get("model_version", "v0.1.0"),
        "trained_at": datetime.utcnow().isoformat(),
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "training_set_size": training_metadata.get("training_set_size", 0),
        "fraud_rate": training_metadata.get("fraud_rate", 0.0),
        "best_iteration": int(model.best_iteration_) if hasattr(model, "best_iteration_") else None,
        "metrics": training_metadata.get("metrics", {}),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return {"model": model_path, "metadata": metadata_path}


def compute_feature_importance(model: lgb.LGBMClassifier) -> pd.DataFrame:
    """Return feature importance as a DataFrame sorted by gain."""
    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame(columns=["feature", "importance"])

    importance = model.feature_importances_
    df = pd.DataFrame({
        "feature": FEATURE_NAMES[: len(importance)],
        "importance": importance,
    })
    return df.sort_values("importance", ascending=False).reset_index(drop=True)