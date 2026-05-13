"""Reusable sklearn pipeline factory + train/score helpers.

Project 7 imports `make_pipeline` and `train_and_score` from this
module, so the breast-cancer triage workflow uses *the same*
classical-ML branch as this project.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


SEED = 42


def make_pipeline(model_name: str) -> Pipeline:
    """Return a fresh fit-ready Pipeline for one of the four baseline models."""
    model_name = model_name.lower()
    if model_name in {"lr", "logistic", "logistic_regression"}:
        clf = LogisticRegression(max_iter=2000, random_state=SEED)
    elif model_name in {"knn", "k_nearest"}:
        clf = KNeighborsClassifier(n_neighbors=5)
    elif model_name in {"rf", "random_forest"}:
        clf = RandomForestClassifier(n_estimators=300, random_state=SEED)
    elif model_name in {"svm", "svc"}:
        clf = SVC(probability=True, random_state=SEED)
    else:
        raise ValueError(f"unknown model_name {model_name!r}")
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


@dataclass
class EvalScores:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float

    def as_dict(self) -> dict[str, float]:
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "roc_auc": self.roc_auc,
            "pr_auc": self.pr_auc,
        }


def train_and_score(
    pipe: Pipeline,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    positive_label: int = 0,  # malignant == 0 in sklearn's load_breast_cancer
) -> EvalScores:
    """Fit `pipe` on (X_train, y_train), then evaluate on (X_test, y_test).

    Positive class is the *malignant* class (label 0 in load_breast_cancer).
    All scores are computed against that class.
    """
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, list(pipe.classes_).index(positive_label)]
    return EvalScores(
        accuracy=accuracy_score(y_test, y_pred),
        precision=precision_score(y_test, y_pred, pos_label=positive_label),
        recall=recall_score(y_test, y_pred, pos_label=positive_label),
        f1=f1_score(y_test, y_pred, pos_label=positive_label),
        roc_auc=roc_auc_score(1 - y_test if positive_label == 0 else y_test, y_proba),
        pr_auc=average_precision_score(
            1 - y_test if positive_label == 0 else y_test, y_proba
        ),
    )
