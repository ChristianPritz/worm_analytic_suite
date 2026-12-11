"""Train and apply a small four-class classifier for 14 worm shape metrics.

The held-out test set is touched only after model selection on validation data.
The input .npy file contains Python objects, so load only files you trust.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


CLASSES = (0, 1, 2, 3)
FEATURE_COUNT = 14


def _features(values):
    """Check the feature contract at both training and inference time."""
    features = np.asarray(values, dtype=np.float64)
    if features.ndim == 1:
        features = features.reshape(1, -1)
    if features.ndim != 2 or features.shape[1] != FEATURE_COUNT:
        raise ValueError(f"Expected an (n, {FEATURE_COUNT}) metric matrix")
    if not np.isfinite(features).all():
        raise ValueError("Metric matrix contains NaN or infinite values")
    return features


def load_data(path):
    """Read metric matrix at index 1 and integer class labels at index 4."""
    data = np.load(path, allow_pickle=True)
    if len(data) <= 4:
        raise ValueError("Expected a list with metrics at index 1 and labels at index 4")
    features = _features(data[1])
    raw_labels = np.asarray(data[4])
    if raw_labels.shape != (len(features),) or not np.isfinite(raw_labels).all():
        raise ValueError("Labels must be a finite vector aligned with the metric rows")
    if not np.all(np.isin(raw_labels, CLASSES)):
        raise ValueError("Labels must be integers from 0 through 3")
    labels = raw_labels.astype(np.int64)
    if set(np.unique(labels)) != set(CLASSES):
        raise ValueError("Training data must contain every class from 0 through 3")
    return features, labels


def split_data(features, labels, seed=42):
    """Create stratified 60/20/20 train, validation, and untouched test sets."""
    indices = np.arange(len(labels))
    train_val, test = train_test_split(
        indices, test_size=0.20, stratify=labels, random_state=seed
    )
    train, validation = train_test_split(
        train_val, test_size=0.25, stratify=labels[train_val], random_state=seed
    )
    return {name: (features[index], labels[index], index)
            for name, index in (("train", train), ("validation", validation), ("test", test))}


def _candidates(seed):
    """Small, fixed search over simple supervised models."""
    return {
        "random_forest": make_pipeline(
            VarianceThreshold(), RandomForestClassifier(
                n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                n_jobs=-1, random_state=seed)),
        "extra_trees": make_pipeline(
            VarianceThreshold(), ExtraTreesClassifier(
                n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                n_jobs=-1, random_state=seed)),
        "hist_gradient_boosting": make_pipeline(
            VarianceThreshold(), HistGradientBoostingClassifier(
                max_iter=150, max_leaf_nodes=15, l2_regularization=1.0,
                random_state=seed)),
        "rbf_svm": make_pipeline(
            VarianceThreshold(), StandardScaler(), SVC(C=2.0, class_weight="balanced")),
        "logistic_regression": make_pipeline(
            VarianceThreshold(), StandardScaler(), LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=2000)),
    }


def _scores(actual, predicted):
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=CLASSES,
                                   average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(actual, predicted, labels=CLASSES,
                                      average="weighted", zero_division=0)),
    }


def train_and_evaluate(data_path, model_path, report_path, seed=42):
    """Select on validation, refit on train + validation, then score test once.

    Writes a joblib model and a JSON report; returns the same report as a dict.
    """
    features, labels = load_data(data_path)
    splits = split_data(features, labels, seed=seed)
    x_train, y_train, _ = splits["train"]
    x_val, y_val, _ = splits["validation"]
    x_test, y_test, _ = splits["test"]

    validation = {}
    for name, candidate in _candidates(seed).items():
        candidate.fit(x_train, y_train)
        validation[name] = _scores(y_val, candidate.predict(x_val))
    # Macro F1 gives rare classes equal weight; accuracy breaks a tie.
    chosen = max(validation, key=lambda name: (validation[name]["macro_f1"],
                                               validation[name]["accuracy"]))
    model = _candidates(seed)[chosen]
    model.fit(np.vstack((x_train, x_val)), np.concatenate((y_train, y_val)))
    test_predictions = model.predict(x_test)

    model_path = Path(model_path)
    report_path = Path(report_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_count": FEATURE_COUNT,
                 "classes": CLASSES, "selected_model": chosen}, model_path)
    report = {
        "data_path": str(Path(data_path).resolve()),
        "model_path": str(model_path.resolve()),
        "seed": seed,
        "split_counts": {name: {str(class_id): int(np.sum(part[1] == class_id))
                                for class_id in CLASSES} for name, part in splits.items()},
        "selected_model": chosen,
        "validation_candidates": validation,
        "test": {**_scores(y_test, test_predictions),
                 "per_class": classification_report(y_test, test_predictions,
                    labels=CLASSES, output_dict=True, zero_division=0),
                 "confusion_matrix": confusion_matrix(y_test, test_predictions,
                                                        labels=CLASSES).tolist()},
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_classifier(model_path):
    """Load a classifier saved by train_and_evaluate (trusted files only)."""
    artifact = joblib.load(model_path)
    if artifact.get("feature_count") != FEATURE_COUNT or tuple(artifact.get("classes", ())) != CLASSES:
        raise ValueError("Incompatible artifact classifier")
    return artifact["model"]


def predict(metrics, model):
    """Classify one 14-value vector or an (n, 14) matrix; return integer labels."""
    return model.predict(_features(metrics)).astype(np.int64)
