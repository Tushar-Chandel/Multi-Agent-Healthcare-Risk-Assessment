"""Shared helpers: build a preprocessing+model pipeline, evaluate, save."""
import json
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score, classification_report, accuracy_score, f1_score
from src.config import MODELS


def make_pipeline(numeric, categorical, model):
    pre = ColumnTransformer([
        ("num", "passthrough", numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def evaluate_binary(pipe, X_test, y_test):
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {"roc_auc": round(roc_auc_score(y_test, proba), 4),
               "accuracy": round(accuracy_score(y_test, pred), 4),
               "f1": round(f1_score(y_test, pred), 4)}
    print(classification_report(y_test, pred, digits=3))
    print(metrics)
    return metrics


def evaluate_multiclass(pipe, X_test, y_test, labels):
    pred = pipe.predict(X_test)
    metrics = {"accuracy": round(accuracy_score(y_test, pred), 4),
               "macro_f1": round(f1_score(y_test, pred, average="macro"), 4)}
    print(classification_report(y_test, pred, target_names=labels, digits=3))
    print(metrics)
    return metrics


def save(pipe, name, features, metrics, extra=None):
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODELS / f"{name}.pkl")
    meta = {"features": features, "metrics": metrics, **(extra or {})}
    (MODELS / f"{name}_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"saved models/{name}.pkl")
