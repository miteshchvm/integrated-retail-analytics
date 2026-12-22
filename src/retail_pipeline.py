"""Reusable helpers for the Integrated Retail Analytics project.

The executed notebook (notebooks/Integrated_Retail_Analytics.ipynb) is the
source of truth for the full analysis. This module packages the pieces that are
useful outside the notebook: loading the saved model, validating an inference
frame against the model's expected feature order, making predictions, and the
evaluation metrics used throughout the project.

Example
-------
    import joblib, pandas as pd
    from retail_pipeline import load_model_bundle, predict_frame

    bundle = load_model_bundle("models")
    df = pd.read_csv("models/sample_features.csv")
    out = predict_frame(bundle, df)
    print(out[["Store", "Dept", "Date", "prediction"]].head())
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_FILE = "best_model.joblib"
METADATA_FILE = "model_metadata.json"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def mae(y, p) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(np.asarray(y, dtype=float) - np.asarray(p, dtype=float))))


def rmse(y, p) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((np.asarray(y, dtype=float) - np.asarray(p, dtype=float)) ** 2)))


def wmae(y, p, holiday) -> float:
    """Walmart weighted MAE: flagged holiday weeks carry weight 5, all others weight 1."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    w = np.where(np.asarray(holiday, dtype=bool), 5, 1)
    return float(np.sum(w * np.abs(y - p)) / np.sum(w))


def wape(y, p) -> float:
    """Weighted absolute percentage error (sum|e| / sum|y|), in percent."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.sum(np.abs(y - p)) / np.sum(np.abs(y)) * 100)


def mape(y, p) -> float:
    """Mean absolute percentage error, in percent (only meaningful at aggregate levels)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    mask = np.abs(y) > 1e-9
    return float(np.mean(np.abs((y[mask] - p[mask]) / y[mask])) * 100)


# ---------------------------------------------------------------------------
# Model bundle and inference
# ---------------------------------------------------------------------------
def load_model_bundle(model_dir: str | Path = MODEL_DIR) -> dict[str, Any]:
    """Load the saved Random Forest model and its metadata.

    Returns a dict with keys ``model``, ``metadata`` and ``features``.
    """
    model_dir = Path(model_dir)
    model = joblib.load(model_dir / MODEL_FILE)
    metadata = json.loads((model_dir / METADATA_FILE).read_text(encoding="utf-8"))
    return {"model": model, "metadata": metadata, "features": list(metadata["features"])}


def validate_feature_frame(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Return the frame re-ordered to the model's expected feature order.

    Raises a clear ValueError if any required feature is missing. The saved
    model was trained on origin-safe F1 features (lags, rolling statistics,
    calendar, store format and lagged external/markdown values); see
    ``models/model_metadata.json`` for the exact list and definitions.
    """
    missing = [c for c in features if c not in frame.columns]
    if missing:
        raise ValueError(
            "Missing required feature column(s): " + ", ".join(missing)
            + ". See models/model_metadata.json for the full feature list and models/sample_features.csv for an example."
        )
    return frame[features].copy()


def predict_frame(bundle: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Add a ``prediction`` column (weekly sales, USD) to a feature frame."""
    X = validate_feature_frame(frame, bundle["features"])
    out = frame.copy()
    out["prediction"] = bundle["model"].predict(X)
    return out
