from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score
from xgboost import XGBClassifier

from src.config import DATA_PROCESSED

MODELS_DIR = Path("models")
FEATURE_COLS = [
    "precip_mm",
    "temp_mean_c",
    "temp_max_c",
    "humidity_mean_pct",
    "precip_lag7",
    "precip_lag14",
    "precip_roll14",
    "temp_lag7",
    "humidity_lag7",
    "dengue_lag7",
    "diarrhea_lag7",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values(["district", "date"]).copy()
    g = out.groupby("district")

    out["precip_lag7"] = g["precip_mm"].shift(7).fillna(0.0)
    out["precip_lag14"] = g["precip_mm"].shift(14).fillna(0.0)
    out["precip_roll14"] = (
        g["precip_mm"].transform(lambda s: s.rolling(14, min_periods=1).sum()).fillna(0.0)
    )
    out["temp_lag7"] = g["temp_mean_c"].shift(7).fillna(out["temp_mean_c"])
    out["humidity_lag7"] = (
        g["humidity_mean_pct"].shift(7).fillna(out["humidity_mean_pct"])
    )
    out["dengue_lag7"] = g["dengue_cases"].shift(7).fillna(0.0)
    out["diarrhea_lag7"] = g["diarrhea_cases"].shift(7).fillna(0.0)

    out["dengue_high_risk"] = (
        out["dengue_cases"]
        >= g["dengue_cases"].transform(lambda s: s.quantile(0.85))
    ).astype(int)
    out["diarrhea_high_risk"] = (
        out["diarrhea_cases"]
        >= g["diarrhea_cases"].transform(lambda s: s.quantile(0.85))
    ).astype(int)
    return out


def _train_binary_xgb(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> Tuple[XGBClassifier, Dict[str, float]]:
    pos = max(int((y_train == 1).sum()), 1)
    neg = max(int((y_train == 0).sum()), 1)
    scale_pos_weight = neg / pos

    model = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_val)[:, 1]
    preds = (probs >= 0.5).astype(int)
    metrics = {
        "roc_auc": float(roc_auc_score(y_val, probs)) if y_val.nunique() > 1 else 0.5,
        "f1": float(f1_score(y_val, preds, zero_division=0)),
    }
    return model, metrics


def train_models() -> Dict[str, Dict[str, float]]:
    data_path = DATA_PROCESSED / "tn_surveillance_daily.csv"
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])

    feat_df = build_features(df)
    cutoff = pd.Timestamp("2025-01-01")
    train_df = feat_df[feat_df["date"] < cutoff]
    val_df = feat_df[feat_df["date"] >= cutoff]

    X_train = train_df[FEATURE_COLS]
    X_val = val_df[FEATURE_COLS]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Dict[str, float]] = {}

    targets: List[Tuple[str, str]] = [
        ("dengue", "dengue_high_risk"),
        ("diarrhea", "diarrhea_high_risk"),
        ("dual_risk", "dual_risk_alert"),
    ]

    for label, col in targets:
        model, metrics = _train_binary_xgb(
            X_train, train_df[col], X_val, val_df[col]
        )
        model.save_model(str(MODELS_DIR / f"xgb_{label}.json"))
        report[label] = metrics

    (MODELS_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    results = train_models()
    print("Training complete:", json.dumps(results, indent=2))