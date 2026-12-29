import json
from pathlib import Path

import pandas as pd
import streamlit as st
import xgboost as xgb

st.set_page_config(
    page_title="BioPulse Dual-Risk Surveillance",
    layout="wide",
)
st.title("BioPulse Dual-Risk Surveillance")

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "tn_surveillance_daily.csv"
METRICS_PATH = ROOT / "metrics.json"


@st.cache_data
def load_surveillance_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["district", "date"]).reset_index(drop=True)


@st.cache_data
def load_metrics(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_models(root: Path) -> dict:
    models = {}
    for name, filename in [
        ("Dengue", "xgb_dengue.json"),
        ("Diarrhea", "xgb_diarrhea.json"),
        ("Dual Risk", "xgb_dual_risk.json"),
    ]:
        model_path = root / filename
        if model_path.exists():
            booster = xgb.Booster()
            booster.load_model(str(model_path))
            models[name] = booster
    return models


if not CSV_PATH.exists():
    st.error(f"Missing `{CSV_PATH.name}` in repository root.")
    st.stop()

df = load_surveillance_data(CSV_PATH)
metrics_data = load_metrics(METRICS_PATH)
models = load_models(ROOT)

# Sidebar filters
st.sidebar.header("Filters")
districts = sorted(df["district"].dropna().unique().tolist())
selected_district = st.sidebar.selectbox("City / District", districts)

district_df = df[df["district"] == selected_district].copy()
min_date = district_df["date"].min().date()
max_date = district_df["date"].max().date()

date_range = st.sidebar.slider(
    "Timeline (Date Range)",
    min_value=min_date,
    max_value=max_date,
    value=(min_date, max_date),
)

start_dt, end_dt = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
filtered_df = district_df[
    (district_df["date"] >= start_dt) & (district_df["date"] <= end_dt)
].copy()

# Compute normalized risk series for the 3-series trend graph
if "dengue_cases" in filtered_df.columns:
    max_dengue = max(float(district_df["dengue_cases"].max()), 1.0)
    filtered_df["dengue_risk"] = (filtered_df["dengue_cases"] / max_dengue).round(4)
else:
    filtered_df["dengue_risk"] = 0.0

if "diarrhea_cases" in filtered_df.columns:
    max_diarrhea = max(float(district_df["diarrhea_cases"].max()), 1.0)
    filtered_df["diarrhea_risk"] = (
        filtered_df["diarrhea_cases"] / max_diarrhea
    ).round(4)
else:
    filtered_df["diarrhea_risk"] = 0.0

if "dual_risk_alert" in filtered_df.columns:
    filtered_df["dual_risk_prob"] = (
        filtered_df["dual_risk_alert"].astype(float).clip(0.0, 1.0)
    )
else:
    filtered_df["dual_risk_prob"] = (
        filtered_df[["dengue_risk", "diarrhea_risk"]].mean(axis=1).round(4)
    )

# 3-series risk trend graph
st.subheader(f"Risk Trend — {selected_district}")
if not filtered_df.empty:
    chart_df = filtered_df.set_index("date")[
        ["dengue_risk", "diarrhea_risk", "dual_risk_prob"]
    ]
    st.line_chart(chart_df, width="stretch")
else:
    st.info("No surveillance records in the selected date range.")

# Validation metrics summary (nested metrics.json mapping)
st.subheader("Model Metrics")
metric_rows = []
if isinstance(metrics_data, dict):
    for key, label in [
        ("dengue", "dengue_risk"),
        ("diarrhea", "diarrhea_risk"),
        ("dual_risk", "dual_risk_prob"),
    ]:
        block = metrics_data.get(key)
        if isinstance(block, dict):
            metric_rows.append(
                {
                    "metric": label,
                    "roc_auc": round(float(block.get("roc_auc", 0.0)), 4),
                    "f1": round(float(block.get("f1", 0.0)), 4),
                }
            )

if metric_rows:
    metrics_table = pd.DataFrame(metric_rows)
    col_table, col_chart = st.columns([1, 1])
    with col_table:
        st.dataframe(metrics_table, width="stretch", hide_index=True)
    with col_chart:
        st.bar_chart(
            metrics_table.set_index("metric")[["roc_auc", "f1"]],
            width="stretch",
        )
else:
    st.info("No nested `dengue` / `diarrhea` / `dual_risk` metrics found in `metrics.json`.")

# Timeline & Metrics Table
st.subheader("Timeline & Metrics Table")
display_df = filtered_df.copy()
display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
st.dataframe(display_df, width="stretch", hide_index=True)

if models:
    st.caption(f"Loaded XGBoost models: {', '.join(models.keys())}")