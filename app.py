from pathlib import Path
import json
import pandas as pd
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="BioPulse Dual-Risk", layout="wide")
st.title("BioPulse Dual-Risk Surveillance")

ROOT = Path(__file__).parent


def resolve_path(*candidates: str) -> Path | None:
    for rel in candidates:
        p = ROOT / rel
        if p.exists():
            return p
    return None


data_path = resolve_path("tn_surveillance_daily.csv", "data/processed/tn_surveillance_daily.csv")
metrics_path = resolve_path("metrics.json", "models/metrics.json")

if data_path:
    df = pd.read_csv(data_path)
    st.subheader("Surveillance Data Preview")
    st.dataframe(df.head(50), use_container_width=True)
else:
    st.warning("tn_surveillance_daily.csv not found.")

if metrics_path:
    st.subheader("Model Metrics")
    st.json(json.loads(metrics_path.read_text(encoding="utf-8")))

model_files = {
    "Dengue": resolve_path("xgb_dengue.json", "models/xgb_dengue.json"),
    "Diarrhea": resolve_path("xgb_diarrhea.json", "models/xgb_diarrhea.json"),
    "Dual Risk": resolve_path("xgb_dual_risk.json", "models/xgb_dual_risk.json"),
}

loaded = []
for label, mpath in model_files.items():
    if mpath:
        booster = xgb.Booster()
        booster.load_model(str(mpath))
        loaded.append(label)

st.caption(f"Loaded XGBoost models: {', '.join(loaded) if loaded else 'none'}")
