from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, DATA_RAW, DISTRICTS


def generate_surveillance_data(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    weather_path = DATA_RAW / "tn_weather_daily.csv"
    df = pd.read_csv(weather_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["district", "date"]).reset_index(drop=True)

    precip_lag14 = df.groupby("district")["precip_mm"].shift(14).fillna(0.0)
    temp_lag7 = df.groupby("district")["temp_mean_c"].shift(7).fillna(df["temp_mean_c"])
    humidity_lag7 = (
        df.groupby("district")["humidity_mean_pct"]
        .shift(7)
        .fillna(df["humidity_mean_pct"])
    )

    district_pop = df["district"].map(
        {name: meta.get("population", 2_500_000) for name, meta in DISTRICTS.items()}
    )

    # Vector-borne (dengue-like) risk signal: warm, humid, lagged rainfall
    vb_rate = np.clip(
        0.15
        + 0.008 * np.clip(precip_lag14, 0, 120)
        + 0.04 * np.clip(humidity_lag7 - 60, -20, 35)
        + 0.05 * np.maximum(0.0, 33.0 - np.abs(temp_lag7 - 28.0)),
        0.05,
        8.0,
    )
    df["dengue_cases"] = rng.poisson(lam=vb_rate * (district_pop / 1_000_000))

    # Waterborne (acute diarrheal) risk signal: heavy rain & heat spikes
    wb_rate = np.clip(
        0.25
        + 0.015 * np.clip(df["precip_mm"].fillna(0), 0, 150)
        + 0.06 * np.maximum(0.0, df["temp_max_c"].fillna(30) - 34.0),
        0.1,
        12.0,
    )
    df["diarrhea_cases"] = rng.poisson(lam=wb_rate * (district_pop / 1_000_000))

    df["dual_risk_alert"] = (
        (df["dengue_cases"] >= df.groupby("district")["dengue_cases"].transform(lambda s: s.quantile(0.85)))
        & (df["diarrhea_cases"] >= df.groupby("district")["diarrhea_cases"].transform(lambda s: s.quantile(0.85)))
    ).astype(int)

    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    out_path = DATA_PROCESSED / "tn_surveillance_daily.csv"
    df.to_csv(out_path, index=False)
    return df


if __name__ == "__main__":
    data = generate_surveillance_data()
    print(f"Generated {len(data)} surveillance rows across {data['district'].nunique()} districts.")