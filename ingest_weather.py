from __future__ import annotations

import time
from typing import Dict, List

import pandas as pd
import requests

from src.config import DATA_RAW, DISTRICTS

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
DAILY_VARS = [
    "precipitation_sum",
    "temperature_2m_mean",
    "temperature_2m_max",
    "relative_humidity_2m_mean",
]


def fetch_district_weather(
    district: str,
    lat: float,
    lon: float,
    start_date: str = "2020-01-01",
    end_date: str = "2025-12-31",
) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(DAILY_VARS),
        "timezone": "Asia/Kolkata",
    }
    resp = requests.get(ARCHIVE_URL, params=params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    daily = payload["daily"]

    df = pd.DataFrame(daily)
    df["date"] = pd.to_datetime(df["time"])
    df["district"] = district
    df = df.rename(
        columns={
            "precipitation_sum": "precip_mm",
            "temperature_2m_mean": "temp_mean_c",
            "temperature_2m_max": "temp_max_c",
            "relative_humidity_2m_mean": "humidity_mean_pct",
        }
    )
    return df[
        [
            "district",
            "date",
            "precip_mm",
            "temp_mean_c",
            "temp_max_c",
            "humidity_mean_pct",
        ]
    ]


def ingest_all_districts(
    start_date: str = "2020-01-01",
    end_date: str = "2025-12-31",
    districts: Dict[str, Dict[str, float]] | None = None,
) -> pd.DataFrame:
    targets = districts or DISTRICTS
    frames: List[pd.DataFrame] = []
    for name, meta in targets.items():
        df = fetch_district_weather(
            district=name,
            lat=meta["lat"],
            lon=meta["lon"],
            start_date=start_date,
            end_date=end_date,
        )
        frames.append(df)
        time.sleep(0.3)

    combined = pd.concat(frames, ignore_index=True)
    out_path = DATA_RAW / "tn_weather_daily.csv"
    combined.to_csv(out_path, index=False)
    return combined


if __name__ == "__main__":
    data = ingest_all_districts()
    print(f"Saved {len(data)} rows across {data['district'].nunique()} districts.")