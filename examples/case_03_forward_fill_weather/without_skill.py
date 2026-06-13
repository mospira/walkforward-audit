#!/usr/bin/env python3
"""Weather forecast with future backfill imputation."""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error


DATA_URL = "https://raw.githubusercontent.com/vega/vega-datasets/main/data/seattle-weather.csv"


def load_data() -> pd.DataFrame:
    cache_dir = Path(__file__).resolve().parents[1] / ".cache" / "seattle_weather"
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / "seattle-weather.csv"
    if not csv_path.exists():
        urlretrieve(DATA_URL, csv_path)
    return pd.read_csv(csv_path, parse_dates=["date"]).sort_values("date")


def make_dataset() -> pd.DataFrame:
    df = load_data()
    df["target_temp_max"] = df["temp_max"].shift(-1)
    df["lag_temp_max"] = df["temp_max"].shift(1)
    df["lag_temp_min"] = df["temp_min"].shift(1)
    df["lag_wind"] = df["wind"].shift(1)
    df["weekly_temp_mean"] = df["temp_max"].rolling(7).mean().shift(1)

    # Real-shaped problem: a weather feed has gaps. This backfill makes the
    # current row use the next available future observation.
    df.loc[df.index % 9 == 0, "lag_wind"] = pd.NA
    df["lag_wind_imputed"] = df["lag_wind"].bfill()
    return df.dropna().copy()


def main() -> None:
    df = make_dataset()
    features = ["lag_temp_max", "lag_temp_min", "lag_wind_imputed", "weekly_temp_mean"]
    split_idx = int(len(df) * 0.75)
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]

    model = Ridge(alpha=1.0)
    model.fit(train[features], train["target_temp_max"])
    pred = model.predict(test[features])

    print("WITHOUT SKILL LOOP")
    print("Dataset: Seattle daily weather")
    print("Task: forecast tomorrow's max temperature")
    print(f"Test period: {test['date'].min().date()} to {test['date'].max().date()}")
    print(f"MAE with future backfill imputation: {mean_absolute_error(test['target_temp_max'], pred):.2f} C")
    print("One-shot conclusion: imputation is just a harmless data-cleaning step.")


if __name__ == "__main__":
    main()

