#!/usr/bin/env python3
"""Monthly passenger forecast with an accidentally included future feature."""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


DATA_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"


def load_data() -> pd.DataFrame:
    cache_dir = Path(__file__).resolve().parents[1] / ".cache" / "airline_passengers"
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / "airline-passengers.csv"
    if not csv_path.exists():
        urlretrieve(DATA_URL, csv_path)
    return pd.read_csv(csv_path, parse_dates=["Month"]).sort_values("Month")


def make_dataset() -> pd.DataFrame:
    df = load_data()
    df["lag_1"] = df["Passengers"].shift(1)
    df["lag_12"] = df["Passengers"].shift(12)
    df["rolling_3"] = df["Passengers"].rolling(3).mean().shift(1)
    df["next_month_passengers"] = df["Passengers"].shift(-1)
    df = df.dropna().copy()
    return df


def main() -> None:
    df = make_dataset()
    features = ["lag_1", "lag_12", "rolling_3", "next_month_passengers"]
    split_idx = int(len(df) * 0.70)
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]

    model = LinearRegression()
    model.fit(train[features], train["Passengers"])
    pred = model.predict(test[features])

    print("WITHOUT SKILL LOOP")
    print("Dataset: monthly airline passengers")
    print("Task: forecast monthly passengers from lag features")
    print(f"Test period: {test['Month'].min().date()} to {test['Month'].max().date()}")
    print(f"Chronological test MAE with future feature: {mean_absolute_error(test['Passengers'], pred):.1f} passengers")
    print("One-shot conclusion: the model is very accurate on the holdout.")


if __name__ == "__main__":
    main()
