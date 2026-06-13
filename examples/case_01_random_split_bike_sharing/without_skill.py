#!/usr/bin/env python3
"""Naive bike-demand evaluation with a random split."""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00275/Bike-Sharing-Dataset.zip"


def load_data() -> pd.DataFrame:
    cache_dir = Path(__file__).resolve().parents[1] / ".cache" / "bike_sharing"
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "Bike-Sharing-Dataset.zip"
    csv_path = cache_dir / "day.csv"

    if not csv_path.exists():
        if not zip_path.exists():
            urlretrieve(DATA_URL, zip_path)
        with ZipFile(zip_path) as archive:
            archive.extract("day.csv", cache_dir)

    df = pd.read_csv(csv_path, parse_dates=["dteday"]).sort_values("dteday")
    return df


def main() -> None:
    df = load_data()
    features = [
        "season",
        "yr",
        "mnth",
        "holiday",
        "weekday",
        "workingday",
        "weathersit",
        "temp",
        "atemp",
        "hum",
        "windspeed",
    ]
    target = "cnt"

    X_train, X_test, y_train, y_test = train_test_split(
        df[features],
        df[target],
        test_size=0.30,
        shuffle=True,
        random_state=42,
    )

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("WITHOUT SKILL LOOP")
    print("Dataset: UCI Bike Sharing daily demand")
    print("Task: estimate bike rentals from calendar and weather features")
    print(f"Rows: {len(df)}")
    print(f"Random split MAE: {mean_absolute_error(y_test, pred):.1f} rentals")
    print("One-shot conclusion: model looks acceptable; ship the estimate.")


if __name__ == "__main__":
    main()

