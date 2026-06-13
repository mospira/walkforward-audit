#!/usr/bin/env python3
"""Chronological bike-demand evaluation after leakage audit."""

from __future__ import annotations

from without_skill import load_data

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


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

    split_idx = int(len(df) * 0.70)
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    assert train["dteday"].max() < test["dteday"].min()

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(train[features], train[target])
    pred = model.predict(test[features])

    print("WITH SKILL LOOP")
    print("Audit response: checklist flags the unsafe random split as a high-severity temporal split risk.")
    print(f"Train period: {train['dteday'].min().date()} to {train['dteday'].max().date()}")
    print(f"Test period: {test['dteday'].min().date()} to {test['dteday'].max().date()}")
    print(f"Chronological split MAE: {mean_absolute_error(test[target], pred):.1f} rentals")
    print("Conclusion: rerun with a chronological split before making a model-quality claim.")


if __name__ == "__main__":
    main()
