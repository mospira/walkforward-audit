#!/usr/bin/env python3
"""Weather forecast with point-in-time-safe imputation."""

from __future__ import annotations

from without_skill import load_data

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error


def make_dataset() -> pd.DataFrame:
    df = load_data()
    df["target_temp_max"] = df["temp_max"].shift(-1)
    df["lag_temp_max"] = df["temp_max"].shift(1)
    df["lag_temp_min"] = df["temp_min"].shift(1)
    df["lag_wind"] = df["wind"].shift(1)
    df["weekly_temp_mean"] = df["temp_max"].rolling(7).mean().shift(1)

    df.loc[df.index % 9 == 0, "lag_wind"] = pd.NA
    df["lag_wind_imputed"] = df["lag_wind"].ffill()
    return df.dropna().copy()


def main() -> None:
    df = make_dataset()
    features = ["lag_temp_max", "lag_temp_min", "lag_wind_imputed", "weekly_temp_mean"]
    split_idx = int(len(df) * 0.75)
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    assert train["date"].max() < test["date"].min()

    model = Ridge(alpha=1.0)
    model.fit(train[features], train["target_temp_max"])
    pred = model.predict(test[features])

    print("WITH SKILL LOOP")
    print("Audit response: checklist flags future backfill as a high-severity imputation risk.")
    print(f"Test period: {test['date'].min().date()} to {test['date'].max().date()}")
    print(f"MAE with past-only forward fill: {mean_absolute_error(test['target_temp_max'], pred):.2f} C")
    print("Conclusion: use point-in-time-safe imputation and rerun before trusting the score.")


if __name__ == "__main__":
    main()
