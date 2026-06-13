#!/usr/bin/env python3
"""Monthly passenger forecast after removing the future feature."""

from __future__ import annotations

from without_skill import load_data

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


def make_dataset():
    df = load_data()
    df["lag_1"] = df["Passengers"].shift(1)
    df["lag_12"] = df["Passengers"].shift(12)
    df["rolling_3"] = df["Passengers"].rolling(3).mean().shift(1)
    df = df.dropna().copy()
    return df


def main() -> None:
    df = make_dataset()
    features = ["lag_1", "lag_12", "rolling_3"]
    split_idx = int(len(df) * 0.70)
    train = df.iloc[:split_idx]
    test = df.iloc[split_idx:]
    assert train["Month"].max() < test["Month"].min()

    model = LinearRegression()
    model.fit(train[features], train["Passengers"])
    pred = model.predict(test[features])

    print("WITH SKILL LOOP")
    print("Audit response: checklist flags the future lead feature as unavailable at prediction time.")
    print(f"Test period: {test['Month'].min().date()} to {test['Month'].max().date()}")
    print(f"Chronological test MAE after removing future feature: {mean_absolute_error(test['Passengers'], pred):.1f} passengers")
    print("Conclusion: the original holdout score depended on information unavailable at prediction time.")


if __name__ == "__main__":
    main()
