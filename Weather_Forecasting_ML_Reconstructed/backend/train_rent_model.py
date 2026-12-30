"""Rent estimator model.

Real data (recommended):
  1. Kaggle se "House Rent Prediction Dataset" (House_Rent_Dataset.csv) download karo.
  2. python train_rent_model.py --data data/House_Rent_Dataset.csv

Demo mode (sirf testing ke liye, NAKLI data):
  python train_rent_model.py --demo
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CAT = ["City", "Furnishing Status"]
NUM = ["BHK", "Size", "Bathroom"]
OUT = Path(__file__).resolve().parent / "models" / "rent_model.joblib"


def demo_data(n=4000, seed=42):
    rng = np.random.default_rng(seed)
    rate = {"Mumbai": 90, "Delhi": 42, "Bangalore": 38, "Chennai": 30, "Hyderabad": 30, "Kolkata": 24}
    furn = {"Unfurnished": 0.9, "Semi-Furnished": 1.0, "Furnished": 1.2}
    city = rng.choice(list(rate), n)
    bhk = rng.integers(1, 5, n)
    size = (bhk * rng.integers(300, 450, n)).astype(int)
    bath = np.clip(bhk + rng.integers(-1, 2, n), 1, 5)
    fs = rng.choice(list(furn), n)
    rent = np.array([rate[c] * s * furn[f] * rng.normal(1, 0.12) for c, s, f in zip(city, size, fs)])
    return pd.DataFrame({"City": city, "BHK": bhk, "Size": size, "Bathroom": bath,
                         "Furnishing Status": fs, "Rent": rent.round(-2)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        df, source = demo_data(), "demo (synthetic data, not real rents)"
    elif a.data:
        df, source = pd.read_csv(a.data), f"kaggle:{Path(a.data).name}"
    else:
        ap.error("Use --data <csv> or --demo")

    df = df.dropna(subset=CAT + NUM + ["Rent"])
    df = df[(df["Rent"].between(1000, 500000)) & (df["Size"].between(100, 5000))]  # outliers hatao

    X, y = df[CAT + NUM], np.log1p(df["Rent"])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CAT)], remainder="passthrough")
    pipe = Pipeline([("pre", pre), ("rf", RandomForestRegressor(n_estimators=200, min_samples_leaf=2,
                                                                 random_state=42, n_jobs=-1))])
    pipe.fit(Xtr, ytr)
    pred = np.expm1(pipe.predict(Xte))
    mae = float(mean_absolute_error(np.expm1(yte), pred))
    r2 = float(r2_score(np.expm1(yte), pred))
    print(f"Rows: {len(df)} | MAE: Rs {mae:,.0f} | R2: {r2:.3f}")

    OUT.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipe, "cities": sorted(df["City"].unique()),
                 "meta": {"source": source, "rows": int(len(df)), "mae": round(mae), "r2": round(r2, 3)}}, OUT)
    print("Saved:", OUT)


if __name__ == "__main__":
    main()
