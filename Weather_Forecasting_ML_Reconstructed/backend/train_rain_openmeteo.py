"""Rainfall model - poore India ke liye, Excel ke bina.

Open-Meteo ka free historical data ~30 Indian shehron ka download karke model train karta hai,
taaki /predict kisi bhi jagah ke liye kaam kare (sirf ek shehar ke liye nahi).
Internet chahiye. Chalane ke liye:
    python train_rain_openmeteo.py
Options:  --years 3
Model features wahi 4 hain jo API deti hai: meantemp, humidity, wind_speed, meanpressure.
Label: us din 1 mm ya usse zyada baarish = Rain (1), warna No Rain (0).
"""
import argparse
import time
from datetime import date, timedelta
from pathlib import Path

import joblib
import pandas as pd
import requests
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FEATURES = ["meantemp", "humidity", "wind_speed", "meanpressure"]
CITIES = {  # alag-alag climate zones
    "Delhi": (28.61, 77.21), "Mumbai": (19.08, 72.88), "Chennai": (13.08, 80.27),
    "Kolkata": (22.57, 88.36), "Bengaluru": (12.97, 77.59), "Hyderabad": (17.38, 78.48),
    "Pune": (18.52, 73.86), "Ahmedabad": (23.02, 72.57), "Jaipur": (26.91, 75.79),
    "Lucknow": (26.85, 80.95), "Patna": (25.59, 85.14), "Bhopal": (23.26, 77.41),
    "Nagpur": (21.15, 79.09), "Chandigarh": (30.73, 76.78), "Shimla": (31.10, 77.17),
    "Srinagar": (34.08, 74.80), "Guwahati": (26.14, 91.74), "Shillong": (25.57, 91.88),
    "Bhubaneswar": (20.30, 85.82), "Visakhapatnam": (17.69, 83.22), "Kochi": (9.93, 76.27),
    "Thiruvananthapuram": (8.52, 76.94), "Panaji": (15.50, 73.83), "Jodhpur": (26.24, 73.02),
    "Amritsar": (31.63, 74.87), "Dehradun": (30.32, 78.03), "Ranchi": (23.34, 85.31),
    "Raipur": (21.25, 81.63), "Coimbatore": (11.02, 76.96), "Varanasi": (25.32, 83.01),
    "Indore": (22.72, 75.86), "Surat": (21.17, 72.83),
}


def fetch_city(name, lat, lon, start, end):
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
              "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,surface_pressure,precipitation",
              "timezone": "auto"}
    for attempt in range(4):
        r = requests.get(ARCHIVE, params=params, timeout=90)
        if r.status_code == 429:  # rate limit -> thoda ruko
            time.sleep(20 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()["hourly"]
    raise RuntimeError(f"Rate limited while downloading {name}. Try again after a few minutes.")


def to_daily(hourly):
    df = pd.DataFrame(hourly)
    df["day"] = pd.to_datetime(df["time"]).dt.date
    g = df.groupby("day")
    return pd.DataFrame({
        "meantemp": g["temperature_2m"].mean(), "humidity": g["relative_humidity_2m"].mean(),
        "wind_speed": g["wind_speed_10m"].mean(), "meanpressure": g["surface_pressure"].mean(),
        "rain_mm": g["precipitation"].sum(min_count=1)}).dropna()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=3)
    a = ap.parse_args()
    end = date.today() - timedelta(days=6)
    start = end - timedelta(days=365 * a.years)

    frames = []
    for i, (name, (lat, lon)) in enumerate(CITIES.items(), 1):
        print(f"[{i}/{len(CITIES)}] downloading {name} ...", flush=True)
        d = to_daily(fetch_city(name, lat, lon, start.isoformat(), end.isoformat()))
        d["city"] = name
        frames.append(d)
        time.sleep(2)
    df = pd.concat(frames)
    y = (df["rain_mm"] >= 1.0).astype(int)
    X = df[FEATURES]
    print(f"Rows: {len(df)} | rainy days: {y.mean() * 100:.1f}%")

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("classifier", RandomForestClassifier(n_estimators=250, min_samples_leaf=3,
                                                            class_weight="balanced", random_state=42, n_jobs=-1))])
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    print("Accuracy:", round(accuracy_score(yte, pred), 4))
    print(classification_report(yte, pred, target_names=["No Rain", "Rain"]))
    out = Path(__file__).resolve().parent / "models" / "rainfall_classifier.joblib"
    out.parent.mkdir(exist_ok=True)
    joblib.dump(model, out)
    print("Saved model:", out)


if __name__ == "__main__":
    main()
