import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

FEATURES = ["meantemp", "humidity", "wind_speed", "meanpressure"]


def load_data(path):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError("Use an Excel or CSV dataset.")
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    aliases = {
        "temperature": "meantemp", "mean_temp": "meantemp", "temp": "meantemp",
        "windspeed": "wind_speed", "wind_speed_10m": "wind_speed",
        "pressure": "meanpressure", "mean_pressure": "meanpressure",
        "rain": "rainfall", "precipitation": "rainfall",
        "precipitation_sum": "rainfall"
    }
    return df.rename(columns={c: aliases[c] for c in df.columns if c in aliases})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--target", default="rainfall")
    args = parser.parse_args()

    df = load_data(args.data)
    target = args.target.strip().lower().replace(" ", "_")
    if target not in df.columns:
        raise ValueError(f"Target '{target}' missing. Available columns: {list(df.columns)}")
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise ValueError(f"Required feature columns missing: {missing}. Your file has: {list(df.columns)}. "
                         "Rename them in the file, or use train_rain_openmeteo.py instead (no Excel needed).")

    df = df[FEATURES + [target]].dropna(subset=[target]).copy()
    for f in FEATURES:
        df[f] = pd.to_numeric(df[f], errors="coerce")
    rainfall = pd.to_numeric(df[target], errors="coerce")
    df = df.loc[rainfall.notna()].dropna(subset=FEATURES)
    y = (rainfall.loc[df.index] > 0).astype(int)
    X = df[FEATURES]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=250, random_state=42, class_weight="balanced", n_jobs=-1
        ))
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("Rows used:", len(df))
    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print(classification_report(y_test, y_pred, target_names=["No Rain", "Rain"]))

    output = Path(__file__).resolve().parent / "models" / "rainfall_classifier.joblib"
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    print("Saved model:", output)


if __name__ == "__main__":
    main()
