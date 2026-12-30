import os
from pathlib import Path

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from requests import RequestException

from utils import (
    WeatherAPIError, get_weather, get_weather_forecast,
    get_hourly, get_history, search_locations, get_nearby
)
from extras import estimate_rent, climate_score, travel_advice, compare_cities

load_dotenv()
BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / os.getenv("MODEL_PATH", "models/rainfall_classifier.joblib")

app = FastAPI(
    title="Weather Forecasting Prediction Using Machine Learning",
    description="Weather and ML-based rainfall classification API"
)
frontend_origin = os.getenv("FRONTEND_ORIGIN", "http://localhost:5173")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[frontend_origin, "http://127.0.0.1:5173"],
    allow_origin_regex=r"^http://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)
model = None
if MODEL_PATH.exists():
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as error:
        print("Model load error:", error)


@app.get("/")
def root():
    return {"message": "Rainfall API Running", "model_loaded": model is not None, "docs": "/docs"}


@app.get("/search/{query}")
def search(query: str):
    try:
        return {"results": search_locations(query)}
    except RequestException as error:
        raise HTTPException(502, "Geocoding service unavailable") from error


def _get_model():
    """Model file baad me bani ho to server restart kiye bina load ho jaye."""
    global model
    if model is None and MODEL_PATH.exists():
        try:
            model = joblib.load(MODEL_PATH)
        except Exception as error:
            print("Model load error:", error)
    return model


@app.get("/predict/{location}")
def predict(location: str):
    try:
        data = get_weather(location)
    except (RequestException, WeatherAPIError) as error:
        raise HTTPException(502, f"Weather service error: {error}") from error

    names = ["meantemp", "humidity", "wind_speed", "meanpressure"]
    features = data["features"]
    ml = _get_model()

    if ml is not None and all(features.get(n) is not None for n in names):
        try:
            x = pd.DataFrame([[float(features[n]) for n in names]], columns=names)
            pred = int(ml.predict(x)[0])
            probability = None
            if hasattr(ml, "predict_proba"):
                probs = ml.predict_proba(x)[0]
                classes = list(getattr(ml, "classes_", [0, 1]))
                probability = float(probs[classes.index(1)]) * 100 if 1 in classes else float(max(probs)) * 100
            return {
                "location": data["location"], "features": features, "source": "ml_model",
                "prediction": pred,
                "prediction_label": "Rain Expected" if pred == 1 else "No Rain Expected",
                "rain_probability_percent": round(probability, 2) if probability is not None else None,
                "note": "ML prediction is an estimate, not an official weather warning."
            }
        except Exception as error:
            print("ML predict failed, using forecast fallback:", error)

    # Fallback: model train nahi hai (ya feature missing) -> Open-Meteo ki rain probability se jawab
    daily = data.get("daily") or {}
    prob = (daily.get("precipitation_probability_max") or [None])[0]
    if prob is None:
        raise HTTPException(502, "Rain data unavailable for this location right now")
    pred = 1 if prob >= 50 else 0
    return {
        "location": data["location"], "features": features, "source": "forecast_fallback",
        "prediction": pred, "prediction_label": "Rain Expected" if pred == 1 else "No Rain Expected",
        "rain_probability_percent": prob,
        "note": "ML model is not trained yet, so this uses the Open-Meteo forecast probability. "
                "Run: python train_rain_openmeteo.py to enable the ML model."
    }


@app.get("/forecast/{location}")
def forecast(location: str):
    try:
        return get_weather_forecast(location)
    except (RequestException, WeatherAPIError) as error:
        raise HTTPException(502, f"Forecast service error: {error}") from error


@app.get("/hourly/{location}")
def hourly(location: str):
    try:
        return get_hourly(location)
    except (RequestException, WeatherAPIError) as error:
        raise HTTPException(502, f"Hourly service error: {error}") from error


@app.get("/history/{location}")
def history(
    location: str,
    start_date: str = Query("2025-01-01", description="YYYY-MM-DD"),
    end_date: str = Query("2025-01-31", description="YYYY-MM-DD")
):
    try:
        return get_history(location, start_date, end_date)
    except (RequestException, WeatherAPIError) as error:
        raise HTTPException(502, f"Historical service error: {error}") from error


@app.get("/nearby/{location}")
def nearby(
    location: str,
    kind: str = Query("hotel", description="hotel | stay | restaurant | hospital | pharmacy | atm"),
    radius: int = Query(3000, description="search radius in metres (500-10000)")
):
    try:
        return get_nearby(location, kind, radius)
    except (RequestException, WeatherAPIError) as error:
        raise HTTPException(502, f"Nearby service error: {error}") from error


def _guard(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except WeatherAPIError as error:
        raise HTTPException(400, str(error)) from error
    except RequestException as error:
        raise HTTPException(502, f"External service error: {error}") from error


@app.get("/rent/{city}")
def rent(city: str, bhk: int = Query(2, ge=1, le=6), size: int = Query(800, ge=100, le=5000),
         bathroom: int = Query(2, ge=1, le=6), furnishing: str = Query("Semi-Furnished")):
    if furnishing not in ("Unfurnished", "Semi-Furnished", "Furnished"):
        raise HTTPException(400, "furnishing must be Unfurnished, Semi-Furnished or Furnished")
    return _guard(estimate_rent, city, bhk, size, bathroom, furnishing)


@app.get("/climate/{location}")
def climate(location: str):
    return _guard(climate_score, location)


@app.get("/advice/{location}")
def advice(location: str):
    return _guard(travel_advice, location)


@app.get("/compare")
def compare(a: str, b: str, bhk: int = Query(2, ge=1, le=6), size: int = Query(800, ge=100, le=5000)):
    return {"cities": _guard(compare_cities, a, b, bhk, size)}
