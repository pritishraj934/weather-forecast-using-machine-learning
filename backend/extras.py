"""Extra features: rent estimate, climate score, travel advice, city comparison."""
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests

from utils import ARCHIVE_URL, TIMEOUT, WeatherAPIError, geocode_location, get_weather, place_key, _COORD, _distance_km

INDEX_PATH = Path(__file__).resolve().parent / "data" / "city_rent_index.csv"
RENT_PATH = Path(__file__).resolve().parent / "models" / "rent_model.joblib"
_rent = None
CITY_ALIASES = {"bengaluru": "Bangalore", "new delhi": "Delhi", "bombay": "Mumbai",
                "madras": "Chennai", "calcutta": "Kolkata"}


_index = None


def _load_index():
    """city -> rent index (Delhi = 1.0). File editable hai: data/city_rent_index.csv"""
    global _index
    if _index is None:
        _index = {}
        if INDEX_PATH.exists():
            df = pd.read_csv(INDEX_PATH)
            _index = {str(c).strip().lower(): float(v) for c, v in zip(df["city"], df["rent_index"])}
    return _index


def _load_rent():
    global _rent
    if _rent is None and RENT_PATH.exists():
        _rent = joblib.load(RENT_PATH)
    return _rent


# Population ke hisaab se rough "city size" factor (sirf un jagahon ke liye jo dataset me nahi hain)
CITY_CENTERS = {"Mumbai": (19.08, 72.88), "Delhi": (28.61, 77.21), "Bangalore": (12.97, 77.59),
                "Chennai": (13.08, 80.27), "Hyderabad": (17.38, 78.48), "Kolkata": (22.57, 88.36)}
TIERS = [(5_000_000, 1.0, "metro"), (1_000_000, 0.65, "large city"),
         (300_000, 0.45, "mid-size city"), (0, 0.3, "small town")]


def _tree_preds(bundle, name, bhk, size, bathroom, furnishing):
    row = pd.DataFrame([{"City": name, "BHK": bhk, "Size": size, "Bathroom": bathroom,
                         "Furnishing Status": furnishing}])
    pipe = bundle["pipeline"]
    xt = pipe.named_steps["pre"].transform(row)
    return np.expm1([t.predict(xt)[0] for t in pipe.named_steps["rf"].estimators_])


def estimate_rent(city, bhk=2, size=800, bathroom=2, furnishing="Semi-Furnished"):
    bundle = _load_rent()
    if bundle is None:
        raise WeatherAPIError("Rent model missing. Run: python train_rent_model.py --data <csv>  (or --demo)")
    meta = bundle["meta"]
    m = _COORD.match(city)
    raw = (m.group(3) or "").strip() if m else city
    name = CITY_ALIASES.get(raw.lower(), raw.title())
    base = {"bhk": bhk, "size": size, "bathroom": bathroom, "furnishing": furnishing, "model": meta}

    if name in bundle["cities"]:  # dataset wala shehar -> seedha ML model
        t = _tree_preds(bundle, name, bhk, size, bathroom, furnishing)
        return {**base, "city": name, "method": "ml_model", "confidence": "medium",
                "estimated_rent": int(round(np.median(t), -2)),
                "range_low": int(round(np.percentile(t, 10), -2)),
                "range_high": int(round(np.percentile(t, 90), -2)),
                "note": "Estimate only (ML model on a dataset), not a live market price."}

    # Baaki kisi bhi jagah ke liye
    place = geocode_location(city)
    pop = place.get("population")
    # 0) city-index file me hai -> Delhi ke ML rent x us shehar ka index
    idx = _load_index().get(place["name"].strip().lower())
    if idx is not None:
        t = _tree_preds(bundle, "Delhi", bhk, size, bathroom, furnishing)
        est = float(np.median(t)) * idx
        return {**base, "city": place["name"], "method": "city_index", "confidence": "low",
                "estimated_rent": int(round(est, -2)),
                "range_low": int(round(est * 0.7, -2)), "range_high": int(round(est * 1.3, -2)),
                "tier": f"city index {idx} (Delhi = 1.0)",
                "note": f"'{place['name']}' is not in the rent dataset. Estimate = Delhi ML prediction x approximate "
                        f"city index {idx} (data/city_rent_index.csv). Approximate, not live listing prices."}
    # 1) Dataset ke shehar ke 50 km ke andar (suburb/satellite town) -> usi shehar ka x 0.85
    near = min(((_distance_km(place["latitude"], place["longitude"], *xy), c)
                for c, xy in CITY_CENTERS.items() if c in bundle["cities"]), default=None)
    if near and near[0] <= 50:
        t = _tree_preds(bundle, near[1], bhk, size, bathroom, furnishing)
        est = float(np.median(t)) * 0.85
        return {**base, "city": place["name"], "method": "heuristic", "confidence": "low",
                "estimated_rent": int(round(est, -2)),
                "range_low": int(round(est * 0.7, -2)), "range_high": int(round(est * 1.3, -2)),
                "tier": f"near {near[1]} ({near[0]:.0f} km)",
                "note": f"'{place['name']}' is not in the rent dataset; estimated from {near[1]} (nearest dataset "
                        f"city, {near[0]:.0f} km away) x 0.85. Rough guess, low accuracy."}
    # 2) Door ki jagah -> metro shehron ka median x city-size factor (population se)
    factor, tier = next((f, t) for lim, f, t in TIERS if (pop or 0) >= lim)
    metro_medians = [np.median(_tree_preds(bundle, c, bhk, size, bathroom, furnishing)) for c in bundle["cities"]]
    est = float(np.median(metro_medians)) * factor
    return {**base, "city": place["name"], "method": "heuristic", "confidence": "low",
            "estimated_rent": int(round(est, -2)),
            "range_low": int(round(est * 0.65, -2)), "range_high": int(round(est * 1.35, -2)),
            "tier": tier + ("" if pop else " (population unknown)"),
            "note": f"'{place['name']}' is not in the rent dataset, so this is a ROUGH guess: "
                    f"median of metro-city predictions x size factor ({factor}) for a {tier}. Low accuracy."}


def climate_score(location):
    place = geocode_location(location)
    end = date.today() - timedelta(days=6)  # archive data me thoda delay hota hai
    start = end - timedelta(days=364)
    r = requests.get(ARCHIVE_URL, params={
        "latitude": place["latitude"], "longitude": place["longitude"],
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "daily": "temperature_2m_mean,temperature_2m_max,precipitation_sum", "timezone": "auto"
    }, timeout=TIMEOUT)
    r.raise_for_status()
    d = r.json().get("daily") or {}
    df = pd.DataFrame(d).dropna()
    if df.empty:
        raise WeatherAPIError("Not enough historical data for this location")
    n = len(df)
    comfortable = ((df.temperature_2m_mean >= 15) & (df.temperature_2m_mean <= 30)).sum() / n
    extreme = ((df.temperature_2m_max >= 40) | (df.temperature_2m_mean <= 5)).sum() / n
    heavy_rain = (df.precipitation_sum >= 10).sum() / n
    score = int(max(0, min(100, round(100 * comfortable - 40 * extreme - 30 * heavy_rain))))
    label = "Excellent" if score >= 75 else "Good" if score >= 55 else "Moderate" if score >= 35 else "Harsh"
    df["month"] = pd.to_datetime(df["time"]).dt.strftime("%b")
    order = list(dict.fromkeys(df["month"]))
    monthly = [{"month": m,
                "avg_temp": round(float(df[df.month == m].temperature_2m_mean.mean()), 1),
                "rain_mm": round(float(df[df.month == m].precipitation_sum.sum()), 1)} for m in order]
    return {"location": place, "score": score, "label": label, "days_analysed": int(n),
            "comfortable_days_pct": round(float(comfortable) * 100),
            "extreme_days_pct": round(float(extreme) * 100),
            "heavy_rain_days": int((df.precipitation_sum >= 10).sum()),
            "avg_temp": round(float(df.temperature_2m_mean.mean()), 1),
            "total_rain_mm": round(float(df.precipitation_sum.sum())),
            "monthly": monthly,
            "formula": "100 x comfortable-day share (15-30C) - 40 x extreme-day share - 30 x heavy-rain-day share"}


def travel_advice(location):
    w = get_weather(location)
    d = w["daily"]
    days = d.get("time") or []
    tips, best, best_key = [], None, None
    for i, day in enumerate(days):
        tmax = d["temperature_2m_max"][i]
        tmin = d["temperature_2m_min"][i]
        prob = d["precipitation_probability_max"][i] or 0
        mm = d["precipitation_sum"][i] or 0
        name = pd.Timestamp(day).strftime("%a %d %b")
        if prob >= 60 or mm >= 10:
            tips.append(f"{name}: baarish ki sambhavna {prob}% - chhata/raincoat saath rakho, outdoor plan avoid karo")
        if tmax is not None and tmax >= 38:
            tips.append(f"{name}: bahut garmi ({tmax} C) - dopahar me bahar na niklo, paani piyo")
        if tmin is not None and tmin <= 8:
            tips.append(f"{name}: thand ({tmin} C) - garam kapde rakho")
        key = (prob, abs((tmax or 25) - 26))
        if best_key is None or key < best_key:
            best_key, best = key, {"day": name, "rain_chance": prob, "max_temp": tmax}
    if not tips:
        tips.append("Agle 7 din me koi bada weather risk nahi dikh raha.")
    return {"location": w["location"], "best_day": best, "tips": tips}


def compare_cities(a, b, bhk=2, size=800):
    out = []
    for q in (a, b):
        item = {"query": q}
        item["climate"] = climate_score(q)
        try:
            item["rent"] = estimate_rent(place_key(item["climate"]["location"]), bhk, size, max(1, bhk))
        except WeatherAPIError as e:
            item["rent"] = None
            item["rent_error"] = str(e)
        out.append(item)
    return out
