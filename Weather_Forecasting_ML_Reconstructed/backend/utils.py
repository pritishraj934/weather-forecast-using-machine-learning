import math
from datetime import datetime, timedelta, timezone
import os
import re
import time
import requests

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
TIMEOUT = 20
GEOCODE_COUNTRY = os.getenv("GEOCODE_COUNTRY", "IN")  # "IN" = sirf India; khali chhodo to poori duniya


class WeatherAPIError(Exception):
    pass


# Frontend exact location bhejta hai: "lat,lon|name|population" (taaki koi bhi jagah sahi se mile)
_COORD = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*(?:\|([^|]*))?(?:\|(\d*))?\s*$")


def _geo_params(query, count):
    params = {"name": query, "count": count, "language": "en", "format": "json"}
    if GEOCODE_COUNTRY:
        params["countryCode"] = GEOCODE_COUNTRY
    return params


def _place(p, query=""):
    return {
        "name": p.get("name", query), "latitude": p["latitude"], "longitude": p["longitude"],
        "country": p.get("country", ""), "admin1": p.get("admin1", ""),
        "timezone": p.get("timezone", "auto"), "population": p.get("population")
    }


def place_key(place):
    name = str(place.get("name", "")).replace("|", " ").replace("/", " ")
    return f"{place['latitude']},{place['longitude']}|{name}|{place.get('population') or ''}"


def geocode_location(query):
    m = _COORD.match(query)
    if m:
        lat, lon = float(m.group(1)), float(m.group(2))
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise WeatherAPIError("Invalid coordinates")
        return {"name": (m.group(3) or "").strip() or f"{lat:.2f}, {lon:.2f}", "latitude": lat,
                "longitude": lon, "country": "", "admin1": "", "timezone": "auto",
                "population": int(m.group(4)) if m.group(4) else None}
    r = requests.get(GEOCODING_URL, params=_geo_params(query, 1), timeout=TIMEOUT)
    r.raise_for_status()
    items = r.json().get("results") or []
    if not items:
        raise WeatherAPIError(f"Location not found: {query}")
    return _place(items[0], query)


def search_locations(query):
    r = requests.get(GEOCODING_URL, params=_geo_params(query, 10), timeout=TIMEOUT)
    r.raise_for_status()
    return [_place(p) for p in (r.json().get("results") or [])]


def get_weather(location):
    place = geocode_location(location)
    params = {
        "latitude": place["latitude"], "longitude": place["longitude"],
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,is_day,precipitation,rain,showers,weather_code,wind_speed_10m,wind_direction_10m,surface_pressure",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,rain_sum,precipitation_probability_max",
        "forecast_days": 7, "timezone": "auto"
    }
    r = requests.get(FORECAST_URL, params=params, timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    c = data.get("current", {})
    return {
        "location": place, "current": c, "daily": data.get("daily", {}),
        "hourly": data.get("hourly", {}),
        "features": {
            "meantemp": c.get("temperature_2m"),
            "humidity": c.get("relative_humidity_2m"),
            "wind_speed": c.get("wind_speed_10m"),
            "meanpressure": c.get("surface_pressure")
        },
        "units": data.get("current_units", {}),
        "daily_units": data.get("daily_units", {}),
        "timezone": data.get("timezone", "auto")
    }


def get_weather_forecast(location):
    return get_weather(location)


def get_hourly(location):
    place = geocode_location(location)
    params = {
        "latitude": place["latitude"], "longitude": place["longitude"],
        "hourly": "temperature_2m,relative_humidity_2m,precipitation_probability,precipitation,rain,weather_code,wind_speed_10m",
        "forecast_days": 3, "timezone": "auto"
    }
    r = requests.get(FORECAST_URL, params=params, timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    hourly = data.get("hourly") or {}
    times = hourly.get("time") or []
    # us jagah ka abhi ka local time (UTC + offset) -> pichhle ghante hata do, agle 24 ghante rakho
    offset = data.get("utc_offset_seconds", 0) or 0
    now_local = (datetime.now(timezone.utc) + timedelta(seconds=offset)).strftime("%Y-%m-%dT%H:00")
    start = next((i for i, t in enumerate(times) if t >= now_local), 0)
    data["hourly"] = {k: v[start:start + 24] for k, v in hourly.items()}
    return {"location": place, **data}


def get_history(location, start_date, end_date):
    place = geocode_location(location)
    params = {
        "latitude": place["latitude"], "longitude": place["longitude"],
        "start_date": start_date, "end_date": end_date,
        "daily": "precipitation_sum,rain_sum,temperature_2m_mean",
        "timezone": "auto"
    }
    r = requests.get(ARCHIVE_URL, params=params, timeout=TIMEOUT)
    r.raise_for_status()
    return {"location": place, **r.json()}


# ---------------- Nearby places (OpenStreetMap: Overpass, fallback Nominatim) ----------------
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
NOMINATIM_TERMS = {"hotel": ["hotel", "guest house"], "stay": ["hostel", "pg", "guest house"],
                   "restaurant": ["restaurant"], "hospital": ["hospital"],
                   "pharmacy": ["pharmacy"], "atm": ["atm", "bank"]}
HTTP_HEADERS = {"User-Agent": "weather-forecasting-ml-student-project/1.0 (college project)"}
NEARBY_FILTERS = {
    "hotel": ['["tourism"~"^(hotel|guest_house|hostel|motel)$"]'],
    "stay": ['["tourism"~"^(hostel|guest_house|apartment|motel)$"]', '["building"="dormitory"]'],
    "restaurant": ['["amenity"~"^(restaurant|cafe|fast_food)$"]'],
    "hospital": ['["amenity"~"^(hospital|clinic)$"]'],
    "pharmacy": ['["amenity"="pharmacy"]'],
    "atm": ['["amenity"~"^(atm|bank)$"]'],
}
_NEARBY_CACHE = {}
_CACHE_TTL = 600  # 10 minute cache, taaki Overpass pe baar-baar request na jaye


def _distance_km(lat1, lon1, lat2, lon2):
    r = 6371
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _run_overpass(query):
    problems = []
    for url in OVERPASS_URLS:
        host = url.split("/")[2]
        try:
            r = requests.post(url, data={"data": query}, headers=HTTP_HEADERS, timeout=40)
            if r.status_code != 200:
                problems.append(f"{host}: HTTP {r.status_code}")
                continue
            try:
                return r.json()
            except ValueError:
                problems.append(f"{host}: non-JSON reply ({r.text[:60]!r})")
        except requests.RequestException as error:
            problems.append(f"{host}: {type(error).__name__}")
    raise WeatherAPIError("Overpass failed -> " + "; ".join(problems))


def _nominatim_nearby(lat, lon, kind, radius):
    dlat = radius / 111000
    dlon = radius / (111000 * max(0.2, math.cos(math.radians(lat))))
    viewbox = f"{lon - dlon},{lat + dlat},{lon + dlon},{lat - dlat}"
    seen, out, last_error = set(), [], None
    for term in NOMINATIM_TERMS[kind]:
        try:
            r = requests.get(NOMINATIM_URL, params={
                "q": term, "format": "jsonv2", "viewbox": viewbox, "bounded": 1, "limit": 25
            }, headers=HTTP_HEADERS, timeout=30)
            r.raise_for_status()
            for it in r.json():
                name = it.get("name") or (it.get("display_name") or "").split(",")[0].strip()
                plat, plon = float(it["lat"]), float(it["lon"])
                key = (name.lower(), round(plat, 4), round(plon, 4))
                if not name or key in seen:
                    continue
                seen.add(key)
                out.append({"name": name, "type": it.get("type"), "latitude": plat, "longitude": plon,
                            "phone": None, "website": None, "address": None})
        except (requests.RequestException, ValueError, KeyError) as error:
            last_error = error
        time.sleep(1.1)  # Nominatim: max 1 request/second
    if not out and last_error:
        raise WeatherAPIError(f"Nominatim failed: {type(last_error).__name__}")
    return out


def get_nearby(location, kind="hotel", radius=3000, limit=15):
    if kind not in NEARBY_FILTERS:
        raise WeatherAPIError(f"Unknown kind '{kind}'. Use one of: {', '.join(NEARBY_FILTERS)}")
    radius = max(500, min(int(radius), 10000))
    place = geocode_location(location)
    lat, lon = place["latitude"], place["longitude"]

    key = (round(lat, 3), round(lon, 3), kind, radius)
    hit = _NEARBY_CACHE.get(key)
    if hit and time.time() - hit[0] < _CACHE_TTL:
        return {"location": place, "kind": kind, "radius_m": radius, "results": hit[1], "cached": True}

    parts = "".join(f"nwr{f}(around:{radius},{lat},{lon});" for f in NEARBY_FILTERS[kind])
    results, source = [], "overpass"
    try:
        data = _run_overpass(f"[out:json][timeout:25];({parts});out center 80;")
        for e in data.get("elements", []):
            tags = e.get("tags", {})
            name = tags.get("name")
            plat = e.get("lat") or (e.get("center") or {}).get("lat")
            plon = e.get("lon") or (e.get("center") or {}).get("lon")
            if not name or plat is None or plon is None:
                continue
            results.append({
                "name": name, "type": tags.get("tourism") or tags.get("amenity") or tags.get("building"),
                "latitude": plat, "longitude": plon,
                "phone": tags.get("phone") or tags.get("contact:phone"),
                "website": tags.get("website") or tags.get("contact:website"),
                "address": ", ".join(filter(None, [tags.get("addr:street"), tags.get("addr:city")])) or None,
            })
    except WeatherAPIError as overpass_error:
        try:
            results, source = _nominatim_nearby(lat, lon, kind, radius), "nominatim"
        except WeatherAPIError as nominatim_error:
            raise WeatherAPIError(f"{overpass_error} | {nominatim_error}")
    for item in results:
        item["distance_km"] = round(_distance_km(lat, lon, item["latitude"], item["longitude"]), 2)
    results.sort(key=lambda x: x["distance_km"])
    results = results[:limit]
    _NEARBY_CACHE[key] = (time.time(), results)
    return {"location": place, "kind": kind, "radius_m": radius, "results": results, "cached": False, "source": source}
