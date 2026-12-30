# Weather Forecasting Prediction Using Machine Learning

This is a reconstructed project based on the project structure/features retained in our prior conversation. It is not a byte-for-byte recovery of the original laptop source. The original dataset and trained model file were not recovered.

## Structure
- backend/main.py: FastAPI application and routes
- backend/utils.py: Open-Meteo geocoding, current/forecast/hourly/history requests
- backend/train_model.py: retrains a rainfall classifier from your dataset
- frontend/: React + Vite web app

## Backend (Windows PowerShell)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload
```
python -m uvicorn main:app --reload
API: http://127.0.0.1:8000 | Docs: http://127.0.0.1:8000/docs

## Frontend (second terminal)
```powershell
cd frontend
npm install
npm run dev
```
Open http://localhost:5173

## Train the model
Place the original Excel/CSV dataset in `backend/data/`, then:
```powershell
cd backend
python train_model.py --data data/india_weather_rainfall_data.xlsx
```
The training script expects columns corresponding to `meantemp`, `humidity`, `wind_speed`, `meanpressure`, and a rainfall target column. It normalizes some common column aliases. If your dataset has different names, edit FEATURES/column mapping in train_model.py.

The script saves `backend/models/rainfall_classifier.joblib`. The API requires a trained model for `/predict/{location}`. This reconstruction maps Open-Meteo current fields to the four model features. If your previous model used different features/preprocessing, align both training and API code.

Do not claim old metrics have been reproduced until you run this reconstructed training process. Predictions are estimates, not official weather warnings.

## Nearby places (new)
`GET /nearby/{location}?kind=hotel&radius=3000` — kind: hotel | restaurant | hospital | pharmacy | atm.
Uses the free OpenStreetMap Overpass API (no API key). Results are cached for 10 minutes and two mirror servers are tried automatically. Overpass has no rent/price data.

## More features (new)
| Endpoint | What it does |
|---|---|
| `GET /advice/{location}` | Rule-based travel tips + best day from the 7-day forecast |
| `GET /climate/{location}` | Climate score (0-100) from the last 365 days of Open-Meteo history |
| `GET /rent/{city}?bhk=2&size=800&bathroom=2&furnishing=Semi-Furnished` | ML rent estimate with a likely range |
| `GET /compare?a=Delhi&b=Mumbai&bhk=2&size=800` | Side-by-side climate score + rent |

### Rent model setup
1. Download the Kaggle "House Rent Prediction Dataset" (`House_Rent_Dataset.csv`) into `backend/data/`.
2. `cd backend && python train_rent_model.py --data data/House_Rent_Dataset.csv`
3. For a quick test only: `python train_rent_model.py --demo` (synthetic data, not real rents; the UI shows a warning).
The model covers the dataset's cities (Mumbai, Delhi, Bangalore, Chennai, Hyderabad, Kolkata).

## Any location, any-city rent, rainfall for all India (update)
- **Any location:** the search box now shows suggestions (city/state/country); picking one sends exact coordinates to the API, so every place in the world works.
- **Rent for any place:** cities in the Kaggle dataset use the ML model. Any other place gets a clearly-labelled ROUGH estimate (metro median x city-size factor from population). To make it truly accurate for more cities, add more rent data and retrain `train_rent_model.py`.
- **Rainfall model for all India:** `python train_rain_openmeteo.py` downloads ~3 years of history for 32 Indian cities from Open-Meteo (internet needed, takes a few minutes) and trains `/predict`. No Excel needed.

## Pan-India update
- Search is limited to India (`GEOCODE_COUNTRY=IN`; set it empty in `.env` for worldwide).
- `/predict` never comes back empty: it uses the ML model if `models/rainfall_classifier.joblib` exists (train with `python train_rain_openmeteo.py`), otherwise it falls back to the Open-Meteo rain probability and says so on screen.
- Rent: room-type buttons (Single room / 1-3 BHK). Dataset cities use the ML model; places within 50 km of one use that city x 0.85; everything else uses a population-based rough guess. All non-dataset values are labelled low confidence.

## Pan-India rent (important, read this)
No free API gives real rent listings or prices for every place in India (99acres, MagicBricks, NoBroker, Housing have no public API and scraping breaks their terms). So the app does this:
1. Dataset cities (Mumbai, Delhi, Bangalore, Chennai, Hyderabad, Kolkata): ML model.
2. ~50 other cities: Delhi ML prediction x `data/city_rent_index.csv` (approximate values, edit/verify them before quoting in a report).
3. Anywhere else: nearby-metro factor or population-based rough guess.
4. "Real listings & prices" buttons open a search on 99acres / MagicBricks / NoBroker / Housing for that place; Nearby has a new "PG/Hostel/Rooms" tab (OpenStreetMap, names and locations only, no prices).
To make estimates truly accurate, add a larger Indian rent dataset and retrain `train_rent_model.py`.

## Bug-fix update (v5)
- Map now moves to the selected place (it used to stay on Delhi).
- Weather icon follows the real weather code; hourly table starts from the current hour (next 24 h).
- Errors show inside their own section (Climate / Rent / Compare / Nearby) instead of one shared place.
- Nearby: tries 3 Overpass servers, then falls back to Nominatim; the error text names the exact reason.
- Input text is readable in dark mode.
