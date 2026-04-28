"""
Flask REST API for the AI Weather Prediction App.

Endpoints
─────────
GET  /fetch-data?city=<name>   Fetch ~2 years of historical daily weather
POST /train                    Train LSTM model on stored data
GET  /predict?city=<name>      Return predictions + historical data
GET  /status?city=<name>       Check if model exists for a city
"""

import logging
import os
import sys
from datetime import date, timedelta

import pandas as pd
import requests
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS 

# Project root (directory containing this file)
ROOT = os.path.abspath(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.lstm_model import predict_weather, train_model, _city_key

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

DATA_DIR = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "saved_models")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Inclusive daily rows from Open-Meteo archive (~2 × 365 days)
ARCHIVE_DAY_COUNT = 730


def _find_csv(city: str) -> str | None:
    """Return the CSV path for a city, or None if not found."""
    key = _city_key(city)
    path = os.path.join(DATA_DIR, f"{key}_weather.csv")
    return path if os.path.exists(path) else None


def _ok(payload: dict):
    return jsonify(payload), 200


def _err(msg: str, code: int = 400):
    return jsonify({"error": msg}), code


def _archive_date_range(num_days: int = ARCHIVE_DAY_COUNT) -> tuple[str, str]:
    """
    Inclusive [start_date, end_date] for Open-Meteo /v1/archive.
    End is yesterday — the archive does not accept 'today' past the latest
    available day (returns 400).
    """
    end = date.today() - timedelta(days=1)
    start = end - timedelta(days=num_days - 1)
    return start.isoformat(), end.isoformat()


# ─── Frontend (static UI; same origin as API when using http://localhost:5000/) ─
@app.route("/")
def serve_index():
    return send_from_directory(ROOT, "index.html", mimetype="text/html; charset=utf-8")


@app.route("/app.js")
def serve_app_js():
    return send_from_directory(ROOT, "app.js", mimetype="application/javascript; charset=utf-8")


@app.route("/style.css")
def serve_style_css():
    return send_from_directory(ROOT, "style.css", mimetype="text/css; charset=utf-8")


@app.route("/fetch-data", methods=["GET"])
def fetch_data():
    """
    Geocode the city with Open-Meteo, then pull ~2 years of daily weather
    from the Open-Meteo archive API. Saves results to a CSV file.
    Temperatures are in °C (Open-Meteo default). No API key required.
    """
    city = request.args.get("city", "").strip()
    if not city:
        return _err("Please provide a ?city= parameter.")

    try:
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1},
            timeout=10,
        )
        geo_resp.raise_for_status()
        geo = geo_resp.json()
    except requests.RequestException as exc:
        log.warning("Geocoding failed: %s", exc)
        return _err(f"Geocoding request failed: {exc}", 502)

    if not geo.get("results"):
        return _err(f'City "{city}" not found. Try a different spelling.', 404)

    loc = geo["results"][0]
    lat = loc["latitude"]
    lon = loc["longitude"]
    city_name = loc["name"]
    country = loc.get("country", "")

    log.info("Fetching weather for %s, %s  (%.4f, %.4f)", city_name, country, lat, lon)

    start_date, end_date = _archive_date_range(ARCHIVE_DAY_COUNT)

    try:
        w_resp = requests.get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": lat,
                "longitude": lon,
                "start_date": start_date,
                "end_date": end_date,
                "daily": (
                    "temperature_2m_max,"
                    "temperature_2m_min,"
                    "precipitation_sum,"
                    "windspeed_10m_max"
                ),
                "timezone": "auto",
            },
            timeout=15,
        )
        w_resp.raise_for_status()
        w_data = w_resp.json()
    except requests.RequestException as exc:
        log.warning("Weather API failed: %s", exc)
        return _err(f"Weather API request failed: {exc}", 502)

    if "daily" not in w_data:
        return _err("Unexpected response from weather API.", 502)

    daily = w_data["daily"]

    df = pd.DataFrame(
        {
            "date": daily["time"],
            "temp_max": daily["temperature_2m_max"],
            "temp_min": daily["temperature_2m_min"],
            "precipitation": daily["precipitation_sum"],
            "windspeed": daily["windspeed_10m_max"],
        }
    )
    df = df.ffill().fillna(0)

    key = _city_key(city_name)
    csv_path = os.path.join(DATA_DIR, f"{key}_weather.csv")
    df.to_csv(csv_path, index=False)
    log.info("Saved %d rows → %s", len(df), csv_path)

    recent = df.tail(30).copy()
    recent["temp_max"] = recent["temp_max"].round(1)
    recent["temp_min"] = recent["temp_min"].round(1)
    recent["precipitation"] = recent["precipitation"].round(1)
    recent["windspeed"] = recent["windspeed"].round(1)

    return _ok(
        {
            "city": city_name,
            "country": country,
            "latitude": lat,
            "longitude": lon,
            "total_records": len(df),
            "temperature_unit": "celsius",
            "data": recent.to_dict(orient="records"),
        }
    )


@app.route("/train", methods=["POST"])
def train():
    """Train the LSTM for the given city. Body: {'city': 'London'}"""
    body = request.get_json(silent=True) or {}
    city = (body.get("city") or "").strip()
    if not city:
        return _err('Request body must include { "city": "..." }.')

    csv_path = _find_csv(city)
    if not csv_path:
        return _err(
            f'No data found for "{city}". Call /fetch-data first.', 404
        )

    log.info("Training model for %s …", city)
    result = train_model(csv_path, MODEL_DIR, city)

    if "error" in result:
        return _err(result["error"], 500)

    log.info("Training complete – MAE %.2f °C", result.get("test_mae_celsius", 0))
    return _ok(result)


@app.route("/predict", methods=["GET"])
def predict():
    """Run inference. Returns current conditions + 3-day forecast + 30-day history."""
    city = request.args.get("city", "").strip()
    if not city:
        return _err("Please provide a ?city= parameter.")

    csv_path = _find_csv(city)
    if not csv_path:
        return _err(
            f'No data found for "{city}". Call /fetch-data first.', 404
        )

    result = predict_weather(csv_path, MODEL_DIR, city)

    if "error" in result:
        code = 404 if "model" in result["error"].lower() else 500
        return _err(result["error"], code)

    return _ok(result)


@app.route("/status", methods=["GET"])
def status():
    """Check whether CSV data and a trained model exist for this city."""
    city = request.args.get("city", "").strip()
    if not city:
        return _err("Please provide a ?city= parameter.")
    key = _city_key(city)
    has_data = os.path.exists(os.path.join(DATA_DIR, f"{key}_weather.csv"))
    has_model = os.path.exists(os.path.join(MODEL_DIR, f"{key}_lstm.keras"))
    return _ok({"city": city, "has_data": has_data, "has_model": has_model})


if __name__ == "__main__":
    print("SkyCast UI + API → http://127.0.0.1:5000/")
    app.run(debug=True, port=5000, host="0.0.0.0")
