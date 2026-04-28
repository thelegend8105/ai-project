# ⛅ SkyCast AI — LSTM Weather Prediction App

A beginner-friendly, full-stack weather forecasting prototype that:
- Fetches real historical weather data (no API key required!)
- Trains a **Long Short-Term Memory (LSTM)** neural network on that data
- Predicts the next **3 days' maximum temperatures**
- Displays everything on a polished interactive dashboard

---

## 📁 Project Structure

```
weather_ai/
├── backend/
│   ├── app.py              # Flask REST API
│   └── requirements.txt    # Python dependencies
├── frontend/
│   ├── index.html          # Dashboard UI
│   ├── style.css           # Deep-sky dark theme
│   └── app.js              # Chart.js + fetch logic
├── model/
│   ├── __init__.py
│   └── lstm_model.py       # LSTM training & prediction
├── data/                   # CSVs are auto-saved here
└── README.md
```

---

## 🌐 Data Source

Uses the **Open-Meteo** API — completely **free, no API key needed**.

- Geocoding: `https://geocoding-api.open-meteo.com`
- Historical weather archive: `https://archive.open-meteo.com`

Variables fetched daily:
| Variable | Description |
|---|---|
| `temperature_2m_max` | Daily maximum temperature (°C) |
| `temperature_2m_min` | Daily minimum temperature (°C) |
| `precipitation_sum` | Total daily precipitation (mm) |
| `windspeed_10m_max` | Peak wind speed at 10 m (km/h) |

---

## 🧠 LSTM Architecture

```
Input  →  (30 days × 4 features)
          ↓
       LSTM(64 units, return_sequences=True)
          ↓
       Dropout(0.2)
          ↓
       LSTM(32 units)
          ↓
       Dropout(0.2)
          ↓
       Dense(16, relu)
          ↓
Output →  Dense(3)   ← next 3 days of temp_max
```

- **Lookback window:** 30 days
- **Prediction horizon:** 3 days
- **Loss function:** Mean Squared Error (MSE)
- **Optimiser:** Adam
- **Early stopping:** patience = 10 epochs

---

## ⚙️ Installation

### Prerequisites
- Python 3.9 or later
- pip

### 1. Clone / download the project

```bash
git clone <repo-url>
cd weather_ai
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# macOS / Linux:
source venv/bin/activate

# Windows:
venv\Scripts\activate
```

### 3. Install Python dependencies

```bash
pip install -r backend/requirements.txt
```

> **Note on TensorFlow:**
> - CPU-only install is fine (no GPU required).
> - On Apple Silicon use: `pip install tensorflow-macos tensorflow-metal`
> - TensorFlow is ~600 MB; the first install may take a few minutes.

---

## 🚀 Running the App

### Start the backend

```bash
# From the project root:
python backend/app.py
```

You should see:
```
 * Running on http://0.0.0.0:5000
```

### Open the frontend

Open `frontend/index.html` directly in your browser — no server needed:

```
# macOS:
open frontend/index.html

# Linux:
xdg-open frontend/index.html

# Windows:
start frontend/index.html
```

Or simply double-click `index.html` in your file explorer.

---

## 🎮 Using the App (3-Step Workflow)

### Step 1 — Fetch Data
1. Type a city name (e.g. `London`, `Tokyo`, `Mumbai`)
2. Click **⬇ Fetch Data**
3. The app downloads 90 days of weather and shows a temperature chart

### Step 2 — Train Model
1. Click **🧠 Train Model**
2. Wait 1–3 minutes (depends on your machine)
3. A training loss chart and model report appear

### Step 3 — Predict
1. Click **🔮 Predict**
2. See the 3-day AI forecast cards and the forecast line on the chart

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/fetch-data?city=London` | Fetch & save 90 days of weather |
| `POST` | `/train` | Train LSTM; body `{"city":"London"}` |
| `GET` | `/predict?city=London` | Run inference, return forecast |
| `GET` | `/status?city=London` | Check if data/model exists |

Example with curl:
```bash
# Fetch
curl "http://localhost:5000/fetch-data?city=Paris"

# Train
curl -X POST "http://localhost:5000/train" \
     -H "Content-Type: application/json" \
     -d '{"city": "Paris"}'

# Predict
curl "http://localhost:5000/predict?city=Paris"
```

---

## 🔧 Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: tensorflow` | Run `pip install tensorflow` |
| `CORS error` in browser | Make sure Flask is running on port 5000 |
| `City not found` | Try alternate spellings (e.g. `Mumbai` not `Bombay`) |
| Training is very slow | Normal on CPU — reduce `epochs=100` to `50` in `lstm_model.py` |
| `Not enough data` error | The archive API only has data up to ~2 days ago; rare for major cities |

---

## 🛠 Customisation Ideas

- **Extend prediction horizon** – change `PREDICTION_DAYS = 3` in `lstm_model.py`
- **Add more features** – include humidity, UV index from Open-Meteo
- **Longer history** – change `timedelta(days=90)` to `365` in `app.py`
- **PyTorch version** – replace `lstm_model.py` with a `torch.nn.LSTM` equivalent
- **SQLite storage** – swap the CSV writes for `sqlite3` / SQLAlchemy

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `flask` | HTTP server |
| `flask-cors` | Allow browser → Flask requests |
| `requests` | Call Open-Meteo API |
| `pandas` | Data manipulation |
| `numpy` | Array maths |
| `scikit-learn` | MinMaxScaler |
| `tensorflow` | LSTM model |
| `chart.js` (CDN) | Frontend charts |

---

## 📜 License

MIT — free to use, modify, and distribute.
