"""
lstm_model.py
=============
LSTM model for weather time-series prediction.
Handles data preprocessing, model training, and forecasting.
"""

import os
import pickle
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─── Configuration ────────────────────────────────────────────────────────────
SEQUENCE_LENGTH = 30       # Days of historical data used as input
PREDICTION_DAYS = 3        # Days to predict into the future
FEATURES = ["temp_max", "temp_min", "precipitation", "windspeed"]
TARGET = "temp_max"        # The variable we want to predict


def create_sequences(
    data: np.ndarray, seq_len: int, pred_len: int, target_idx: int
):
    """
    Slide a window over `data` to produce (X, y) pairs.

    X shape : (n_samples, seq_len, n_features)
    y shape : (n_samples, pred_len)  – only the TARGET column
    """
    X, y = [], []
    for i in range(len(data) - seq_len - pred_len + 1):
        X.append(data[i : i + seq_len])
        y.append(data[i + seq_len : i + seq_len + pred_len, target_idx])
    return np.array(X), np.array(y)


def train_model(csv_path: str, model_dir: str, city_name: str) -> dict:
    try:
        import tensorflow as tf
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
        from tensorflow.keras.models import Sequential

        tf.get_logger().setLevel("ERROR")
    except ImportError:
        return {"error": "TensorFlow not installed. Run: pip install tensorflow"}

    df = pd.read_csv(csv_path)

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return {"error": f"CSV missing columns: {missing}"}

    df[FEATURES] = df[FEATURES].ffill().fillna(0)

    min_required = SEQUENCE_LENGTH + PREDICTION_DAYS + 10
    if len(df) < min_required:
        return {
            "error": f"Not enough data ({len(df)} rows). Need at least {min_required} records."
        }

    from sklearn.preprocessing import MinMaxScaler

    # ✅ STEP 1: Split BEFORE scaling (prevents leakage)
    split_idx = int(len(df) * 0.8)
    train_df = df[:split_idx]
    test_df = df[split_idx:]

    # ✅ STEP 2: Fit scaler ONLY on training data
    scaler = MinMaxScaler()
    scaler.fit(train_df[FEATURES].values)

    train_scaled = scaler.transform(train_df[FEATURES].values)
    test_scaled = scaler.transform(test_df[FEATURES].values)

    target_idx = FEATURES.index(TARGET)

    # ✅ STEP 3: Create sequences separately
    X_train, y_train = create_sequences(
        train_scaled, SEQUENCE_LENGTH, PREDICTION_DAYS, target_idx
    )
    X_test, y_test = create_sequences(
        test_scaled, SEQUENCE_LENGTH, PREDICTION_DAYS, target_idx
    )

    if len(X_train) < 10 or len(X_test) < 5:
        return {"error": "Not enough sequence data after preprocessing."}

    # ✅ STEP 4: Create validation split from training data
    val_split = int(len(X_train) * 0.8)
    X_tr, X_val = X_train[:val_split], X_train[val_split:]
    y_tr, y_val = y_train[:val_split], y_train[val_split:]

    # ✅ STEP 5: Build model
    model = Sequential(
        [
            Input(shape=(SEQUENCE_LENGTH, len(FEATURES))),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(16, activation="relu"),
            Dense(PREDICTION_DAYS),
        ]
    )

    model.compile(optimizer="adam", loss="mse", metrics=["mae"])

    early_stop = EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True, verbose=0
    )

    history = model.fit(
        X_tr,
        y_tr,
        epochs=100,
        batch_size=16,
        validation_data=(X_val, y_val),
        callbacks=[early_stop],
        verbose=0,
    )

    # ✅ STEP 6: Final evaluation ONLY on test set
    test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)

    # Convert scaled MAE → Celsius
    temp_range = float(scaler.data_max_[target_idx] - scaler.data_min_[target_idx])
    if temp_range < 1e-6:
        temp_range = 1.0

    test_mae_celsius = float(test_mae) * temp_range

    # ✅ Save model & scaler
    os.makedirs(model_dir, exist_ok=True)
    city_key = _city_key(city_name)

    model_path = os.path.join(model_dir, f"{city_key}_lstm.keras")
    scaler_path = os.path.join(model_dir, f"{city_key}_scaler.pkl")

    model.save(model_path)
    with open(scaler_path, "wb") as fh:
        pickle.dump(scaler, fh)

    # Training history
    train_losses = [round(float(v), 6) for v in history.history["loss"]]
    val_losses = [round(float(v), 6) for v in history.history["val_loss"]]

    return {
        "status": "success",
        "city": city_name,
        "epochs_trained": len(train_losses),
        "test_mae_celsius": round(test_mae_celsius, 2),
        "test_loss": round(float(test_loss), 6),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_losses": train_losses[-15:],
        "val_losses": val_losses[-15:],
        "model_path": model_path,
    }


def predict_weather(csv_path: str, model_dir: str, city_name: str) -> dict:
    """
    Load a trained model and scaler, run inference on the most recent
    SEQUENCE_LENGTH days, and return the next PREDICTION_DAYS forecasts.
    """
    try:
        from tensorflow.keras.models import load_model
    except ImportError:
        return {"error": "TensorFlow not installed."}

    city_key = _city_key(city_name)
    model_path = os.path.join(model_dir, f"{city_key}_lstm.keras")
    scaler_path = os.path.join(model_dir, f"{city_key}_scaler.pkl")

    if not os.path.exists(model_path):
        return {
            "error": (
                f'No trained model found for "{city_name}". '
                "Please train the model first."
            )
        }
    if not os.path.exists(scaler_path):
        return {
            "error": "Scaler file missing for this city. Please train the model again."
        }

    model = load_model(model_path, compile=False)
    with open(scaler_path, "rb") as fh:
        scaler = pickle.load(fh)

    df = pd.read_csv(csv_path)
    if "date" not in df.columns:
        return {"error": "CSV missing date column."}
    for col in FEATURES:
        if col not in df.columns:
            return {"error": f"CSV missing column: {col}"}

    df[FEATURES] = df[FEATURES].ffill().fillna(0)

    recent = df[FEATURES].values[-SEQUENCE_LENGTH:]
    scaled_recent = scaler.transform(recent)
    X = scaled_recent.reshape(1, SEQUENCE_LENGTH, len(FEATURES))

    pred_scaled = model.predict(X, verbose=0)[0]

    target_idx = FEATURES.index(TARGET)
    dummy = np.zeros((PREDICTION_DAYS, len(FEATURES)))
    dummy[:, target_idx] = pred_scaled
    pred_actual = scaler.inverse_transform(dummy)[:, target_idx]

    last_date = pd.to_datetime(df["date"].iloc[-1])
    future_dates = [
        (last_date + timedelta(days=i + 1)).strftime("%Y-%m-%d")
        for i in range(PREDICTION_DAYS)
    ]

    predictions = [
        {"date": future_dates[i], "predicted_temp": round(float(pred_actual[i]), 1)}
        for i in range(PREDICTION_DAYS)
    ]

    historical = (
        df[["date", "temp_max", "temp_min"]]
        .tail(30)
        .to_dict(orient="records")
    )
    for row in historical:
        row["temp_max"] = round(float(row["temp_max"]), 1)
        row["temp_min"] = round(float(row["temp_min"]), 1)

    current = df.iloc[-1]

    return {
        "status": "success",
        "city": city_name,
        "current": {
            "date": str(current["date"]),
            "temp_max": round(float(current["temp_max"]), 1),
            "temp_min": round(float(current["temp_min"]), 1),
            "precipitation": round(float(current["precipitation"]), 1),
            "windspeed": round(float(current["windspeed"]), 1),
        },
        "predictions": predictions,
        "historical": historical,
    }


def _city_key(city_name: str) -> str:
    """Normalise a city name to a filesystem-safe key."""
    return city_name.strip().lower().replace(" ", "_").replace(",", "")
