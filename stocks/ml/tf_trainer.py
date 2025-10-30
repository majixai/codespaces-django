"""Minimal TensorFlow trainer for next-day close forecasting using lag features.

This trainer is lightweight for demos and tests: small model, few epochs.
"""
from __future__ import annotations
import os
from typing import Tuple
import numpy as np
import pandas as pd

try:
    import tensorflow as tf
except Exception:
    tf = None


def make_lag_features(series: pd.Series, lags: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.DataFrame({"y": series})
    for lag in range(1, lags + 1):
        df[f"lag_{lag}"] = df["y"].shift(lag)
    df = df.dropna()
    X = df[[f"lag_{i}" for i in range(1, lags + 1)]].values.astype(float)
    y = df["y"].values.astype(float)
    return X, y


def build_model(input_dim: int):
    if tf is None:
        raise RuntimeError("TensorFlow is not available")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Reshape((input_dim, 1)),
        tf.keras.layers.LSTM(16, activation='tanh'),
        tf.keras.layers.Dense(8, activation='relu'),
        tf.keras.layers.Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model


def train_and_save(ticker: str, series: pd.Series, save_dir: str, epochs: int = 5) -> str:
    X, y = make_lag_features(series)
    if len(X) < 2:
        raise RuntimeError("Not enough data to train")
    model = build_model(X.shape[1])
    model.fit(X, y, epochs=epochs, batch_size=8, verbose=0)
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{ticker}_tf")
    model.save(path)
    return path


def load_model(path: str):
    if tf is None:
        raise RuntimeError("TensorFlow is not available")
    return tf.keras.models.load_model(path)
