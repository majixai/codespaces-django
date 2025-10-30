"""Simple trainer for next-day stock close forecasting.

This trainer builds lag features (lags 1..5) and trains a RandomForestRegressor.
It saves the trained model with joblib.
"""
from __future__ import annotations
import os
from typing import Tuple
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import joblib


def fetch_close_prices(ticker: str, period: str = "1y") -> pd.Series:
    import yfinance as yf

    df = yf.download(ticker, period=period, progress=False)
    closes = df["Close"]
    # yfinance may return a DataFrame for Close when multiple tickers are requested
    if isinstance(closes, pd.DataFrame):
        # prefer a column matching the ticker, otherwise take the first column
        if ticker in closes.columns:
            series = closes[ticker]
        else:
            series = closes.iloc[:, 0]
    else:
        series = closes
    return series.dropna()


def make_lag_features(series: pd.Series, lags: int = 5) -> Tuple[pd.DataFrame, pd.Series]:
    df = pd.DataFrame({"y": series})
    for lag in range(1, lags + 1):
        df[f"lag_{lag}"] = df["y"].shift(lag)
    df = df.dropna()
    X = df[[f"lag_{i}" for i in range(1, lags + 1)]]
    y = df["y"]
    return X, y


def train_and_save(ticker: str, save_path: str, period: str = "1y") -> str:
    series = fetch_close_prices(ticker, period=period)
    if series.empty:
        raise RuntimeError(f"No data fetched for {ticker}")
    X, y = make_lag_features(series, lags=5)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(model, save_path)
    # register model metadata in DB if Django environment available
    try:
        from stocks.models import StockModelRecord
        # mark previous models for ticker as not active
        StockModelRecord.objects.filter(ticker=ticker).update(active=False)
        rec = StockModelRecord.objects.create(ticker=ticker, model_path=save_path, active=True)
        rec.save()
    except Exception:
        # non-fatal if called outside Django
        pass
    return save_path


def backtest_model(model, series: pd.Series, lags: int = 5) -> float:
    """Return MAE of model on the last portion of series (holdout 10%)."""
    if series.empty:
        raise RuntimeError("empty series")
    X, y = make_lag_features(series, lags=lags)
    if len(X) < 2:
        return float('nan')
    split = int(len(X) * 0.9)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    # if model supports refit, assume trained; else we cannot refit here
    preds = model.predict(X_test)
    mae = float(np.mean(np.abs(preds - y_test)))
    return mae


if __name__ == "__main__":
    # simple local test
    path = train_and_save("AAPL", os.path.join("..", "models", "AAPL_model.joblib"))
    print("Saved", path)
