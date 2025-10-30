"""Simple Bayesian trainer using PyMC for lag-feature linear regression.

Runs a light-weight inference (ADVI) for small datasets used in tests.
"""
from __future__ import annotations
import os
from typing import Tuple
import numpy as np
import pandas as pd

try:
    import pymc as pm
    import aesara.tensor as at
except Exception:
    pm = None


def make_lag_features(series: pd.Series, lags: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.DataFrame({"y": series})
    for lag in range(1, lags + 1):
        df[f"lag_{lag}"] = df["y"].shift(lag)
    df = df.dropna()
    X = df[[f"lag_{i}" for i in range(1, lags + 1)]].values.astype(float)
    y = df["y"].values.astype(float)
    return X, y


def train_bayesian(ticker: str, series: pd.Series, save_dir: str, draws: int = 100, tune: int = 100) -> str:
    if pm is None:
        raise RuntimeError("PyMC is not available")
    X, y = make_lag_features(series)
    if len(X) < 2:
        raise RuntimeError("Not enough data to train")

    with pm.Model() as model:
        sigma = pm.HalfNormal('sigma', sigma=1.0)
        coeffs = pm.Normal('coeffs', mu=0, sigma=1, shape=X.shape[1])
        mu = pm.math.dot(X, coeffs)
        y_obs = pm.Normal('y_obs', mu=mu, sigma=sigma, observed=y)
        # run short ADVI for speed in tests
        approx = pm.fit(n=200, method='advi', progressbar=False)
        trace = approx.sample(draws)

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"{ticker}_bayes.npy")
    # save posterior means as a quick artifact
    summary = pm.summary(trace)
    np.save(path, summary.to_records())
    return path


def load_bayesian_summary(path: str):
    return np.load(path, allow_pickle=True)
