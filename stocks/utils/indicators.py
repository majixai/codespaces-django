from typing import List
import numpy as np
import pandas as pd


def sma(values: List[float], period: int) -> List[float]:
    v = pd.Series(values)
    return v.rolling(period).mean().tolist()


def ema(values: List[float], period: int) -> List[float]:
    v = pd.Series(values)
    return v.ewm(span=period, adjust=False).mean().tolist()


def rsi(values: List[float], period: int = 14) -> List[float]:
    v = pd.Series(values)
    delta = v.diff()
    up = delta.clip(lower=0).rolling(period).mean()
    down = -delta.clip(upper=0).rolling(period).mean()
    rs = up / (down + 1e-9)
    return (100 - (100 / (1 + rs))).tolist()


def bollinger_bands(values: List[float], period: int = 20, n_std: int = 2):
    v = pd.Series(values)
    ma = v.rolling(period).mean()
    std = v.rolling(period).std()
    upper = (ma + n_std * std).tolist()
    lower = (ma - n_std * std).tolist()
    return upper, lower


def macd(values: List[float], fast: int = 12, slow: int = 26, signal: int = 9):
    v = pd.Series(values)
    ema_fast = v.ewm(span=fast, adjust=False).mean()
    ema_slow = v.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = (macd_line - signal_line).tolist()
    return macd_line.tolist(), signal_line.tolist(), hist


def atr(values_high: List[float], values_low: List[float], values_close: List[float], period: int = 14):
    h = pd.Series(values_high)
    l = pd.Series(values_low)
    c = pd.Series(values_close)
    tr1 = h - l
    tr2 = (h - c.shift(1)).abs()
    tr3 = (l - c.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    return atr.tolist()
