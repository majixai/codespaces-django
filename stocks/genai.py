"""GenAI indicator recommender.

This module provides a thin wrapper that can use a real LLM if configured
or a heuristic fallback that inspects price series (via yfinance) and
recommends indicator types and parameters.
"""
from __future__ import annotations
from typing import List, Dict, Any, Optional
import os
import numpy as np
import pandas as pd

try:
    # optional OpenAI usage if openai package and key available
    import openai
    OPENAI_AVAILABLE = True
except Exception:
    OPENAI_AVAILABLE = False

def _fetch_recent_prices_for_template(ticker: str, period: str = "10d"):
    try:
        import yfinance as yf

        df = yf.download(ticker, period=period, progress=False)
        if df.empty:
            return [], []
        closes = df["Close"]
        labels = [d.strftime("%Y-%m-%d") for d in closes.index]
        values = [float(v) for v in closes.values]
        return labels, values
    except Exception:
        return [], []


def _heuristic_recommendation(labels: List[str], values: List[float]) -> List[Dict[str, Any]]:
    """Simple heuristic to recommend indicators.

    - If recent returns stdev is high -> recommend volatility indicators (ATR, RSI)
    - If long-term slope positive -> recommend trend indicators (EMA, MACD)
    - Otherwise recommend SMA and Bollinger Bands
    """
    if not values:
        return []
    arr = np.array(values)
    # returns
    rets = np.diff(arr) / (arr[:-1] + 1e-9)
    vol = float(np.nanstd(rets[-10:]) if len(rets) >= 10 else np.nanstd(rets))
    # slope over entire window
    if len(arr) >= 2:
        slope = float((arr[-1] - arr[0]) / len(arr))
    else:
        slope = 0.0

    recommendations: List[Dict[str, Any]] = []
    if not np.isnan(vol) and vol > 0.01:
        # volatile
        recommendations.append({"type": "ATR", "period": 14})
        recommendations.append({"type": "RSI", "period": 14})
    if slope > 0.05:
        # trending up
        recommendations.append({"type": "EMA", "period": 10})
        recommendations.append({"type": "MACD", "fast": 12, "slow": 26, "signal": 9})
    if abs(slope) <= 0.05 and (np.isnan(vol) or vol <= 0.01):
        # sideways
        recommendations.append({"type": "SMA", "period": 20})
        recommendations.append({"type": "Bollinger", "period": 20, "n_std": 2})

    # always offer a short SMA for smoothing
    recommendations.insert(0, {"type": "SMA", "period": 5})
    return recommendations


def recommend_indicators_for_ticker(ticker: str, period: str = "1mo") -> List[Dict[str, Any]]:
    """Return recommended indicators for a single ticker.

    If OPENAI_API_KEY is set and openai is available, this function may call
    the LLM to get a richer recommendation. Otherwise, it falls back to a
    deterministic heuristic.
    """
    labels, values = _fetch_recent_prices_for_template(ticker, period=period)
    # if LLM available and key present, call it (simple prompt) -- optional
    api_key = os.environ.get("OPENAI_API_KEY")
    if OPENAI_AVAILABLE and api_key:
        try:
            openai.api_key = api_key
            prompt = (
                f"Given the recent closing prices for {ticker}, labels={labels[-8:]}, "
                f"values={values[-8:]}, recommend 3 indicators and parameters to detect bullish setups."
            )
            resp = openai.Completion.create(engine="text-davinci-003", prompt=prompt, max_tokens=150)
            text = resp.choices[0].text.strip()
            # naive parse: expect lines like TYPE:param
            recs = []
            for line in text.splitlines():
                if not line.strip():
                    continue
                parts = line.replace(':', ' ').split()
                recs.append({"type": parts[0].upper(), "raw": line})
            if recs:
                return recs
        except Exception:
            # fall back to heuristic on any error
            pass

    return _heuristic_recommendation(labels, values)


def recommend_indicators(tickers: List[str], period: str = "1mo") -> Dict[str, List[Dict[str, Any]]]:
    out = {}
    for t in tickers:
        out[t.upper()] = recommend_indicators_for_ticker(t, period=period)
    return out
