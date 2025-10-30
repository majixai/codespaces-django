import os
import json
from django.conf import settings
from django.shortcuts import render, redirect
from django.views import View
from django.views.generic import TemplateView
import joblib
import pandas as pd
import math
from django.http import JsonResponse, HttpResponseBadRequest, HttpResponseForbidden
from django.views.decorators.csrf import csrf_exempt
from django.utils.decorators import method_decorator
from django.conf import settings
from . import reports_store
import json as _json
from django.views.decorators.http import require_POST
from django.shortcuts import get_object_or_404
from .models import StockModelRecord
from . import genai


def load_model_for_ticker(ticker: str):
    model_dir = os.path.join(settings.BASE_DIR, "stocks", "models")
    model_path = os.path.join(model_dir, f"{ticker}_model.joblib")
    if os.path.exists(model_path):
        return joblib.load(model_path), model_path
    return None, None


def fetch_recent_prices_for_template(ticker: str, period: str = "10d"):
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


def compute_bullish_rankings(tickers, period="1mo"):
    """Return list of dicts with ticker, pct_change over period, last_close.

    tickers: iterable of ticker symbols
    period: yfinance period string (1d,5d,1mo,3mo,6mo,1y, etc.)
    """
    try:
        import yfinance as yf

        # download multi-ticker close prices
        df = yf.download(list(tickers), period=period, progress=False)
        if df.empty:
            return []
        closes = df["Close"]
        results = []
        # when single ticker, closes is a Series
        if isinstance(closes, pd.Series):
            closes = closes.to_frame()

        for col in closes.columns:
            series = closes[col].dropna()
            if series.empty:
                continue
            first = float(series.iloc[0])
            last = float(series.iloc[-1])
            pct = (last - first) / first * 100 if first != 0 else math.nan
            results.append({"ticker": col.upper(), "pct_change": round(pct, 2), "last_close": round(last, 2)})

        # sort by pct_change descending (most bullish first)
        results.sort(key=lambda r: (r["pct_change"] is not None, r["pct_change"]), reverse=True)
        return results
    except Exception:
        return []


class IndexView(TemplateView):
    template_name = "stocks/index.html"

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        ticker = self.request.GET.get("ticker", "AAPL").upper()
        # timeframe for bullish scan (yfinance period strings)
        period = self.request.GET.get("period", "1mo")
        # tickers to scan (comma separated) or default watchlist
        tickers_param = self.request.GET.get("tickers", "AAPL,MSFT,GOOGL,AMZN,TSLA")
        watchlist = [t.strip().upper() for t in tickers_param.split(",") if t.strip()]
        model, model_path = load_model_for_ticker(ticker)

        forecast = None
        chart_labels, chart_data = fetch_recent_prices_for_template(ticker, period="10d")
        if model is not None and chart_data:
            # build lag features matching trainer (lags 1..5) using last values
            lags = []
            for lag in range(1, 6):
                if len(chart_data) >= lag:
                    lags.append(chart_data[-lag])
                else:
                    lags.append(chart_data[0])
            X = pd.DataFrame([lags], columns=[f"lag_{i}" for i in range(1, 6)])
            try:
                pred = model.predict(X)[0]
                forecast = round(float(pred), 2)
            except Exception:
                forecast = None

        ctx.update(
            {
                "ticker": ticker,
                "forecast": forecast,
                "chart_labels": json.dumps(chart_labels),
                "chart_data": json.dumps(chart_data),
                "model_path": model_path,
                "watchlist": ",".join(watchlist),
                "period": period,
                "watch_results": [],
            }
        )
        # compute bullish rankings for watchlist and enrich with projected pct using saved models
        watch_results = []
        if watchlist:
            rankings = compute_bullish_rankings(watchlist, period=period)
            for r in rankings:
                t = r["ticker"]
                # get projection if model exists
                m, _ = load_model_for_ticker(t)
                proj = None
                if m is not None and r.get("last_close") is not None:
                    try:
                        # build lags from recent prices using same period but short
                        labels, data_vals = fetch_recent_prices_for_template(t, period="10d")
                        if data_vals:
                            lags = []
                            for lag in range(1, 6):
                                if len(data_vals) >= lag:
                                    lags.append(data_vals[-lag])
                                else:
                                    lags.append(data_vals[0])
                            X = pd.DataFrame([lags], columns=[f"lag_{i}" for i in range(1, 6)])
                            pred = m.predict(X)[0]
                            proj = round((float(pred) - r["last_close"]) / r["last_close"] * 100, 2)
                    except Exception:
                        proj = None
                r["projected_pct"] = proj
            watch_results = rankings
        ctx["watch_results"] = watch_results
        # prepare diagnostic payload (server-side) for Report button
        try:
            diag = {
                "view": "index",
                "ticker": ticker,
                "forecast": forecast,
                "model_path": model_path,
                "period": period,
                "watchlist": watchlist,
                "watch_results": watch_results,
                "chart_points": {"labels": len(chart_labels), "values": len(chart_data)}
            }
        except Exception:
            diag = {"view": "index", "error": "failed to build diag"}
        ctx["diag"] = json.dumps(diag)
        # inject diag JSON into page for client-side copying
        ctx["diag_json_script"] = f"window.__DIAG = {ctx['diag']};"
        return ctx


class TickerDetailView(TemplateView):
    template_name = "stocks/detail.html"

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        ticker = kwargs.get("ticker").upper()
        model, model_path = load_model_for_ticker(ticker)
        chart_labels, chart_data = fetch_recent_prices_for_template(ticker, period="3mo")

        forecast = None
        if model is not None and chart_data:
            lags = []
            for lag in range(1, 6):
                if len(chart_data) >= lag:
                    lags.append(chart_data[-lag])
                else:
                    lags.append(chart_data[0])
            X = pd.DataFrame([lags], columns=[f"lag_{i}" for i in range(1, 6)])
            try:
                forecast = round(float(model.predict(X)[0]), 2)
            except Exception:
                forecast = None

        ctx.update(
            {
                "ticker": ticker,
                "forecast": forecast,
                "chart_labels": json.dumps(chart_labels),
                "chart_data": json.dumps(chart_data),
                "model_path": model_path,
            }
        )
        # diagnostic payload for detail view
        try:
            diag = {
                "view": "detail",
                "ticker": ticker,
                "forecast": forecast,
                "model_path": model_path,
                "chart_points": {"labels": len(chart_labels), "values": len(chart_data)}
            }
        except Exception:
            diag = {"view": "detail", "error": "failed to build diag"}
        ctx["diag"] = json.dumps(diag)
        ctx["diag_json_script"] = f"window.__DIAG = {ctx['diag']};"
        return ctx


class TrainView(View):
    def get(self, request, ticker: str):
        # Redirect to management command for safety; user should run manage.py in prod
        return redirect("/")


class APIScanView(View):
    """AJAX endpoint to scan a watchlist and return rankings and projected pct."""

    def get(self, request):
        tickers_param = request.GET.get("tickers", "AAPL,MSFT,GOOGL,AMZN,TSLA")
        period = request.GET.get("period", "1mo")
        watchlist = [t.strip().upper() for t in tickers_param.split(",") if t.strip()]
        results = compute_bullish_rankings(watchlist, period=period)
        # add projected_pct similar to IndexView
        for r in results:
            t = r["ticker"]
            m, _ = load_model_for_ticker(t)
            proj = None
            if m is not None and r.get("last_close") is not None:
                try:
                    labels, data_vals = fetch_recent_prices_for_template(t, period="10d")
                    if data_vals:
                        lags = []
                        for lag in range(1, 6):
                            if len(data_vals) >= lag:
                                lags.append(data_vals[-lag])
                            else:
                                lags.append(data_vals[0])
                        X = pd.DataFrame([lags], columns=[f"lag_{i}" for i in range(1, 6)])
                        pred = m.predict(X)[0]
                        proj = round((float(pred) - r["last_close"]) / r["last_close"] * 100, 2)
                except Exception:
                    proj = None
            r["projected_pct"] = proj
        return JsonResponse({"watch_results": results, "period": period})


@method_decorator(csrf_exempt, name="dispatch")
class APIReportView(View):
    """Endpoint to receive a diagnostics report (stored in-memory)."""

    def post(self, request):
        # allow anonymous in DEBUG; otherwise require X-REPORT-TOKEN header matching settings.REPORT_TOKEN
        token_required = getattr(settings, "REPORT_TOKEN", None)
        if token_required and not settings.DEBUG:
            token = request.headers.get("X-REPORT-TOKEN") or request.POST.get("report_token")
            if not token or token != token_required:
                return HttpResponseForbidden("Invalid report token")

        try:
            payload = _json.loads(request.body.decode("utf-8")) if request.body else request.POST.dict()
        except Exception:
            return HttpResponseBadRequest("Invalid JSON")

        # annotate with server timestamp and remote addr
        payload.setdefault("_server_ts", pd.Timestamp.utcnow().isoformat())
        payload.setdefault("_remote_addr", request.META.get("REMOTE_ADDR"))
        reports_store.add_report(payload)
        return JsonResponse({"status": "ok", "stored_count": len(reports_store.get_reports())})


@method_decorator(csrf_exempt, name="dispatch")
class APIPromoteModelView(View):
    """Promote a saved model path as active for a ticker (POST)."""

    def post(self, request):
        try:
            body = _json.loads(request.body.decode('utf-8')) if request.body else {}
        except Exception:
            return HttpResponseBadRequest('Invalid JSON')
        ticker = body.get('ticker')
        path = body.get('model_path')
        if not ticker or not path:
            return HttpResponseBadRequest('ticker and model_path required')
        # create or update StockModelRecord
        rec = StockModelRecord.objects.create(ticker=ticker.upper(), model_path=path, active=True)
        # deactivate older ones
        StockModelRecord.objects.filter(ticker=ticker.upper()).exclude(id=rec.id).update(active=False)
        return JsonResponse({'status': 'ok', 'id': rec.id, 'model_path': rec.model_path})


class APIGenAIView(View):
    """Return GenAI-recommended indicators for a watchlist."""

    def get(self, request):
        tickers_param = request.GET.get('tickers', 'AAPL')
        period = request.GET.get('period', '1mo')
        watchlist = [t.strip().upper() for t in tickers_param.split(',') if t.strip()]
        recs = genai.recommend_indicators(watchlist, period=period)
        return JsonResponse({'recommendations': recs, 'period': period})

