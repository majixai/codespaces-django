import os
import json
import pandas as pd
import pytest

# Ensure Django settings are configured for tests run with pytest directly
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'hello_world.settings')
import django
django.setup()

from django.test import Client, override_settings


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Prevent real yfinance calls by default; tests will patch where needed."""
    import yfinance as yf

    def fake_download(tickers, period=None, progress=False):
        # build dummy DataFrame: dates and increasing values
        idx = pd.date_range(end=pd.Timestamp.today(), periods=5)
        if isinstance(tickers, (list, tuple)):
            data = {}
            for t in tickers:
                data[t] = [100 + i * 2 for i in range(len(idx))]
            df = pd.DataFrame(data, index=idx)
            # return multi-level DataFrame matching yfinance structure
            return pd.concat({"Close": df}, axis=1)
        else:
            df = pd.DataFrame({"Close": [100 + i * 2 for i in range(len(idx))]}, index=idx)
            return df

    monkeypatch.setattr('yfinance.download', fake_download)


def test_compute_bullish_rankings_basic():
    from stocks.views import compute_bullish_rankings
    res = compute_bullish_rankings(['AAA','BBB'], period='5d')
    assert isinstance(res, list)
    assert len(res) == 2
    for r in res:
        assert 'ticker' in r and 'pct_change' in r and 'last_close' in r


def test_api_scan_view():
    client = Client()
    resp = client.get('/api/scan/', {'tickers': 'AAA,BBB', 'period': '5d'})
    assert resp.status_code == 200
    data = json.loads(resp.content)
    assert 'watch_results' in data
    assert isinstance(data['watch_results'], list)


def test_api_report_endpoint_in_memory():
    client = Client()
    reports_before = client.get('/api/scan/').json()
    payload = {"foo": "bar", "value": 123}
    resp = client.post('/api/report/', data=json.dumps(payload), content_type='application/json')
    assert resp.status_code == 200
    body = resp.json()
    assert body.get('status') == 'ok'
    # second post
    resp2 = client.post('/api/report/', data=json.dumps({'x':1}), content_type='application/json')
    assert resp2.status_code == 200
