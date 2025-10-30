from stocks.utils import indicators


def test_sma_and_ema_basic():
    values = [1,2,3,4,5,6]
    s = indicators.sma(values, period=3)
    assert s[-1] == (4+5+6)/3
    e = indicators.ema(values, period=3)
    assert len(e) == len(values)


def test_bollinger_and_macd():
    values = [i for i in range(1,51)]
    upper, lower = indicators.bollinger_bands(values, period=5)
    macd_line, signal, hist = indicators.macd(values)
    assert len(upper) == len(values)
    assert len(hist) == len(values)
