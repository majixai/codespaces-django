import pandas as pd
from stocks.ml import trainer


def test_make_lag_features_basic():
    # simple increasing series -> lag features are shifted correctly
    s = pd.Series([10.0, 11.0, 12.0, 13.0, 14.0, 15.0])
    X, y = trainer.make_lag_features(s, lags=3)
    # after shifting and dropping NA, expect rows = len(s) - lags
    assert len(X) == len(s) - 3
    # check columns
    assert list(X.columns) == ["lag_1", "lag_2", "lag_3"]
    # first row of X corresponds to y=13 with lags [12,11,10]
    first_row = X.iloc[0].tolist()
    assert first_row == [12.0, 11.0, 10.0]
    # corresponding first y
    assert y.iloc[0] == 13.0
