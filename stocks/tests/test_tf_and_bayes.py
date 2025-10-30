import os
import tempfile
import numpy as np
import pandas as pd

from stocks.ml import tf_trainer, bayesian_trainer
import pytest


def make_series(n=60):
    idx = pd.date_range(end=pd.Timestamp.today(), periods=n)
    vals = np.linspace(100, 120, n) + np.random.RandomState(0).randn(n)*0.1
    return pd.Series(vals, index=idx)


def test_tf_train_and_load(tmp_path):
    pytest.importorskip('tensorflow')
    series = make_series(80)
    out = tf_trainer.train_and_save('TEST', series, str(tmp_path), epochs=1)
    assert os.path.exists(out)
    m = tf_trainer.load_model(out)
    assert m is not None


def test_bayesian_train_and_load(tmp_path):
    pytest.importorskip('pymc')
    series = make_series(80)
    out = bayesian_trainer.train_bayesian('TEST', series, str(tmp_path), draws=10, tune=10)
    assert os.path.exists(out)
    summ = bayesian_trainer.load_bayesian_summary(out)
    assert summ is not None
