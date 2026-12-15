import numpy as np
import pandas as pd
import pytest

from qmp.evaluation.walk_forward import REGIME_FEATURES, simulate


def inputs():
    rng = np.random.default_rng(17)
    dates = pd.date_range("2000-01-31", periods=126, freq="ME")
    returns = pd.DataFrame(rng.normal(.005, .03, (126, 4)), index=dates,
                           columns=["SPY", "IEF", "GLD", "QQQ"])
    features = pd.DataFrame(rng.normal(size=(126, len(REGIME_FEATURES))),
                            index=dates, columns=REGIME_FEATURES)
    return returns, features


def constant(history, features, k):
    return np.array([.5, .5, 0., 0.])


def test_no_future_data():
    r, f = inputs()
    seen = []
    def observe(history, features, k):
        seen.append((history.index[-1], features.index[-1]))
        return constant(history, features, k)
    simulate(r, f, warmup=124, k=2, selector=observe)
    assert seen == [(r.index[123],)*2, (r.index[124],)*2]


def test_costs_and_weight_drift():
    r, f = inputs()
    r[:] = 0.
    r.iloc[-2, 0] = .1
    rows = simulate(r, f, warmup=124, k=2, selector=constant)
    pair = rows[rows.strategy == "regime_qubo"]
    assert pair.iloc[0].net == pytest.approx(.999 * 1.05 - 1)
    assert pair.iloc[1].traded == pytest.approx(2*(.55/1.05 - .5))
    assert rows[rows.strategy == "SPY"].iloc[-1].traded == pytest.approx(0)


def test_invalid_input():
    r, f = inputs()
    with pytest.raises(ValueError):
        simulate(r.drop(r.index[90]), f)
    with pytest.raises(ValueError):
        simulate(r, f, cost_bps=-1)


def test_exact_strategy():
    r, f = inputs()
    out = simulate(r, f, warmup=125, k=2)
    assert len(out) == 4
    assert (out.iloc[0][r.columns] > 0).sum() == 2
