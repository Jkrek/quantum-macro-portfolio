"""Expanding-window benchmark for the exact regime-aware QUBO objective."""
import numpy as np
import pandas as pd

from qmp.models.regime_model import (
    REGIME_FEATURES, RegimeModel, blend_moments, regime_at_decision_time, regime_moments,
)
from qmp.optimization.qubo import build_portfolio_qubo
from qmp.optimization.classical_solver import brute_force


def allocation(history, features, k):
    """Only receives data available strictly before the return under test."""
    model = RegimeModel(n_init=3, seed=42).fit(features)
    filtered = model.filtered_probabilities(features)
    labels = regime_at_decision_time(model.most_likely(filtered))
    estimates = regime_moments(history, labels)
    if estimates and filtered.iloc[-1].reindex(list(estimates)).sum() > 0:
        mu, cov = blend_moments(filtered.iloc[-1], estimates)
    else:
        mu, cov = 12 * history.mean(), 12 * history.cov()
    problem = build_portfolio_qubo(mu, cov, k=k)
    chosen = brute_force(problem).x
    if not problem.is_feasible(chosen):
        raise ValueError("Infeasible solution")
    return np.asarray(chosen, dtype=float) / k


def simulate(returns, features, warmup=60, cost_bps=10, k=3, selector=allocation):
    """Monthly simple returns, month-end release-adjusted features and per-side costs."""
    if not 0 <= cost_bps < 5000 or not 2 <= warmup < len(returns):
        raise ValueError("Invalid cost or warmup")
    for panel in (returns, features):
        if (not panel.index.is_monotonic_increasing or panel.index.has_duplicates or
                not panel.index.is_month_end.all() or not np.isfinite(panel.to_numpy()).all()):
            raise ValueError("Expected finite, ordered, unique month-end observations")
    if not returns.index.equals(pd.date_range(returns.index[0], periods=len(returns), freq="ME")):
        raise ValueError("Missing return month")
    if (returns <= -1).any().any() or not returns.columns.is_unique:
        raise ValueError("Invalid return or duplicate ticker")
    tickers = returns.columns
    n = len(tickers)
    equity = (tickers == "SPY").astype(float)
    bonds = (tickers == "IEF").astype(float)
    if not equity.any() or not bonds.any() or not 1 <= k <= n:
        raise ValueError("Need SPY, IEF and a valid cardinality")
    prior, records = {}, []
    for i in range(warmup, len(returns)):
        stop = returns.index[i-1]
        known = features.loc[:stop, REGIME_FEATURES]
        if known.empty or known.index[-1] != stop:
            raise ValueError("Missing decision-month features")
        weights = selector(returns.iloc[:i], known, k)
        targets = {"regime_qubo": weights, "equal": np.ones(n)/n,
                   "60_40": .6*equity + .4*bonds, "SPY": equity}
        r = returns.iloc[i].to_numpy()
        for label, w in targets.items():
            if not np.isclose(w.sum(), 1) or (w < 0).any():
                raise ValueError("Invalid allocation")
            traded = np.abs(w - prior.get(label, np.zeros(n))).sum()
            gross = float(w @ r)
            net = (1 - traded * cost_bps / 10000) * (1 + gross) - 1
            prior[label] = w * (1 + r) / (1 + gross)
            records.append(dict(month=returns.index[i], strategy=label, gross=gross,
                                traded=traded, net=net, **dict(zip(tickers, w))))
    return pd.DataFrame(records)


if __name__ == "__main__":
    from qmp.config import FULL_UNIVERSE
    from qmp.data.macro_data import available_at, load_macro
    from qmp.data.market_data import load_prices
    from qmp.features.features import monthly_macro_features

    prices = load_prices(list(FULL_UNIVERSE)[:8], start="2007-01-01")
    panel = monthly_macro_features(available_at(load_macro(start="1985-01-01")))
    features = panel.loc["1990-06":, REGIME_FEATURES].dropna()
    returns = prices.resample("ME").last().pct_change().dropna()
    result = simulate(returns, features)
    result.to_csv("walk_forward.csv", index=False)
    print(result.groupby("strategy").net.agg(lambda x: (1 + x).prod() - 1))
