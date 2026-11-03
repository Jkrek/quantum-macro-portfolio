"""Regime model tests on synthetic data with known regimes (no network)."""

import numpy as np
import pandas as pd
import pytest

from qmp.models.regime_model import (
    REGIME_FEATURES,
    RegimeModel,
    blend_moments,
    performance_by_regime,
    recession_overlap,
    regime_at_decision_time,
    regime_moments,
)

# Feature means for four well-separated synthetic regimes, in feature order:
# yield_curve, inflation_yoy, unemployment_change_12m, industrial_production_yoy,
# credit_spread, vix
PROFILES = {
    "Expansion":    [1.5, 2.0, -0.5, 4.0, 1.8, 13.0],
    "Inflationary": [0.3, 6.0, -0.2, 2.0, 2.0, 18.0],
    "Slowdown":     [0.0, 2.5, 0.4, -1.0, 2.6, 21.0],
    "Stress":       [1.0, 1.0, 2.5, -8.0, 5.0, 40.0],
}


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(42)
    # Persistent regime path: long blocks, as in a real business cycle.
    blocks = ["Expansion", "Inflationary", "Slowdown", "Stress", "Expansion",
              "Slowdown", "Stress", "Expansion", "Inflationary", "Expansion"]
    path = np.concatenate([[b] * int(rng.integers(18, 36)) for b in blocks])
    means = np.array([PROFILES[r] for r in path])
    scale = np.array([0.3, 0.4, 0.2, 0.8, 0.2, 2.0])
    X = pd.DataFrame(means + rng.normal(size=means.shape) * scale, columns=REGIME_FEATURES,
                     index=pd.date_range("1995-01-31", periods=len(path), freq="ME"))
    truth = pd.Series(path, index=X.index)
    model = RegimeModel(n_init=5, seed=0).fit(X)
    return X, truth, model


def test_recovers_and_names_known_regimes(synthetic):
    X, truth, model = synthetic
    predicted = model.most_likely(model.smoothed_probabilities(X))
    assert (predicted == truth).mean() > 0.95
    assert set(model.regime_names) == set(PROFILES)


def test_filtered_probabilities_are_causal(synthetic):
    """Appending future months must not change any earlier filtered probability."""
    X, _, model = synthetic
    full = model.filtered_probabilities(X)
    truncated = model.filtered_probabilities(X.iloc[:150])
    pd.testing.assert_frame_equal(full.iloc[:150], truncated, atol=1e-10, rtol=0)


def test_smoothed_probabilities_use_the_future(synthetic):
    """...whereas smoothing does change past values — which is why it is not tradeable.

    Needs overlapping regimes: with perfectly separated ones every posterior is
    pinned at 0 or 1 and there is nothing left for future data to revise.
    """
    X, _, _ = synthetic
    rng = np.random.default_rng(7)
    noisy = X + rng.normal(size=X.shape) * X.std().to_numpy() * 4.0
    model = RegimeModel(n_init=3, seed=0, covariance_type="diag").fit(noisy)
    full = model.smoothed_probabilities(noisy)
    truncated = model.smoothed_probabilities(noisy.iloc[:150])
    assert np.abs(full.iloc[:150].to_numpy() - truncated.to_numpy()).max() > 0.01
    # The filtered version of the same data is unaffected, as required.
    pd.testing.assert_frame_equal(model.filtered_probabilities(noisy).iloc[:150],
                                  model.filtered_probabilities(noisy.iloc[:150]),
                                  atol=1e-10, rtol=0)


def test_filtered_equals_smoothed_at_final_step(synthetic):
    """Forward-backward identity: with no future data left, the two agree."""
    X, _, model = synthetic
    np.testing.assert_allclose(model.filtered_probabilities(X).iloc[-1],
                               model.smoothed_probabilities(X).iloc[-1], atol=1e-6)


def test_probabilities_are_distributions(synthetic):
    X, _, model = synthetic
    probs = model.filtered_probabilities(X)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-9)
    assert (probs >= 0).all().all()


def test_regimes_are_persistent(synthetic):
    _, _, model = synthetic
    assert (model.expected_duration_months() > 6).all()
    np.testing.assert_allclose(model.transition_matrix().sum(axis=1), 1.0)


def test_profiles_are_in_original_units(synthetic):
    _, _, model = synthetic
    profiles = model.regime_profiles()
    assert profiles.loc["Stress", "vix"] == pytest.approx(40.0, abs=2.0)
    assert profiles.loc["Inflationary", "inflation_yoy"] == pytest.approx(6.0, abs=0.5)


def test_decision_time_lag_moves_labels_forward_one_month():
    labels = pd.Series(["A", "B"], index=pd.to_datetime(["2020-01-31", "2020-02-29"]))
    lagged = regime_at_decision_time(labels)
    assert list(lagged.index) == list(pd.to_datetime(["2020-02-29", "2020-03-31"]))
    assert list(lagged) == ["A", "B"]


def test_recession_overlap_counts():
    idx = pd.date_range("2000-01-31", periods=6, freq="ME")
    regimes = pd.Series(["Stress", "Stress", "Expansion", "Expansion", "Stress", "Expansion"], index=idx)
    recession = pd.Series([1, 1, 0, 0, 0, 1], index=idx)
    out = recession_overlap(regimes, recession)
    assert out.loc["Stress", "share_in_recession"] == pytest.approx(2 / 3)
    assert out.loc["Stress", "recall"] == pytest.approx(2 / 3)


def test_regime_moments_and_blend():
    idx = pd.date_range("2000-01-31", periods=48, freq="ME")
    returns = pd.DataFrame({"A": [0.02] * 24 + [-0.01] * 24, "B": [0.0] * 24 + [0.01] * 24}, index=idx)
    regimes = pd.Series(["Good"] * 24 + ["Bad"] * 24, index=idx)
    moments = regime_moments(returns, regimes)
    assert moments["Good"][0]["A"] == pytest.approx(0.24)
    mu, sigma = blend_moments(pd.Series({"Good": 0.5, "Bad": 0.5}), moments)
    assert mu["A"] == pytest.approx(0.5 * 0.24 + 0.5 * -0.12)
    # Regime uncertainty alone creates variance even though returns within each
    # regime are constant: Var = E[mu^2] - E[mu]^2.
    assert sigma.loc["A", "A"] == pytest.approx(0.5 * 0.24**2 + 0.5 * 0.12**2 - mu["A"] ** 2)

    stats = performance_by_regime(returns, regimes)
    assert set(stats["regime"]) == {"Good", "Bad"}
