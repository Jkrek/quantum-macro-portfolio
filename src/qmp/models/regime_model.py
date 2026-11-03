"""Macroeconomic regime detection with a Gaussian hidden Markov model.

The economy is modelled as moving between a few unobserved states (regimes);
each month's macro features are a noisy draw from the current regime's
distribution, and regimes persist according to a transition matrix. An HMM fits
both, which suits economics: regimes are sticky, so "last month looked like a
recession" is real evidence about this month.

Two kinds of regime probability, and the difference matters:

    filtered  P(regime_t | x_1..x_t)   uses data up to t only -> tradeable
    smoothed  P(regime_t | x_1..x_T)   uses the whole sample  -> descriptive only

hmmlearn's predict/predict_proba return *smoothed* values. They are excellent for
describing history and fatal in a backtest, because they let next year's data
relabel this month. `filtered_probabilities` implements the forward pass alone.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

# Growth, inflation, policy stance and financial stress: the four axes
# economists usually use to tell regimes apart.
REGIME_FEATURES = [
    "yield_curve",
    "inflation_yoy",
    "unemployment_change_12m",
    "industrial_production_yoy",
    "credit_spread",
    "vix",
]

STRESS, INFLATION, EXPANSION, SLOWDOWN = "Stress", "Inflationary", "Expansion", "Slowdown"
REGIME_ORDER = [EXPANSION, SLOWDOWN, INFLATION, STRESS]


@dataclass
class RegimeModel:
    n_regimes: int = 4
    covariance_type: str = "full"
    n_init: int = 20
    seed: int = 0
    features: list[str] = field(default_factory=lambda: list(REGIME_FEATURES))

    def fit(self, X: pd.DataFrame) -> "RegimeModel":
        """Fit on a monthly feature panel. Rows with missing features are dropped.

        The scaler is fit on the same window and stored, so the model can later be
        applied to new months without re-using future statistics. Several random
        initializations are tried because EM only finds a local optimum.
        """
        import logging

        from hmmlearn.hmm import GaussianHMM

        # EM's log-likelihood can dip by ~1e-6 from float rounding, which hmmlearn
        # reports as "not converging". It is noise; keep real errors visible.
        logging.getLogger("hmmlearn").setLevel(logging.ERROR)
        data = X[self.features].dropna()
        self.mean_, self.std_ = data.mean(), data.std()
        Z = self._standardize(data)

        best, best_score = None, -np.inf
        for attempt in range(self.n_init):
            model = GaussianHMM(n_components=self.n_regimes, covariance_type=self.covariance_type,
                                n_iter=500, tol=1e-5, random_state=self.seed + attempt,
                                min_covar=1e-3)
            model.fit(Z)
            score = model.score(Z)
            if np.isfinite(score) and score > best_score:
                best, best_score = model, score

        self.hmm_ = best
        self.log_likelihood_ = float(best_score)
        self.n_obs_ = len(Z)
        self.labels_ = self._name_states()
        return self

    # -- probabilities ---------------------------------------------------------

    def _standardize(self, X: pd.DataFrame) -> np.ndarray:
        return ((X[self.features] - self.mean_) / self.std_).to_numpy()

    def _log_emissions(self, Z: np.ndarray) -> np.ndarray:
        return np.column_stack([
            multivariate_normal(self.hmm_.means_[k], self.hmm_.covars_[k],
                                allow_singular=True).logpdf(Z)
            for k in range(self.n_regimes)
        ]).reshape(len(Z), self.n_regimes)

    def filtered_probabilities(self, X: pd.DataFrame) -> pd.DataFrame:
        """P(regime_t | data through t): the forward algorithm only. Causal."""
        data = X[self.features].dropna()
        log_b = self._log_emissions(self._standardize(data))
        log_A = np.log(self.hmm_.transmat_ + 1e-300)

        log_alpha = np.empty_like(log_b)
        log_alpha[0] = np.log(self.hmm_.startprob_ + 1e-300) + log_b[0]
        log_alpha[0] -= logsumexp(log_alpha[0])
        for t in range(1, len(log_b)):
            log_alpha[t] = logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0) + log_b[t]
            log_alpha[t] -= logsumexp(log_alpha[t])
        return self._frame(np.exp(log_alpha), data.index)

    def smoothed_probabilities(self, X: pd.DataFrame) -> pd.DataFrame:
        """P(regime_t | the whole sample). Uses future data: description only."""
        data = X[self.features].dropna()
        return self._frame(self.hmm_.predict_proba(self._standardize(data)), data.index)

    def most_likely(self, probabilities: pd.DataFrame) -> pd.Series:
        return probabilities.idxmax(axis=1).rename("regime")

    def _frame(self, probabilities: np.ndarray, index) -> pd.DataFrame:
        frame = pd.DataFrame(probabilities, index=index,
                             columns=[self.labels_[k] for k in range(self.n_regimes)])
        return frame[[r for r in self.regime_names if r in frame.columns]]

    # -- interpretation --------------------------------------------------------

    @property
    def regime_names(self) -> list[str]:
        known = [r for r in REGIME_ORDER if r in self.labels_.values()]
        return known + sorted(set(self.labels_.values()) - set(known))

    def _name_states(self) -> dict[int, str]:
        """Attach economic names to the fitted states from their mean features.

        Works in standardized units, in order of how unambiguous each signal is:
          Stress        wide spreads, high VIX, rising unemployment, falling output
          Expansion     of the rest, the calmest: lowest VIX + credit spread
          Inflationary  of the remaining two, the higher inflation
          Slowdown      the last one (typically a flat curve and choppier markets)
        Any other state count gets neutral names ordered by stress.
        """
        z = pd.DataFrame(self.hmm_.means_, columns=self.features)
        stress = (z["credit_spread"] + z["vix"] + z["unemployment_change_12m"]
                  - z["industrial_production_yoy"])
        if self.n_regimes != 4:
            order = stress.sort_values().index
            return {int(k): f"Regime {i + 1}" for i, k in enumerate(order)}

        labels, remaining = {}, list(range(4))

        def take(state, name):
            labels[int(state)] = name
            remaining.remove(int(state))

        take(stress.idxmax(), STRESS)
        take((z["vix"] + z["credit_spread"]).loc[remaining].idxmin(), EXPANSION)
        take(z.loc[remaining, "inflation_yoy"].idxmax(), INFLATION)
        take(remaining[0], SLOWDOWN)
        return labels

    def regime_profiles(self) -> pd.DataFrame:
        """Mean of each feature per regime, in original units."""
        means = pd.DataFrame(self.hmm_.means_, columns=self.features) * self.std_.values + self.mean_.values
        means.index = [self.labels_[k] for k in range(self.n_regimes)]
        return means.loc[self.regime_names]

    def transition_matrix(self) -> pd.DataFrame:
        names = [self.labels_[k] for k in range(self.n_regimes)]
        frame = pd.DataFrame(self.hmm_.transmat_, index=names, columns=names)
        return frame.loc[self.regime_names, self.regime_names]

    def expected_duration_months(self) -> pd.Series:
        """1 / (1 - P(stay)): how long a regime typically lasts once entered."""
        stay = pd.Series(np.diag(self.transition_matrix()), index=self.regime_names)
        return 1.0 / (1.0 - stay)


def recession_overlap(regimes: pd.Series, recession: pd.Series) -> pd.DataFrame:
    """How each regime lines up with NBER-dated recessions.

    `share_in_recession` is P(recession | regime), `recall` is the fraction of
    all recession months that the regime captured.
    """
    joined = pd.concat([regimes.rename("regime"), recession.rename("recession")],
                       axis=1, join="inner").dropna()
    total_recession = joined["recession"].sum()
    out = joined.groupby("regime")["recession"].agg(months="size", recession_months="sum")
    out["share_in_recession"] = out["recession_months"] / out["months"]
    out["recall"] = out["recession_months"] / total_recession if total_recession else np.nan
    return out


def performance_by_regime(monthly_returns: pd.DataFrame, regimes: pd.Series) -> pd.DataFrame:
    """Annualized return, volatility and Sharpe of each asset within each regime.

    `regimes` must already be lagged so the label applied to month m was known
    at the end of month m-1 (see `regime_at_decision_time`).
    """
    joined = monthly_returns.join(regimes.rename("regime"), how="inner").dropna(subset=["regime"])
    rows = []
    for regime, group in joined.groupby("regime"):
        returns = group.drop(columns="regime")
        mean, vol = returns.mean() * 12, returns.std() * np.sqrt(12)
        for asset in returns.columns:
            rows.append({"regime": regime, "asset": asset, "months": len(returns),
                         "ann_return": mean[asset], "ann_volatility": vol[asset],
                         "sharpe": mean[asset] / vol[asset] if vol[asset] > 0 else np.nan,
                         "worst_month": returns[asset].min()})
    return pd.DataFrame(rows)


def regime_at_decision_time(regimes: pd.Series) -> pd.Series:
    """Shift month-end regime labels forward one month.

    The regime filtered at the end of month m is what an investor knows when
    choosing the portfolio held during month m+1.
    """
    shifted = regimes.copy()
    shifted.index = shifted.index + pd.offsets.MonthEnd(1)
    return shifted


def regime_moments(monthly_returns: pd.DataFrame, regimes: pd.Series,
                   min_months: int = 12) -> dict[str, tuple[pd.Series, pd.DataFrame]]:
    """Regime-conditional annualized (mu, Sigma) for every regime with enough data."""
    joined = monthly_returns.join(regimes.rename("regime"), how="inner").dropna(subset=["regime"])
    moments = {}
    for regime, group in joined.groupby("regime"):
        returns = group.drop(columns="regime")
        if len(returns) >= min_months:
            moments[regime] = (returns.mean() * 12, returns.cov() * 12)
    return moments


def blend_moments(probabilities: pd.Series,
                  moments: dict[str, tuple[pd.Series, pd.DataFrame]]) -> tuple[pd.Series, pd.DataFrame]:
    """Probability-weighted mixture of regime moments.

    mu = sum_r p_r mu_r. The mixture covariance adds the spread of the regime
    means: Sigma = sum_r p_r (Sigma_r + mu_r mu_r^T) - mu mu^T, so uncertainty
    about *which* regime we are in shows up as extra risk.
    """
    regimes = [r for r in moments if probabilities.get(r, 0) > 0]
    weights = probabilities[regimes] / probabilities[regimes].sum()
    mu = sum(weights[r] * moments[r][0] for r in regimes)
    second = sum(weights[r] * (moments[r][1] + np.outer(moments[r][0], moments[r][0])) for r in regimes)
    sigma = second - np.outer(mu, mu)
    return mu, pd.DataFrame(sigma, index=mu.index, columns=mu.index)
