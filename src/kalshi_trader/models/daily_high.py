"""Fair value of Kalshi daily-high brackets from NBM forecasts.

The idea
--------
A bracket such as "81 to 82 degrees" pays $1 if the day's high lands in it, so
its fair value is the probability of that. We get it in two steps:

1. **Distribution of the high.** Start from NOAA's blend (NBM), which publishes
   a mean, a spread and percentiles, then correct its systematic errors using
   past forecast/outcome pairs. The high is modelled as a Student-t variable

       T ~ center + w1 * (NBS high - center) + w2 * (NBS hourly max - center)
             + bias[station] + season(day of year) + scale * t(nu)
       log(scale) = a + b * log(NBM spread) + c * log(1 + disagreement) + extra[station]

   ``center`` and the spread come from NBM's percentile bulletin (NBP); the
   other two inputs from its short-range one (NBS). Disagreement is the gap
   between the two bulletins: when they differ, the day is hard to forecast.

   This is "EMOS" (ensemble model output statistics), the standard way to
   calibrate a weather ensemble, with fat tails instead of Gaussian ones.
2. **Brackets.** The official high is a whole degree, so P(T = 81) is the
   mass between 80.5 and 81.5, and a bracket sums its degrees.

Fitting maximises the likelihood of the *whole-degree* outcomes, which is the
log score of the very thing being priced. Two priors keep it stable: station
terms are shrunk towards zero, and older days are down-weighted
exponentially so the model follows seasons and NBM version changes.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import stdtr
from scipy.stats import t as t_dist

Z90 = 1.2815515655446004  # 90th percentile of the standard normal
MIN_SPREAD = 0.7  # NBM rounds to whole degrees; its "0" and "1" are not literal
P_FLOOR = 1e-9
NU_GRID = (3.0, 4.0, 6.0, 10.0, 30.0)  # tail weights tried; 30 is close to Gaussian
SPREAD_PRIOR = 0.3  # a 0.3 log-scale offset is penalised like a 1 degree bias


def center_and_spread(f: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Undo some of NBM's whole-degree rounding by averaging its summaries.

    The mean and the percentiles are each rounded separately, so averaging them
    recovers a fraction of a degree. That matters when a bracket is 2 wide.
    """
    center = (f["mean"] + (f["p25"] + f["p50"] + f["p75"]) / 3 + (f["p10"] + f["p90"]) / 2) / 3
    spread = (f["sd"] + (f["p90"] - f["p10"]) / (2 * Z90)) / 2
    return center.to_numpy(float), np.maximum(spread.to_numpy(float), MIN_SPREAD)


def nbs_gaps(f: pd.DataFrame, center: np.ndarray) -> np.ndarray:
    """NBS high and hourly max relative to ``center``; 0 where NBS is missing."""
    cols = f.reindex(columns=["txn", "t3h_max"]).to_numpy(float)
    return np.nan_to_num(cols - center[:, None], nan=0.0)


def _season_wave(dates: pd.Series) -> np.ndarray:
    angle = 2 * np.pi * pd.to_datetime(dates).dt.dayofyear.to_numpy() / 365.25
    return np.column_stack([np.cos(angle), np.sin(angle)])


def interval_prob(lo, hi, loc, scale, nu) -> np.ndarray:
    """P(lo < X < hi) for X ~ loc + scale * t(nu), accurate in both tails."""
    a, b = (np.asarray(lo) - loc) / scale, (np.asarray(hi) - loc) / scale
    flip = a > 0  # use the symmetric lower tail to avoid 1 - 1 cancellation
    a, b = np.where(flip, -b, a), np.where(flip, -a, b)
    return stdtr(nu, b) - stdtr(nu, a)


@dataclass(frozen=True)
class Hyper:
    nbs: bool = True  # use the NBS inputs
    half_life_days: float = 365.0  # weight of a training day halves every this many days
    seasonal: bool = True  # NBM runs cold in winter and warm in spring
    shrink: float = 20.0  # pull of station terms towards zero, in (weighted) days of data


@dataclass(frozen=True)
class HighModel:
    """A fitted calibration. Immutable, so a backtest cannot refit by accident."""

    stations: tuple[str, ...]
    bias0: float
    bias: np.ndarray
    log_scale0: float
    spread_power: float
    log_scale: np.ndarray
    nu: float
    season: np.ndarray  # coefficients of (cos, sin) of the day of year
    nbs_weights: np.ndarray  # (w1, w2)
    disagreement: float

    # ------------------------------------------------------------- fitting
    @classmethod
    def fit(cls, train: pd.DataFrame, hyper: Hyper = Hyper()) -> HighModel:
        """``train``: NBM columns plus ``station``, ``target_date``, ``high_f``."""
        if len(train) < 100:
            raise ValueError(f"only {len(train)} training days")
        stations = tuple(sorted(train["station"].unique()))
        idx = train["station"].map({s: i for i, s in enumerate(stations)}).to_numpy()
        center, spread = center_and_spread(train)
        y = train["high_f"].to_numpy(float)
        dates = pd.to_datetime(train["target_date"])
        age = (dates.max() - dates).dt.days.to_numpy()
        w = 0.5 ** (age / hyper.half_life_days)
        wave = _season_wave(train["target_date"])
        k, log_spread = len(stations), np.log(spread)

        # One row of the design matrix per day: location terms, then log-scale terms.
        one_hot = np.eye(k)[idx]
        gaps = nbs_gaps(train, center) * hyper.nbs
        disagree = np.log1p(np.abs(gaps[:, 0]))
        loc_x = np.column_stack([np.ones(len(y)), gaps, wave * hyper.seasonal, one_hot])
        scale_x = np.column_stack([np.ones(len(y)), log_spread, disagree, one_hot])
        n_loc = loc_x.shape[1]
        pull_loc = np.r_[np.zeros(3), np.ones(n_loc - 3)] * hyper.shrink
        pull_scale = np.r_[np.zeros(3), np.full(k, SPREAD_PRIOR**-2)] * hyper.shrink

        def loss(x: np.ndarray, nu: float) -> tuple[float, np.ndarray]:
            """Penalised negative log likelihood per unit weight, and its gradient."""
            beta, gamma = x[:n_loc], x[n_loc:]
            loc, scale = center + loc_x @ beta, np.exp(np.clip(scale_x @ gamma, -3, 4))
            a, b = (y - 0.5 - loc) / scale, (y + 0.5 - loc) / scale
            p = np.maximum(interval_prob(y - 0.5, y + 0.5, loc, scale, nu), P_FLOOR)
            fa, fb = t_dist.pdf(a, nu), t_dist.pdf(b, nu)
            g_loc = w * (fb - fa) / (scale * p)
            g_scale = w * (b * fb - a * fa) / p
            value = -(w * np.log(p)).sum() + (pull_loc @ beta**2 + pull_scale @ gamma**2) / 2
            grad = np.r_[loc_x.T @ g_loc + pull_loc * beta, scale_x.T @ g_scale + pull_scale * gamma]
            return value / w.sum(), grad / w.sum()

        best, x0 = None, np.zeros(n_loc + scale_x.shape[1])
        x0[n_loc + 1] = 0.7
        for nu in NU_GRID:
            res = minimize(loss, x0, args=(nu,), jac=True, method="L-BFGS-B")
            if best is None or res.fun < best[0]:
                best = (res.fun, nu, res.x)
            x0 = res.x
        _, nu, x = best
        beta, gamma = x[:n_loc], x[n_loc:]
        return cls(
            stations=stations, bias0=float(beta[0]), nbs_weights=beta[1:3] * hyper.nbs,
            season=beta[3:5] * hyper.seasonal, bias=beta[5:], log_scale0=float(gamma[0]),
            spread_power=float(gamma[1]), disagreement=float(gamma[2]) * hyper.nbs,
            log_scale=gamma[3:], nu=nu,
        )

    # --------------------------------------------------------- prediction
    def params(self, f: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        idx = f["station"].map({s: i for i, s in enumerate(self.stations)}).to_numpy()
        center, spread = center_and_spread(f)
        gaps = nbs_gaps(f, center)
        loc = (center + self.bias0 + gaps @ self.nbs_weights + self.bias[idx]
               + _season_wave(f["target_date"]) @ self.season)
        log_scale = (self.log_scale0 + self.spread_power * np.log(spread) + self.log_scale[idx]
                     + self.disagreement * np.log1p(np.abs(gaps[:, 0])))
        return loc, np.exp(np.clip(log_scale, -3, 4))

    def bracket_probs(self, f: pd.DataFrame, lo: Sequence[float], hi: Sequence[float]) -> np.ndarray:
        """P(lo <= high <= hi), whole degrees, one row of ``f`` per bracket."""
        loc, scale = self.params(f)
        return interval_prob(np.asarray(lo) - 0.5, np.asarray(hi) + 0.5, loc, scale, self.nu)


def raw_nbm_probs(f: pd.DataFrame, lo: Sequence[float], hi: Sequence[float]) -> np.ndarray:
    """Benchmark: NBM taken at face value, as a Gaussian with its mean and sd."""
    sd = np.maximum(f["sd"].to_numpy(float), MIN_SPREAD)
    return interval_prob(
        np.asarray(lo) - 0.5, np.asarray(hi) + 0.5, f["mean"].to_numpy(float), sd, 1e6
    )


def bracket_bounds(market: dict) -> tuple[float, float]:
    """Inclusive whole-degree bounds of a Kalshi temperature market.

    "greater than 82" wins from 83 up and "less than 75" from 74 down; "between"
    brackets include both ends.
    """
    kind = market["strike_type"]
    if kind == "greater":
        return float(market["floor_strike"]) + 1, np.inf
    if kind == "less":
        return -np.inf, float(market["cap_strike"]) - 1
    if kind == "between":
        return float(market["floor_strike"]), float(market["cap_strike"])
    raise ValueError(f"unknown strike_type {kind!r}")
