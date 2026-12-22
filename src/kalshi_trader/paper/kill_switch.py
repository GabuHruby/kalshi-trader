"""Rules that pull our quotes when the market is likely to know more than we do.

Each rule is a pure function of recent facts and returns a ``Trigger`` or None,
so every rule can be tested alone and every firing is logged with its reason.
The thresholds are starting points to tune on recordings, not fitted values.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class KillConfig:
    # Hourly station reports land near :51 to :56. The daily high is decided in
    # the afternoon, and the last reports come just before midnight.
    obs_hours: tuple[int, ...] = (12, 13, 14, 15, 16, 17, 23)
    obs_minutes: tuple[int, int] = (50, 58)
    # UTC minute-of-hour windows around forecast releases, once learned.
    model_minutes: tuple[tuple[int, int], ...] = ()
    burst_floor: float = 150  # risk-weighted contracts in 60 s
    burst_multiple: float = 5
    one_sided: float = 0.8
    burst_cooldown_s: float = 120
    temp_move_f: float = 1.0
    temp_window_s: float = 120
    temp_cooldown_s: float = 120
    toxic_fills: int = 3
    toxic_window_s: float = 30
    toxic_markout: float = -3  # cents, average over recent fills
    toxic_sample: int = 20
    toxic_cooldown_s: float = 600
    daily_loss_limit: float = 200  # dollars, marked to market
    blind_after_s: float = 5


@dataclass(frozen=True)
class Trigger:
    rule: str
    until: float  # quotes stay off until this time
    detail: str = ""


def observation_window(now: float, tz: ZoneInfo, event_day: str, cfg: KillConfig) -> Trigger | None:
    """Station readings are about to be published on the day that settles."""
    local = datetime.fromtimestamp(now, tz)
    start, end = cfg.obs_minutes
    if (
        local.strftime("%Y-%m-%d") == event_day
        and local.hour in cfg.obs_hours
        and start <= local.minute < end
    ):
        left = (end - local.minute) * 60 - local.second - local.microsecond / 1e6
        return Trigger("observation", now + left, f"local {local:%H:%M}")
    return None


def model_window(now: float, cfg: KillConfig) -> Trigger | None:
    """A forecast model run is about to be released."""
    minute, second = divmod(now % 3600, 60)
    for start, end in cfg.model_minutes:
        if start <= minute < end:
            return Trigger("model_run", now + (end - minute) * 60 - second, f"minute {minute:.0f}")
    return None


def risk_weight(price: float) -> float:
    """1 at 50c, near 0 at the extremes: 1,000 contracts at 1c are not news."""
    return 4 * price * (100 - price) / 10_000


def trade_burst(
    now: float, trades: Sequence[tuple[float, str, float]], cfg: KillConfig
) -> Trigger | None:
    """``trades``: (time, taker side, risk-weighted size) over the last hour."""
    recent = [t for t in trades if t[0] > now - 60]
    volume = sum(t[2] for t in recent)
    if volume < cfg.burst_floor:
        return None
    usual = sum(t[2] for t in trades if t[0] <= now - 60) / 59
    yes = sum(t[2] for t in recent if t[1] == "yes")
    one_sided = max(yes, volume - yes) / volume
    if volume > cfg.burst_multiple * usual or one_sided > cfg.one_sided:
        detail = f"{volume:.0f} vs usual {usual:.0f}/min, {one_sided:.0%} one-sided"
        return Trigger("burst", now + cfg.burst_cooldown_s, detail)
    return None


def implied_temperature(mids: Sequence[float], strikes: Sequence[float]) -> float:
    """Mean temperature implied by the bracket prices."""
    return sum(m * s for m, s in zip(mids, strikes)) / sum(mids)


def book_move(now: float, temps: Sequence[tuple[float, float]], cfg: KillConfig) -> Trigger | None:
    """``temps``: (time, implied temperature). One city-day shares one number."""
    recent = [x for t, x in temps if t >= now - cfg.temp_window_s]
    if recent and max(recent) - min(recent) > cfg.temp_move_f:
        detail = f"{max(recent) - min(recent):.1f}F"
        return Trigger("book_move", now + cfg.temp_cooldown_s, detail)
    return None


def toxic_flow(
    now: float,
    fills: Sequence[tuple[float, int]],
    markouts: Sequence[float],
    cfg: KillConfig,
) -> Trigger | None:
    """``fills``: (time, order id). ``markouts``: cents per contract, recent last."""
    orders = {oid for ts, oid in fills if ts > now - cfg.toxic_window_s}
    if len(orders) >= cfg.toxic_fills:
        return Trigger("toxic", now + cfg.toxic_cooldown_s, f"{len(orders)} orders hit")
    sample = list(markouts)[-cfg.toxic_sample :]
    if len(sample) == cfg.toxic_sample and sum(sample) / len(sample) < cfg.toxic_markout:
        return Trigger("toxic", now + cfg.toxic_cooldown_s, f"mark-out {sum(sample) / len(sample):.1f}c")
    return None


def daily_loss(now: float, day_pnl: float, cfg: KillConfig) -> Trigger | None:
    if day_pnl < -cfg.daily_loss_limit:
        return Trigger("daily_loss", (now // 86_400 + 1) * 86_400, f"${day_pnl:.0f}")
    return None
