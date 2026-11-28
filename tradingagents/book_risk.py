"""The book measured as one position, before it is placed.

Every name of the book is analysed alone and sized by its own ceiling, and
nothing looked at what the names add up to. Over the desk's first fourteen
sessions about two thirds of its loss came from that sum: the book leaned
one way against the market, a different way from one night to the next, and
the lean was on the wrong side of the next day's index on eleven nights of
thirteen. The lean was never a number anyone saw.

This puts numbers on the book as a whole, from a year of daily closes:

- the net market exposure by beta: each position's signed value times its
  beta to SPY, summed, and what a 2% move in the index does to it;
- the book's own volatility and its one-day loss at the 95th percentile,
  with every position at today's size over the past year;
- how alike the positions are: the average correlation between them as they
  are held (a long and a short in two stocks that move together offset each
  other, and count as moving apart);
- which positions carry the risk: each one's share of the book's variance,
  and how many independent positions the book amounts to by weight and by risk.

They describe the past year at today's sizes, not what tomorrow will do.
It is a reading: it is saved beside the book, logged, written into the book
email and shown on the page. It changes no order and is no rule: balance is
never a rule of this desk, and the best call still wins.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BENCHMARK = "SPY"
MIN_SESSIONS = 60       # fewer shared sessions than this and the book is not measured
INDEX_MOVE_PCT = 2.0    # the index move the net exposure is put in dollars for


@dataclass
class BookRisk:
    equity: float
    long: float
    short: float                        # negative
    sessions: int                       # the shared daily returns everything below is measured on
    beta_net: float | None = None       # signed value times beta, summed: the book as dollars of SPY
    betas: dict[str, float] = field(default_factory=dict)
    volatility_pct: float | None = None       # a year, as a share of equity
    var_1d: float | None = None         # the one-day loss exceeded on 5% of the past year's days, in dollars
    worst_day: float | None = None      # the worst day of the past year at today's sizes, in dollars
    correlation: float | None = None    # average between pairs of positions as held
    shares: dict[str, float] = field(default_factory=dict)     # each position's share of the variance
    effective_by_weight: float | None = None
    effective_by_risk: float | None = None
    unmeasured: list[str] = field(default_factory=list)        # names without enough history

    @property
    def net(self) -> float:
        return self.long + self.short

    @property
    def gross(self) -> float:
        return self.long - self.short

    @property
    def index_move(self) -> float | None:
        """What a ``INDEX_MOVE_PCT`` rise in SPY does to the book, in dollars, by its betas."""
        return None if self.beta_net is None else self.beta_net * INDEX_MOVE_PCT / 100

    def to_dict(self) -> dict:
        return {**asdict(self), "net": self.net, "gross": self.gross, "index_move": self.index_move,
                "index_move_pct": INDEX_MOVE_PCT, "lines": describe(self)}


def measure(positions: dict[str, float], equity: float, closes: pd.DataFrame, benchmark: str = BENCHMARK) -> BookRisk:
    """Measure ``positions`` (ticker -> signed value, a short negative) on ``closes``.

    ``closes`` is daily closes by date, a column a ticker, the benchmark among
    them. A name with too little history is left out of the measures and named.
    """
    positions = {t: float(v) for t, v in positions.items() if v}
    long = sum(v for v in positions.values() if v > 0)
    short = sum(v for v in positions.values() if v < 0)
    risk = BookRisk(equity, long, short, 0)
    held = [t for t in positions if t in closes.columns and closes[t].notna().sum() > MIN_SESSIONS]
    risk.unmeasured = sorted(t for t in positions if t not in held)
    if not held or benchmark not in closes.columns:
        return risk
    returns = closes[[*held, benchmark] if benchmark not in held else held].pct_change().dropna(how="any")
    risk.sessions = len(returns)
    if risk.sessions < MIN_SESSIONS:
        risk.unmeasured = sorted(positions)
        return risk

    market = returns[benchmark]
    market_var = float(market.var(ddof=1))
    values = np.array([positions[t] for t in held])
    if market_var > 0:
        risk.betas = {t: round(float(returns[t].cov(market) / market_var), 2) for t in held}
        risk.beta_net = float(sum(positions[t] * risk.betas[t] for t in held))

    # The book's daily result over the past year, every position at today's size.
    daily = returns[held].to_numpy() @ values
    cov = np.cov(returns[held].to_numpy(), rowvar=False, ddof=1).reshape(len(held), len(held))
    variance = float(values @ cov @ values)
    if equity > 0 and variance > 0:
        risk.volatility_pct = math.sqrt(variance * 252) / equity * 100
        risk.var_1d = float(-np.percentile(daily, 5))
        risk.worst_day = float(daily.min())
        contributions = values * (cov @ values) / variance
        risk.shares = {t: round(float(c), 4) for t, c in sorted(zip(held, contributions, strict=True), key=lambda x: -x[1])}
        squares = float((contributions ** 2).sum())
        risk.effective_by_risk = 1 / squares if squares > 0 else None
    weights = np.abs(values) / np.abs(values).sum()
    risk.effective_by_weight = float(1 / (weights ** 2).sum())
    if len(held) > 1:
        # As held: a short's returns are turned round, so two positions that
        # gain and lose together count as alike whichever sides they are on.
        signed = returns[held].to_numpy() * np.sign(values)
        corr = np.corrcoef(signed, rowvar=False)
        risk.correlation = float(corr[np.triu_indices(len(held), k=1)].mean())
    return risk


def describe(risk: BookRisk) -> list[str]:
    """The reading in words, a line a measure; the lines the log, the email and the page show."""
    if not risk.long and not risk.short:
        return ["the book is empty"]

    def pct(value: float) -> str:
        return f"{value / risk.equity * 100:+.0f}% of equity" if risk.equity else ""

    lines = [f"long {risk.long:,.0f}, short {abs(risk.short):,.0f}: net {risk.net:+,.0f} ({pct(risk.net)})"]
    if risk.beta_net is not None:
        lean = "long" if risk.beta_net > 0 else "short"
        lines.append(f"by beta the book is {abs(risk.beta_net):,.0f} net {lean} the market ({pct(risk.beta_net)}): "
                     f"SPY up {INDEX_MOVE_PCT:g}% is {risk.index_move:+,.0f}, down {INDEX_MOVE_PCT:g}% is {-risk.index_move:+,.0f}")
    if risk.volatility_pct is not None:
        lines.append(f"volatility {risk.volatility_pct:.1f}% of equity a year; one day in twenty loses more than "
                     f"{risk.var_1d:,.0f}; the worst day of the past year at these sizes was {risk.worst_day:+,.0f}")
    if risk.correlation is not None:
        lines.append(f"the positions as held move together {risk.correlation:+.2f} on average"
                     + (f"; {len(risk.betas)} names amount to {risk.effective_by_risk:.1f} independent ones by risk "
                        f"({risk.effective_by_weight:.1f} by weight)" if risk.effective_by_risk else ""))
    top = [(t, s) for t, s in risk.shares.items() if s > 0][:3]
    if top:
        lines.append("most of the risk: " + ", ".join(f"{t} {s:.0%}" for t, s in top)
                     + ((" | offsetting it: " + ", ".join(f"{t} {s:.0%}" for t, s in offset))
                        if (offset := [(t, s) for t, s in reversed(list(risk.shares.items())) if s < 0][:2]) else ""))
    if risk.unmeasured:
        lines.append("not measured, too little history: " + ", ".join(risk.unmeasured))
    lines.append(f"measured on {risk.sessions} sessions at today's sizes; a description of the past year, not a forecast"
                 if risk.sessions else "not measured: no shared price history")
    return lines


def closes_for(tickers: list[str], as_of: str, days: int = 365, benchmark: str = BENCHMARK) -> pd.DataFrame:
    """A year of daily closes up to and including ``as_of`` for ``tickers`` and the benchmark, a column each.

    A ticker whose prices cannot be had is left out, for :func:`measure` to name.
    """
    from datetime import datetime, timedelta

    from tradingagents.dataflows.vendors.alpaca import get_closes

    day = datetime.strptime(as_of, "%Y-%m-%d")
    start, end = (day - timedelta(days=days)).strftime("%Y-%m-%d"), (day + timedelta(days=1)).strftime("%Y-%m-%d")
    columns = {}
    for ticker in dict.fromkeys([*tickers, benchmark]):
        try:
            closes = get_closes(ticker, start, end)
        except Exception as exc:
            logger.warning("No closes for %s to measure the book with: %s", ticker, exc)
            continue
        if not closes.empty:
            columns[ticker] = closes[~closes.index.duplicated(keep="last")]
    return pd.DataFrame(columns)


def for_positions(positions: dict[str, float], equity: float, as_of: str) -> BookRisk:
    """Fetch the closes and measure ``positions`` as of ``as_of``."""
    return measure(positions, equity, closes_for(list(positions), as_of))
