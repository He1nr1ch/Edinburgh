"""The market guard: which way the whole market is running, read from SPY.

Every other guard of the desk looks at one name: its stop, its target, its
news. None of them sees that twenty names are falling because the market is,
and so a long stopped out in a sell-off was replaced with another long, which
was stopped out in turn. This reads the market itself, by arithmetic, with no
model asked: SPY's price now against its last close, and against its close
``market_guard_days`` sessions back.

A market past either threshold is running, down or up. While it runs the desk
opens nothing against it: no new long in a falling market, no new short in a
rising one, from the book or from the bench. What is held stays with its own
stop; the best call still wins among those that may be opened; and the two
sides are not balanced by rule. A falling market is also when a net-long book
is hedged with SPY puts (hedge.py).

A market further out still, past ``market_swing_day_pct`` or
``market_swing_period_pct``, has swung, and the desk is married to no
position: the Watcher closes the shorts held against a swing up, at a profit
or a loss (worker/market.py). A swing down closes nothing unless
``market_swing_closes_longs`` is set: over ten years of SPY (2016 to 2026)
covering the shorts in a swing up was right 63% of the time by the close,
and selling the longs in a swing down was right 51% by the close and 47%
five sessions on, worst of all when the swing was a gap at the open. The
longs keep their own stops, and the guard still opens no new long.

A sharp day against the run of the week (a bounce in a sell-off) is neither:
the two readings disagree, and nothing is held back or closed.

Those readings compare closes, and a market that turns during the session is
past none of them: on 2026-12-08 SPY had turned up from the day before's low
and the desk still replaced a stopped short with another short at 15:00. So
the guard also reads the session itself, on SPY's one-minute bars, as the
user's chart does (the user's rule, 2026-12-08): the price above its
200-minute average, the 10-minute average above it too, and the 200-minute
average higher than half an hour ago is a market trending up, and the mirror
is one trending down. While it trends, the trend decides what may be opened:
no new short in an uptrend, no new long in a downtrend, whatever the closes
say. It closes nothing, and the hedge still goes by the closes.

Built at the user's word against the test: over SPY's one-minute bars from
December 2024 to December 2026, an afternoon uptrend in a week down 1.5% or
more (33 days) was followed by -0.35% over five sessions, the afternoon still
falling (66 days) by +1.08%, and all afternoons (491) by +0.22%. The trend
did not predict the days a position is held for. ``market_intraday`` turns
the reading off.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
BENCHMARK = "SPY"


@dataclass(frozen=True)
class Tape:
    """SPY now, against where it closed."""
    price: float
    day_pct: float | None       # from the last close
    period_pct: float | None    # from the close ``days`` sessions back
    days: int
    direction: int              # -1 falling, +1 rising, 0 neither
    swing: int = 0              # -1 swung down, +1 swung up, 0 no swing: past the larger limits, the way it runs
    closes_longs: bool = True   # whether a swing down closes the longs; a swing up always closes the shorts
    intraday: int = 0           # the session's own trend on one-minute bars: -1 down, +1 up, 0 none or not read
    slow_average: float | None = None   # the slow one-minute average the trend was read against

    @property
    def falling(self) -> bool:
        return self.direction < 0

    @property
    def barred(self) -> str | None:
        """The side nothing new is opened on: long, short, or None.

        The session's trend decides when there is one, and the closes when there
        is none: a market that has turned up within the day opens no new short,
        though the week behind it is still down.
        """
        return {-1: "long", 1: "short"}.get(self.intraday or self.direction)

    @property
    def closes(self) -> str | None:
        """The side closed out while the market has swung: short in a swing up, long in a swing down
        when ``closes_longs``, or None."""
        return {-1: "long" if self.closes_longs else None, 1: "short"}.get(self.swing)

    def describe(self) -> str:
        parts = [f"{self.day_pct:+.1f}% on the day" if self.day_pct is not None else "",
                 f"{self.period_pct:+.1f}% over {self.days} sessions" if self.period_pct is not None else ""]
        moves = ", ".join(p for p in parts if p) or "no closes to compare"
        state = {-1: "falling", 1: "rising", 0: "neither falling nor rising"}[self.direction]
        state += {-1: ", a swing down", 1: ", a swing up", 0: ""}[self.swing]
        if self.intraday:
            state += (f"; trending {'up' if self.intraday > 0 else 'down'} within the session"
                      + (f" ({'above' if self.intraday > 0 else 'below'} its slow average {self.slow_average:,.2f})"
                         if self.slow_average else ""))
        return f"{BENCHMARK} {self.price:,.2f}, {moves}: {state}"

    def why_not(self, side: str) -> str | None:
        """Why a new position on ``side`` is not opened now, or None when it may be."""
        if side != self.barred:
            return None
        if self.intraday:
            return f"the market is trending {'up' if self.intraday > 0 else 'down'} within the session ({self.describe()}); no new {side}"
        return f"the market is {'falling' if self.falling else 'rising'} ({self.describe()}); no new {side}"


def _run(pct: float | None, limit: float) -> int:
    if pct is None or limit <= 0:
        return 0
    return -1 if pct <= -limit else 1 if pct >= limit else 0


def judge(price: float, closes: list[float], day_limit_pct: float, days: int, period_limit_pct: float,
          swing_day_pct: float = 0.0, swing_period_pct: float = 0.0, swing_closes_longs: bool = True) -> Tape:
    """Read ``price`` against ``closes``, the completed sessions before today, oldest first.

    Falling or rising when the day's move or the move over ``days`` sessions
    (today the last of them) is past its limit; neither when the two point
    opposite ways. A limit of 0 turns that reading off. A swing is the same
    question asked of the larger ``swing_`` limits, and only ever the way the
    market is running: a day past its swing limit against a week running the
    other way is the bounce again, and no swing.
    """
    day = (price / closes[-1] - 1) * 100 if closes else None
    period = (price / closes[-days] - 1) * 100 if days > 0 and len(closes) >= days else None
    runs = {_run(day, day_limit_pct), _run(period, period_limit_pct)} - {0}
    direction = runs.pop() if len(runs) == 1 else 0
    swung = {_run(day, swing_day_pct), _run(period, swing_period_pct)} - {0}
    swing = direction if direction and swung == {direction} else 0
    return Tape(price, day, period, days, direction, swing, swing_closes_longs)


def trend(minutes: list[float], price: float | None = None, fast: int = 10, slow: int = 200,
          slope: int = 30) -> tuple[int, float | None]:
    """The session's trend from one-minute closes, oldest first, and the slow average it was read against.

    Up when the price (the last bar's close when none is given) is above the
    ``slow``-bar average, the ``fast``-bar average is above it too, and the slow
    average is higher than it was ``slope`` bars ago; down when all three are
    the other way; else none. The bars run on across sessions, as a chart's
    do, so the morning is read against the afternoon before. Too few bars for
    the slow average and its slope is no reading.
    """
    if fast <= 0 or slow <= fast or slope <= 0 or len(minutes) < slow + slope:
        return 0, None
    slow_now = sum(minutes[-slow:]) / slow
    slow_then = sum(minutes[-slow - slope:-slope]) / slow
    fast_now = sum(minutes[-fast:]) / fast
    price = price or minutes[-1]
    if price > slow_now and fast_now > slow_now and slow_now > slow_then:
        return 1, slow_now
    if price < slow_now and fast_now < slow_now and slow_now < slow_then:
        return -1, slow_now
    return 0, slow_now


def minute_closes(today, sessions_back: int = 6) -> list[float]:
    """The benchmark's one-minute closes of the regular session, oldest first, from a few days back through now."""
    from tradingagents.dataflows.vendors.alpaca import intraday_bars

    frame = intraday_bars(BENCHMARK, (today - timedelta(days=sessions_back)).isoformat(), today.isoformat(), minutes=1)
    stamps = frame["Date"].dt
    regular = frame[((stamps.hour > 9) | ((stamps.hour == 9) & (stamps.minute >= 30))) & (stamps.hour < 16)]
    return [float(c) for c in regular["Close"]]


def closes(config: dict, today):
    """The benchmark's closes of the sessions before ``today``, oldest first, far enough back for the guard."""
    from tradingagents.dataflows.vendors.alpaca import get_closes

    days = int(config.get("market_guard_days") or 0)
    # Up to, not including, today: the sessions that have closed.
    return get_closes(BENCHMARK, (today - timedelta(days=2 * days + 14)).isoformat(), today.isoformat())


def judged(config: dict, price: float, history: list[float]) -> Tape:
    """``price`` read against ``history`` by the desk's own limits."""
    return judge(float(price), history, float(config.get("market_guard_day_pct") or 0),
                 int(config.get("market_guard_days") or 0), float(config.get("market_guard_period_pct") or 0),
                 float(config.get("market_swing_day_pct") or 0), float(config.get("market_swing_period_pct") or 0),
                 bool(config.get("market_swing_closes_longs")))


def read_tape(config: dict, now: datetime | None = None) -> Tape | None:
    """The market as it stands, or None when the guard is off or SPY cannot be read.

    None bars nothing: a desk that cannot see the market trades as it did
    before it had a guard, and says so in the log.
    """
    if not config.get("market_guard", True):
        return None
    from tradingagents.dataflows.vendors.alpaca import latest_price

    today = (now or datetime.now(ET)).astimezone(ET).date()
    try:
        history = closes(config, today)
        price = latest_price(BENCHMARK)
    except Exception as exc:
        logger.warning("The market guard could not read %s (%s); nothing is held back", BENCHMARK, exc)
        return None
    if not price or history.empty:
        logger.warning("The market guard has no %s price or closes; nothing is held back", BENCHMARK)
        return None
    tape = judged(config, price, [float(c) for c in history])
    if not config.get("market_intraday", True):
        return tape
    # The session's own trend. Unreadable, it is no trend: the closes then decide alone, as before.
    try:
        way, slow = trend(minute_closes(today), float(price), int(config.get("market_intraday_fast") or 0),
                          int(config.get("market_intraday_slow") or 0), int(config.get("market_intraday_slope") or 0))
    except Exception as exc:
        logger.warning("The market guard could not read %s's minute bars (%s); the closes decide alone", BENCHMARK, exc)
        return tape
    return replace(tape, intraday=way, slow_average=slow)
