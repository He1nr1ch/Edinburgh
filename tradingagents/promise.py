"""Which names the sweep should reach first: those likeliest to make the book.

A weeknight's sweep covers about 360 of the 503 names before the book is
built, and the book takes the 25 calls with the largest expected move, which
in November 2026 meant a target about 16% away. Which names went unanalysed
was an accident of the queue (least recently analysed first). This ranks the
queue instead, by two things known before a model is asked anything:

- the name's own recent calls: the mean expected move of its last
  ``RECENT_CALLS`` decisions, each measured at the close it was made on, a
  Hold or a call the book would not take counting as nought;
- how much the stock moves: its mean daily range (high less low, as a
  percentage of the close) over the last ``RANGE_SESSIONS`` sessions.

Each is turned into a rank among the names (0 lowest, 1 highest) and the
promise is the calls' rank plus ``RANGE_WEIGHT`` of the range's. Measured on
the decisions of 2026-11-06 to 11-27, walking forward, the first 200 names
by this order held 20 of the day's best 25 calls, and the first 250 held 22;
the range alone or the calls alone held one to two fewer.

It decides only the order. Every name is still queued, so a cycle that has
the time (a weekend's) analyses them all and a quiet name that wakes is
found then.
"""

from __future__ import annotations

import json
import logging
from datetime import date as _date, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

RECENT_CALLS = 3
RANGE_SESSIONS = 14
RANGE_WEIGHT = 0.5
BARS_DAYS = 45          # calendar days of bars: the range's sessions and the closes the recent calls were made on


def ranks(values: dict[str, float]) -> dict[str, float]:
    """Each key's rank among the values, 0 for the lowest to 1 for the highest; equal values share their mean rank."""
    if len(values) < 2:
        return {k: 0.0 for k in values}
    ordered = sorted(values, key=values.get)
    out, i = {}, 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and values[ordered[j + 1]] == values[ordered[i]]:
            j += 1
        for k in ordered[i:j + 1]:
            out[k] = (i + j) / 2 / (len(ordered) - 1)
        i = j + 1
    return out


def promise_scores(moves: dict[str, float], ranges: dict[str, float]) -> dict[str, float]:
    """The promise of every name in either reading; a name missing from one ranks lowest in it."""
    names = set(moves) | set(ranges)
    by_move = ranks({t: moves.get(t, 0.0) for t in names})
    by_range = ranks({t: ranges.get(t, 0.0) for t in names})
    return {t: by_move[t] + RANGE_WEIGHT * by_range[t] for t in names}


def mean_ranges(bars, sessions: int = RANGE_SESSIONS) -> dict[str, float]:
    """Each symbol's mean daily range, % of the close, over its last ``sessions`` bars."""
    if bars is None or bars.empty:
        return {}
    last = bars.sort_values("day").groupby("symbol").tail(sessions)
    spread = (last["high"] - last["low"]) / last["close"] * 100
    return {symbol: float(value) for symbol, value in spread.groupby(last["symbol"]).mean().dropna().items()}


def recent_moves(results_dir: Path, bars, as_of: str, min_target_pct: float, calls: int = RECENT_CALLS,
                 min_price: float = 0.0) -> dict[str, float]:
    """Each ticker's mean expected move over its last ``calls`` decisions up to ``as_of``.

    A decision's move is from the close of its own date to its target, in its
    own direction; one the book would not take (a Hold, a target under the
    floor, a ceiling of nought, already through its stop, a stock under the
    minimum price) counts as nought.
    A decision whose close is not in ``bars`` is left out.
    """
    from tradingagents.sizing import call_from_state, worth_trading
    from tradingagents.web.data import all_decisions

    closes: dict[str, list[tuple[str, float]]] = {}
    if bars is not None and not bars.empty:
        for symbol, day, close in zip(bars["symbol"], bars["day"].dt.strftime("%Y-%m-%d"), bars["close"]):
            closes.setdefault(symbol, []).append((day, float(close)))
        for series in closes.values():
            series.sort()

    def close_on(ticker: str, day: str) -> float | None:
        return next((close for d, close in reversed(closes.get(ticker.upper(), [])) if d <= day), None)

    found = {}
    for ticker, refs in all_decisions(Path(results_dir)).items():
        moves, seen = [], set()
        for ref in refs:                          # newest first; one decision a date
            if ref.date > as_of or ref.date in seen:
                continue
            seen.add(ref.date)
            close = close_on(ticker, ref.date)
            if close is None:
                continue
            try:
                call = call_from_state(json.loads(ref.path.read_text(encoding="utf-8")), ticker, ref.date)
            except (OSError, ValueError):
                continue
            taken = not worth_trading(call, close, min_target_pct, min_price) and (call.ceiling_pct or 0) > 0
            moves.append((call.target_move_pct(close) or 0.0) if taken else 0.0)
            if len(moves) == calls:
                break
        if moves:
            found[ticker.upper()] = sum(moves) / len(moves)
    return found


def promise_for(config: dict, tickers: list[str], as_of: str) -> dict[str, float]:
    """Every ticker's promise on ``as_of``'s close, or {} when ``sweep_by_promise`` is off.

    Never the sweep's failure: without bars the names are ranked by their
    calls' targets against nothing and so not at all, and the queue keeps its
    old order (least recently analysed first).
    """
    if not config.get("sweep_by_promise", True) or not tickers:
        return {}
    try:
        from tradingagents.dataflows.vendors.alpaca import daily_bars

        day = _date.fromisoformat(as_of)
        bars = daily_bars(tickers, (day - timedelta(days=BARS_DAYS)).isoformat(), (day + timedelta(days=1)).isoformat())
        if bars.empty:
            logger.warning("No bars to rank the sweep's queue by; it keeps the least recently analysed first.")
            return {}
        moves = recent_moves(Path(config["results_dir"]), bars, as_of, float(config.get("min_target_pct") or 0),
                             min_price=float(config.get("min_price") or 0))
        scores = promise_scores(moves, mean_ranges(bars))
        return {t.upper(): scores.get(t.upper(), 0.0) for t in tickers}
    except Exception as exc:
        logger.warning("The sweep's queue could not be ranked (%s); it keeps the least recently analysed first.", exc)
        return {}
