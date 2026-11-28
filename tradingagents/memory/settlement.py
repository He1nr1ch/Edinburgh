"""Settling past decisions: once a decision's holding window has traded, score
it against its benchmark and record a reflection on it in the memory log."""

import logging
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from tradingagents.dataflows.symbols import is_crypto_symbol, normalize_symbol
from tradingagents.dataflows.vendors.alpaca import get_closes

logger = logging.getLogger(__name__)


def resolve_benchmark(ticker: str, config: dict) -> str:
    """The benchmark ticker for alpha calculation against ``ticker``.

    ``config["benchmark_ticker"]`` when set, else SPY: Alpaca serves US
    equities and crypto pairs, and SPY is the US market's reference. Returns
    are compared as percentages.
    """
    explicit = config.get("benchmark_ticker")
    return normalize_symbol(explicit) if explicit else "SPY"


ET = ZoneInfo("America/New_York")
# When a US session's close is taken as final: the closing auction is printed
# and the daily bar no longer moves. An early close is final sooner, and waits.
FINAL_FROM = time(16, 15)


def final_through(ticker: str, now: datetime | None = None) -> date:
    """The last calendar day whose close for ``ticker`` is final.

    Alpaca serves the daily bar of a session still trading, with the price of
    the moment as its close. Scored on that, a decision whose window ends
    today is settled for good on a price minutes after the open (2,472 of the
    desk's first 2,690 outcomes were). Today counts once the session has
    closed; a coin's day once it has ended in UTC, where its bars are cut.
    """
    now = now or datetime.now(UTC)
    if is_crypto_symbol(normalize_symbol(ticker)):
        return now.astimezone(UTC).date() - timedelta(days=1)
    local = now.astimezone(ET)
    return local.date() if local.time() >= FINAL_FROM else local.date() - timedelta(days=1)


def _final(closes, ticker: str, now: datetime | None):
    """``closes`` without any bar of a day whose close is not yet final."""
    if closes.empty:
        return closes
    return closes[closes.index <= pd.Timestamp(final_through(ticker, now))]


def _by_day(closes):
    """Closes keyed by the calendar day of their bar, missing closes dropped.

    Two series meet on their dates, not their instants, so a coin's bar and an
    index's bar for the same day line up. A missing or non-positive close is no price at all, not a bar to
    score on.
    """
    closes = closes[closes > 0]
    if getattr(closes.index, "tz", None) is not None:
        closes = closes.tz_localize(None)
    return closes


@dataclass(frozen=True)
class Window:
    """A decision's holding window as it traded: entry at the first close after the
    analysis date, exit ``holding_days`` sessions later, the closes between."""

    entry_date: str
    exit_date: str
    entry: float
    exit: float
    benchmark_entry: float
    benchmark_exit: float
    closes: pd.Series          # the instrument's closes from entry through exit, by date

    @property
    def raw_return(self) -> float:
        return (self.exit - self.entry) / self.entry

    @property
    def benchmark_return(self) -> float:
        return (self.benchmark_exit - self.benchmark_entry) / self.benchmark_entry

    @property
    def alpha(self) -> float:
        return self.raw_return - self.benchmark_return


def fetch_window(ticker: str, trade_date: str, holding_days: int = 5, benchmark: str = "SPY",
                 now: datetime | None = None) -> Window | None:
    """The holding window after ``trade_date``, or None while it has not fully traded.

    The position is entered at the first close after ``trade_date``: a run dated
    ``trade_date`` reads news published after that day's close. Both series must
    have traded through the exit, and only final closes count (``final_through``):
    a session still trading has a bar, and its close may yet move. A failure to
    get or read the prices is raised, for the caller to report.
    """
    start = datetime.strptime(trade_date, "%Y-%m-%d")
    # The window is holding_days + 1 sessions after the decision's day, each on
    # a day of its own: with fewer final days than that behind us it cannot
    # have traded, and no prices are asked for. Every pending decision is
    # looked at on every run, and most of them are this young.
    if (final_through(ticker, now) - start.date()).days < holding_days + 1:
        return None
    # holding_days counts trading days after the entry session, so ask for the
    # calendar span they occupy (about 7 for every 5) plus a week for holidays.
    end = start + timedelta(days=round((holding_days + 1) * 7 / 5) + 7)
    end_str = end.strftime("%Y-%m-%d")

    stock = _final(_by_day(get_closes(ticker, trade_date, end_str)), ticker, now)
    stock = stock[stock.index > start]
    # From a week earlier, so the benchmark has a close on or before entry.
    bench_start = (start - timedelta(days=7)).strftime("%Y-%m-%d")
    bench = _final(_by_day(get_closes(benchmark, bench_start, end_str)), benchmark, now)

    if len(stock) <= holding_days:
        return None
    entry, exit_ = stock.index[0], stock.index[holding_days]
    # The window is the stock's own sessions; the benchmark is valued at its
    # last close by each end, so both returns span the same dates even when
    # the calendars differ (a coin trades at weekends, an index does not).
    if bench.empty or bench.index[0] > entry or bench.index[-1] < exit_:
        return None
    return Window(
        entry_date=entry.strftime("%Y-%m-%d"), exit_date=exit_.strftime("%Y-%m-%d"),
        entry=float(stock.iloc[0]), exit=float(stock.iloc[holding_days]),
        benchmark_entry=float(bench.asof(entry)), benchmark_exit=float(bench.asof(exit_)),
        closes=stock.iloc[: holding_days + 1].astype(float),
    )


def fetch_returns(
    ticker: str, trade_date: str, holding_days: int = 5,
    benchmark: str = "SPY",
) -> tuple[float | None, float | None, int | None, str | None]:
    """Fetch raw and alpha return for ticker over holding_days after trade_date.

    The position is entered at the first close after ``trade_date``: a run dated
    ``trade_date`` reads news published after that day's close (#1518).

    ``benchmark`` is the index used as the alpha baseline (resolved by the
    caller via ``resolve_benchmark``). Returns ``(raw_return, alpha_return,
    holding_days, resolution_date)`` — where ``resolution_date`` is the date
    of the last price bar used, i.e. when the outcome became known (#1251) —
    or ``(None, None, None, None)`` when the full holding window has not traded
    yet (#1169). A failure to get or read the prices is raised, for the caller
    to report.
    """
    window = fetch_window(ticker, trade_date, holding_days, benchmark)
    if window is None:
        return None, None, None, None
    # Every close used is known by the exit: the point-in-time cutoff for
    # injecting the lesson.
    return window.raw_return, window.alpha, holding_days, window.exit_date


@dataclass
class Settlement:
    """What a settlement pass did: the decisions it settled and those it could not."""

    settled: list[tuple[str, str]] = field(default_factory=list)        # (ticker, date)
    failed: list[tuple[str, str, str]] = field(default_factory=list)    # (ticker, date, reason)


def settle_pending(ticker: str, memory_log, reflector, config: dict, wait: bool = True) -> Settlement:
    """Settle ``ticker``'s pending decisions whose holding window has traded.

    One pass at a time per log (``memory_log.settling()``), so runs sharing a log
    never pay for the same reflection twice. Each outcome is written as soon as
    its reflection is done, so an interrupted pass keeps what it finished.
    Entries whose window has not traded yet are skipped; an entry whose prices
    or reflection could not be had stays pending and is reported as failed.
    With ``wait=False`` a pass already running elsewhere is left to do the work.
    """
    result = Settlement()
    with memory_log.settling(wait=wait) as held:
        if not held:
            return result
        pending = [e for e in memory_log.get_pending_entries() if e["ticker"] == ticker]
        if not pending:
            return result
        benchmark = resolve_benchmark(ticker, config)
        for entry in pending:
            try:
                raw, alpha, days, resolution_date = fetch_returns(
                    ticker, entry["date"], config.get("holding_period_days", 5), benchmark=benchmark,
                )
            except Exception as exc:
                logger.warning("Prices for settling %s on %s were unavailable: %s", ticker, entry["date"], exc)
                result.failed.append((ticker, entry["date"], f"prices unavailable: {exc}"))
                continue
            if raw is None:
                continue  # the holding window has not traded yet: try again next run
            try:
                reflection = reflector.reflect_on_final_decision(
                    final_decision=entry.get("decision", ""),
                    raw_return=raw,
                    alpha_return=alpha,
                    benchmark_name=benchmark,
                    holding_days=days,
                )
            except Exception as exc:
                # Reflection calls a provider: a transient failure leaves the entry
                # pending for the next pass rather than stopping the analysis.
                logger.warning("Reflection failed for %s on %s: %s", ticker, entry["date"], exc)
                result.failed.append((ticker, entry["date"], f"reflection failed: {exc}"))
                continue
            if memory_log.update_with_outcome(ticker, entry["date"], raw, alpha, days, reflection,
                                              resolution_date=resolution_date):
                result.settled.append((ticker, entry["date"]))
    return result


def settle_all_pending(memory_log, reflector, config: dict, wait: bool = True) -> Settlement:
    """Settle every ticker's pending decisions whose holding window has traded (#1445).

    A run settles its own ticker; a ticker no longer analysed would otherwise
    keep its decisions pending, and their lessons out of later runs.
    """
    result = Settlement()
    for ticker in dict.fromkeys(e["ticker"] for e in memory_log.get_pending_entries()):
        done = settle_pending(ticker, memory_log, reflector, config, wait=wait)
        result.settled.extend(done.settled)
        result.failed.extend(done.failed)
    return result
