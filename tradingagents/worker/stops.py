"""The Watcher's stop and take-profit guards: a position through its stop or its target is closed.

The desk's stops are levels in a file, not orders at the broker, so nothing
would act on them by itself. Each pass checks every watched position's price
against the stop that stands for it: the Risk Manager's or the Trader's from
its decision, as the desk gave it; the 2% default, measured from the entry
price, only when the desk gave none. No model is asked: a breach is
arithmetic, and the exit goes out on the same pass, from the open on: the
trading window (``worker_trade_from``) holds the orders the desk chooses to
make, not its stops.

The opening scan (:class:`StopScanDuty`) only reports: on the day's first pass
it names every position whose stop stands further from the price than
``stop_scan_pct``. The stop is the desk's and stays where the desk put it.
"""

from __future__ import annotations

import logging
from pathlib import Path

from tradingagents.dataflows.vendors.alpaca.trading import Holding
from tradingagents.sizing import Call, stop_for
from tradingagents.web import data
from tradingagents.worker.duty import Action, Finding, WorkerContext

logger = logging.getLogger(__name__)


def standing_stop(h: Holding, decisions: dict[str, data.DecisionRef], default_stop_pct: float) -> tuple[float, str]:
    """The stop for a held position, and where it came from."""
    ref = decisions.get(h.symbol.upper())
    rating = "Buy" if h.qty > 0 else "Sell"
    if ref is not None:
        # The desk's stop as it gave it, not re-read against the entry price: a
        # stop the position was entered beyond is still the price at which the
        # desk says its case is wrong, and a default put in its place is a
        # level nobody chose.
        summary = data.decision_summary(data.load_decision(ref), None, default_stop_pct)
        # Only a decision for the side that is held speaks for the position. One
        # that has since turned the other way carries the other side's stop, on
        # the profit side of this position: read as its own, a long would be
        # "through its stop" at any price. The review closes such a position at
        # the open; until then the default from the entry price stands.
        if summary["stop"] and summary["side"] == h.side:
            return summary["stop"], summary["stop_from"]
    return stop_for(Call(h.symbol, rating, None), h.avg_entry_price, default_stop_pct)


def breached(h: Holding, stop: float) -> bool:
    """Whether the position's price is through its stop on the losing side."""
    price = abs(h.market_value) / abs(h.qty) if h.qty else None
    if not price:
        return False
    return price <= stop if h.qty > 0 else price >= stop


def standing_target(h: Holding, decisions: dict[str, data.DecisionRef]) -> float | None:
    ref = decisions.get(h.symbol.upper())
    if ref is None:
        return None
    summary = data.decision_summary(data.load_decision(ref), None, 0)
    # As with the stop: a decision for the other side has its target on this
    # position's losing side, and is not this position's target.
    return summary["target"] if summary["side"] == h.side else None


def reached(h: Holding, target: float) -> bool:
    """Whether the position's price is through its target on the profit side."""
    price = abs(h.market_value) / abs(h.qty) if h.qty else None
    if not price:
        return False
    return price >= target if h.qty > 0 else price <= target


class TargetDuty:
    """Take the profit: a position through the desk's target is closed."""
    name = "targets"

    def run(self, context: WorkerContext) -> list[Finding]:
        decisions = data.find_decisions(Path(context.config["results_dir"]))
        findings = []
        for h in context.watched():
            target = standing_target(h, decisions)
            if not target or not reached(h, target):
                continue
            price = abs(h.market_value) / abs(h.qty)
            gain = (price / h.avg_entry_price - 1) * 100 * (1 if h.qty > 0 else -1) if h.avg_entry_price else 0.0
            reason = f"price {price:,.2f} is through the target {target:,.2f}; {gain:+.1f}% on the position"
            findings.append(Finding(
                self.name, h.symbol, "notable", f"{h.side} {h.symbol}: target reached at {target:,.2f}", reason,
                Action(h.symbol, "exit", "sell" if h.qty > 0 else "buy", abs(int(h.qty)), reason),
            ))
        return findings


class StopDuty:
    name = "stops"
    from_the_open = True        # runs before ``worker_trade_from`` too; see runner.run_day

    def run(self, context: WorkerContext) -> list[Finding]:
        decisions = data.find_decisions(Path(context.config["results_dir"]))
        default_pct = float(context.config.get("default_stop_pct") or 0)
        findings = []
        for h in context.watched():
            if default_pct <= 0 and h.symbol.upper() not in decisions:
                continue
            stop, source = standing_stop(h, decisions, default_pct)
            if not breached(h, stop):
                continue
            price = abs(h.market_value) / abs(h.qty)
            loss = (price / h.avg_entry_price - 1) * 100 * (1 if h.qty > 0 else -1) if h.avg_entry_price else 0.0
            reason = f"price {price:,.2f} is through the stop {stop:,.2f} ({source}); {loss:+.1f}% on the position"
            findings.append(Finding(
                self.name, h.symbol, "urgent",
                f"{h.side} {h.symbol}: stop hit at {stop:,.2f} ({source})",
                reason,
                Action(h.symbol, "exit", "sell" if h.qty > 0 else "buy", abs(int(h.qty)), reason, at_stop=True),
            ))
        return findings


class StopScanDuty:
    """The opening scan: on the day's first pass, each position whose stop is far from the price is named.

    A stop follows the ticker's newest decision, so a night's analysis can leave
    a held position with a stop a long way off. The scan changes nothing and
    sends no order; it puts the distance, and the money it stands for, in the
    day's record before the first order of the desk's choosing.
    """
    name = "stop scan"
    from_the_open = True        # the day's first pass is before ``worker_trade_from``

    def run(self, context: WorkerContext) -> list[Finding]:
        from zoneinfo import ZoneInfo

        limit = float(context.config.get("stop_scan_pct") or 0)
        if limit <= 0:
            return []
        day = context.state.day(context.now.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d"))
        if day.get("stop_scan"):
            return []
        day["stop_scan"] = context.now.isoformat(timespec="seconds")
        decisions = data.find_decisions(Path(context.config["results_dir"]))
        default_pct = float(context.config.get("default_stop_pct") or 0)
        wide = []
        for h in context.watched():
            if not h.qty or (default_pct <= 0 and h.symbol.upper() not in decisions):
                continue
            stop, source = standing_stop(h, decisions, default_pct)
            price = abs(h.market_value) / abs(h.qty)
            if not stop or not price:
                continue
            away = (price / stop - 1) * 100 * (1 if h.qty > 0 else -1)
            if away > limit:
                wide.append((away, h, stop, source, price))
        wide.sort(key=lambda w: -w[0])
        findings = [Finding(
            self.name, h.symbol, "notable",
            f"{h.side} {h.symbol}: opening scan, stop {stop:,.2f} ({source}) is {away:.1f}% from the price {price:,.2f}, "
            f"over the {limit:g}% the scan flags",
            f"{abs(h.qty) * abs(price - stop):,.0f} is at risk between the price and the stop on {abs(int(h.qty))} shares. "
            "The stop stands as the desk gave it; the scan changes nothing.",
        ) for away, h, stop, source, price in wide]
        return findings or [Finding(self.name, "-", "info", f"opening scan: no stop is more than {limit:g}% from the price", "")]
