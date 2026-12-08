"""The Watcher's stop and take-profit guards: a position through its stop or its target is closed.

The desk's stops are levels in a file, not orders at the broker, so nothing
would act on them by itself. Each pass checks every watched position's price
against the stop that stands for it: the Risk Manager's or the Trader's from
its decision, as the desk gave it; the 2% default, measured from the entry
price, only when the desk gave none. No model is asked: a breach is
arithmetic, and the exit goes out on the same pass, from the open on: the
trading window (``worker_trade_from``) holds the orders the desk chooses to
make, not its stops.

No stop stands more than ``max_stop_pct`` from the entry (the user's rule, see
``sizing.capped_stop``): a stop the desk put further off is held at the limit,
here and in the order left at the broker. :class:`StopScanDuty` says so in the
day's record, from the first pass, for each stop it pulled in.
"""

from __future__ import annotations

import logging
from pathlib import Path

from tradingagents.dataflows.vendors.alpaca.trading import Holding
from tradingagents.sizing import Call, capped_stop, max_stop_pct, stop_for, tightened_stop
from tradingagents.web import data
from tradingagents.worker.duty import Action, Finding, WorkerContext

logger = logging.getLogger(__name__)


def standing_stop(h: Holding, decisions: dict[str, data.DecisionRef], default_stop_pct: float,
                  tight: dict[str, dict] | None = None) -> tuple[float, str]:
    """The stop for a held position, and where it came from: the desk's, held to the limit from the entry,
    or the one pulled in on a market turn (``tight``, the worker's record by symbol) when that is nearer."""
    side = 1 if h.qty > 0 else -1
    stop, source = capped_stop(side, h.avg_entry_price, *desk_stop(h, decisions, default_stop_pct))
    return tightened_stop(side, stop, source, (tight or {}).get(h.symbol.upper()))


def desk_stop(h: Holding, decisions: dict[str, data.DecisionRef], default_stop_pct: float) -> tuple[float, str]:
    """The stop the desk gave for a held position, before the limit, and where it came from."""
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
            stop, source = standing_stop(h, decisions, default_pct, getattr(context.state, "tight", None))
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
    """The opening scan: each stop the desk put past the limit is pulled in, and the record says so.

    A stop follows the ticker's newest decision, so a night's analysis can leave
    a held position with a stop a long way off. :func:`standing_stop` holds
    every such stop at ``max_stop_pct`` from the entry; the stop guard acts on
    that level and the order at the broker is moved to it on the same pass. The
    scan is where that is written down: on the day's first pass for every
    position, and on a later pass for a stop the desk has moved since.
    """
    name = "stop scan"
    from_the_open = True        # the day's first pass is before ``worker_trade_from``; a stop is not held for the clock

    def run(self, context: WorkerContext) -> list[Finding]:
        from zoneinfo import ZoneInfo

        limit = max_stop_pct()
        if limit <= 0:
            return []
        day = context.state.day(context.now.astimezone(ZoneInfo("America/New_York")).strftime("%Y-%m-%d"))
        first = not day.get("stop_scan")
        said = day.setdefault("stops_pulled_in", {})
        day["stop_scan"] = day.get("stop_scan") or context.now.isoformat(timespec="seconds")
        decisions = data.find_decisions(Path(context.config["results_dir"]))
        default_pct = float(context.config.get("default_stop_pct") or 0)
        pulled = []
        for h in context.watched():
            if not h.qty or not h.avg_entry_price or (default_pct <= 0 and h.symbol.upper() not in decisions):
                continue
            given, source = desk_stop(h, decisions, default_pct)
            stop, _ = standing_stop(h, decisions, default_pct)
            if stop == given or said.get(h.symbol.upper()) == given:
                continue
            said[h.symbol.upper()] = given
            away = abs(given / h.avg_entry_price - 1) * 100
            pulled.append((away, h, given, source, stop))
        pulled.sort(key=lambda w: -w[0])
        findings = []
        for away, h, given, source, stop in pulled:
            price = abs(h.market_value) / abs(h.qty)
            through = breached(h, stop)
            findings.append(Finding(
                self.name, h.symbol, "notable",
                f"{h.side} {h.symbol}: opening scan, the desk's stop {given:,.2f} ({source}) is {away:.1f}% from the entry "
                f"{h.avg_entry_price:,.2f}; the stop is now {stop:,.2f}, the {limit:g}% limit",
                f"The most the position can lose to its stop falls from {abs(h.qty) * abs(given - h.avg_entry_price):,.0f} to "
                f"{abs(h.qty) * abs(stop - h.avg_entry_price):,.0f} on {abs(int(h.qty))} shares. "
                + (f"The price {price:,.2f} is already through {stop:,.2f}: the stop guard closes the position."
                   if through else f"The stop order at the broker is moved to {stop:,.2f}."),
            ))
        if first and not findings:
            return [Finding(self.name, "-", "info", f"opening scan: no stop is more than {limit:g}% from its entry", "")]
        return findings
