"""The daily worker's loop: a pass every few minutes while the market is open.

Each pass reads the account, runs every duty, sends the actions that pass the
guardrails, logs everything, and emails what needs attention. After the close
it emails the day's summary and sleeps until the next open: it runs for good,
as the container's process.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from tradingagents import build, futures
from tradingagents.dataflows.config import run_config
from tradingagents.dataflows.vendors.alpaca import trading
from tradingagents.market_guard import read_tape
from tradingagents.worker.duty import Action, Duty, Finding, WorkerContext
from tradingagents.worker import trmnl
from tradingagents.worker.notify import send_email
from tradingagents.dataflows.vendors.alpaca import latest_price
from tradingagents.sizing import capped_stop
from tradingagents.worker.policy import _number, newest_levels, refusal, stale_levels, too_early
from tradingagents.worker.state import WorkerState
from tradingagents.web.snapshots import write_snapshot

logger = logging.getLogger(__name__)


ET = ZoneInfo("America/New_York")


def default_duties() -> list[Duty]:
    """The Watcher's guards, in order: stop, the opening scan of the stops' distances, target, the gains banked
    before the close, market swing, the market's turn within the session and earnings (arithmetic, no model), news,
    replacements, then the review of the hedge against the book as those have left it."""
    from tradingagents.worker.bank import BankDuty
    from tradingagents.worker.earnings import EarningsDuty
    from tradingagents.worker.hedges import HedgeDuty
    from tradingagents.worker.market import MarketDuty, TurnDuty
    from tradingagents.worker.news import WatcherDuty
    from tradingagents.worker.replace import ReplacementDuty
    from tradingagents.worker.stops import StopDuty, StopScanDuty, TargetDuty

    return [StopDuty(), StopScanDuty(), TargetDuty(), BankDuty(), MarketDuty(), TurnDuty(), EarningsDuty(), WatcherDuty(), ReplacementDuty(), HedgeDuty()]


def follow_mirror(config: dict, dry_run: bool, market_open: bool) -> None:
    """Bring the mirror account (Valya) to the opposite of the main one; a failure is logged, never fatal."""
    from tradingagents import mirror

    if not mirror.configured(config):
        return
    try:
        mirror.follow(config, dry_run, market_open=market_open)
    except Exception as exc:
        logger.warning("The mirror account could not be followed: %s", exc)


def _log(config: dict, now: datetime, text: str) -> None:
    path = Path(config["results_dir"]) / "worker" / f"{now:%Y-%m-%d}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{now:%H:%M:%S} {text}\n")


def _closable(a: Action, live: dict[str, float]) -> int:
    """How many of the shares an exit or trim asks for are there to close: none when the position is gone or on the other side."""
    have = live.get(a.symbol.upper(), 0)
    if not have or (have > 0) != (a.side == "sell"):
        return 0
    return min(a.qty, int(abs(have)))


# How long a close waits for Alpaca to free the shares of an order just cancelled.
HELD_WAIT_SECONDS = 15.0


def _held_for_orders(exc: Exception) -> bool:
    """Alpaca's refusal of an order while a waiting order stands in its way (code 40310000): one that still
    claims the shares, or one on the other side ("potential wash trade")."""
    text = str(exc)
    return "40310000" in text or "insufficient qty available" in text


def _submit(a: Action, wait: float = 0) -> str:
    """Send the market order; one refused for shares still held by an order just cancelled is sent again.

    Alpaca reports a stop cancelled before it has freed the shares the stop
    claimed: in the first minutes after the open that took longer than the
    cancel itself, and every close of a position with a stop behind it was
    refused. The cancel is through by then, so the order is sent again, each
    second, for up to ``wait`` seconds; any other refusal is raised at once.
    """
    deadline = time.monotonic() + wait
    while True:
        try:
            return trading.submit_market_order(a.symbol, a.qty, a.side)
        except Exception as exc:
            if not _held_for_orders(exc) or time.monotonic() >= deadline:
                raise
        time.sleep(1.0)


def _act(f: Finding, context: WorkerContext, market_open: bool, pending: set[str],
         open_now: dict[str, str], dry_run: bool, live: dict[str, float] | None = None) -> None:
    """Send the finding's order if the guardrails allow it.

    ``live`` is the account as it stands now (symbol -> signed shares), read
    just before the orders go out. An exit or a trim never sells or covers
    more than it shows: the pass's own picture of the account is minutes old
    by then, and an exit for a position already closed would open it the
    other way round.
    """
    a = f.action
    why_not = refusal(a, market_open=market_open, paper=context.account.paper,
                      pending=pending, config=context.config)
    if not why_not and live is not None and a.kind in ("exit", "trim"):
        closable = _closable(a, live)
        if closable < 1:
            why_not = f"{a.symbol} is no longer held {'long' if a.side == 'sell' else 'short'}"
        elif closable < a.qty:
            a = f.action = replace(a, qty=closable)
    # A close or trim first cancels the symbol's waiting orders: Alpaca holds the
    # shares a waiting sell has claimed, and a take-profit left behind after the
    # position is closed would fill later and open it the other way round.
    waiting = sum(1 for sym in open_now.values() if sym == a.symbol)
    # An add first cancels the position's own stop, and only that: the stop is
    # an order on the other side, and Alpaca refuses the add while it waits
    # ("potential wash trade", 40310000), as it did every add the Watcher sent
    # with a stop behind the position. The stops are brought in line again
    # right after the duty's orders (``_protect``), for the larger position, or
    # for the same one if the add fails.
    own_stop = (context.state.stops.get(a.symbol.upper()) or {}).get("order_id") if a.kind == "add" and context.state else None
    own_stop = own_stop if own_stop in open_now else None
    if why_not:
        f.outcome = f"not sent: {why_not}"
    elif dry_run:
        f.outcome = "dry run: not sent" + (f"; would first cancel {waiting} waiting order(s)"
                                           if a.kind in ("exit", "trim") and waiting else
                                           "; would first cancel the position's stop" if own_stop else "")
    else:
        try:
            cancelled = (trading.cancel_orders_for(a.symbol, open_now) if a.kind in ("exit", "trim")
                         else trading.cancel_orders_for(a.symbol, {own_stop: a.symbol}) if own_stop else 0)
            order_id = _submit(a, wait=HELD_WAIT_SECONDS if cancelled else 0)
            held = next((h for h in context.account.holdings if h.symbol.upper() == a.symbol.upper()), None)
            context.state.record_order(a.symbol, a.kind, a.side, a.qty, order_id, context.now, a.reason,
                                       entry_price=held.avg_entry_price if held and a.kind in ("exit", "trim") else None,
                                       stop=a.stop if a.kind in ("open", "replace") else None,
                                       decided=a.decided if a.kind in ("open", "replace") else None)
            if a.kind == "replace":
                context.state.book[a.symbol.upper()] = {"placed_on": context.now.strftime("%Y-%m-%d"),
                                                        "side": "long" if a.side == "buy" else "short",
                                                        "value": a.value}
            if a.kind == "exit" and not a.refill:
                context.state.book.pop(a.symbol.upper(), None)      # the slot lapses; tomorrow's book refills it
            pending.add(a.symbol)
            if live is not None:
                live[a.symbol.upper()] = live.get(a.symbol.upper(), 0) + (a.qty if a.side == "buy" else -a.qty)
            f.outcome = f"sent, order {order_id}" + (
                "; the position's stop was cancelled first and is left again for the larger position" if cancelled and own_stop
                else f"; cancelled {cancelled} waiting order(s) first" if cancelled else "")
        except Exception as exc:
            f.outcome = f"failed: {exc}" + ("; the position's stop was cancelled for it and is left again on this pass"
                                            if own_stop else "")


def _protect(context: WorkerContext, market_open: bool, dry_run: bool) -> list[Finding]:
    """Keep the stops held at Alpaca in line with the account; a failure is a finding, never the pass's."""
    from tradingagents.worker.protect import NAME, protect

    try:
        return protect(context, market_open, dry_run)
    except Exception as exc:
        return [Finding(NAME, "-", "notable", "the stops at Alpaca could not be checked", str(exc))]


def _send(batch: list[Finding], context: WorkerContext, market_open: bool, dry_run: bool) -> None:
    """Send one duty's orders now, against the account and the open orders as they stand this moment."""
    if not any(f.action for f in batch):
        return
    try:
        open_now = trading.open_orders()
        live = {h.symbol.upper(): h.qty for h in trading.get_account().holdings}
    except Exception as exc:
        for f in batch:
            if f.action:
                f.outcome = f"failed: the account could not be read before sending: {exc}"
        return
    # Only the worker's own orders, sent and not yet filled, hold a symbol back;
    # orders placed by anything else (a bracket's take-profit) do not.
    mine = {o["order_id"] for o in context.state.orders}
    pending = {sym for order_id, sym in open_now.items() if order_id in mine}
    for f in batch:
        if f.action:
            _act(f, context, market_open, pending, open_now, dry_run, live)
    context.state.save()


def run_pass(config: dict, llm, duties: list[Duty], dry_run: bool = False) -> list[Finding]:
    """One look at the account: every duty, the guardrails, the log and the alert."""
    with run_config(config):
        now = datetime.now(UTC).astimezone()
        state = WorkerState.load(config["worker_state_path"])
        account = trading.get_account()
        clock = trading.get_clock()
        market_open = clock.is_open
        context = WorkerContext(account, now, config, state, llm, closes=getattr(clock, "next_close", None) if market_open else None)
        findings: list[Finding] = []
        # Each duty's orders go out as soon as it has spoken, not at the end of
        # the pass: the news duty asks the model and can take ten minutes, and a
        # stop found in the first second must not wait for it.
        for duty in duties:
            try:
                found = duty.run(context)
            except Exception as exc:     # a failing duty is reported, not fatal to the others
                found = [Finding(duty.name, "-", "notable", f"the {duty.name} duty failed", str(exc))]
            _send(found, context, market_open, dry_run)
            findings.extend(found)
            # After every duty, not once a pass: a position opened or trimmed a
            # moment ago should not wait out the news duty for its stop.
            for f in _protect(context, market_open, dry_run):
                if (f.symbol, f.headline) not in {(g.symbol, g.headline) for g in findings}:
                    findings.append(f)
        state.save()
        follow_mirror(config, dry_run, market_open)
        # The day's record for the positions page: the last pass of the day
        # leaves the close-of-day picture.
        try:
            snapshot = write_snapshot(Path(config["results_dir"]), trading.get_account(), config.get("default_stop_pct") or 0, now,
                                      broker_stops=set(state.stops) if market_open and config.get("worker_broker_stops", True) else None,
                                      tight=state.tight)
        except Exception as exc:
            snapshot = None
            logger.warning("The positions snapshot could not be written: %s", exc)
        # The same picture on the TRMNL display, when one is set up.
        if snapshot and not dry_run:
            try:
                trmnl.push(json.loads(Path(snapshot).read_text(encoding="utf-8")))
            except Exception as exc:
                logger.warning("The TRMNL screen could not be sent: %s", exc)

    mode = "paper" if account.paper else "LIVE"
    _log(config, now, f"pass ({mode}, {len(context.watched())} positions watched): {len(findings)} finding(s)")
    logger.info("Pass (%s): %d positions watched, %d finding(s).", mode, len(context.watched()), len(findings))
    for f in findings:
        order = f" -> {f.action.kind} {f.action.side} {f.action.qty} [{f.outcome}]" if f.action else ""
        _log(config, now, f"  [{f.severity}] {f.symbol} {f.headline}{order}")
        if f.duty == "protect" and f.severity != "info":
            # Why Alpaca would not take the stop, and what guards the position meanwhile.
            _log(config, now, f"      {f.detail}")
        logger.info("[%s] %s %s%s", f.severity, f.symbol, f.headline, order)
    alerts = [f for f in findings if f.severity != "info" or f.action]
    if alerts:
        body = "\n\n".join(
            f"[{f.severity.upper()}] {f.headline}\n"
            + (f"Order: {f.action.kind} — {f.action.side} {f.action.qty} {f.symbol} — {f.outcome}\n" if f.action else "")
            + f"\n{f.detail}" for f in alerts)
        sent = send_email(f"Edinburgh worker ({mode}): {len(alerts)} alert(s) at {now:%H:%M}", body, config)
        if not sent:
            _log(config, now, "  (alert email not sent: email is not set up or failed)")
    return findings


def _live_price(ticker: str) -> float | None:
    """The latest price, or None when it cannot be read (the name is then not opened)."""
    try:
        return latest_price(ticker)
    except Exception as exc:
        logger.warning("No live price for %s: %s", ticker, exc)
        return None


def review_exits(holdings, decisions) -> list[tuple]:
    """Held positions whose newest decision no longer backs their side, with the rating that says so.

    The nightly sweep reviews the holdings first; a long now rated Hold, Underweight
    or Sell, or a short now rated Hold, Overweight or Buy, is closed at the open.
    """
    from tradingagents.sizing import SIDE
    from tradingagents.web.data import load_decision

    out = []
    for h in holdings:
        if h.asset_class != "us_equity":
            continue
        ref = decisions.get(h.symbol.upper())
        if ref is None:
            continue
        rating = load_decision(ref).get("final_rating") or ""
        if SIDE.get(rating, 0) != (1 if h.qty > 0 else -1):
            out.append((h, rating or "no rating", ref.date))
    return out


def place_book(config: dict, dry_run: bool = False) -> list[str]:
    """Open the day's book at the open, once per day, after the holdings review.

    First the review: a held position whose newest decision no longer backs its
    side is closed. Then the book's orders (the one the daily job built this
    morning, or the newest saved, with a note) are opened, skipping names held,
    and only while the gross exposure, counting what is still held, stays within
    ``gross_pct`` of equity and the positions, counting those too, within
    ``max_positions``.
    """
    from tradingagents.book import load_rows
    from tradingagents.hedge import is_hedge_row, open_hedges
    from tradingagents.web.data import latest_book

    with run_config(config):
        now = datetime.now(UTC).astimezone()
        today = now.strftime("%Y-%m-%d")
        state = WorkerState.load(config["worker_state_path"])
        day = state.day(today)
        # ``placed_at`` marks the day's placement as done, whatever it placed: the
        # day's loop asks on every turn until the trading window has opened.
        if day.get("placed_at") or day["placed"] or not config.get("worker_place_book", True):
            return []
        if too_early(config):
            return []
        ledger = Path(config["hedge_ledger_path"])
        hedged = open_hedges(ledger, today)
        book_path = Path(day["book_path"]) if day.get("book_path") else None
        if book_path is None or not book_path.is_file():
            book_path, _ = latest_book(Path(config["results_dir"]))
            if book_path is None:
                _log(config, now, "no book to place")
                return []
            _log(config, now, f"today's job left no book; placing the newest, {book_path.name}")
        from tradingagents.web.data import find_decisions

        account = trading.get_account()
        market_open = trading.get_clock().is_open
        open_now = trading.open_orders()
        # Only the worker's own unfilled orders hold a name back (a bracket's
        # take-profit does not); the review cancels those before it closes.
        mine = {o["order_id"] for o in state.orders}
        pending = {sym for oid, sym in open_now.items() if oid in mine}
        closed = set()
        decisions = find_decisions(Path(config["results_dir"]))
        default_stop = float(config.get("default_stop_pct") or 0)
        for h, rating, decided in review_exits(account.holdings, decisions):
            qty, side = abs(int(h.qty)), "sell" if h.qty > 0 else "buy"
            action = Action(h.symbol, "exit", side, qty, f"review on {decided}: rated {rating}, no longer {h.side}")
            why_not = refusal(action, market_open=market_open, paper=account.paper, pending=pending, config=config)
            if why_not:
                _log(config, now, f"  review exit not sent: {h.symbol}: {why_not}")
                continue
            if dry_run:
                _log(config, now, f"  dry run: would close {h.side} {h.symbol} ({action.reason})")
                closed.add(h.symbol.upper())
                continue
            try:
                trading.cancel_orders_for(h.symbol, open_now)
                order_id = trading.submit_market_order(h.symbol, qty, side)
            except Exception as exc:
                _log(config, now, f"  review exit failed: {h.symbol}: {exc}")
                continue
            state.record_order(h.symbol, "exit", side, qty, order_id, now, action.reason, entry_price=h.avg_entry_price)
            state.book.pop(h.symbol.upper(), None)     # the book refills it, not the bench
            closed.add(h.symbol.upper())
            _log(config, now, f"  closed {h.side} {h.symbol}: {action.reason} (order {order_id})")
        held = {h.symbol.upper() for h in account.holdings} - closed
        gross = sum(abs(h.market_value) for h in account.holdings
                    if h.symbol.upper() in held and h.asset_class == "us_equity")
        gross_cap = account.equity * float(config["gross_pct"]) / 100
        positions = sum(1 for h in account.holdings if h.symbol.upper() in held and h.asset_class == "us_equity")
        most = int(config.get("max_positions") or 0)
        placed = []
        hedge_rows: list[dict] = []
        opened: dict[str, float] = {}       # what this placement opens: ticker -> signed value
        waiting = set(open_now.values()) - closed
        rows = load_rows(book_path)
        # Best first: when the gross target leaves room for only some of the
        # book, the highest-scored calls take it (see ranking.py).
        rows.sort(key=lambda o: -float(o["score"]) if o.get("score") not in (None, "") else 0.0)
        tape = read_tape(config, now)
        if tape:
            _log(config, now, f"  market: {tape.describe()}")
        for o in rows:
            if o["ticker"].upper() in held | waiting:
                continue
            if is_hedge_row(o):
                # The hedge is bought last, against the book as it was placed
                # and not as it was planned: see ``_place_hedge``.
                hedge_rows.append(o)
                continue
            if o["side"] not in ("long", "short"):
                continue
            against = tape.why_not(o["side"]) if tape else None
            if against:
                _log(config, now, f"  not placed: {o['ticker']}: {against}")
                continue
            if most and positions >= most:
                _log(config, now, f"  not placed: {o['ticker']}: the book is at its {most} positions with what is still held")
                continue
            if gross + float(o["value"]) > gross_cap:
                _log(config, now, f"  not placed: {o['ticker']}: the book is at its {config['gross_pct']:g}% gross "
                                  f"({gross:,.0f} of {gross_cap:,.0f}) with what is still held")
                continue
            action = Action(o["ticker"], "open", "buy" if o["side"] == "long" else "sell", abs(int(float(o["shares"]))),
                            f"the day's book ({book_path.name})")
            why_not = refusal(action, market_open=market_open, paper=account.paper, pending=pending, config=config)
            if why_not:
                _log(config, now, f"  not placed: {o['ticker']}: {why_not}")
                continue
            # The book was sized on the last close; it opens hours, on a Monday
            # days, later, and the sweep has gone on deciding since. A name the
            # desk has turned on, one now through or too near its stop, with too
            # little left to its target, or already run its own way, is not
            # opened (the Watcher asks the same of a bench candidate), and the
            # shares are counted at the price they are bought at.
            live = _live_price(o["ticker"])
            turned, stop, target, decided = newest_levels(o, decisions, default_stop)
            # The stop it will be held to: the desk's, no further than the limit from the price it opens at.
            stop, _ = capped_stop(1 if o["side"] == "long" else -1, live, stop)
            stale = turned or stale_levels(o["side"], live, stop, target, float(config.get("min_target_pct") or 0),
                                           float(config.get("entry_min_stop_pct") or 0), _number(o.get("price")),
                                           float(config.get("entry_max_run_pct") or 0),
                                           float(config.get("min_price") or 0))
            if stale:
                _log(config, now, f"  not placed: {o['ticker']}: {stale}")
                continue
            qty = int(float(o["value"]) // live)
            if qty < 1:
                _log(config, now, f"  not placed: {o['ticker']}: {float(o['value']):,.0f} buys no whole share at {live:,.2f}")
                continue
            value = round(qty * live, 2)
            if dry_run:
                _log(config, now, f"  dry run: would open {o['side']} {qty} {o['ticker']}")
                placed.append(o["ticker"])
                opened[o["ticker"]] = value if o["side"] == "long" else -value
                gross += value
                positions += 1
                continue
            try:
                order_id = trading.submit_market_order(o["ticker"], qty, action.side)
            except Exception as exc:
                _log(config, now, f"  failed: {o['ticker']}: {exc}")
                continue
            state.record_order(o["ticker"], "open", action.side, qty, order_id, now, action.reason, stop=stop, decided=decided)
            state.book[o["ticker"].upper()] = {"placed_on": today, "side": o["side"], "value": value}
            opened[o["ticker"]] = value if o["side"] == "long" else -value
            gross += value
            positions += 1
            placed.append(o["ticker"])
            _log(config, now, f"  opened {o['side']} {qty} {o['ticker']} at about {live:,.2f} (order {order_id})"
                 + (f"; {o['earnings']}" if o.get("earnings") else ""))
        as_placed = {**{h.symbol: h.market_value for h in account.holdings
                        if h.symbol.upper() in held and h.asset_class == "us_equity"}, **opened}
        for o in hedge_rows:
            if _place_hedge(o, config, now, state, as_placed, tape, hedged, book_path,
                            market_open=market_open, paper=account.paper, pending=pending, dry_run=dry_run):
                placed.append(o["ticker"])
        day["placed"] = placed
        if not dry_run:
            day["placed_at"] = now.isoformat()
        state.save()
        _log(config, now, f"book placed: {len(placed)} order(s) from {book_path.name}")
        if placed and not dry_run:
            for line in _risk_as_held(config, today):
                _log(config, now, f"  book risk: {line}")
        follow_mirror(config, dry_run, market_open)
        if placed:
            send_email(f"Edinburgh: the day's book, {len(placed)} order(s)",
                       "\n".join(f"- {t}" for t in placed) + f"\n\nfrom {book_path}", config)
        return placed


def _hedge_needed(kind: str, positions: dict[str, float], today: str, tape) -> tuple[int | None, str]:
    """The contracts of ``kind`` the book as placed calls for, and why when it calls for none.

    None when that cannot be said (the market or the betas cannot be read):
    the hedge is then bought as the job priced it, as it was before this check.
    """
    from tradingagents import hedge

    if tape is None:
        return None, ""
    try:
        exposure = hedge.exposure_of(positions, today)
    except Exception as exc:
        logger.warning("The book as placed could not be measured for its hedge: %s", exc)
        return None, ""
    if hedge.stands(kind, exposure, tape.price, tape.falling):
        return hedge.contracts_for(exposure, tape.price, tape.falling), ""
    return 0, hedge.why_gone(kind, exposure, tape.price, tape.falling)


def _place_hedge(o: dict, config: dict, now: datetime, state: WorkerState, positions: dict[str, float], tape,
                 hedged, book_path: Path, *, market_open: bool, paper: bool, pending: set[str], dry_run: bool) -> bool:
    """Buy the book's hedge row, if the book as placed still calls for it; whether it was bought.

    The SPY calls the job priced for a net-short book, or the puts for a
    net-long one in a falling market. The job priced them for the book it
    planned; what was placed can differ (on 2026-11-30 every short was refused
    in a rising market and the call was bought all the same), so the hedge is
    judged against the positions held and opened, and bought only for those.
    They are the hedge ledger's business, not the book's: the Watcher never
    replaces them, and reviews them on their own terms (worker/hedges.py).
    """
    from tradingagents.hedge import held_from_row, kind_of, record_held

    today, ledger = now.strftime("%Y-%m-%d"), Path(config["hedge_ledger_path"])
    contracts, kind = abs(int(float(o["shares"]))), kind_of(o["ticker"])
    same = [h for h in hedged if kind_of(h.symbol) == kind]
    if same:
        _log(config, now, "  hedge not bought: still hedged with "
             + ", ".join(f"{h.contracts} {h.symbol} until {h.expiry}" for h in same))
        return False
    needed, why = _hedge_needed(kind, positions, today, tape)
    if needed == 0:
        _log(config, now, f"  hedge not bought: {o['ticker']}: as placed, {why}")
        return False
    if needed is not None and needed < contracts:
        _log(config, now, f"  hedge: {needed} of the {contracts} {o['ticker']} priced, for the book as placed")
        contracts = needed
    action = Action(o["ticker"], "open", "buy", contracts, f"the day's book ({book_path.name}): its SPY {kind} hedge")
    why_not = refusal(action, market_open=market_open, paper=paper, pending=pending, config=config)
    if why_not:
        _log(config, now, f"  hedge not bought: {why_not}")
        return False
    if dry_run:
        _log(config, now, f"  dry run: would buy {contracts} {o['ticker']} (hedge)")
        return True
    try:
        order_id = trading.submit_market_order(o["ticker"], contracts, "buy")
    except Exception as exc:
        _log(config, now, f"  hedge failed: {o['ticker']}: {exc}")
        return False
    state.record_order(o["ticker"], "open", "buy", contracts, order_id, now, action.reason)
    held = held_from_row(o, today)
    record_held(ledger, replace(held, contracts=contracts, cost=round(held.cost * contracts / max(held.contracts, 1), 2)))
    _log(config, now, f"  bought {contracts} {o['ticker']} (hedge, order {order_id}); recorded in {ledger.name}")
    return True


def _risk_as_held(config: dict, today: str) -> list[str]:
    """The account's equity positions measured as one (book_risk.py), after the book is placed; [] when it cannot be."""
    if not config.get("book_risk"):
        return []
    try:
        from tradingagents import book_risk

        account = trading.get_account()
        positions = {h.symbol: h.market_value for h in account.holdings if h.asset_class == "us_equity"}
        return book_risk.describe(book_risk.for_positions(positions, account.equity, today)) if positions else []
    except Exception as exc:
        logger.warning("The book as held could not be measured: %s", exc)
        return []


def build_book_job(config: dict) -> None:
    """The morning book, once per trading day, from the decisions the sweep has left; recorded whatever happens."""
    from tradingagents.book import earnings_lines, risk_lines
    from tradingagents.daily import build_morning_book, describe_timing
    from tradingagents.hedge import describe_hedge

    with run_config(config):
        today = datetime.now(ET).strftime("%Y-%m-%d")
        state = WorkerState.load(config["worker_state_path"])
        day = state.day(today)
        if day["analysis"].startswith("book built"):
            return
        try:
            equity = trading.get_account().equity
            built = build_morning_book(config, equity)
            tape = read_tape(config)
            overnight = futures.read_overnight(config)
            day.update(analysis=f"book built {datetime.now(ET).strftime('%H:%M')}", book_path=str(built.book_path))
            send_email(f"Edinburgh: the book for {today}",
                       f"{len(built.book.orders)} orders and a bench of {len(built.bench)} on {built.date}'s close.\n"
                       f"Hedge: {describe_hedge(built.hedge)}\n"
                       + (f"Market: {tape.describe()}"
                          + (f"; no new {tape.barred}s are opened while it runs" if tape.barred else "")
                          + (f"; the {tape.closes}s held are closed" if tape.closes else "") + "\n" if tape else "")
                       + (f"Background, not traded on: {overnight.describe()}\n"
                          + "".join(f"Background: {b['text']}\n" for b in futures.background(config, overnight.close_day))
                          if overnight else "")
                       + "".join(f"Book risk: {line}\n" for line in risk_lines(built))
                       + "".join(f"Earnings: {line}\n" for line in earnings_lines(built))
                       + f"{describe_timing(built.timing or {})}\n"
                       + "\n".join(f"- {o.side} {abs(o.shares)} {o.ticker} @ {o.price:,.2f}, stop {o.stop}, target {o.target}"
                                   for o in built.book.orders), config)
        except Exception as exc:
            logger.exception("The morning book could not be built")
            day["analysis"] = f"failed: {exc}"
        state.save()


def book_due(config: dict, now: datetime, state: WorkerState, next_open: datetime) -> bool:
    """Whether today's book should be built now: its time (ET) has come on a day the market opens
    (by Alpaca's clock, so not a weekend or a holiday) and it is not built yet."""
    local = now.astimezone(ET)
    if next_open.astimezone(ET).date() != local.date():
        return False
    hour, minute = (int(x) for x in str(config["daily_book_time"]).split(":"))
    due_at = local.replace(hour=hour, minute=minute, second=0, microsecond=0)
    # Anything but a built book counts as not built: a failure is retried, and
    # the old nightly job's "running" or "done" marker (a record from before the
    # sweep ran around the clock) does not stand in for today's book.
    status = state.day(local.strftime("%Y-%m-%d"))["analysis"]
    return local >= due_at and not status.startswith("book built")


SWEEP_LOOK_SECONDS = 30      # how often the loop looks whether the sweep's pool has a place free
SWEEP_FULL_TICK_SECONDS = 300  # a tick with nothing to start still runs this often, to see a new close


def tick_sweep(sweep, config: dict, market_open: bool) -> None:
    """Advance the continuous sweep; a failure here is logged, never the loop's.

    Asked every half minute, so a process that ends is replaced at once (at a
    look every five minutes each run waited two and a half on average before
    the next began). A look that finds the pool full and no run ended costs
    nothing: the broker and the decision files are read only when there is a
    run to start, or five minutes have passed.
    """
    from tradingagents.web.data import all_decisions

    now_s = time.monotonic()
    if not sweep.due(market_open) and now_s - getattr(sweep, "ticked_at", -SWEEP_FULL_TICK_SECONDS) < SWEEP_FULL_TICK_SECONDS:
        return
    sweep.ticked_at = now_s
    try:
        with run_config(config):
            now = datetime.now().astimezone()
            date = trading.last_trading_day(now)
            holdings = [h.symbol for h in trading.get_account().holdings if h.asset_class == "us_equity"]
        last = {t: refs[0].date for t, refs in all_decisions(Path(config["results_dir"])).items()}
        sweep.tick(date, market_open, holdings, last)
    except Exception as exc:
        logger.warning("The sweep could not be advanced: %s", exc)
    watch_model(config)


def watch_model(config: dict) -> None:
    """Email when the model has gone silent and when it is back; never the loop's failure."""
    from tradingagents import errors

    try:
        errors.watch(config)
    except Exception as exc:
        logger.warning("The model's health could not be checked: %s", exc)


def summarize_day(config: dict, day: str) -> str:
    """The close-of-day email: the transactions with their reasons, then the day's notable findings."""
    from tradingagents.web.transactions import summarize, transactions_on

    state = WorkerState.load(config["worker_state_path"])
    try:
        with run_config(config):
            fills = trading.fills_on(day)
    except Exception as exc:      # the list still goes out, without fill prices
        logger.warning("Fill prices for %s could not be read: %s", day, exc)
        fills = {}
    lines = [summarize(transactions_on(state, day, fills, config=config), day)]
    log = Path(config["results_dir"]) / "worker" / f"{day}.log"
    if log.is_file():
        notable = [line for line in log.read_text(encoding="utf-8").splitlines() if "[urgent]" in line or "[notable]" in line]
        lines += ["", f"{len(notable)} notable or urgent finding(s):"] + notable
    return "\n".join(lines)


def _wait(seconds: float, sweep, config: dict, market_open: bool) -> None:
    """Sleep ``seconds``, looking in on the sweep's pool every half minute."""
    for _ in range(max(1, math.ceil(seconds / SWEEP_LOOK_SECONDS))):
        time.sleep(min(SWEEP_LOOK_SECONDS, seconds))
        if sweep is not None:
            tick_sweep(sweep, config, market_open)


def run_day(config: dict, llm, duties: list[Duty], interval_minutes: int, dry_run: bool = False, sweep=None) -> None:
    """Passes from now until the close, then the day's summary. Call while the market is open.

    The Watcher's pass runs first on every turn and the sweep is advanced after
    it; during market hours the sweep runs on one node, so the Watcher's calls
    find the others free."""
    # The build again at the top of the trading day: this process may have been
    # running since a deploy days ago, and the day's record is what later answers
    # "which build traded on this date".
    today = datetime.now(ET).strftime("%Y-%m-%d")
    _log(config, datetime.now(UTC).astimezone(), build.log_banner(f"trading day {today}"))
    state = WorkerState.load(config["worker_state_path"])
    # A deploy during the session restarts this process: the builds are kept in
    # order, so the record does not credit the morning's trades to the new one.
    running, day_rec = build.describe(), state.day(today)
    if running not in day_rec.get("build", ""):
        day_rec["build"] = (f"{day_rec['build']}; then {running} from {datetime.now(ET):%H:%M} ET"
                            if day_rec.get("build") else running)
    state.save()
    waiting = placed = False
    while True:
        # Before ``worker_trade_from`` the desk makes no order of its choosing,
        # so the duties that would only choose are not run: a replacement chosen
        # then would spend its bench candidate on an order that is refused. The
        # stops are run, and left at Alpaca, from the first minute: a stop is not
        # held for the clock. The sweep keeps turning; the first full pass after
        # the window opens reads the news back to the previous close.
        early = too_early(config)
        if early and not waiting:
            _log(config, datetime.now(UTC).astimezone(), f"the market is open; {early}; the stops act from now")
            waiting = True
        if early:
            run_pass(config, llm, [d for d in duties if getattr(d, "from_the_open", False)], dry_run)
        else:
            if not placed:
                place_book(config, dry_run)
                placed = True
            run_pass(config, llm, duties, dry_run)
        if sweep is not None:
            tick_sweep(sweep, config, market_open=True)
        with run_config(config):
            clock = trading.get_clock()
        if not clock.is_open:
            break
        _wait(interval_minutes * 60, sweep, config, market_open=True)
    day = datetime.now().strftime("%Y-%m-%d")
    send_email(f"Edinburgh worker: summary for {day}", summarize_day(config, day), config)
    run_reports(config, day)


def run_reports(config: dict, day: str) -> None:
    """The daily report after the close, and the weekly one on the week's last session; never fatal."""
    from tradingagents.reports import daily, weekly

    with run_config(config):
        try:
            path, rev = daily.run(config, day)
            send_email(f"Edinburgh daily report, {day}", path.read_text(encoding="utf-8"), config)
        except Exception:
            logger.exception("The daily report failed")
            return
        try:
            next_open = trading.get_clock().next_open
        except Exception as exc:
            logger.warning("Could not tell whether the week ended: %s", exc)
            return
        if daily.is_week_end(day, next_open):
            try:
                wpath, _ = weekly.run(config, day)
                send_email(f"Edinburgh weekly report, week ending {day}", wpath.read_text(encoding="utf-8"), config)
            except Exception:
                logger.exception("The weekly report failed")


def run_forever(config: dict, llm, duties: list[Duty], interval_minutes: int, dry_run: bool = False) -> None:
    """The container's loop: the sweep around the clock, the book at its time, the Watcher through each session.

    Weekends and holidays follow Alpaca's clock. A failure (the broker or the
    model unreachable) is logged and retried a minute later, never fatal.
    """
    from tradingagents.sweep import Sweep

    build.log_banner("worker start")
    sweep = Sweep(config)
    logger.info("Sweep: %s", sweep.status())
    while True:
        try:
            with run_config(config):
                clock = trading.get_clock()
                state = WorkerState.load(config["worker_state_path"])
            tick_sweep(sweep, config, clock.is_open)
            if not clock.is_open and book_due(config, clock.now, state, clock.next_open):
                logger.info("Building the morning book.")
                build_book_job(config)
                continue
            if clock.is_open:
                logger.info("The market is open; watching until the close.")
                run_day(config, llm, duties, interval_minutes, dry_run, sweep)
                continue
            with run_config(config):
                futures.watch(config)
            # Closed: sleep a short while so the sweep's pool stays full and
            # the book is built on the minute.
            time.sleep(min(SWEEP_LOOK_SECONDS, max(1.0, (clock.next_open - clock.now).total_seconds())))
        except Exception:
            logger.exception("The worker hit an error; trying again in a minute.")
            time.sleep(60)
