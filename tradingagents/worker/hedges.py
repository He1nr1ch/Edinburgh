"""The Watcher's review of the hedge: an option bought to cover the book is not left to run out.

The desk bought its SPY calls and puts and held them to expiry, whatever
became of the book they were bought for. On 2026-11-30 a call priced for a
net-short book was bought minutes after every short had been refused, and
a put bought into a falling market on 2026-11-25 was held through a 5.7%
rise to a quarter of its cost.

Each pass now puts every SPY option held to ``hedge.review``, by arithmetic,
with no model asked:

- the book is no longer exposed the way the option covers: it is sold;
- its value is up ``hedge_review_pct`` on its cost and the book still needs
  it: it is rolled, sold and a new one bought at the money;
- its value is down that much and the book still needs it: it is kept, and
  the log says so once a day;
- a monthly with ``hedge_roll_sessions`` sessions or fewer left: rolled.

The book's exposure is the equity positions held, each at its value times
its beta to SPY, as the hedge was sized. These are orders the desk chooses
to make, so they wait for the trading window like any other. The ledger is
kept in line with the account on every pass, so the day's book knows what
is still held.
"""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

from tradingagents import hedge
from tradingagents.dataflows.vendors.alpaca.options import expiry_of
from tradingagents.earnings import weekdays_between
from tradingagents.market_guard import read_tape
from tradingagents.worker.duty import Action, Finding, WorkerContext

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
UNDERLYING = "SPY"
# A hedge bought with more calendar days than this to its expiry is a monthly.
WEEKLY_MAX_DAYS = 10


class HedgeDuty:
    name = "hedge"

    def run(self, context: WorkerContext) -> list[Finding]:
        config = context.config
        if not config.get("hedge_review", True):
            return []
        today = context.now.astimezone(ET).date()
        options = [h for h in context.account.holdings
                   if h.asset_class == "us_option" and h.qty > 0 and hedge.underlying_of(h.symbol) == UNDERLYING]
        ledger = Path(config["hedge_ledger_path"])
        sold = {o["symbol"] for o in context.state.orders if o["kind"] == "exit"}
        hedge.sync_ledger(ledger, {h.symbol: (int(h.qty), h.avg_entry_price * 100 * h.qty) for h in options},
                          today.isoformat(), sold)
        if not options:
            return []
        tape = read_tape(config, context.now)
        if tape is None:
            return []       # a desk that cannot see the market does not judge its cover of it
        # A position another guard closed a moment ago on this pass is still in
        # the pass's picture of the account.
        at = context.now.isoformat()
        leaving = {o["symbol"].upper() for o in context.state.orders if o["kind"] == "exit" and o["at"] == at}
        positions = {h.symbol: h.market_value for h in context.account.holdings
                     if h.asset_class == "us_equity" and h.symbol.upper() not in leaving}
        try:
            exposure = hedge.exposure_of(positions, today.isoformat())
        except Exception as exc:
            logger.warning("The book's exposure could not be measured (%s); the hedge is left as it is", exc)
            return []
        bought = {h.symbol: h.bought_on for h in hedge.open_hedges(ledger, today.isoformat())}
        notes = context.state.day(today.isoformat()).setdefault("hedge_notes", [])
        findings: list[Finding] = []
        for h in options:
            cost = h.avg_entry_price * 100 * h.qty
            if cost <= 0 or h.market_value <= 0:
                continue        # no price to judge it on, and nothing to sell it for
            kind, qty, expiry = hedge.kind_of(h.symbol), int(h.qty), expiry_of(h.symbol)
            gain = (h.market_value / cost - 1) * 100
            monthly = (expiry - date.fromisoformat(bought.get(h.symbol, today.isoformat()))).days > WEEKLY_MAX_DAYS
            gone = hedge.why_gone(kind, exposure, tape.price, tape.falling)
            if gone == "the market is no longer falling":
                gone += f" ({tape.describe()})"
            verdict = hedge.review(gain, weekdays_between(today, expiry), monthly, gone,
                                   float(config.get("hedge_review_pct") or 0), int(config.get("hedge_roll_sessions") or 0))
            worth = f"worth {h.market_value:,.0f} against a cost of {cost:,.0f}"
            if verdict.verdict == "sell":
                reason = f"the {kind} hedge is sold: {verdict.why} ({worth})"
                findings.append(Finding(self.name, h.symbol, "notable", f"{kind} hedge {h.symbol}: sold, no longer needed",
                                        reason, Action(h.symbol, "exit", "sell", qty, reason)))
            elif verdict.verdict == "roll":
                findings += self._roll(context, h, kind, qty, exposure, tape, today, verdict.why, worth, notes)
            elif verdict.noted and h.symbol not in notes:
                notes.append(h.symbol)
                findings.append(Finding(self.name, h.symbol, "info", f"{kind} hedge {h.symbol}: {verdict.why}",
                                        f"{verdict.why} ({worth}); exposure {exposure:+,.0f}, {tape.describe()}"))
        return findings

    def _roll(self, context: WorkerContext, h, kind: str, qty: int, exposure: float, tape, today: date,
              why: str, worth: str, notes: list) -> list[Finding]:
        """Sell the option and buy the one at the money now; kept, and said once a day, when there is none to buy."""
        config = context.config
        try:
            quote, choice, _ = hedge.roll_quote(kind, tape.price, today, float(config["hedge_monthly_ratio"]))
        except Exception as exc:
            logger.warning("No SPY %s could be quoted to roll %s into: %s", kind, h.symbol, exc)
            quote, choice = None, None
        held = {o.symbol for o in context.account.holdings if o.asset_class == "us_option" and o.qty > 0}
        if quote is not None and held & {quote.symbol} - {h.symbol}:
            # The option it would be rolled into is held already (an earlier roll
            # bought it and the sale of this one did not go through): only sold.
            out = f"the {kind} hedge is sold, {quote.symbol} is held in its place: {why} ({worth})"
            return [Finding(self.name, h.symbol, "notable", f"{kind} hedge {h.symbol}: rolled", out,
                            Action(h.symbol, "exit", "sell", qty, out))]
        if quote is None or quote.symbol == h.symbol:
            if h.symbol in notes:
                return []
            notes.append(h.symbol)
            what = "no SPY option is quoted to roll it into" if quote is None else "the one at the money is the one held"
            return [Finding(self.name, h.symbol, "info", f"{kind} hedge {h.symbol}: kept, {what}", f"{why} ({worth}); {what}")]
        contracts = hedge.contracts_for(exposure, tape.price, tape.falling)
        out = f"the {kind} hedge is rolled: {why} ({worth})"
        into = (f"the {kind} hedge rolled out of {h.symbol}: {contracts} {quote.symbol} ({choice}) at about {quote.ask:.2f}, "
                f"{contracts * quote.contract_cost:,.0f} in all, against a beta-weighted exposure of {exposure:+,.0f}")
        return [
            Finding(self.name, h.symbol, "notable", f"{kind} hedge {h.symbol}: rolled", out,
                    Action(h.symbol, "exit", "sell", qty, out)),
            Finding(self.name, quote.symbol, "notable", f"{kind} hedge {quote.symbol}: bought in the roll", into,
                    Action(quote.symbol, "open", "buy", contracts, into, value=contracts * quote.contract_cost)),
        ]
