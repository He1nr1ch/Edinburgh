"""The Watcher's market guard on what is held: a market that swings takes the side against it out.

The market guard (market_guard.py) stops the desk opening anything against a
market that is running. This is the other half: the desk is married to no
position, and when SPY has swung up, past ``market_swing_day_pct`` on the day or
``market_swing_period_pct`` over ``market_guard_days`` sessions, every short
is closed on the pass that sees it, whether that takes a profit or cuts a
loss. No model is asked: it is arithmetic on SPY.

A swing down closes nothing unless ``market_swing_closes_longs`` is set. Ten
years of SPY showed no edge in selling the longs into one (right 51% of the
time by the close, 47% five sessions on), and the desk's own sale of eighteen
longs at the open of 2026-11-25 cost it about 2,000 by that close. The longs
stay with their own stops.

Like a stop, it acts from the open and is not held for the trading window
(``worker_trade_from``): a market that has gapped two percent against a side
of the book is not waited out for the clock. What it closes the replacement
guard refills from the bench, once the window has opened, from the side the
market is not running against.

A market that only turns within the session closes nothing by itself, but the
desk does not sit through it either (the user's rule, 2026-12-08: the desk is
to be nimble, not set and forgotten). On the pass that first sees SPY's
intraday trend (market_guard.trend) against a position, a turn up against a
short or down against a long, :class:`TurnDuty` pulls that position's stop in
to ``market_turn_stop_pct`` from its price. A position that goes on against
the desk is then out within a percent, at the broker's speed; one that holds
stays. The stop is never let out again, and a later turn pulls it in further
if the price has moved the desk's way meanwhile. The trend turns about 1.7
times a day (two years of one-minute bars), which is why a turn tightens and
does not close: closing would turn the book over twice on half of all days.
"""

from __future__ import annotations

from pathlib import Path

from tradingagents.market_guard import read_tape
from tradingagents.worker.duty import Action, Finding, WorkerContext


class MarketDuty:
    name = "market"
    from_the_open = True        # runs before ``worker_trade_from`` too; see runner.run_day

    def run(self, context: WorkerContext) -> list[Finding]:
        tape = read_tape(context.config, context.now)
        if not tape or not tape.closes:
            return []
        # A position another guard closed a moment ago on this pass (its stop,
        # its target) is still in the pass's picture of the account.
        at = context.now.isoformat()
        leaving = {o["symbol"].upper() for o in context.state.orders if o["kind"] == "exit" and o["at"] == at}
        way = "up" if tape.swing > 0 else "down"
        findings = []
        for h in context.watched():
            if h.side != tape.closes or h.symbol.upper() in leaving or not h.qty:
                continue
            price = abs(h.market_value) / abs(h.qty)
            gain = (price / h.avg_entry_price - 1) * 100 * (1 if h.qty > 0 else -1) if h.avg_entry_price else 0.0
            reason = (f"the market has swung {way} ({tape.describe()}); the {h.side} is closed at {price:,.2f}, "
                      f"{'taking' if gain >= 0 else 'cutting'} {gain:+.1f}% on the position")
            findings.append(Finding(
                self.name, h.symbol, "urgent", f"{h.side} {h.symbol}: closed against a market swinging {way}", reason,
                Action(h.symbol, "exit", "sell" if h.qty > 0 else "buy", abs(int(h.qty)), reason, at_stop=True),
            ))
        return findings


class TurnDuty:
    """A market turning within the session against a position pulls that position's stop in."""
    name = "turn"
    from_the_open = True        # a stop is not held for the trading window

    def run(self, context: WorkerContext) -> list[Finding]:
        from tradingagents.web import data
        from tradingagents.worker.stops import breached, standing_stop

        pct = float(context.config.get("market_turn_stop_pct") or 0)
        tight = context.state.tight
        watched = {h.symbol.upper(): h for h in context.watched() if h.qty}
        # A record outlives neither its position nor its side.
        for symbol in [s for s, rec in tight.items() if s not in watched or rec.get("side") != watched[s].side]:
            del tight[symbol]
        if pct <= 0:
            return []
        tape = read_tape(context.config, context.now)
        way = tape.intraday if tape else 0
        decisions = data.find_decisions(Path(context.config["results_dir"]))
        default_pct = float(context.config.get("default_stop_pct") or 0)
        findings = []
        for symbol, h in watched.items():
            side = 1 if h.qty > 0 else -1
            rec = tight.get(symbol)
            against = way == -side
            if not against:
                if rec:
                    rec["against"] = False      # the turn is over; the stop it left stays
                continue
            if rec and rec.get("against"):
                continue                        # this turn has already pulled it in
            price = abs(h.market_value) / abs(h.qty)
            level = round(price * (1 - side * pct / 100), 2)
            stands, source = standing_stop(h, decisions, default_pct, tight)
            if breached(h, stands):
                continue                        # through its stop already: the stop guard closes it
            if (level - stands) * side <= 0:
                # The stop that stands is already nearer than the turn would put it.
                tight[symbol] = {**(rec or {"side": h.side}), "against": True}
                continue
            tight[symbol] = {"stop": level, "side": h.side, "against": True, "was": stands,
                             "at": context.now.isoformat(timespec="seconds")}
            trend = "up" if way > 0 else "down"
            findings.append(Finding(
                self.name, h.symbol, "notable",
                f"{h.side} {h.symbol}: stop pulled in from {stands:,.2f} to {level:,.2f}, the market has turned {trend}",
                f"{tape.describe()}. The stop was {stands:,.2f} ({source}); it is now {pct:g}% from the price {price:,.2f}, "
                f"and the order at the broker is moved to it. The most the position can still give back falls from "
                f"{abs(h.qty) * abs(stands - price):,.0f} to {abs(h.qty) * abs(level - price):,.0f}.",
            ))
        return findings
