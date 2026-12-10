"""The Watcher banks the day's gains before the close, and then opens nothing new.

A position's stop guards it while the market trades. Overnight nothing does:
the stops at Alpaca are day orders, and a market that turns after the close
opens wherever it likes, through any stop. On 2026-12-10 the book of 25
shorts stood 1,230 up at 15:18 on a market falling all day, with no SPY call
held, and a bounce by the next open would have taken it back (the user's
rule, that afternoon: the profit is taken, not left to the night).

In the session's last ``bank_before_close_minutes`` every watched position
that is up more than ``bank_gain_pct`` on its entry is closed, long or short,
on the pass that sees it. No model is asked: it is arithmetic on the price.
The line is the default stop's distance: a gain smaller than that is what an
ordinary day's noise gives and takes, and such a position keeps its stop and
its night.

What is banked is not refilled from the bench, and from the same minute the
desk opens no new position at all (worker/replace.py): one opened then would
put the money just taken back in front of the same night, with no gain to
cushion it. The slots lapse; tomorrow's book refills them.
"""

from __future__ import annotations

from datetime import datetime

from tradingagents.worker.duty import Action, Finding, WorkerContext


def minutes_left(context: WorkerContext) -> float | None:
    """Minutes to the close while the session is in its banking window; None before it, or with the rule off."""
    window = float(context.config.get("bank_before_close_minutes") or 0)
    if window <= 0 or float(context.config.get("bank_gain_pct") or 0) <= 0 or not isinstance(context.closes, datetime):
        return None
    left = (context.closes - context.now).total_seconds() / 60
    return left if 0 <= left <= window else None


class BankDuty:
    name = "bank"

    def run(self, context: WorkerContext) -> list[Finding]:
        left = minutes_left(context)
        if left is None:
            return []
        line = float(context.config["bank_gain_pct"])
        # A position another guard closed a moment ago on this pass (its stop,
        # its target) is still in the pass's picture of the account.
        at = context.now.isoformat()
        leaving = {o["symbol"].upper() for o in context.state.orders if o["kind"] == "exit" and o["at"] == at}
        findings = []
        for h in context.watched():
            if not h.qty or not h.avg_entry_price or h.symbol.upper() in leaving:
                continue
            price = abs(h.market_value) / abs(h.qty)
            gain = (price / h.avg_entry_price - 1) * 100 * (1 if h.qty > 0 else -1)
            if gain <= line:
                continue
            reason = (f"banked before the close: {gain:+.1f}% on the position at {price:,.2f} "
                      f"(entry {h.avg_entry_price:,.2f}), over the {line:g}% line with {left:.0f} minutes left; "
                      f"{abs(h.qty) * abs(price - h.avg_entry_price):,.0f} taken, and the slot is not refilled today")
            findings.append(Finding(
                self.name, h.symbol, "notable", f"{h.side} {h.symbol}: {gain:+.1f}% banked before the close", reason,
                Action(h.symbol, "exit", "sell" if h.qty > 0 else "buy", abs(int(h.qty)), reason, refill=False),
            ))
        return findings
