"""The Watcher's earnings watch: a held position about to go into a report is said, in time to act.

The desk's stops are 2% away and act between one print and the next. A
report lands between a close and the next open, and the position opens
wherever the news puts it. This looks at every watched position against the
earnings calendar (earnings.py) and says, once a day for each:

- on the last session before the report, that the position is held into it:
  a notable finding, so it is in the alert and the day's log while the
  position can still be closed or cut;
- in the sessions before that, that a report is coming and when: for the log.

It proposes no order. Whether to hold through a report is the desk's call,
and the calendar's job is that the call is made knowingly.
"""

from __future__ import annotations

from datetime import timedelta

from tradingagents import earnings
from tradingagents.worker.duty import Finding, WorkerContext

AHEAD_SESSIONS = 5      # how far ahead a coming report is mentioned in the log


class EarningsDuty:
    name = "earnings"
    from_the_open = True        # arithmetic on a calendar: said from the first pass, not held for the trading window

    def run(self, context: WorkerContext) -> list[Finding]:
        if not context.config.get("earnings_calendar"):
            return []
        today = context.now.astimezone(earnings.ET).date()
        calendar = earnings.load(context.config, today)
        if not calendar.known:
            return []
        said = context.state.day(today.isoformat()).setdefault("earnings_said", [])
        findings = []
        for h in context.watched():
            # As of yesterday: a report before today's open is still "coming" on the
            # first pass, when the position has just opened on it.
            report = calendar.upcoming(h.symbol, today - timedelta(days=1))
            if report is None or h.symbol.upper() in said:
                continue
            consensus = report.consensus()
            tail = f" ({consensus})" if consensus else ""
            if report.first_session <= today:
                severity, headline = "notable", f"{h.side} {h.symbol}: reported {report.said()}; today's session trades on it"
                detail = (f"{h.symbol} reported {report.said()}{tail}. The position, {h.side} {abs(int(h.qty))} shares, "
                          "was held through the report and opened on it today.")
            elif report.held_through <= today:
                severity, headline = "notable", f"{h.side} {h.symbol}: reports {report.said()}; held into it at today's close"
                detail = (f"{h.symbol} reports {report.said()}{tail}. The {h.side} of {abs(int(h.qty))} shares, if still held at "
                          f"today's close, opens on {report.first_session.isoformat()} wherever the report puts it: "
                          "its stop does not limit the loss across that gap.")
            else:
                sessions = earnings.weekdays_between(today, report.first_session)
                if sessions > AHEAD_SESSIONS:
                    continue
                severity, headline = "info", f"{h.side} {h.symbol}: reports {report.said()}, {sessions} sessions from now"
                detail = f"{h.symbol} reports {report.said()}{tail}; held until {report.held_through.isoformat()}'s close, the position goes into it."
            said.append(h.symbol.upper())
            findings.append(Finding(self.name, h.symbol, severity, headline, detail))
        return findings

