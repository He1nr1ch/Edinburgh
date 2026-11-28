"""The earnings calendar: which companies report, and when, so nobody is caught unawares.

The desk analysed, sized and held positions with no idea a company was about
to report. A report moves a stock overnight, between one close and the next
open, and a stop does nothing across that gap: the desk's stops, set 2% away,
were filled 4% away on average.

This keeps a calendar of the reports a week back and three weeks ahead, from
Nasdaq's public earnings calendar (one request a day of the calendar, no key),
in ``earnings_calendar_path``. It is refreshed once a day by whichever part of
the desk asks first, and everything else reads the file. It is told to:

- every agent of a run, in the instrument context: the next report, the
  session that opens on it, and the consensus the market holds going in;
- the book and the bench, as a column, and the book email;
- the Watcher (worker/earnings.py), which says so on the day a held position
  goes into a report.

Nothing here decides anything or bars a trade: it makes the date known.
A calendar that cannot be read says nothing, and claims nothing.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
URL = "https://api.nasdaq.com/api/calendar/earnings"
# Nasdaq's site answers a browser, not a script's default client.
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
DAYS_BACK = 7
WHEN = {"time-pre-market": "before", "time-after-hours": "after"}
WHEN_WORDS = {"before": "before the open", "after": "after the close", "": "at a time not given"}


def canonical(symbol: str) -> str:
    """One spelling for a symbol across the desk and the calendar (``BRK.B``, not ``BRK/B`` or ``BRK-B``)."""
    return str(symbol or "").strip().upper().replace("/", ".").replace("-", ".")


def next_weekday(day: date) -> date:
    day += timedelta(days=1)
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return day


def weekdays_between(start: date, end: date) -> int:
    """Weekdays after ``start`` up to and including ``end``: the sessions between them, holidays aside."""
    n, day = 0, start
    while day < end:
        day += timedelta(days=1)
        n += day.weekday() < 5
    return n


@dataclass(frozen=True)
class Report:
    symbol: str
    day: date
    when: str = ""               # "before" the open, "after" the close, "" when the calendar does not say
    eps_forecast: str = ""       # the consensus, as the calendar prints it ("$2.41")
    estimates: int | None = None
    quarter: str = ""            # the fiscal quarter reported ("Oct/2026")

    @property
    def first_session(self) -> date:
        """The first session that opens on the report: the same day, or the next after a report after the close.

        A report at a time not given is taken as before the open, the earlier
        of the two: the warning comes a day soon rather than a day late.
        """
        return next_weekday(self.day) if self.when == "after" else self.day

    @property
    def held_through(self) -> date:
        """The last session before the report: a position held at its close takes the gap."""
        day = self.first_session - timedelta(days=1)
        while day.weekday() >= 5:
            day -= timedelta(days=1)
        return day

    def said(self) -> str:
        """``Wed 2026-12-02 after the close``."""
        return f"{self.day:%a} {self.day.isoformat()} {WHEN_WORDS[self.when]}"

    def consensus(self) -> str:
        if not self.eps_forecast:
            return ""
        of = f" from {self.estimates} estimate{'s' if self.estimates != 1 else ''}" if self.estimates else ""
        return f"consensus EPS {self.eps_forecast}{of}" + (f" for the quarter ending {self.quarter}" if self.quarter else "")


def _row(raw: dict, day: date) -> Report | None:
    symbol = canonical(raw.get("symbol"))
    if not symbol:
        return None
    try:
        estimates = int(str(raw.get("noOfEsts") or "").strip())
    except ValueError:
        estimates = None
    return Report(symbol, day, WHEN.get(str(raw.get("time") or ""), ""), str(raw.get("epsForecast") or "").strip(),
                  estimates, str(raw.get("fiscalQuarterEnding") or "").strip())


def fetch_day(day: date, timeout: float = 20.0) -> list[Report]:
    """The companies Nasdaq's calendar has reporting on ``day``. Raises when it cannot be had."""
    import requests

    response = requests.get(URL, params={"date": day.isoformat()}, headers=HEADERS, timeout=timeout)
    response.raise_for_status()
    rows = ((response.json() or {}).get("data") or {}).get("rows") or []
    return [r for r in (_row(raw, day) for raw in rows) if r is not None]


@dataclass
class Calendar:
    fetched_on: str = ""                    # the New York date it was last refreshed
    first: str = ""                         # the days it covers, inclusive; a day outside them is not known
    last: str = ""
    reports: dict[str, list[Report]] = None   # symbol -> its reports, oldest first

    def __post_init__(self):
        self.reports = self.reports or {}

    @property
    def known(self) -> bool:
        return bool(self.first and self.last)

    def covers(self, day: date) -> bool:
        return self.known and self.first <= day.isoformat() <= self.last

    def upcoming(self, symbol: str, as_of: date) -> Report | None:
        """The next report whose first session comes after ``as_of``: the one a position opened now may meet."""
        return next((r for r in self.reports.get(canonical(symbol), []) if r.first_session > as_of), None)

    def recent(self, symbol: str, as_of: date) -> Report | None:
        """The last report already traded on by ``as_of``."""
        past = [r for r in self.reports.get(canonical(symbol), []) if r.first_session <= as_of]
        return past[-1] if past else None

    # --- the file -----------------------------------------------------------------

    @classmethod
    def read(cls, path: Path) -> Calendar:
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        reports: dict[str, list[Report]] = {}
        for r in raw.get("reports") or []:
            try:
                report = Report(**{**r, "day": date.fromisoformat(r["day"])})
            except (TypeError, ValueError, KeyError):
                continue
            reports.setdefault(report.symbol, []).append(report)
        for rows in reports.values():
            rows.sort(key=lambda r: r.day)
        return cls(raw.get("fetched_on") or "", raw.get("first") or "", raw.get("last") or "", reports)

    def write(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [{**asdict(r), "day": r.day.isoformat()} for rs in self.reports.values() for r in rs]
        rows.sort(key=lambda r: (r["day"], r["symbol"]))
        tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"fetched_on": self.fetched_on, "first": self.first, "last": self.last,
                                   "reports": rows}, indent=1) + "\n", encoding="utf-8")
        tmp.replace(path)


def refreshed(old: Calendar, today: date, days_ahead: int, fetch=fetch_day) -> Calendar:
    """``old`` brought up to ``today``: every weekday from a week back to ``days_ahead`` ahead asked for again.

    A day that cannot be fetched keeps what the old calendar had for it. When
    not one day answers, the old calendar is returned as it was, still marked
    with the day it was last good, so the next caller tries again.
    """
    first, last = today - timedelta(days=DAYS_BACK), today + timedelta(days=days_ahead)
    reports: dict[str, list[Report]] = {}
    fetched = failed = 0
    day = first
    while day <= last:
        if day.weekday() < 5:
            try:
                rows = fetch(day)
                fetched += 1
            except Exception as exc:
                failed += 1
                rows = [r for rs in old.reports.values() for r in rs if r.day == day]
                logger.warning("The earnings calendar for %s could not be fetched: %s", day, exc)
            for r in rows:
                reports.setdefault(r.symbol, []).append(r)
        day += timedelta(days=1)
    if not fetched:
        return old
    if failed:
        logger.warning("The earnings calendar is short of %d day(s); what it had for them is kept", failed)
    return Calendar(today.isoformat(), first.isoformat(), last.isoformat(), reports)


_loaded: dict[tuple[str, str], Calendar] = {}


def load(config: dict, today: date | None = None, fetch=fetch_day) -> Calendar:
    """The calendar, refreshed if it was last fetched on an earlier day. Never raises.

    One refresh a day for the whole desk: the sweep's processes, the worker
    and the page share the file, a lock keeps them from fetching together, and
    each process keeps the day's calendar once it has read it.
    """
    if not config.get("earnings_calendar"):
        return Calendar()
    path = Path(config["earnings_calendar_path"])
    today = today or datetime.now(UTC).astimezone(ET).date()
    key = (str(path), today.isoformat())
    if key in _loaded:
        return _loaded[key]
    calendar = Calendar.read(path)
    if calendar.fetched_on != today.isoformat():
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path.with_suffix(".lock"), "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                calendar = Calendar.read(path)       # another process may have refreshed it while this one waited
                if calendar.fetched_on != today.isoformat():
                    calendar = refreshed(calendar, today, int(config.get("earnings_days_ahead") or 21), fetch)
                    if calendar.fetched_on == today.isoformat():
                        calendar.write(path)
        except Exception as exc:     # a calendar that cannot be refreshed is used as it stands
            logger.warning("The earnings calendar could not be refreshed: %s", exc)
    if calendar.fetched_on == today.isoformat():
        _loaded[key] = calendar      # a failed refresh is not kept: the next call tries again
    return calendar


def as_filed(config: dict) -> Calendar:
    """The calendar as the file has it, never refreshed: for a reader that may not write (the page)."""
    if not config.get("earnings_calendar"):
        return Calendar()
    return Calendar.read(Path(config["earnings_calendar_path"]))


# --- what the desk is told ---------------------------------------------------------

def context_line(ticker: str, trade_date: str, config: dict, today: date | None = None) -> str:
    """What a run's agents are told about ``ticker``'s earnings as of ``trade_date``, or "".

    Only for a run on the market as it stands (a ``trade_date`` within the
    calendar): a run dated in the past would be told a date nobody knew then.
    """
    try:
        as_of = date.fromisoformat(str(trade_date)[:10])
    except ValueError:
        return ""
    calendar = load(config, today)
    if not calendar.covers(as_of):
        return ""
    report = calendar.upcoming(ticker, as_of)
    if report is not None:
        sessions = weekdays_between(as_of, report.first_session)
        consensus = report.consensus()
        return (f"Earnings: the company reports {report.said()}. The session of {report.first_session.isoformat()} "
                f"opens on that report, {sessions} session{'s' if sessions != 1 else ''} after this analysis date"
                + (f"; {consensus}" if consensus else "") + ". "
                "A position held into that open takes the whole move at once, up or down: a stop does not limit "
                "the loss across an overnight gap. Say whether the trade is meant to be held through the report, "
                "and size and time it accordingly.")
    report = calendar.recent(ticker, as_of)
    if report is not None:
        return (f"Earnings: the company reported {report.said()}; the market has traded on it since "
                f"{report.first_session.isoformat()}, so the recent price move includes its reaction. "
                f"No further report is on the calendar through {calendar.last}.")
    return f"Earnings: no report is on the calendar through {calendar.last}."


def note(symbol: str, as_of: date, config: dict, calendar: Calendar | None = None) -> str:
    """The short form for a table: ``reports Wed 2026-12-02 after the close``, or "" when none is in sight."""
    calendar = calendar or load(config)
    report = calendar.upcoming(symbol, as_of) if calendar.known else None
    return f"reports {report.said()}" if report is not None else ""
