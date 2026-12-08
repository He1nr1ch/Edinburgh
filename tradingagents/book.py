"""Build the day's book from a list run's calls, with its bench, and save both.

The `size` command and the 4 AM job share this: the sizing rules make the
book (the best names, long or short, up to ``max_positions``), the bench is the next-best calls after it,
long or short together, and both go to the sizing folder as CSVs the page
and the Watcher read back.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from tradingagents.ranking import age_days, balances_book, levels_pct, score_call
from tradingagents.sizing import SIDE, Book, Call, bench_for, last_closes, load_calls, size_book, stop_for


@dataclass
class BuiltBook:
    date: str
    run_ids: list[str]
    equity: float
    book: Book
    bench: list[dict]
    book_path: Path | None = None
    bench_path: Path | None = None
    timing: dict | None = None
    timing_path: Path | None = None
    hedge: object | None = None        # the hedge.Hedge plan when the daily job priced one
    earnings: dict | None = None       # ticker -> "reports Wed 2026-12-02 after the close", for the names with a report in sight
    risk: object | None = None         # the book_risk.BookRisk reading of the book as one position
    risk_path: Path | None = None


def recent_calls(results_dir: Path, as_of: str, max_age_days: int) -> list[Call]:
    """Each ticker's newest call dated within ``max_age_days`` of ``as_of``.

    The nightly sweep covers part of the index each night (thinking makes it
    slow), so the book draws on every decision still fresh, not one night's.
    """
    import json
    from datetime import date as _date, timedelta

    from tradingagents.sizing import call_from_state
    from tradingagents.web.data import all_decisions

    oldest = (_date.fromisoformat(as_of) - timedelta(days=max_age_days)).isoformat()
    calls = []
    for ticker, refs in all_decisions(Path(results_dir)).items():
        fresh = next((r for r in refs if oldest <= r.date <= as_of), None)
        if fresh is not None:
            calls.append(call_from_state(json.loads(fresh.path.read_text(encoding="utf-8")), ticker, fresh.date))
    return calls


def build_book(run_ids: list[str], date: str, config: dict, equity: float,
               gross_pct: float | None = None, cap_pct: float | None = None,
               min_target_pct: float | None = None, max_positions: int | None = None,
               calls: list[Call] | None = None) -> BuiltBook:
    """Size the calls of ``run_ids`` on ``date`` (or the ``calls`` given) into a book and a bench."""
    root = Path(config["results_dir"]) / "backtest"
    if calls is None:
        calls = [c for run_id in run_ids for c in load_calls(root / run_id, date)]
    if not calls:
        raise ValueError(f"no calls for {date} under {', '.join(run_ids)} in {root}")
    floor = config["min_target_pct"] if min_target_pct is None else min_target_pct
    most = config["max_positions"] if max_positions is None else max_positions
    prices = last_closes([c.ticker for c in calls], date)
    book = size_book(calls, prices, equity, config["gross_pct"] if gross_pct is None else gross_pct,
                     config["position_cap_pct"] if cap_pct is None else cap_pct, floor, most,
                     config["default_stop_pct"], float(config.get("min_price") or 0))
    chosen = {o.ticker for o in book.orders}
    by_ticker = {c.ticker: c for c in calls}
    net = sum(o.value * (1 if o.shares > 0 else -1) for o in book.orders)
    for o in book.orders:
        o.score = scored(by_ticker[o.ticker], o.price, date, config["default_stop_pct"], net).score
    # The bench: every call that clears the rules and is not in the book, the
    # best-scored bench_size of them, so the wings are ranked the same way the
    # morning placement and the Watcher rank them.
    bench = []
    for c in bench_for(calls, prices, chosen, floor, len(calls), float(config.get("min_price") or 0)):
        price = prices[c.ticker]
        stop, stop_from = stop_for(c, price, config["default_stop_pct"])
        s = scored(c, price, date, config["default_stop_pct"], net)
        bench.append({"ticker": c.ticker, "side": "long" if c.rating in ("Buy", "Overweight") else "short",
                      "rating": c.rating, "risk_level": c.risk_level or "", "ceiling_pct": c.ceiling_pct,
                      "price": price, "stop": stop, "stop_from": stop_from, "target": c.target,
                      "expected_move_pct": round(c.target_move_pct(price) or 0.0, 2),
                      "decided": c.decided, "score": s.score, "score_parts": s.parts()})
    bench.sort(key=lambda b: (-b["score"], b["ticker"]))
    built = BuiltBook(date, list(run_ids), equity, book, bench[:config["bench_size"]])
    built.earnings = earnings_notes([o.ticker for o in book.orders] + [b["ticker"] for b in built.bench], date, config)
    for b in built.bench:
        b["earnings"] = built.earnings.get(b["ticker"], "")
    built.risk = measured(book, equity, date, config)
    return built


def earnings_notes(tickers: list[str], date: str, config: dict) -> dict[str, str]:
    """Each ticker's coming earnings report, for those with one in sight; {} when the calendar cannot be read."""
    if not config.get("earnings_calendar"):
        return {}
    try:
        from datetime import date as _date

        from tradingagents import earnings

        calendar, as_of = earnings.load(config), _date.fromisoformat(date)
        notes = {t: earnings.note(t, as_of, config, calendar) for t in tickers}
        return {t: n for t, n in notes.items() if n}
    except Exception as exc:     # the book stands without the dates; the log says so
        import logging

        logging.getLogger(__name__).warning("The earnings calendar could not be read for the book: %s", exc)
        return {}


def measured(book: Book, equity: float, date: str, config: dict):
    """The book as one position (book_risk.py), or None when it is off or the prices cannot be had."""
    if not config.get("book_risk") or not book.orders:
        return None
    try:
        from tradingagents import book_risk

        return book_risk.for_positions({o.ticker: o.value * (1 if o.shares > 0 else -1) for o in book.orders}, equity, date)
    except Exception as exc:
        import logging

        logging.getLogger(__name__).warning("The book could not be measured: %s", exc)
        return None


def scored(call: Call, price: float, as_of: str, default_stop_pct: float, net_value: float = 0.0):
    """The call's score at ``price``: reward and risk from its own levels (the sizing rules' stop).

    The risk is to the desk's own stop, not to the limit a far one is held at
    (``sizing.capped_stop``): a call the desk gave a wide stop has done worst,
    and holding its stop nearer must not make it rank better.
    """
    side = SIDE.get(call.rating, 0)
    stop, _ = stop_for(call, price, default_stop_pct, max_pct=0)
    reward, risk = levels_pct(side, price, call.target, stop, default_stop_pct)
    return score_call(reward, risk, call.rating, call.risk_level, age_days(call.decided, as_of),
                      balances_book(side, net_value), min_risk_pct=default_stop_pct)


BOOK_COLUMNS = ["ticker", "side", "rating", "risk_level", "ceiling_pct", "weight_pct", "price", "shares", "value",
                "stop", "stop_from", "target", "score", "decided", "earnings"]
BENCH_COLUMNS = ["ticker", "side", "rating", "risk_level", "ceiling_pct", "price", "stop", "stop_from", "target",
                 "expected_move_pct", "decided", "score", "score_parts", "earnings"]


def save_book(built: BuiltBook, config: dict, hedge_row: list | None = None) -> BuiltBook:
    """Write the orders CSV and the bench CSV beside the run logs; returns ``built`` with the paths."""
    folder = Path(config["results_dir"]) / "backtest" / "sizing"
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{'+'.join(built.run_ids)}_{built.date}"
    built.book_path = folder / f"{stem}.csv"
    with built.book_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(BOOK_COLUMNS)
        for o in built.book.orders:
            writer.writerow([o.ticker, o.side, o.rating, o.risk_level or "", o.ceiling_pct,
                             round(o.weight_pct, 4), o.price, o.shares, round(o.value, 2),
                             o.stop, o.stop_from, o.target or "", getattr(o, "score", ""), o.decided,
                             (built.earnings or {}).get(o.ticker, "")])
        if hedge_row:
            writer.writerow(list(hedge_row) + [""] * (len(BOOK_COLUMNS) - len(hedge_row)))
    built.bench_path = folder / f"{stem}_bench.csv"
    with built.bench_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BENCH_COLUMNS)
        writer.writeheader()
        writer.writerows(built.bench)
    if built.risk is not None:
        import json

        built.risk_path = folder / f"{stem}_risk.json"
        built.risk_path.write_text(json.dumps(built.risk.to_dict(), indent=1) + "\n", encoding="utf-8")
    return built


def risk_lines(built: BuiltBook) -> list[str]:
    """The book's reading as one position, in words; none when it was not measured."""
    from tradingagents import book_risk

    return book_risk.describe(built.risk) if built.risk is not None else []


def earnings_lines(built: BuiltBook) -> list[str]:
    """The book's names with an earnings report in sight, a line each."""
    held = {o.ticker: o.side for o in built.book.orders}
    return [f"{held[t]} {t} {note}" for t, note in (built.earnings or {}).items() if t in held]


def load_rows(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def latest_bench(results_dir: Path) -> tuple[Path | None, list[dict]]:
    """The newest bench CSV, as rows."""
    folder = Path(results_dir) / "backtest" / "sizing"
    files = sorted(folder.glob("*_bench.csv"), key=lambda p: p.stat().st_mtime) if folder.is_dir() else []
    return (files[-1], load_rows(files[-1])) if files else (None, [])
