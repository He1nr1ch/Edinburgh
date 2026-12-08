"""The positions page: every open position today, each linked to what the desk's agents decided.

A small read-only FastAPI app, in the shape of Dublin's logbook viewer. It
reads the account from Alpaca and the decisions from the results directory
the worker also uses, so on Colossus it runs as its own container beside the
worker with the same data folder mounted. Nothing here places an order.

Routes: ``/`` the positions and the day's book; ``/report/<ticker>`` the
newest decision for a ticker, ``/report/<ticker>/<date>`` a given day's;
``/api/positions`` and ``/api/report/<ticker>/<date>`` the same as JSON;
``/health``.

Local run: tradingagents web --port 8010
"""

from __future__ import annotations

import html
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from markdown_it import MarkdownIt

from tradingagents import build
from tradingagents.dataflows.config import get_config
from tradingagents.web import data, snapshots, transactions
from tradingagents.worker.state import WorkerState

app = FastAPI(title="Edinburgh positions", docs_url=None, redoc_url=None)

# Raw HTML in a model's text is not rendered: the text is the model's, not ours.
_md = MarkdownIt("commonmark", {"html": False, "linkify": False}).enable("table")

# Dark slate and amber, as Dublin's internal pages.
_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  body {{ background: #1e2129; color: #e8e8e8; font: 15px/1.55 system-ui, sans-serif;
         max-width: 1200px; margin: 0 auto; padding: 1.5rem 1rem; }}
  a {{ color: #ffc107; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  h1, h2, h3, h4 {{ color: #fff; line-height: 1.25; }}
  h2 {{ border-bottom: 1px solid #3a3f4b; padding-bottom: .3rem; margin-top: 2rem; }}
  .meta {{ color: #9aa3b2; font-size: .9rem; }}
  table {{ border-collapse: collapse; margin: 1rem 0; width: 100%; font-variant-numeric: tabular-nums; }}
  .wrap {{ overflow-x: auto; }}
  th, td {{ border: 1px solid #3a3f4b; padding: .3rem .6rem; white-space: nowrap; text-align: right; }}
  th:first-child, td:first-child, td.l, th.l {{ text-align: left; }}
  th {{ background: #2a2f3a; }}
  tr:hover td {{ background: #262b36; }}
  .long {{ color: #7ed67e; }} .short {{ color: #f28b82; }} .none {{ color: #9aa3b2; }}
  .pos {{ color: #7ed67e; }} .neg {{ color: #f28b82; }}
  .dflt {{ color: #9aa3b2; font-style: italic; }}
  .agent {{ background: #242833; border: 1px solid #3a3f4b; border-radius: 6px; padding: .2rem 1rem 1rem; margin: 1rem 0; }}
  .agent h3 {{ margin: .8rem 0 .4rem; color: #ffc107; }}
  .agent table {{ width: auto; }}
  .agent td, .agent th {{ white-space: normal; text-align: left; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: .6rem; margin: 1rem 0; }}
  .card {{ background: #242833; border: 1px solid #3a3f4b; border-radius: 6px; padding: .5rem .8rem; }}
  .card .k {{ color: #9aa3b2; font-size: .8rem; }} .card .v {{ font-size: 1.15rem; }}
  code {{ background: #2a2f3a; padding: .1rem .3rem; border-radius: 3px; }}
  footer {{ margin-top: 3rem; color: #9aa3b2; font-size: .8rem; border-top: 1px solid #3a3f4b; padding-top: .6rem; }}
</style>
</head>
<body>
{body}
<footer>Edinburgh build {build}</footer>
</body>
</html>"""


def _results_dir() -> Path:
    return Path(get_config()["results_dir"])


def _default_stop() -> float:
    return float(get_config().get("default_stop_pct") or 0)


def _page(title: str, body: str, status_code: int = 200) -> HTMLResponse:
    return HTMLResponse(_PAGE.format(title=html.escape(title), body=body, build=html.escape(build.describe())),
                        status_code=status_code)


def _num(value, digits=2, suffix="", signed=False) -> str:
    if value is None:
        return "—"
    text = f"{value:+,.{digits}f}" if signed else f"{value:,.{digits}f}"
    return text + suffix


def _pct(value) -> str:
    if value is None:
        return "—"
    cls = "pos" if value > 0 else "neg" if value < 0 else ""
    return f'<span class="{cls}">{value:+.1f}%</span>'


def _tight() -> dict:
    """The stops the Watcher has pulled in on a market turn, by symbol; none when its record cannot be read."""
    try:
        return WorkerState.load(get_config()["worker_state_path"]).tight
    except (OSError, ValueError, KeyError):
        return {}


def _holdings():
    from tradingagents.dataflows.vendors.alpaca import trading

    return trading.get_account()


def _mark_broker_stops(rows: list[dict]) -> None:
    """Carry over, from the worker's last look today, which positions have no stop standing at Alpaca."""
    from datetime import datetime

    try:
        record = snapshots.read_day(_results_dir(), datetime.now().astimezone().strftime("%Y-%m-%d")) or {}
    except (OSError, ValueError):
        return
    seen = {p["ticker"]: p["broker_stop"] for p in record.get("positions", []) if "broker_stop" in p}
    for r in rows:
        if r["ticker"] in seen:
            r["broker_stop"] = seen[r["ticker"]]


def _positions_table(rows: list[dict]) -> str:
    out = ['<div class="wrap"><table><tr><th>Ticker</th><th>Side</th><th>Qty</th><th>Value</th>'
           '<th>Entry</th><th>Price</th><th>P&amp;L</th><th>Rating</th><th>Risk</th>'
           '<th>Stop</th><th>To stop</th><th>Target</th><th>To target</th><th>Decided</th><th class="l">Earnings</th><th>Report</th></tr>']
    for r in rows:
        d = r["decision"] or {}
        stop_cls = ' class="dflt"' if str(d.get("stop_from", "")).startswith("default") else ""
        stop = (f'<span{stop_cls} title="{html.escape(str(d.get("stop_from", "")))}">{_num(d.get("stop"))}</span>'
                if d.get("stop") else "—")
        if r.get("broker_stop") is False:
            stop += ' <span class="none" title="No stop order stands at Alpaca: only the Watcher\'s passes guard it">no broker stop</span>'
        report = (f'<a href="/report/{html.escape(r["ticker"])}/{r["decision_date"]}">agents</a>'
                  if r.get("decision_date") else '<span class="none">none</span>')
        out.append(
            f'<tr><td><b>{html.escape(r["ticker"])}</b></td><td class="{r["side"]}">{r["side"]}</td>'
            f'<td>{_num(r["qty"], 0, signed=True)}</td><td>{_num(abs(r["market_value"]), 0)}</td>'
            f'<td>{_num(r["avg_entry_price"])}</td><td>{_num(r["price"])}</td><td>{_pct(r["pnl_pct"])}</td>'
            f'<td class="l">{html.escape(d.get("rating") or "—")}</td><td class="l">{html.escape(d.get("risk_level") or "—")}</td>'
            f'<td>{stop}</td><td>{_pct(r["to_stop_pct"])}</td><td>{_num(d.get("target"))}</td>'
            f'<td>{_pct(r["to_target_pct"])}</td><td class="l">{r.get("decision_date") or "—"}</td>'
            f'<td class="l">{html.escape(r.get("earnings") or "")}</td><td class="l">{report}</td></tr>')
    out.append("</table></div><p class=\"meta\">A stop in italics is the 2% default: the desk gave none, "
               "or one on the wrong side. \"To stop\" and \"to target\" are from the price shown, "
               "in the position's direction.</p>")
    return "\n".join(out)


def _book_table(orders: list[dict], held: set[str]) -> str:
    out = ['<div class="wrap"><table><tr><th>Ticker</th><th>Side</th><th>Rating</th><th>Risk</th>'
           '<th>Shares</th><th>Price</th><th>Value</th><th>Stop</th><th>From</th><th>Target</th><th>Held</th><th class="l">Earnings</th><th>Report</th></tr>']
    for o in orders:
        if o["side"] not in ("long", "short"):
            out.append(f'<tr><td><b>{html.escape(o["ticker"])}</b></td><td class="l" colspan="7">{html.escape(o["side"])}</td>'
                       f'<td colspan="2">{html.escape(o["value"])}</td><td></td><td></td><td></td></tr>')
            continue
        out.append(
            f'<tr><td><b>{html.escape(o["ticker"])}</b></td><td class="{o["side"]}">{o["side"]}</td>'
            f'<td class="l">{html.escape(o["rating"])}</td><td class="l">{html.escape(o["risk_level"])}</td>'
            f'<td>{html.escape(o["shares"])}</td><td>{html.escape(o["price"])}</td><td>{html.escape(o["value"])}</td>'
            f'<td>{html.escape(o.get("stop") or "")}</td><td class="l">{html.escape(o.get("stop_from") or "")}</td>'
            f'<td>{html.escape(o.get("target") or "")}</td><td class="l">{"yes" if o["ticker"] in held else "no"}</td>'
            f'<td class="l">{html.escape(o.get("earnings") or "")}</td>'
            f'<td class="l"><a href="/report/{html.escape(o["ticker"])}">agents</a></td></tr>')
    out.append("</table></div>")
    return "\n".join(out)


def _transactions_rows(day: str) -> list[dict]:
    state = WorkerState.load(get_config()["worker_state_path"])
    cache: dict[str, dict] = {}

    def fills_for(d: str) -> dict:
        if d not in cache:
            try:
                from tradingagents.dataflows.vendors.alpaca import trading

                cache[d] = trading.fills_on(d)
            except Exception:
                cache[d] = {}
        return cache[d]

    fills = fills_for(day) if state.orders_on(day) else {}
    return transactions.transactions_on(state, day, fills, fills_for, config=get_config())


def _transactions_table(rows: list[dict]) -> str:
    if not rows:
        return "<p>No orders were sent.</p>"
    total = transactions.realised(rows)
    out = []
    if total is not None:
        in_r = transactions.r_text(transactions.realised_r(rows))
        out.append(f'<p class="meta">Realised on the exits: {_pct_money(total)}'
                   + (f' · {in_r} (R is the result over the risk to the stop at entry)' if in_r else '') + '</p>')
    out.append('<div class="wrap"><table><tr><th>Time</th><th>Action</th><th>Ticker</th><th>Side</th><th class="l">Position</th><th class="l">Decided</th><th>Shares</th>'
               '<th>Entry</th><th>Fill</th><th>Value</th><th>P/L</th><th>P/L %</th><th>R</th><th class="l">Why</th><th>Report</th></tr>')
    for r in rows:
        cls = "neg" if r["flow"] == "out" else "pos"
        out.append(
            f'<tr><td class="l">{r["time"]}</td><td class="l {cls}">{html.escape(r["action"])}</td>'
            f'<td><b>{html.escape(r["ticker"])}</b></td><td class="{r["position"]}">{r["position"]}</td>'
            f'<td class="l" title="{html.escape(transactions.position_text(r))}">{html.escape(r["position_id"])}'
            f'{" · carried" if r["carried"] else ""}</td>'
            f'<td class="l">{html.escape(f"{r['decided']} · {transactions.age_text(r)}") if r.get("decided") else "—"}</td>'
            f'<td>{r["qty"]:,}</td><td>{_num(r["entry_price"])}</td><td>{_num(r["price"])}</td><td>{_num(r["value"], 0)}</td>'
            f'<td>{_pct_money(r["pnl"]) if r["pnl"] is not None else "—"}</td><td>{_pct(r["pnl_pct"])}</td>'
            f'<td>{f"{r['r']:+.2f}R" if r.get("r") is not None else "—"}</td>'
            f'<td class="l" style="white-space:normal;max-width:48rem">{html.escape(r["reason"])}</td>'
            f'<td class="l"><a href="/report/{html.escape(r["ticker"])}">agents</a></td></tr>')
    out.append("</table></div>")
    return "\n".join(out)


def _pct_money(value: float) -> str:
    cls = "pos" if value > 0 else "neg" if value < 0 else ""
    return f'<span class="{cls}">{value:+,.2f}</span>'


@app.get("/transactions", response_class=HTMLResponse)
def transactions_index():
    state = WorkerState.load(get_config()["worker_state_path"])
    days = transactions.days_with_transactions(state)
    body = ['<p class="meta"><a href="/">← positions</a></p><h1>Transactions</h1>']
    if not days:
        body.append("<p>No orders sent yet.</p>")
    else:
        body.append('<div class="wrap"><table><tr><th>Day</th><th>Exits</th><th>Entries</th></tr>')
        body += [f'<tr><td class="l"><a href="/transactions/{d}">{d}</a></td><td>{outs}</td><td>{ins}</td></tr>'
                 for d, outs, ins in days]
        body.append("</table></div>")
    return _page("Transactions", "\n".join(body))


@app.get("/transactions/{day}", response_class=HTMLResponse)
def transactions_day(day: str):
    rows = _transactions_rows(day)
    outs, ins = sum(r["flow"] == "out" for r in rows), sum(r["flow"] == "in" for r in rows)
    body = [f'<p class="meta"><a href="/transactions">← transactions</a> · <a href="/day/{html.escape(day)}">positions that day</a></p>',
            f"<h1>Transactions on {html.escape(day)}</h1>",
            f'<p class="meta">{outs} exit(s), {ins} entr{"y" if ins == 1 else "ies"}. Fill prices are Alpaca\'s; '
            "the reason is the Watcher's own record of why it sent the order.</p>",
            _transactions_table(rows)]
    return _page(f"Transactions {day}", "\n".join(body))


def _sweep_progress() -> dict:
    from tradingagents.sweep import progress

    path = Path(get_config().get("sweep_state_path") or "")
    try:
        return progress(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else {}
    except (OSError, ValueError):
        return {}


def _usage_today() -> dict:
    from tradingagents import usage

    try:
        return usage.today_summary(get_config(), data.now_text()[:10])
    except Exception:
        return {}


def _nodes(hours: float = 24) -> dict:
    from tradingagents import pair

    try:
        return pair.shares(hours, pair.pair_dir(get_config()))
    except Exception:
        return {}


def _status_section() -> str:
    """The desk's running state: the sweep's progress, the day's model spend, the PAIR nodes' shares."""
    from tradingagents import sweep as sw

    out = ['<h2>Desk status</h2>']
    p = _sweep_progress()
    cards = []
    if p:
        pct = f' ({p["pct"]:.0f}%)' if "pct" in p else ""
        cards.append(('Sweep', f'{p["analysed"]} of {p["total"]}{pct}', f'cycle {p["cycle"]} on {p["date"]}'))
        cards.append(('In flight', f'{p["in_flight"]}', (f'in {p["parts"]} process(es)' if p.get("parts") else '')))
        cards.append(('Queued', f'{p["queued"]}', ''))
        if p.get("minutes_per_round"):
            cards.append(('Pace', f'{p["minutes_per_ticker"]:.1f} min / ticker',
                          f'wall clock; a run of {p["tickers_per_round"]:.0f} takes {p["minutes_per_round"]:.0f} min'))
        if p.get("eta_hours") is not None:
            cards.append(('Cycle ends in', html.escape(sw.describe_eta(p)), 'at the recent pace'))
    else:
        cards.append(('Sweep', '—', 'no sweep state yet'))
    from tradingagents import futures

    f = futures.last_reading(get_config())
    if f:
        cards.append(('Futures', f'{f["pct"]:+.1f}%', html.escape(f'{f["symbol"]} {f["price"]:,.2f} since the close of {f["close_day"]}; '
                                                                 f'SPY implied {f["implied_spy"]:,.2f}; background only')))
        for b in f.get("background") or []:
            level = f'{b["value"]:.2f}%' if b["unit"] == "bp" else f'{b["value"]:,.2f}'
            moved = "" if b.get("change") is None else (f'{b["change"]:+.0f} bp' if b["unit"] == "bp" else f'{b["change"]:+.1f}%') + " since the close; "
            cards.append((html.escape(b["name"]), level, moved + "background only"))
    u = _usage_today()
    if u and u["total"]["calls"]:
        t = u["total"]
        cards.append(('Model calls today', f'{t["calls"]:,}', f'{t["tickers"]} ticker(s)'))
        cards.append(('Tokens today', f'{(t["tokens_in"] + t["tokens_out"]) / 1e6:.1f} M',
                      f'{t["tokens_in"] / 1e6:.1f} M in, {t["tokens_out"] / 1e6:.1f} M out'))
        cards.append(('Model time today', f'{t["hours"]:.1f} h', 'server time over all nodes'))
    out.append('<div class="cards">' + ''.join(
        f'<div class="card"><div class="k">{html.escape(k)}</div><div class="v">{v}</div><div class="k">{html.escape(sub)}</div></div>'
        for k, v, sub in cards) + '</div>')
    if p and p.get("saved"):
        out.append(f'<p class="meta">Sweep state saved {html.escape(p["saved"][:16].replace("T", " "))}'
                   + (f' · oldest run started {html.escape(p["round_started"][11:16])}' if p.get("round_started") else '') + '</p>')
    if u and u["total"]["calls"]:
        out.append('<details><summary class="meta">Model time by agent today</summary><div class="wrap"><table>'
                   '<tr><th class="l">Agent</th><th>Calls</th><th>Tokens in</th><th>Tokens out</th><th>Minutes</th></tr>')
        for name, r in u["by_agent"].items():
            out.append(f'<tr><td class="l">{html.escape(name)}</td><td>{r["calls"]}</td><td>{r["tokens_in"]:,}</td>'
                       f'<td>{r["tokens_out"]:,}</td><td>{r["seconds"] / 60:.0f}</td></tr>')
        out.append('</table></div></details>')
    n = _nodes()
    if n and n.get("calls"):
        out.append(f'<h3 class="meta">PAIR nodes, last {n["hours"]:g} h: {n["calls"]:,} calls, {n["busy_hours"]:.1f} busy hours</h3>'
                   '<div class="wrap"><table><tr><th class="l">Node</th><th>Calls</th><th>Share</th><th>Busy hours</th><th class="l">Models</th></tr>')
        for node in n["nodes"]:
            models = ", ".join(f'{m} {v["calls"]}' for m, v in node["models"].items())
            out.append(f'<tr><td class="l"><b>{html.escape(node["node"])}</b></td><td>{node["calls"]:,}</td><td>{node["share_pct"]:.0f}%</td>'
                       f'<td>{node["busy_hours"]:.1f}</td><td class="l">{html.escape(models)}</td></tr>')
        out.append('</table></div>')
    return "\n".join(out)


@app.get("/health")
def health():
    decisions = data.find_decisions(_results_dir())
    from tradingagents import sweep as sw

    p = _sweep_progress()
    return {"ok": True, "build": build.BUILD_VERSION, "git_sha": build.git_sha(), "decisions": len(decisions),
            "results_dir": str(_results_dir()), "sweep": p, "sweep_text": sw.describe(p),
            "usage_today": (_usage_today() or {}).get("total", {})}


@app.get("/api/status")
def api_status():
    from tradingagents import sweep as sw

    p = _sweep_progress()
    from tradingagents import futures

    return {"as_of": data.now_text(), "sweep": p, "sweep_text": sw.describe(p), "usage_today": _usage_today(),
            "nodes": _nodes(), "futures": futures.last_reading(get_config())}


@app.get("/api/positions")
def api_positions():
    account = _holdings()
    rows = data.positions_view(account.holdings, data.find_decisions(_results_dir()), _default_stop(), _tight())
    return {"as_of": data.now_text(), "paper": account.paper, "equity": account.equity,
            "cash": account.cash, "positions": rows}


@app.get("/api/report/{ticker}/{date}")
def api_report(ticker: str, date: str):
    ref = _find(ticker, date)
    state = data.load_decision(ref)
    return {"ticker": ref.ticker, "date": ref.date, "run": ref.run,
            "summary": data.decision_summary(state, None, _default_stop()),
            "agents": [{"agent": name, "text": text} for name, text in data.agent_outputs(state)]}


def _find(ticker: str, date: str | None) -> data.DecisionRef:
    decisions = data.find_decisions(_results_dir())
    ticker = ticker.upper()
    if date is None:
        ref = decisions.get(ticker)
        if ref is None:
            raise HTTPException(404, f"no decision saved for {ticker}")
        return ref
    for pattern in (f"backtest/*/{ticker}/TradingAgentsStrategy_logs/full_states_log_{date}.json",
                    f"{ticker}/TradingAgentsStrategy_logs/full_states_log_{date}.json"):
        for path in sorted(_results_dir().glob(pattern)):
            run = path.parts[-4] if "backtest" in path.parts else "single"
            return data.DecisionRef(ticker, date, path, run)
    raise HTTPException(404, f"no decision saved for {ticker} on {date}")


def _book_risk(book_path: Path) -> str:
    """The book's reading as one position (book_risk.py), saved beside it; "" when it was not measured."""
    path = book_path.with_name(book_path.stem + "_risk.json")
    try:
        lines = json.loads(path.read_text(encoding="utf-8")).get("lines") or []
    except (OSError, ValueError):
        return ""
    if not lines:
        return ""
    return ('<p class="meta">The book as one position, as it was built:</p><ul class="meta">'
            + "".join(f"<li>{html.escape(line)}</li>" for line in lines) + "</ul>")


def _with_earnings(rows: list[dict]) -> list[dict]:
    """The open positions, each with its coming earnings report when the calendar has one."""
    try:
        from datetime import date, timedelta

        from tradingagents import earnings

        calendar, today = earnings.as_filed(get_config()), date.fromisoformat(data.now_text()[:10])
        if calendar.known:
            for r in rows:
                # As of yesterday, so a report this morning still shows on the day it is traded.
                r["earnings"] = earnings.note(r["ticker"], today - timedelta(days=1), get_config(), calendar)
    except Exception:   # noqa: BLE001  the page opens without the dates
        pass
    return rows


@app.get("/", response_class=HTMLResponse)
def index():
    try:
        account = _holdings()
        rows = _with_earnings(data.positions_view(account.holdings, data.find_decisions(_results_dir()), _default_stop(), _tight()))
        _mark_broker_stops(rows)
        account_line = (f"{'Paper' if account.paper else 'LIVE'} account · equity {account.equity:,.0f} · "
                        f"cash {account.cash:,.0f} · {len(rows)} open position(s)")
    except Exception as exc:   # the page must open even when Alpaca does not answer
        rows, account_line = [], f"Alpaca did not answer: {html.escape(str(exc))}"

    days = snapshots.list_days(_results_dir())
    today = days[0] if days and days[0]["date"] == data.now_text()[:10] else None
    recorded = (f' · today recorded at {today["as_of"][11:16]}' if today else " · no record of today yet")
    body = [f"<h1>Edinburgh positions</h1><p class=\"meta\">{account_line} · as of {data.now_text()}{recorded} · "
            f'<a href="/days">past days</a> · <a href="/transactions">transactions</a> · <a href="/reports">reports</a>'
            + _mirror_link() + '</p>']
    body.append("<h2>Open positions</h2>")
    body.append(_positions_table(rows) if rows else "<p>No open positions.</p>")
    body.append(_status_section())

    today_rows = _transactions_rows(data.now_text()[:10])
    body.append(f'<h2>Today\'s transactions <span class="meta">· <a href="/transactions">all days</a></span></h2>')
    body.append(_transactions_table(today_rows))

    book_path, orders = data.latest_book(_results_dir())
    body.append("<h2>The day's book</h2>")
    if orders:
        body.append(f'<p class="meta">From <code>{html.escape(book_path.name)}</code></p>')
        body.append(_book_risk(book_path))
        body.append(_book_table(orders, {r["ticker"] for r in rows}))
    else:
        body.append("<p>No sized book yet: run <code>tradingagents size</code>.</p>")

    from tradingagents.book import latest_bench

    bench_path, bench = latest_bench(_results_dir())
    body.append("<h2>Waiting in the wings</h2>")
    if bench:
        body.append(f'<p class="meta">The bench, best score first, from <code>{html.escape(bench_path.name)}</code>. '
                    "Score = reward to risk × conviction × stance × freshness × balance; the Watcher re-scores "
                    "at live prices when a slot opens.</p>")
        body.append('<div class="wrap"><table><tr><th>#</th><th>Ticker</th><th>Side</th><th>Rating</th><th>Risk</th>'
                    '<th>Decided</th><th>Price</th><th>Stop</th><th>Target</th><th>Move</th><th>Score</th><th class="l">Earnings</th><th>Report</th></tr>')
        for i, b in enumerate(bench, 1):
            body.append(
                f'<tr><td>{i}</td><td><b>{html.escape(b["ticker"])}</b></td><td class="{b["side"]}">{b["side"]}</td>'
                f'<td class="l">{html.escape(b["rating"])}</td><td class="l">{html.escape(b.get("risk_level") or "")}</td>'
                f'<td class="l">{html.escape(b.get("decided") or "")}</td><td>{html.escape(b["price"])}</td>'
                f'<td>{html.escape(b.get("stop") or "")}</td><td>{html.escape(b.get("target") or "")}</td>'
                f'<td>{html.escape(b.get("expected_move_pct") or "")}%</td>'
                f'<td title="{html.escape(b.get("score_parts") or "")}"><b>{html.escape(b.get("score") or "")}</b></td>'
                f'<td class="l">{html.escape(b.get("earnings") or "")}</td>'
                f'<td class="l"><a href="/report/{html.escape(b["ticker"])}">agents</a></td></tr>')
        body.append("</table></div>")
    else:
        body.append("<p>No bench yet.</p>")
    return _page("Edinburgh positions", "\n".join(body))


def _mirror_link() -> str:
    from tradingagents import mirror

    cfg = get_config()
    return f' · <a href="/mirror">{html.escape(cfg.get("mirror_name") or "mirror")}</a>' if mirror.configured(cfg) else ""


@app.get("/mirror", response_class=HTMLResponse)
def mirror_page():
    """The mirror account: the desk's positions the other way round, with her levels swapped."""
    from tradingagents import mirror

    cfg = get_config()
    name = cfg.get("mirror_name") or "Mirror"
    if not mirror.configured(cfg):
        return _page(name, f"<h1>{html.escape(name)}</h1><p>No mirror account is configured (API_KEY_VALYA / API_SECRET_VALYA).</p>", 404)
    try:
        main, her = _holdings(), _mirror_account()
    except Exception as exc:
        return _page(name, f"<h1>{html.escape(name)}</h1><p>Alpaca did not answer: {html.escape(str(exc))}</p>", 503)
    state = mirror.MirrorState(cfg["mirror_state_path"])
    rows = mirror.positions_view(her, main, data.find_decisions(_results_dir()), _default_stop(), state.refused)
    open_rows = [r for r in rows if not r.get("missing")]
    unrealised = sum((r["pnl_pct"] or 0) / 100 * abs(r["market_value"]) for r in open_rows if r.get("pnl_pct") is not None)
    body = [f'<h1>{html.escape(name)}</h1><p class="meta"><a href="/">← the desk</a> · '
            f"{'Paper' if her.paper else 'LIVE'} account · equity {her.equity:,.0f} · cash {her.cash:,.0f} · "
            f'{len(open_rows)} open position(s) · unrealised {_pct_money(unrealised)} · as of {data.now_text()}'
            + (f' · last followed {html.escape(state.last_follow[11:16])}' if state.last_follow else '') + '</p>',
            f'<p class="meta">{html.escape(name)} holds the exact opposite of the desk: every long of the desk is her short and every '
            'short her long, in the same shares. Her stop is the desk\'s target and her target the desk\'s stop; she leaves a name '
            'the moment the desk does. The SPY call hedge is the desk\'s alone.</p>']
    body.append('<div class="wrap"><table><tr><th>Ticker</th><th>Side</th><th>Desk</th><th>Qty</th><th>Value</th><th>Entry</th><th>Price</th>'
                '<th>P&amp;L</th><th>Stop</th><th>To stop</th><th>Target</th><th>To target</th><th>Decided</th><th>Report</th></tr>')
    for r in rows:
        if r.get("missing"):
            body.append(f'<tr><td><b>{html.escape(r["ticker"])}</b></td><td class="{r["side"]}">{r["side"]}</td>'
                        f'<td class="{r["desk_side"]}">{r["desk_side"]}</td><td colspan="11" class="l none">not held: {html.escape(r["missing"])}</td></tr>')
            continue
        report = f'<a href="/report/{html.escape(r["ticker"])}/{r["decision_date"]}">agents</a>' if r.get("decision_date") else '<span class="none">none</span>'
        desk = f'<td class="{r["desk_side"]}">{r["desk_side"]}' + ('' if r["matched"] else ' <span class="none">(size differs)</span>') + '</td>' \
            if r.get("desk_side") else '<td class="none">not held</td>'
        body.append(f'<tr><td><b>{html.escape(r["ticker"])}</b></td><td class="{r["side"]}">{r["side"]}</td>{desk}'
                    f'<td>{_num(r["qty"], 0, signed=True)}</td><td>{_num(abs(r["market_value"]), 0)}</td>'
                    f'<td>{_num(r["avg_entry_price"])}</td><td>{_num(r["price"])}</td><td>{_pct(r["pnl_pct"])}</td>'
                    f'<td>{_num(r["stop"])}</td><td>{_pct(r["to_stop_pct"])}</td><td>{_num(r["target"])}</td><td>{_pct(r["to_target_pct"])}</td>'
                    f'<td class="l">{r.get("decision_date") or "—"}</td><td class="l">{report}</td></tr>')
    body.append('</table></div>')
    return _page(name, "\n".join(body))


def _mirror_account():
    from tradingagents import mirror

    return mirror.get_account()


@app.get("/api/mirror")
def api_mirror():
    from tradingagents import mirror

    cfg = get_config()
    if not mirror.configured(cfg):
        raise HTTPException(404, "no mirror account is configured")
    main, her = _holdings(), _mirror_account()
    rows = mirror.positions_view(her, main, data.find_decisions(_results_dir()), _default_stop(),
                                 mirror.MirrorState(cfg["mirror_state_path"]).refused)
    return {"as_of": data.now_text(), "name": cfg.get("mirror_name"), "paper": her.paper, "equity": her.equity, "cash": her.cash,
            "positions": rows}


@app.get("/days", response_class=HTMLResponse)
def days():
    rows = snapshots.list_days(_results_dir())
    body = ['<p class="meta"><a href="/">← positions</a></p><h1>Past days</h1>']
    if not rows:
        body.append("<p>No days recorded yet. The worker records one on every pass; "
                    "<code>tradingagents snapshot</code> records one now.</p>")
    else:
        body.append('<div class="wrap"><table><tr><th>Day</th><th>Recorded at</th><th>Positions</th><th>Equity</th><th>Account</th></tr>')
        for d in rows:
            body.append(f'<tr><td class="l"><a href="/day/{d["date"]}">{d["date"]}</a></td><td class="l">{html.escape(d["as_of"][11:16])}</td>'
                        f'<td>{d["positions"]}</td><td>{_num(d["equity"], 0)}</td>'
                        f'<td class="l">{"paper" if d["paper"] else "LIVE"}</td></tr>')
        body.append("</table></div>")
    return _page("Past days", "\n".join(body))


@app.get("/day/{day}", response_class=HTMLResponse)
def day(day: str):
    record = snapshots.read_day(_results_dir(), day)
    if record is None:
        raise HTTPException(404, f"no record of {day}")
    rows = record.get("positions", [])
    body = [f'<p class="meta"><a href="/days">← past days</a> · <a href="/">today</a></p>',
            f"<h1>On {html.escape(day)}</h1>",
            f'<p class="meta">Recorded at {html.escape(record.get("as_of", "")[11:16])} · '
            f'{"paper" if record.get("paper") else "LIVE"} account · equity {_num(record.get("equity"), 0)} · '
            f'cash {_num(record.get("cash"), 0)} · {len(rows)} position(s)</p>']
    body.append("<h2>Positions held</h2>")
    body.append(_positions_table(rows) if rows else "<p>No positions were held.</p>")
    body.append(f'<h2>Transactions that day <span class="meta">· <a href="/transactions/{html.escape(day)}">full page</a></span></h2>')
    body.append(_transactions_table(_transactions_rows(day)))
    book_path, orders = data.latest_book(_results_dir(), day)
    if orders:
        body.append(f"<h2>The book sized for {html.escape(day)}</h2>")
        body.append(f'<p class="meta">From <code>{html.escape(book_path.name)}</code></p>')
        body.append(_book_table(orders, {r["ticker"] for r in rows}))
    return _page(f"On {day}", "\n".join(body))


@app.get("/reports", response_class=HTMLResponse)
def reports_index():
    from tradingagents.lessons import Lessons
    from tradingagents.reports.daily import report_dir
    from tradingagents.reports.weekly import weekly_dir

    cfg = get_config()
    dailies = sorted((p.stem for p in report_dir(cfg).glob("????-??-??.md")), reverse=True) if report_dir(cfg).is_dir() else []
    weeklies = sorted((p.stem for p in weekly_dir(cfg).glob("????-??-??.md")), reverse=True) if weekly_dir(cfg).is_dir() else []
    lessons = Lessons(cfg["lessons_path"])
    body = ['<p class="meta"><a href="/">← positions</a></p><h1>Reports</h1>']
    body.append("<h2>Weekly</h2>" + ("<p>" + " · ".join(f'<a href="/reports/week/{w}">week ending {w}</a>' for w in weeklies) + "</p>" if weeklies else "<p>None yet.</p>"))
    body.append("<h2>Daily</h2>" + ("<p>" + " · ".join(f'<a href="/reports/{d}">{d}</a>' for d in dailies) + "</p>" if dailies else "<p>None yet.</p>"))
    body.append("<h2>Standing lessons the agents read</h2>")
    if lessons.standing:
        body.append("<ul>" + "".join(f"<li><b>{html.escape(l['agent'])}</b>: {html.escape(l['lesson'])} "
                                     f'<span class="meta">({html.escape(l.get("evidence", ""))}; since {html.escape(l.get("since", ""))})</span></li>'
                                     for l in lessons.standing) + "</ul>")
    else:
        body.append("<p>None yet: the first weekly review sets them.</p>")
    recent = lessons.daily[-15:]
    if recent:
        body.append("<h2>Recent daily lessons</h2><ul>" + "".join(
            f"<li>{html.escape(l['date'])} <b>{html.escape(l['agent'])}</b>: {html.escape(l['lesson'])} "
            f'<span class="meta">({html.escape(l.get("evidence", ""))})</span></li>' for l in reversed(recent)) + "</ul>")
    return _page("Reports", "\n".join(body))


@app.get("/reports/{day}", response_class=HTMLResponse)
def report_day(day: str):
    from tradingagents.reports.daily import report_dir

    path = report_dir(get_config()) / f"{day}.md"
    if not path.is_file():
        raise HTTPException(404, f"no daily report for {day}")
    return _page(f"Daily report {day}", '<p class="meta"><a href="/reports">← reports</a> · '
                 f'<a href="/day/{html.escape(day)}">positions that day</a> · <a href="/transactions/{html.escape(day)}">transactions</a></p>'
                 + _md.render(path.read_text(encoding="utf-8")))


@app.get("/reports/week/{day}", response_class=HTMLResponse)
def report_week(day: str):
    from tradingagents.reports.weekly import weekly_dir

    path = weekly_dir(get_config()) / f"{day}.md"
    if not path.is_file():
        raise HTTPException(404, f"no weekly report for the week ending {day}")
    return _page(f"Weekly report {day}", '<p class="meta"><a href="/reports">← reports</a></p>' + _md.render(path.read_text(encoding="utf-8")))


@app.get("/report/{ticker}", response_class=HTMLResponse)
def report_latest(ticker: str):
    return _report(_find(ticker, None))


@app.get("/report/{ticker}/{date}", response_class=HTMLResponse)
def report(ticker: str, date: str):
    return _report(_find(ticker, date))


def _report(ref: data.DecisionRef) -> HTMLResponse:
    state = data.load_decision(ref)
    summary = data.decision_summary(state, None, _default_stop())
    cards = [("Rating", summary["rating"] or "—"), ("Side", summary["side"]), ("Risk", summary["risk_level"] or "—"),
             ("Size", f'{summary["size_pct"]:g}% of equity' if summary["size_pct"] is not None else "—"),
             ("Ceiling", f'{summary["ceiling_pct"]:g}%' if summary["ceiling_pct"] is not None else "—"),
             ("Stop", f'{_num(summary["stop"])} <span class="meta">{html.escape(summary["stop_from"])}</span>' if summary["stop"] else "—"),
             ("Target", _num(summary["target"])), ("Horizon", summary["horizon"] or "—")]
    body = [f'<p class="meta"><a href="/">← positions</a></p>',
            f"<h1>{html.escape(ref.ticker)} · {ref.date}</h1>",
            f'<p class="meta">run <code>{html.escape(ref.run)}</code> · file <code>{html.escape(ref.path.name)}</code></p>',
            '<div class="cards">' + "".join(f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div></div>'
                                            for k, v in cards) + "</div>"]
    if summary["summary"]:
        body.append(f"<p><b>Executive summary.</b> {html.escape(summary['summary'])}</p>")
    body.append("<h2>What each agent decided</h2>")
    for name, text in data.agent_outputs(state):
        body.append(f'<div class="agent"><h3>{html.escape(name)}</h3>{_md.render(text)}</div>')
    return _page(f"{ref.ticker} {ref.date}", "\n".join(body))


@app.exception_handler(HTTPException)
async def _not_found(_, exc: HTTPException):
    if exc.status_code == 404:
        return _page("Not found", f'<p class="meta"><a href="/">← positions</a></p><h1>Not found</h1><p>{html.escape(str(exc.detail))}</p>',
                     status_code=404)
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)
