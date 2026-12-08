# Edinburgh

A multi-agent trading desk on Alpaca market data, forked from
[TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents) v0.7.0
and cut down to the parts that matter here.

## The pipeline

```
Market Analyst ─┐
News Analyst   ─┼─► Bull vs Bear debate ─► Research Manager ─► Trader ─► Aggressive / Neutral / Conservative debate ─► Risk Manager ─► Portfolio Manager
Fundamentals  ─┘
```

1. **Analysts** gather evidence. Prices, indicators and news come from Alpaca;
   financial statements come from SEC EDGAR as filed; macro series from FRED.
2. **Bull and Bear researchers** argue the case; the **Research Manager** rules.
   A Hold from it ends the analysis there as a Hold (`stop_on_research_hold`), except
   for a name the desk holds, whose run the sweep always takes to the end.
3. The **Trader** proposes a transaction (direction, entry, stop, sizing).
4. **Risk Management** debates it from aggressive, neutral and conservative
   stances; the **Risk Manager** settles on a risk level (Aggressive, Neutral or
   Conservative), a position ceiling as a percentage of equity, and a stop.
5. The **Portfolio Manager** makes the final call: a rating for direction and a
   numeric position size, within the ceiling unless it says why not. Both the
   risk level and the size are typed fields, not prose, so they can be scored.
6. The **feedback loop** records every run's typed calls in a database, settles
   each decision against the market after its holding window, scores every
   agent's call, and shows the track record back to the Risk Manager and the
   Portfolio Manager on the next run. See below.

## Setup

Python 3.11 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env     # add ALPACA_API_KEY / ALPACA_SECRET_KEY and the LLM you use
```

Run the interactive desk:

```bash
tradingagents
```

Or unattended, with every question answered by a flag or a `TRADINGAGENTS_*`
variable (see `.env.example`):

```bash
TRADINGAGENTS_LLM_PROVIDER=ollama OLLAMA_BASE_URL=http://127.0.0.1:11435 \
TRADINGAGENTS_QUICK_THINK_LLM=qwen3.8:27b TRADINGAGENTS_DEEP_THINK_LLM=qwen3.8:27b \
TRADINGAGENTS_MAX_DEBATE_ROUNDS=1 TRADINGAGENTS_MAX_RISK_ROUNDS=1 \
tradingagents --ticker NVDA --date 2026-10-16 --analysts market,news,fundamentals --save --no-show
```

Programmatic use:

```python
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph

graph = TradingAgentsGraph(config=DEFAULT_CONFIG)
state, rating = graph.propagate("NVDA", "2026-10-16")
```

## Data

| Category | Vendor | Notes |
|---|---|---|
| Daily bars, indicators, verified snapshot | Alpaca | `alpaca_feed` picks `sip` (paid) or `iex` (free) |
| Company and market news | Alpaca | Benzinga-backed feed, windowed by publish date |
| Balance sheet, cash flow, income statement | SEC EDGAR | as filed, US filers; no key, set `SEC_EDGAR_USER_AGENT` |
| Macro series | FRED | needs `FRED_API_KEY` |
| Instrument identity | Alpaca assets | name, exchange, asset class |

Alpaca has no fundamentals feed, so there is no market-cap or valuation-multiple
tool; the Fundamentals Analyst works from the statements.

Crypto pairs are spelled Alpaca's way, `BTC/USD`; `BTCUSD` and `BTC-USD` are
accepted and normalized.

## The inference client

Every model call goes through one class (`tradingagents/llm_clients/ollama_client.py`);
a test fails if any other module builds a client or posts to the server itself.

- **Time limits.** Calls are streamed. `TRADINGAGENTS_OLLAMA_IDLE_TIMEOUT` (600 s)
  is the longest silence allowed between chunks, which includes the wait in
  PAIR's queue; `TRADINGAGENTS_OLLAMA_CALL_TIMEOUT` (900 s) is for the whole
  call. Past either the call is dropped, which frees the node, and
  `InferenceTimeout` is raised.
- **Fail closed.** No answer is never taken for an answer. A ticker's run
  fails and is tried again; the Watcher leaves news it could not ask about
  unread for its next pass, and opens no replacement until the model has
  chosen one.
- **Per-call settings.** `agent_calls` gives a tier or a single agent its own
  model, context window, call limit or temperature, e.g.
  `TRADINGAGENTS_AGENT_CALLS={"Portfolio Manager": {"timeout": 1200}}`.
  The temperature is for a model that cannot run at the desk's 0:
  qwen3.5:122b loops in its thinking there and never answers, so its calls
  take one above it (`{"deep": {"temperature": 0.6}}`). An agent can also be
  given a machine of its own (`url`) and a longer wait before its first chunk
  (`idle_timeout`): the Portfolio Manager alone on the PGX's large model, say,
  since three managers there held the sweep to a third of its pace. On such a
  machine the whole-call limit runs from the first chunk, not from the wait in line.
- **A debater's turn has a length.** At temperature 0 a debater now and then
  repeats a passage until it has written 25,000 tokens; the turn then filled the
  Risk Manager's prompt, whose answer was cut off halfway through its JSON and
  the run closed. A debater's turn is held to `debate_max_tokens` (2,000; a
  sound one is about 350), and one that reaches it is asked for once more with
  the reason. Any typed answer that is cut off, by its own limit or by a full
  context window, is reported as that instead of as "Invalid json output".
  The second attempt at any typed answer is made at
  `contract_retry_temperature` (0.6): at 0 a turn that repeated itself tends
  to repeat itself again.
  `{"Neutral Analyst": {"max_tokens": 900}}` in `agent_calls` gives one agent
  a length of its own.
- **The Shadow Portfolio Manager.** With `TRADINGAGENTS_SHADOW_PORTFOLIO_MANAGER=true`
  every symbol's Portfolio Manager prompt is also put, word for word and at the
  same moment, to the deep tier's own model (`shadow.py`). Both decisions are
  written side by side in `<results>/shadow/<date>.jsonl`, with whether they
  agree on the rating and on the side. The desk acts on the Portfolio Manager's
  alone: the shadow's answer is never traded and never reaches another agent,
  and a shadow call that fails costs the run nothing. It is how a Portfolio
  Manager on a larger model is compared with the one it replaced.
- **PAIR.** On a machine that runs PAIR the endpoint must be its own loopback
  proxy, and the client refuses anything else. Each call's usage record is
  given the node that served it, read from the router's history a few seconds
  after the call (`tradingagents usage` and the positions page total by node).

- **Errors reach you.** Every call that got no answer (a timeout, the server
  unreachable), every answer that failed its contract and every ticker run
  that failed is one line in `errors/<date>.jsonl` under the results folder.
  The daily report has a **Model errors** section with the counts by kind and
  agent and the tickers that failed; `tradingagents usage` prints the same for
  a day. When the model has given no answer for
  `TRADINGAGENTS_MODEL_OUTAGE_MINUTES` (15) the worker sends one email, and one
  more when it answers again. A ticker whose run failed goes back in the
  sweep's queue, once per cycle.

## Typed contracts

Every agent answers to a Pydantic schema (`tradingagents/agents/schemas.py`),
and every answer carries the same envelope: a **confidence** from 0 to 1 and
the **evidence** that decided it, which the model states, plus the **model**
that answered, the **seconds** it took and the tokens, which the code stamps.
The answers are kept in the run's state as `verdicts`, one per agent, with a
common shape (call, thesis, confidence, evidence, model, latency); the feedback
store reads the calls from there, not from the prose, and writes them all to
its `agent_verdicts` table. The markdown each agent renders is for people and
for the next agent's prompt.

- The **deciders** (Research Manager, Trader, Risk Manager, Portfolio Manager)
  and the **debaters** (Bull, Bear, and the three risk analysts) answer in
  their schema directly. A debater's call is its stance.
- Each **analyst** writes its report with its tools as before, then states a
  verdict on it (Bullish / Neutral / Bearish) in one more short call. Switch
  that off with `TRADINGAGENTS_ANALYST_VERDICTS=false`.
- The calls made **outside a run** carry the same envelope and are kept in the
  store's `desk_verdicts` table, one row per call: the **Watcher's** news
  judgements (call: materiality and direction) and replacement picks (call: the
  ticker, or NONE), and the **daily and weekly reviews**. Each row also holds
  the answer's own fields, what the desk did with it (`exit 40`, `open short
  NOW 42`, `none`) and what it was asked about (the headlines, the candidates),
  so a call can later be set against what the price did. A failed answer is
  kept too, with its error.

An answer that does not validate is asked for once more with the error quoted
back. If the second fails too, the run is **closed**: nobody after that agent is
asked, the Portfolio Manager's decision names the agent that failed, and the
ticker is rated `REVIEW`, which is never traded. An analyst's verdict is the
one exception: its report stands and the run goes on. A model that cannot be
reached is not a failed answer; that error is raised so the run can be retried.
`TRADINGAGENTS_CONTRACT_FALLBACK=free_text` restores the old behaviour (prose,
read back with regexes) for a provider without structured output.

## The feedback loop

Every finished run writes a row to `decisions`: the Portfolio Manager's rating,
position size and risk level, the Risk Manager's stance, ceiling and stop, the
Trader's action, entry and stop, and the Research Manager's recommendation.
Once the holding window has traded (5 trading days by default), the next run
settles it: `outcomes` gets entry and exit prices, raw return, alpha against
SPY, drawdown, whether the stop was hit, and a verdict; `agent_scores` gets one
row per agent saying whether its call was right.

The rules are plain and live in `tradingagents/feedback/scoring.py`: a Buy wins
when the price rises, a Sell when it falls, a Hold is right within a 2% band,
and a risk stance is right when the outcome justified it (Aggressive on a clear
win, Conservative on a loss or a stop hit, Neutral otherwise).

The track record, hit rate and mean return per agent and per call plus the
ticker's own settled history with its lessons, is injected into the Risk Manager
and Portfolio Manager prompts, point-in-time filtered so a backtest only sees
what was known by its date.

```bash
tradingagents scorecard --ticker NVDA
```

The store is a SQLAlchemy URL (`TRADINGAGENTS_FEEDBACK_DB_URL`): SQLite under
`~/.tradingagents/memory/feedback.db` by default, or Postgres
(`postgresql+psycopg://user:pass@host/db`; the driver is installed with the
app). On Colossus it is the `edinburgh` database, set in `~/edinburgh/.env`;
the tables are created on first use. `tradingagents feedback-copy` moves an
existing SQLite store into a new, empty database once, ids included, in one
transaction: a copy that fails leaves the destination empty. The
markdown memory log still writes the per-decision reflections; the store keeps
each lesson with its outcome.

## Sizing and the daily worker

`tradingagents size <run IDs> --date YYYY-MM-DD` turns a list run's calls into
a long/short book in whole shares (`--equity`, `--gross`, `--cap`), weighted by
each call's Risk Manager ceiling, and prices a SPY call hedge for a net-short
book: the weekly at-the-money call unless the monthly costs less than
`hedge_monthly_ratio` (2.1) times it. The hedge goes into the book CSV as a
row of its own; `--record-hedge` records calls bought by hand in the hedge
ledger, so later runs do not hedge again until they expire.

`tradingagents worker` is the always-on desk. Its sweep runs around the clock
(`sweep.py`): the held positions first, then the watchlist (`daily_watchlist`,
`~/.tradingagents/watchlists/sp500.txt`, seeded from the repo's copy and refreshed from
Wikipedia when a month old) with the names likeliest to make the book first (`promise.py`: by each
name's last three calls' expected moves and its mean daily range; `sweep_by_promise` false puts
the least recently analysed first), by a pool of processes that each
take `sweep_round_size` tickers and, the moment they are done, the next: `daily_parts` (five)
processes outside market hours and `daily_parts_market_hours` (two) during them, when the
smaller pool leaves the Watcher's calls a short queue; the sweep's processes also run at a
lower CPU priority than the worker. There are more processes than PAIR nodes on purpose: with
one a node, PAIR's own record showed its nodes idle a third of the night. A run still at work
after `sweep_run_timeout_minutes` (two hours; a run takes about half of one) is ended and its
undecided tickers queued once more, so a hung process cannot hold up the cycle. A run that exits
with an error before deciding anything (the feedback database out of reach) is not counted as
analysed: its tickers return to the front of the queue and the sweep starts no run for
`sweep_failure_pause_minutes` (five, doubling up to thirty while runs keep failing). A cycle that
ends is not begun again on the same close: the sweep waits for the next close, on a weeknight,
over a weekend or through a session, since the bars it reads end at that close and the book
would be built from whichever answer came last. Each analyst is
handed its data in one message and writes its report in one model call (`analyst_briefing`,
`agents/analysts/briefing.py`), where it used to ask for it a tool call at a time; the
market-wide news and the macro series, the same for every ticker, are fetched once a day. The
S&P 500 index, the ten-year Treasury yield and WTI crude, each to the close of the run's date
(`vendors/market_series.py`: Yahoo's daily `^GSPC`, `^TNX` and `CL=F`, the front-month future;
FRED's `SP500`, `DGS10` and `DCOILWTICO`, which run a day to several behind, only when that does
not answer), go to both the News Analyst and the Market Analyst, who reads the stock's chart
against them.
PAIR has no setting for a node's speed and
assigns a call as it arrives, so the fastest machine, a desktop, stood idle while the others
queued. The direct lane (`lane.py`) sends it calls straight, but only while nobody is at it: a
gateway on the desktop (`tradingagents lane`, `scripts/lane/edinburgh-lane.service`) passes
calls to its own Ollama once it has seen no key or mouse for ten minutes or its screen is
locked, and answers 503 otherwise; the worker (`TRADINGAGENTS_OLLAMA_LANE_URL`) sends a call
down the lane when a place is free and the gateway is open, and through PAIR as ever when
not. A call in flight when its owner returns finishes; nothing new is taken. A model the
desktop does not have (an agent with a model of its own) is refused there once and goes
through PAIR; the lane stays open to the rest.
A tier can also have a machine of its own, outside the cluster: an Ollama tier whose endpoint
(`TRADINGAGENTS_DEEP_THINK_BACKEND_URL`) is on another host is called there directly, never
through PAIR or the lane, and the usage log names the host. That is how the three managers
(and the daily and weekly reports, which use the deep tier) can run a large model on a
machine too slow for the analysts' many calls.
When the session closes the cycle restarts on the holdings against the new
close. At `daily_book_time` (9 AM ET) on a day the market opens it builds the book. Size the book from every decision under
`decision_max_age_days` old and write a bench of the `bench_size` best-scored calls after it, long or short together
(a call whose close is already through the desk's own stop is not taken: the 2% default is for a call with no stop, not one whose stop has been hit;
the score, in `ranking.py`, is reward to risk × conviction × stance × freshness × balance,
recomputed at live prices wherever a waiting call is chosen: the bench, the opening placement
when the gross target has room for only some, and the Watcher's replacement), and price the SPY call hedge for a net-short book into the same
CSV (`daily_hedge`; a hedge that cannot be priced leaves the book unhedged, and
the email says so); the job times itself, each part and the whole, into a timing file
beside the book and the morning email. No order the desk chooses to make goes out before `worker_trade_from` (10:30 ET, when the opening
spreads have narrowed; empty trades from the open), for the desk and the mirror account alike, and the Watcher's
full passes start then too. Its stops do not wait: from the open the stop guard runs every pass and the stops are
left at Alpaca, and the mirror follows a position they close; the shorts held against a market swinging up are closed from the open too. At that time it first closes any holding whose newest decision no longer backs its side, then
places the book's orders within the gross target, counting what is still held (`worker_place_book`),
leaving out a name the desk's newest decision no longer backs, or whose live price is by then through its stop,
nearer to it than `entry_min_stop_pct` (2%), within the minimum move of its target, or already run more than
`entry_max_run_pct` (5%) its own way from the close it was sized on, and counting its shares at the live price.
No stock under `min_price` ($5) is traded, long or short: it is not sized into the book or the bench, and not opened,
taken as a replacement or added to at a live price under it; a position held that falls under it keeps its stop.
The placement then
buys the hedge's calls unless the ledger shows calls still held or the book as placed (not as planned)
no longer calls for them, and records the ones it buys in the ledger. A hedge held is reviewed on every pass
(`hedge_review`): sold once the book is no longer exposed the way it covers, rolled to the money when its value
is up `hedge_review_pct` (25%) on its cost, kept when down that much while the book still needs it, and a
monthly rolled with `hedge_roll_sessions` (5) sessions or fewer left. Then
the Watcher runs over the account's equity positions until the close, with
four guards on every pass. The stop guard and the target guard close a
position through its stop (the Risk Manager's or the Trader's as the desk gave it, or the 2% default
from entry when it gave none) or its target, no model asked; a decision that has turned to the
other side does not speak for the position, whose default stop stands until the
review closes it. The stop is also left at Alpaca, as a day stop order for the
whole position (`worker_broker_stops`), so it acts between passes and while the
worker is down: after every guard the Watcher brings those orders in line with
the account, placing one for a new position, replacing it after a trim, an add
or a new decision, cancelling one whose position has gone, and recording one
Alpaca filled as the exit it was. They are placed on the first pass after the open
and lapse at the close; the target
stays with the Watcher alone. Each guard's orders go out as soon as it has spoken, and an
exit or a trim never sells or covers more than the account holds at that
moment. The news guard reads what was
published since the last pass and has the model judge it against the desk's
own case, the Portfolio Manager's thesis and the news the desk had read when it
decided: adverse, material news the case did not account for exits (high) or
halves (medium) the position; favorable, material, unaccounted-for news adds a
quarter, up to `worker_position_cap_pct`. The replacement guard sees a book
position that has closed (by the broker's own account read at that moment, not the pass's earlier picture of it) and asks the model to pick its replacement from the
bench, among the candidates that still clear the rules at live prices, and
opens it with the freed capital. Over all of this stands the market guard
(`market_guard`), which is arithmetic on SPY and asks no model: with SPY
`market_guard_day_pct` (1.5%) from its last close, or `market_guard_period_pct`
(3%) from its close `market_guard_days` (5) sessions back, the market is
running, and nothing new is opened against it, from the book or the bench: no
long while it falls, no short while it rises. A position held keeps its own
stop until the market swings: with SPY `market_swing_day_pct` (2%) from its
last close, or `market_swing_period_pct` (4%) from its close five sessions
back, the Watcher closes every short held against a swing up, at a profit or
a loss (a swing down closes nothing, the longs keeping their own stops, unless
`market_swing_closes_longs` is set), and a slot the bench cannot fill from the other side stays empty until
the next book. A falling market is also when a net-long book is hedged, with
SPY puts priced into the book as the calls of a net-short one are. A day past
its limit against a week past its own (a bounce in a sell-off) holds nothing
back, and neither does a SPY that cannot be read. SPY is silent from Friday's close to Monday's
pre-market, so while the market is shut the worker also reads the E-mini S&P 500 future
(`futures.py`, `futures_symbol`, every `futures_look_minutes`): its move since the cash close is
put on SPY's last close and judged by the same limits. That is a reading and no more: it is on the
status page and in `/api/status`, in the morning's book email, and emailed when what it implies
changes (a market that has begun to run or to swing overnight, or stopped); the desk still acts
on SPY, from the open. The desk does not trade futures. The ten-year Treasury yield (`^TNX`) and
oil (`CL=F`, the front-month WTI future, the nearest live price to spot) are read with it and
shown beside it, judged by nothing. All three are background. The quotes are Yahoo's public,
delayed chart; `futures_watch` off stops the look. A close or trim first cancels the symbol's
waiting orders. It trades a paper account only,
unless `worker_allow_live` is on; `--dry-run` sends nothing, `--once` makes one
pass. Alerts go by email when `TRADINGAGENTS_SMTP_USER` and
`TRADINGAGENTS_SMTP_PASSWORD` are set (for Gmail, an app password).

It is deployed to Colossus as an always-on container, the same way as Dublin:
`./deploy.sh` builds the image, pushes it to Docker Hub and, over SSH, pulls
and restarts `edinburgh-worker` on Colossus with `--env-file ~/edinburgh/.env`,
host networking (PAIR answers only on each machine's own loopback) and
`~/edinburgh/data` mounted as the worker's data folder. It refuses to deploy
uncommitted work. Builds are numbered as Dublin's are, `1.YYYY.MM.DD.HH` (major 1 =
Edinburgh, then the build's date and hour on the builder's clock), stamped into the image
and used as its tag, so `docker ps` on Colossus names the running build; a checkout reports
`1.dev` plus its git sha (`tradingagents/build.py`). The page's footer and `/health` show it. Provision the env once with
`scp .env heinrich@192.168.0.98:edinburgh/.env`, with `OLLAMA_BASE_URL` set to
PAIR's proxy on Colossus (`http://127.0.0.1:11434`).

`tradingagents web --port 8010` serves the positions page: every open position
in the Alpaca account with the desk's rating, stop (the Risk Manager's, the
Trader's, or the 2% default), target and distance to each, a link per ticker
to what every agent decided, and the day's sized book. The worker records the
account on every pass to `positions/<date>.json`, so `/days` lists each day
and `/day/<date>` shows the positions held that day, frozen with the decision
that stood for each; `tradingagents snapshot` records a day by hand. Decisions are read
from the results directory, so `scripts/publish_runs.sh` copies the dev box's
run states and books to Colossus after a list run. `deploy.sh` runs it there
as `edinburgh-web` on port 8010, read-only on the worker's data folder:
http://192.168.0.98:8010/. Colossus runs firewalld and a host-networked
container gets no port opened for it, so once, with sudo on Colossus:
`sudo firewall-cmd --permanent --add-port=8010/tcp && sudo firewall-cmd --reload`.

To run it on this machine instead, `docker compose --profile worker up -d worker`
does the same from the compose file; set `TRADINGAGENTS_DATA_DIR` in `.env` to
the full path of `~/.tradingagents` (Compose does not expand `~`) so the container
shares its state, logs and hedge record with runs on the host.

## The dev box as a PAIR node

PAIR spreads the model calls over every node that is up, and this box
(InfinitiDev, the RTX 5090) takes about half of them when it is. The 3 AM
analysis runs on Colossus, so for it to use this box the box must be awake,
with PAIR running, at 3 AM ET. PAIR here is the desktop app (`/opt/PAIR/nvpair`),
which survives suspend and rejoins the mesh within seconds of a resume, but it
starts only with the desktop session and the box is usually suspended by hand
at night. `scripts/pair-node/install.sh` fixes both: it puts a PAIR entry in
`~/.config/autostart`, and installs `edinburgh-wake.timer`, a system timer with
`WakeSystem` that wakes the box from suspend at 02:50 ET on weekdays (sudo
once). GNOME's idle suspend on AC is off on this box, so after the wake it stays
up until suspended again; a market holiday just means a wake for nothing. A
reboot still needs a login before PAIR is up.

## The P and B range model

`tradingagents pb-range NVDA` reads the 15-minute chart the way Patrick Nill
does (the Robbins World Cup trader; the model is condensed in Trading Notes'
[video](https://www.youtube.com/watch?v=kJyooWDFXyk)). It is arithmetic on
bars, no model, and lives in `tradingagents/pb_range/`:

- **Zones.** A **P** is a strong move up followed by a range, a **B** a strong
  move down followed by one. A range is valid after **three touches** of its
  edges and at least half a session of bars. The impulse is a move of 3 ATRs
  within 16 bars that gives back little; the range is the box of the bars
  after it, at most 35% of the impulse tall; a close outside ends it. Nill does
  not share his drawing rules, so these are the module's own, all in `Params`.
- **Three trades.** The *range trade*, a limit at one edge of a big range for
  the other, in and out, not opened when the range completes in the evening.
  The *breakout with confirmation*: a close outside, a pullback to the edge, a
  close beyond the breakout bar; best on small ranges after a big move. The
  *fake breakout*: a close outside and the next bar back inside, bought at the
  edge with the stop just beyond the fake low, held past the top of the range.
  By default only in the direction of the impulse (a long on a P, a short on a
  B), Nill's favourite; `fake_breakout_against_impulse` turns the other on.
- **Stop first, then size.** The stop leans on structure and is never widened.
  The size is what risks `risk_pct` of equity to it, in lots of three so the
  partials come out even, and never more than the account. Targets run from
  fair value to fair value: the next range's edge, the origin of the move, or
  the impulse projected one to one at a new high. Under 3R to the final
  target, no trade. After three losses in a row the day is over.
- **The big picture.** The 4-hour bias (blocks of 16 bars) and the week's
  volume-profile value area; a range on the value area high or low is noted
  as the stronger setup.

The command prints the zones, the setups of the last session with entry, stop,
targets, R:R and units, and with `--backtest` trades every setup in the window
by the rules (limits, stops first, a third off at each target, break-even
after the first, the stop trailed under each new range, range trades closed
with the session) and reports the R multiples. Intraday bars come from Alpaca;
the free IEX feed carries little volume, so the value area is only as good as
the feed.

**What four months of the S&P 100 said.** The defaults were checked on
15-minute bars of the 102 names in `watchlists/sp100.txt` from July to October
2026, split at 1 September, one parameter at a time and then in combination
(fills at the limit, no costs). Two changes held in every period and
combination and are now the defaults: a range cap of 35% of the impulse
instead of 50%, and fake breakouts with the impulse only. Two defects the
sweep exposed were fixed: a range order filled in the last hour and held
overnight was the worst trade of every run, so range orders no longer fill in
the evening and a range trade still open at the last bar is closed there.
With those defaults the sweep made +56R on July–August and −5R on
September–October over 314 trades, winning 20% of them; five trades supplied
all of the profit and without them it lost 45R. Read that as a method with a
small hit rate and rare ten-to-forty R winners whose edge, if any, this sample
cannot confirm, not as a system to size up. The breakout with confirmation
fired 27 times and lost; the range trade was flat; the against-impulse fake
breakout lost in every cut.

## Daily and weekly reports, and what they teach

After the close the worker writes the daily report (`reports/daily/<date>.md`; `tradingagents
report --date` by hand): equity and the day's realised and unrealised result, every transaction
with its cause and P/L and the position it belongs to (each position gets an ID such as `FDX-20261113-S` and its entry date when it is opened,
and every add, trim and exit carries both, so two positions in one ticker are told apart and a carried-over one from one opened today;
a position the worker has no opening order for reads `-unrecorded-`;
an entry also carries the date of the decision it was opened on, so the lists say how old the desk's call was at entry,
one day being the freshest, since a decision is dated by the close it analysed), the open positions against their stops and targets, the Watcher's
findings, the book, the sweep's coverage and the feedback scorecard, then the deep model's
review in the voice of the desk's reflections: what happened, what worked, what did not, up to
five lessons each addressed to one agent or to the desk's rules, and any rule changes the day
argues for (listed, never applied). On the week's last session the weekly report follows
(`reports/weekly/<week-ending>.md`; `--weekly`): the week by day, side and exit cause, the
agents' record, and the standing lessons the desk carries forward.

The lessons feed back (`lessons.py`, `memory/lessons.json`): each day's lessons are kept for
thirty days and the weekly review consolidates them with the standing ones into a short list
that holds until a later week rewrites it. Before every call the Research Manager, Trader, Risk
Manager and Portfolio Manager read the standing lessons addressed to them or to the desk plus
the last week's daily ones for them, and the Watcher reads its own in its news judgment and its
replacement choice. The page lists the reports and the lessons at `/reports`.

## The mirror account: Valya, the exact opposite of the desk

A second Alpaca paper account (`API_KEY_VALYA` / `API_SECRET_VALYA` in `.env`, the names
Dublin uses) holds every equity position of the main account the other way round, in the same
number of shares (`mirror.py`): where the desk is long she is short, and where it is short she
is long. Her stop is the desk's target and her target the desk's stop, which the geometry gives
for free, and she leaves a name the moment the desk does, for whatever reason it did. Nothing
is decided for her: after every Watcher pass, and after the book is placed, the
worker reads both accounts and sends the market orders that make her equity positions the
negation of the desk's. A name whose desk order has not filled waits for the next pass (the stop the desk keeps
waiting at Alpaca is not such an order, and holds nothing back); a name
that must change side is flattened first and opened the other way on the pass after; a name
Alpaca will not lend is noted and shown on her page as unmirrored. The SPY call hedge and
crypto are not mirrored.

`tradingagents mirror` syncs her by hand (`--dry-run` to see the orders, `--show` to compare the
books), which is how she is brought level the first time. Her page is `/mirror`: equity, cash and
her positions with her levels; no transaction list or report is kept for her, by design.
`TRADINGAGENTS_MIRROR_ENABLED=false` switches her off.

## What the models cost, how far the sweep is, and which node did the work

Every answered Ollama call is recorded (`usage.py`): the model, the agent that asked (the
LangGraph node, or the name a structured caller such as the Watcher or a reviewer gives), the
ticker and run under analysis, the tokens in and out and the seconds the server spent, one
JSON-lines file per day in `logs/usage/`. `tradingagents usage [--date]` totals a day by agent,
host and model and names the dearest tickers; a single run's `timing.json` carries its usage by
agent; the daily report has a "Model usage" section; the positions page shows the day's calls,
tokens and model hours.

The sweep keeps its finished runs in `sweep_state.json`, so the page's "Desk status" cards,
`/health` and `/api/status` say how far the cycle has come (analysed, in flight, queued), the
recent pace in wall-clock minutes per ticker, and when the cycle should end at that pace;
the worker logs the same after every run.

PAIR's proxy does not say which node served a call, but the router keeps that record itself:
`workloads-history.json` in its config folder (`~/.config/Nvidia Corporation/Personal AI
Router`), synced between the nodes. `tradingagents nodes [--hours 24]` tallies it by serving
node and model (`pair.py`); the page shows the same table when the folder is readable
(`TRADINGAGENTS_PAIR_DIR`; `deploy.sh` mounts it read-only into the web container on Colossus).

## LLM providers

`ollama` (local or LAN, no key), `anthropic`, `openai`, or any OpenAI-compatible
endpoint via `openai_compatible` with `TRADINGAGENTS_LLM_BACKEND_URL`. The quick
tier (analysts, researchers, debaters, trader) and the deep tier (the two
managers) can each run on their own provider.

## Tests

```bash
pytest -q
ruff check .
```

The suite runs offline; every vendor is mocked.

## Removed from the upstream project

Yahoo Finance, Alpha Vantage, Reddit, StockTwits and Polymarket vendors; the
Sentiment Analyst; Google, Azure, Bedrock, ChatGPT-plan, DeepSeek, Qwen, GLM,
MiniMax, OpenRouter, Mistral, Kimi, Groq, NVIDIA and xAI providers; translated
output; the start-up update check; the HTML report; remembered CLI selections.

> Research software. Not investment advice.
