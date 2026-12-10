import os

_TRADINGAGENTS_HOME = os.path.join(os.path.expanduser("~"), ".tradingagents")

# Single source of truth for env-var → config-key overrides. To expose
# a new config key for environment-based override, add a row here — no
# entry-point script changes required. Coercion is driven by the type
# of the existing default, so users can keep writing plain strings in
# their .env file.
_ENV_OVERRIDES = {
    "TRADINGAGENTS_LLM_PROVIDER":         "llm_provider",
    "TRADINGAGENTS_DEEP_THINK_LLM":       "deep_think_llm",
    "TRADINGAGENTS_QUICK_THINK_LLM":      "quick_think_llm",
    "TRADINGAGENTS_DEEP_THINK_PROVIDER":       "deep_think_provider",
    "TRADINGAGENTS_QUICK_THINK_PROVIDER":      "quick_think_provider",
    "TRADINGAGENTS_DEEP_THINK_BACKEND_URL":    "deep_think_backend_url",
    "TRADINGAGENTS_QUICK_THINK_BACKEND_URL":   "quick_think_backend_url",
    "TRADINGAGENTS_LLM_BACKEND_URL":      "backend_url",
    "TRADINGAGENTS_MAX_DEBATE_ROUNDS":    "max_debate_rounds",
    "TRADINGAGENTS_MAX_RISK_ROUNDS":      "max_risk_discuss_rounds",
    "TRADINGAGENTS_STOP_ON_RESEARCH_HOLD": "stop_on_research_hold",
    "TRADINGAGENTS_MAX_TOOL_ROUNDS":      "max_tool_rounds",
    "TRADINGAGENTS_MAX_TOOL_OUTPUT_CHARS": "max_tool_output_chars",
    "TRADINGAGENTS_MAX_TOOL_HISTORY_CHARS": "max_tool_history_chars",
    "TRADINGAGENTS_CHECKPOINT_ENABLED":   "checkpoint_enabled",
    "TRADINGAGENTS_BENCHMARK_TICKER":     "benchmark_ticker",
    "TRADINGAGENTS_ALPACA_FEED":          "alpaca_feed",
    "TRADINGAGENTS_ALPACA_PAPER":         "alpaca_paper",
    "TRADINGAGENTS_FEEDBACK_HOLD_BAND_PCT": "feedback_hold_band_pct",
    "TRADINGAGENTS_TEMPERATURE":          "temperature",
    "TRADINGAGENTS_LLM_MAX_RETRIES":      "llm_max_retries",
    "TRADINGAGENTS_MAX_TOKENS":           "max_tokens",
    "TRADINGAGENTS_DEBATE_MAX_TOKENS":    "debate_max_tokens",
    "TRADINGAGENTS_CONTRACT_RETRY_TEMPERATURE": "contract_retry_temperature",
    # Provider-specific reasoning/thinking knobs (None = each provider's own
    # default). Settable here for non-interactive runs; the CLI also offers an
    # interactive choice, which is skipped when the matching var is set.
    "TRADINGAGENTS_OPENAI_REASONING_EFFORT": "openai_reasoning_effort",
    "TRADINGAGENTS_ANTHROPIC_EFFORT":        "anthropic_effort",
    "TRADINGAGENTS_OLLAMA_NUM_CTX":          "ollama_num_ctx",
    "TRADINGAGENTS_OLLAMA_THINKING":         "ollama_thinking",
    "TRADINGAGENTS_OLLAMA_IDLE_TIMEOUT":     "ollama_idle_timeout",
    "TRADINGAGENTS_OLLAMA_CALL_TIMEOUT":     "ollama_call_timeout",
    "TRADINGAGENTS_OLLAMA_LANE_URL":         "ollama_lane_url",
    "TRADINGAGENTS_OLLAMA_LANE_SLOTS":       "ollama_lane_slots",
    "TRADINGAGENTS_AGENT_CALLS":             "agent_calls",
    "TRADINGAGENTS_MODEL_OUTAGE_MINUTES":    "model_outage_minutes",
    "TRADINGAGENTS_REPORT_STYLE":            "report_style",
    "TRADINGAGENTS_CONTRACT_FALLBACK":       "contract_fallback",
    "TRADINGAGENTS_ANALYST_VERDICTS":        "analyst_verdicts",
    "TRADINGAGENTS_ANALYST_BRIEFING":        "analyst_briefing",
    "TRADINGAGENTS_HEDGE_MONTHLY_RATIO":     "hedge_monthly_ratio",
    "TRADINGAGENTS_HEDGE_REVIEW":            "hedge_review",
    "TRADINGAGENTS_HEDGE_REVIEW_PCT":        "hedge_review_pct",
    "TRADINGAGENTS_HEDGE_ROLL_SESSIONS":     "hedge_roll_sessions",
    "TRADINGAGENTS_MIN_TARGET_PCT":          "min_target_pct",
    "TRADINGAGENTS_MIN_PRICE":               "min_price",
    "TRADINGAGENTS_MAX_POSITIONS":           "max_positions",
    "TRADINGAGENTS_DEFAULT_STOP_PCT":        "default_stop_pct",
    "TRADINGAGENTS_MAX_STOP_PCT":            "max_stop_pct",
    "TRADINGAGENTS_GROSS_PCT":               "gross_pct",
    "TRADINGAGENTS_POSITION_CAP_PCT":        "position_cap_pct",
    "TRADINGAGENTS_BENCH_SIZE":              "bench_size",
    "TRADINGAGENTS_DAILY_BOOK_TIME":         "daily_book_time",
    "TRADINGAGENTS_DAILY_PARTS_MARKET_HOURS": "daily_parts_market_hours",
    "TRADINGAGENTS_SWEEP_ROUND_SIZE":        "sweep_round_size",
    "TRADINGAGENTS_SWEEP_BY_PROMISE":        "sweep_by_promise",
    "TRADINGAGENTS_SWEEP_RUN_TIMEOUT_MINUTES": "sweep_run_timeout_minutes",
    "TRADINGAGENTS_SWEEP_FAILURE_PAUSE_MINUTES": "sweep_failure_pause_minutes",
    "TRADINGAGENTS_DECISION_MAX_AGE_DAYS":   "decision_max_age_days",
    "TRADINGAGENTS_DAILY_WATCHLIST":         "daily_watchlist",
    "TRADINGAGENTS_DAILY_PARTS":             "daily_parts",
    "TRADINGAGENTS_DAILY_HEDGE":             "daily_hedge",
    "TRADINGAGENTS_DAILY_ANALYSTS":          "daily_analysts",
    "TRADINGAGENTS_WORKER_PLACE_BOOK":       "worker_place_book",
    "TRADINGAGENTS_WORKER_TRADING_ENABLED":  "worker_trading_enabled",
    "TRADINGAGENTS_WORKER_TRADE_FROM":       "worker_trade_from",
    "TRADINGAGENTS_WORKER_ALLOW_LIVE":       "worker_allow_live",
    "TRADINGAGENTS_WORKER_BROKER_STOPS":     "worker_broker_stops",
    "TRADINGAGENTS_MARKET_GUARD":            "market_guard",
    "TRADINGAGENTS_MARKET_GUARD_DAY_PCT":    "market_guard_day_pct",
    "TRADINGAGENTS_MARKET_GUARD_DAYS":       "market_guard_days",
    "TRADINGAGENTS_MARKET_GUARD_PERIOD_PCT": "market_guard_period_pct",
    "TRADINGAGENTS_MARKET_INTRADAY":         "market_intraday",
    "TRADINGAGENTS_MARKET_TURN_STOP_PCT":    "market_turn_stop_pct",
    "TRADINGAGENTS_BANK_GAIN_PCT":           "bank_gain_pct",
    "TRADINGAGENTS_BANK_BEFORE_CLOSE_MINUTES": "bank_before_close_minutes",
    "TRADINGAGENTS_MARKET_SWING_DAY_PCT":    "market_swing_day_pct",
    "TRADINGAGENTS_MARKET_SWING_PERIOD_PCT": "market_swing_period_pct",
    "TRADINGAGENTS_MARKET_SWING_CLOSES_LONGS": "market_swing_closes_longs",
    "TRADINGAGENTS_EARNINGS_CALENDAR":       "earnings_calendar",
    "TRADINGAGENTS_EARNINGS_DAYS_AHEAD":     "earnings_days_ahead",
    "TRADINGAGENTS_BOOK_RISK":               "book_risk",
    "TRADINGAGENTS_FUTURES_WATCH":           "futures_watch",
    "TRADINGAGENTS_FUTURES_SYMBOL":          "futures_symbol",
    "TRADINGAGENTS_FUTURES_LOOK_MINUTES":    "futures_look_minutes",
    "TRADINGAGENTS_ENTRY_MIN_STOP_PCT":      "entry_min_stop_pct",
    "TRADINGAGENTS_ENTRY_MAX_RUN_PCT":       "entry_max_run_pct",
    "TRADINGAGENTS_WORKER_SYMBOLS":          "worker_symbols",
    "TRADINGAGENTS_WORKER_ALERT_EMAIL":      "worker_alert_email",
    "TRADINGAGENTS_MIRROR_ENABLED":          "mirror_enabled",
    "TRADINGAGENTS_SHADOW_PORTFOLIO_MANAGER": "shadow_portfolio_manager",
    "TRADINGAGENTS_MIRROR_NAME":             "mirror_name",
}


_BOOL_TRUE = ("true", "1", "yes", "on")
_BOOL_FALSE = ("false", "0", "no", "off")


def _coerce(value: str, reference):
    """Coerce env-var string to the type of the existing default value.

    Invalid values raise ``ValueError`` rather than silently falling back to a
    default — a misspelled boolean (e.g. ``treu``) or non-numeric int should fail
    loudly at startup, not quietly misconfigure an unattended run.
    """
    if isinstance(reference, bool):
        normalized = value.strip().lower()
        if normalized in _BOOL_TRUE:
            return True
        if normalized in _BOOL_FALSE:
            return False
        raise ValueError(
            f"expected a boolean ({'/'.join(_BOOL_TRUE + _BOOL_FALSE)}), got {value!r}"
        )
    if isinstance(reference, int) and not isinstance(reference, bool):
        return int(value)
    if isinstance(reference, float):
        return float(value)
    if isinstance(reference, dict):
        import json

        parsed = json.loads(value)
        if not isinstance(parsed, dict):
            raise ValueError(f"expected a JSON object, got {value!r}")
        return parsed
    return value


def _apply_env_overrides(config: dict) -> dict:
    """Apply TRADINGAGENTS_* env vars to the config dict in-place."""
    for env_var, key in _ENV_OVERRIDES.items():
        raw = os.environ.get(env_var)
        if raw is None or raw == "":
            continue
        try:
            config[key] = _coerce(raw, config.get(key))
        except ValueError as exc:
            raise ValueError(f"Invalid value for {env_var}: {exc}") from exc
    return config


def build_default_config() -> dict:
    """The built-in defaults with the TRADINGAGENTS_* environment folded in.

    Read when the package is imported, as DEFAULT_CONFIG; call it again to see
    the environment as it is now.
    """
    return _apply_env_overrides({
        "results_dir": os.getenv("TRADINGAGENTS_RESULTS_DIR") or os.path.join(_TRADINGAGENTS_HOME, "logs"),
        "data_cache_dir": os.getenv("TRADINGAGENTS_CACHE_DIR") or os.path.join(_TRADINGAGENTS_HOME, "cache"),
        "memory_log_path": os.getenv("TRADINGAGENTS_MEMORY_LOG_PATH") or os.path.join(_TRADINGAGENTS_HOME, "memory", "trading_memory.md"),
        # The SPY calls bought to hedge a book (by the worker at the open, or by
        # hand with tradingagents size --record-hedge), so a book that is already
        # hedged is not hedged again until they expire.
        "hedge_ledger_path": os.getenv("TRADINGAGENTS_HEDGE_LEDGER_PATH") or os.path.join(_TRADINGAGENTS_HOME, "memory", "hedges.json"),
        "worker_state_path": os.getenv("TRADINGAGENTS_WORKER_STATE_PATH") or os.path.join(_TRADINGAGENTS_HOME, "memory", "worker_state.json"),
        "sweep_state_path": os.getenv("TRADINGAGENTS_SWEEP_STATE_PATH") or os.path.join(_TRADINGAGENTS_HOME, "memory", "sweep_state.json"),
        # The last reading of the overnight futures (futures.py), for the status page.
        "futures_state_path": os.getenv("TRADINGAGENTS_FUTURES_STATE_PATH") or os.path.join(_TRADINGAGENTS_HOME, "memory", "futures.json"),
        # The earnings calendar (earnings.py): a week back and earnings_days_ahead ahead.
        "earnings_calendar_path": os.getenv("TRADINGAGENTS_EARNINGS_CALENDAR_PATH") or os.path.join(_TRADINGAGENTS_HOME, "memory", "earnings.json"),
        # The mirror account's ledger: the orders sent to keep it the exact opposite of
        # the main account (mirror.py), and the names it could not mirror.
        "mirror_state_path": os.getenv("TRADINGAGENTS_MIRROR_STATE_PATH") or os.path.join(_TRADINGAGENTS_HOME, "memory", "mirror_state.json"),
        # The lessons the daily and weekly reviews teach, read back by the deciding
        # agents and the Watcher before each call (see lessons.py).
        "lessons_path": os.getenv("TRADINGAGENTS_LESSONS_PATH") or os.path.join(_TRADINGAGENTS_HOME, "memory", "lessons.json"),
        # Every model call's tokens and seconds, one JSON-lines file per day (usage.py);
        # empty means <results_dir>/usage.
        "usage_dir": os.getenv("TRADINGAGENTS_USAGE_DIR") or "",
        # The log of model failures, one file per day; "" keeps it in results_dir/errors.
        "errors_dir": os.getenv("TRADINGAGENTS_ERRORS_DIR") or "",
        # NVIDIA PAIR's config folder, whose workload history says which node served
        # each call (pair.py); empty means the router's default folder for this user.
        "pair_dir": os.getenv("TRADINGAGENTS_PAIR_DIR") or "",
        # Optional cap on the number of resolved memory log entries. When set,
        # the oldest resolved entries are pruned once this limit is exceeded.
        # Pending entries are never pruned. None disables rotation entirely.
        "memory_log_max_entries": None,
        # The feedback loop's database: decisions, settled outcomes and per-agent
        # scores, shown back to the deciding agents as a track record. A SQLAlchemy
        # URL; SQLite by default, Postgres when it lands
        # (postgresql+psycopg://user:pass@host/db). Empty disables the store.
        "feedback_db_url": os.getenv("TRADINGAGENTS_FEEDBACK_DB_URL") or "sqlite:///" + os.path.join(_TRADINGAGENTS_HOME, "memory", "feedback.db"),
        # A Hold, or a Neutral stance, is right when the price stays within this
        # band (percent) over the holding window; an Aggressive stance needs a
        # move beyond it.
        "feedback_hold_band_pct": 2.0,
        # How many settled decisions the track record summarises.
        "feedback_context_decisions": 30,
        # LLM settings
        "llm_provider": "openai",
        "deep_think_llm": "gpt-6-sol",
        "quick_think_llm": "gpt-6-luna",
        # When None, each provider's client falls back to its own default endpoint
        # (api.openai.com for OpenAI, generativelanguage.googleapis.com for Gemini, ...).
        # The CLI overrides this per provider when the user picks one. Keeping a
        # provider-specific URL here would leak (e.g. OpenAI's /v1 was previously
        # being forwarded to Gemini, producing malformed request URLs).
        "backend_url": None,
        # A tier may name its own provider and endpoint (#1440): the quick tier serves
        # the analysts, researchers, debaters and trader, the deep tier the managers.
        # None means the tier uses llm_provider and backend_url. An Ollama tier's own
        # endpoint on another host is a machine called directly, outside PAIR and never
        # down the lane: the managers' large model on the PGX, say
        # (deep_think_llm "qwen3.5:122b", deep_think_backend_url "http://192.168.0.95:11434").
        "quick_think_provider": None,
        "deep_think_provider": None,
        "quick_think_backend_url": None,
        "deep_think_backend_url": None,
        # Provider-specific thinking configuration
        "openai_reasoning_effort": None,    # "medium", "high", "low"
        "anthropic_effort": None,           # "high", "medium", "low"
        # Context window asked of an Ollama server per request. The server's own
        # default (often 4,096) truncates the prompt once tool results arrive,
        # which drops the user message and fails the call; the analysts need
        # tens of thousands of tokens. Lower it if the model does not fit.
        "ollama_num_ctx": 32768,
        # Whether an Ollama model that can think (qwen3.x) does so: on or off, no
        # levels. On, as the user chose on 2026-11-09: on qwen3.8:27b a call takes
        # about 27 s instead of 3-6 s and writes ~1,500 tokens instead of ~90, and
        # the reasoning checks the debaters' figures against the reports (it caught
        # a misquoted RSI that the fast mode passed over). It applies to every agent.
        "ollama_thinking": True,
        # Time limits on every Ollama call, in seconds. Calls are streamed, so
        # the idle limit is the longest silence allowed between chunks, and the
        # silence before the first chunk is the wait in PAIR's queue: it has to
        # cover a busy sweep. The call limit is for the whole call. Past either,
        # the call is dropped and fails closed (no answer is never an answer).
        # Set from 2.2 days of PAIR's history on 2026-11-11 (10,000 calls): the
        # longest queue wait was 585 s (99% under 170 s) and the longest call
        # 841 s (99% under 315 s), so these cut off nothing that was healthy.
        "ollama_idle_timeout": 600.0,
        "ollama_call_timeout": 900.0,
        # The direct lane (see lane.py): the gateway on the fastest machine, e.g.
        # http://192.168.0.62:11436. A call goes down it when a place is free and
        # the gateway says the machine is not in use; otherwise through PAIR as
        # ever. None: no lane. ollama_lane_slots is how many calls it carries at
        # once (the machine's Ollama answers one at a time unless told otherwise).
        "ollama_lane_url": None,
        "ollama_lane_slots": 1,
        # Per-tier and per-agent call settings on top of the above: a model, a
        # context window, a call limit or a temperature of its own, by tier
        # ("quick", "deep") or by agent name as the graph names it, the agent
        # winning. For example
        # {"deep": {"timeout": 1200}, "Portfolio Manager": {"model": "qwen3.5:122b", "num_ctx": 65536}}.
        # The temperature is there for qwen3.5:122b: at the run's 0 it loops in
        # its thinking on some prompts and never answers (7 manager calls in 16
        # on 2026-11-24, each cut off after 20 minutes; none in 11 at its own
        # default), so its calls need one above 0, e.g. {"deep": {"temperature": 0.6}}.
        # An agent can also have a machine of its own ("url"), called directly as
        # a tier's own endpoint is, and a longer silence allowed before its first
        # chunk ("idle_timeout"), for a machine whose calls wait in line: three
        # managers on the PGX held the sweep to a third of its pace, one does not.
        # {"Portfolio Manager": {"url": "http://192.168.0.95:11434", "model": "qwen3.5:122b",
        #                        "num_ctx": 65536, "temperature": 0.6, "idle_timeout": 1800}}
        # An agent can have its thinking off ("thinking": false) while the desk's
        # stays on (ollama_thinking), or the other way round: the debaters write
        # a third of a symbol's tokens, most of it reasoning, e.g.
        # {"Bull Researcher": {"thinking": false}, "Bear Researcher": {"thinking": false}}.
        # From the environment, TRADINGAGENTS_AGENT_CALLS takes the same as JSON.
        "agent_calls": {},
        # The most a debater's turn may run to, in tokens (the Bull and Bear
        # Researchers and the three risk analysts; Ollama only). A turn is about
        # 350 tokens and the longest sound one in a week was 1,107. At
        # temperature 0 one of them, the Neutral Analyst most often, now and
        # then repeats a passage until it has written 25,000: that turn then
        # fills the Risk Manager's prompt, whose own answer is cut off halfway
        # through its JSON and the run is closed (all 45 "Invalid json output"
        # failures of 2026-12-01 to 12-07 were this). Past the limit the turn is
        # asked for once more, with the reason. An agent's own "max_tokens" in
        # agent_calls wins; a debater with its thinking on needs one, since the
        # reasoning counts. 0 or None: no limit.
        "debate_max_tokens": 2000,
        # The temperature of an agent's second attempt, when its first answer
        # did not meet its contract (Ollama only). At the desk's 0 a turn that
        # repeated itself tends to do so again when asked again: two of nine
        # did on 2026-12-07 and their runs were closed. First answers stay at
        # the desk's temperature. 0: the second attempt is as cold as the first.
        "contract_retry_temperature": 0.6,
        # The Shadow Portfolio Manager (see shadow.py): every symbol's Portfolio
        # Manager prompt is also put to the deep tier's own model, at the same
        # moment, and both decisions are written side by side in
        # <results_dir>/shadow/<date>.jsonl. The desk acts on the Portfolio
        # Manager's alone. It is how a Portfolio Manager on a model of its own
        # (agent_calls) is compared with the one it replaced; "Shadow Portfolio
        # Manager" in agent_calls gives the shadow settings of its own. One more
        # deep-tier call a symbol. "" keeps the record in results_dir/shadow.
        "shadow_portfolio_manager": False,
        "shadow_dir": os.getenv("TRADINGAGENTS_SHADOW_DIR") or "",
        # Minutes without an answer from the model (at least two calls, none
        # answered since) before the worker emails that it is down. One more
        # email says when it is back.
        "model_outage_minutes": 15,
        # Sampling temperature, forwarded to every provider when set. None leaves
        # each provider at its own default. Lower values reduce run-to-run
        # variation on models that honor it; reasoning models largely ignore it
        # and no setting makes LLM output bit-identical across runs (see README).
        "temperature": None,
        # SDK retry budget forwarded to every provider chat client. None leaves each
        # provider/SDK at its own default (usually 2). Raise it to ride out bursty
        # 429 throttling on rate-limited deployments instead of aborting a run (#1091).
        "llm_max_retries": None,
        # Cap on output tokens forwarded to every provider chat client. None leaves
        # each provider at its own default. Set it to bound a model that emits
        # unbounded reasoning/output and hangs or trips a gateway idle timeout
        # (e.g. some deepseek-v4-flash deployments, #1204).
        "max_tokens": None,
        # Checkpoint/resume: when True, LangGraph saves state after each node
        # so a crashed run can resume from the last successful step.
        "checkpoint_enabled": False,
        # How long the agents write: "concise" gives each report, debate turn and
        # decision a length to keep to; "detailed" leaves it to the model, as the
        # prompts did before. Later agents read every earlier report, so concise
        # output is also shorter input and a faster run.
        "report_style": "concise",
        # What an agent does when its answer does not meet its typed contract
        # after one corrected retry. "fail" closes the run: the agent's verdict
        # is marked failed, no later agent is asked, and the ticker is rated
        # REVIEW, never traded on prose nobody could check. "free_text" is the
        # old behaviour, for a provider without structured output: the agent
        # answers in prose and its call is read back from the text.
        "contract_fallback": "fail",
        # Whether each analyst states a typed verdict (Bullish / Neutral /
        # Bearish, confidence, evidence) after its report, so its calls can be
        # scored against outcomes. One more quick-model call per analyst.
        "analyst_verdicts": True,
        # Whether each analyst is handed its data in one message (see
        # agents/analysts/briefing.py) and writes its report in one call, instead
        # of asking for the data a tool call at a time: about four model calls a
        # ticker became one for the Market Analyst, three for the others. Off,
        # the analysts call their tools as before.
        "analyst_briefing": True,
        # Debate and discussion settings
        "max_debate_rounds": 1,
        "max_risk_discuss_rounds": 1,
        # A Research Manager's Hold ends the analysis: the Trader, the risk
        # debate, the Risk Manager and the Portfolio Manager are not asked and
        # the decision is a Hold. In November 2026 the Portfolio Manager made a
        # tradable call of 30 such Holds in 612, at four tenths of a run's time
        # each. The sweep turns this off for a run with a held name in it,
        # where a Hold closes the position. False asks everyone, as before.
        "stop_on_research_hold": True,
        "max_recur_limit": 100,
        # Rounds of tool calls an analyst may make before it is asked for its report.
        "max_tool_rounds": 20,
        # Each tool result is cut at this many characters (about 4,000 tokens), and
        # an analyst whose tool results together pass the history budget (about
        # 40,000 tokens) is asked for its report: tool results are what fills a
        # model's context window, and a call past it fails.
        "max_tool_output_chars": 16_000,
        "max_tool_history_chars": 160_000,
        # News / data fetching parameters
        # Increase for longer lookback strategies or to broaden macro coverage;
        # decrease to reduce token usage in agent prompts.
        "news_article_limit": 20,             # max articles per ticker (ticker-news)
        "global_news_article_limit": 10,      # max articles for global/macro news
        "global_news_lookback_days": 7,       # macro news lookback window
        # Data vendor configuration
        # Category-level configuration (default for all tools in category).
        # The configured value is the exact vendor chain — requests are NOT silently
        # routed to vendors you didn't choose. For ordered fallback, list several,
        # e.g. "alpaca,other". "default" uses all available vendors.
        "data_vendors": {
            "core_stock_apis": "alpaca",        # Options: alpaca
            "technical_indicators": "alpaca",   # Options: alpaca
            "fundamental_data": "sec_edgar",    # Options: sec_edgar (statements as filed, US filers)
            "news_data": "alpaca",              # Options: alpaca
            "macro_data": "fred",               # Options: fred (needs FRED_API_KEY)
        },
        # Tool-level configuration (takes precedence over category-level)
        "tool_vendors": {
            # Example: "get_news": "alpaca",  # Override category default
        },
        # Alpaca: the equity data feed (sip needs a paid market-data plan; iex is
        # free) and whether the key pair is a paper-trading account's.
        "alpaca_feed": "sip",
        "alpaca_paper": True,
        # Trading days from the first close after the analysis date over which a
        # decision's outcome is measured, for reflection and for the backtest figures.
        "holding_period_days": 5,
        # A net-short book is hedged with the one-week at-the-money SPY call,
        # unless the one-month call costs less than this many times the weekly.
        "hedge_monthly_ratio": 2.1,
        # The Watcher's review of a hedge held (hedge.review, worker/hedges.py):
        # sold once the book is no longer exposed the way it covers; rolled to
        # the money when its value is up hedge_review_pct on its cost; kept when
        # down that much while the book still needs it; and a monthly rolled
        # with hedge_roll_sessions sessions or fewer left. 0 turns a reading off.
        "hedge_review": True,
        "hedge_review_pct": 25.0,
        "hedge_roll_sessions": 5,
        # A call is sized only when its target is more than this far from the close
        # in its own direction (a long's above, a short's below); 0 takes every call.
        "min_target_pct": 5.0,
        # No stock under this price is traded, long or short: not sized into the
        # book or the bench on its close, and not opened, taken as a replacement
        # or added to at a live price under it. A position already held that
        # falls under it is not sold for that; its stop still stands. The SPY
        # hedge is an option and is not a stock. 0 sets no minimum.
        "min_price": 5.0,
        # The book holds at most this many positions, long and short together:
        # of the calls that clear the floor, those with the largest expected move
        # are sized, whichever side they are on, and the morning placement opens
        # no name past this count of what is held. Neither side has a number of
        # its own. 0 sets no limit.
        "max_positions": 25,
        # When the Risk Manager and the Trader give no usable stop, the stop is this
        # far from the close against the position: below for a long, above for a short.
        "default_stop_pct": 2.0,
        # No stop stands further than this from the entry (the user's rule,
        # 2026-12-08): a stop the desk puts further off is held at this distance,
        # for a position held and for one about to be opened, and the Watcher's
        # opening scan records each stop it pulled in. 0 sets no limit.
        "max_stop_pct": 6.0,
        # The book's gross exposure (longs plus shorts) as % of equity, and the
        # most one name may be.
        "gross_pct": 75.0,
        "position_cap_pct": 10.0,
        # The bench: the next-best calls after the book, long or short together,
        # for the Watcher to replace a position that sells out during the day.
        "bench_size": 10,
        # The sweep runs around the clock (see sweep.py): the held positions first,
        # then the watchlist least recently analysed first, by a pool of
        # processes that each take sweep_round_size tickers at a time: daily_parts
        # processes outside market hours and daily_parts_market_hours during
        # them, when the smaller pool leaves the Watcher's calls a short queue.
        # There are more processes than PAIR nodes (three) on purpose: with one a
        # node the nodes stood idle 35% of the night and 66% of the session,
        # by PAIR's own record. The book is built at daily_book_time (ET) on a
        # day the market opens, from every decision under decision_max_age_days
        # old. The watchlist lives in the data folder, where the sweep can read
        # and refresh it; a missing file is seeded from the repo's copy.
        "daily_book_time": "09:00",
        "decision_max_age_days": 5,
        "daily_watchlist": os.path.join(_TRADINGAGENTS_HOME, "watchlists", "sp500.txt"),
        "daily_parts_market_hours": 2,
        "sweep_round_size": 2,
        # After the holdings the queue runs the names likeliest to make the book
        # first: by their own recent calls' expected moves and how much the
        # stock moves (see promise.py). A weeknight reaches about 360 of the
        # 503, and this chooses which. False puts the least recently analysed
        # first, as it was.
        "sweep_by_promise": True,
        # A run still at work after this many minutes is ended and its tickers
        # queued once more (a run takes about half an hour; 0 never ends one).
        "sweep_run_timeout_minutes": 120,
        # A run that exits with an error before deciding anything (the
        # feedback database out of reach) puts its tickers back and holds the
        # sweep this long, doubling up to half an hour while runs keep failing
        # (0 never holds it).
        "sweep_failure_pause_minutes": 5,
        "daily_parts": 5,
        "daily_analysts": "",               # "" runs every analyst; e.g. "market,news" for a faster sweep
        # Price the SPY call hedge for a net-short book after sizing, as `size`
        # does, and write it into the book for the worker to buy at the open.
        "daily_hedge": True,
        # Whether the worker places the day's book at the open (paper only
        # unless worker_allow_live). Off, it builds the book and watches only.
        # The mirror account (API_KEY_VALYA / API_SECRET_VALYA): every equity position of
        # the main account held the other way round, same size, followed after each pass.
        "mirror_enabled": True,
        "mirror_name": "Valya",
        "worker_place_book": True,
        # The daily worker (tradingagents worker). It trades by itself within these
        # limits: on a paper account unless worker_allow_live is turned on.
        "worker_trading_enabled": True,
        "worker_allow_live": False,
        "worker_interval_minutes": 5,
        # No order the desk chooses to make goes out before this time of day (ET,
        # "HH:MM"): not the book, not a review exit, not a target, not a replacement,
        # and not what the mirror account opens. The first minutes after the open
        # are the dearest of the day to trade in: the desk's first week paid 0.32% a
        # side in the first five and 0.07% after 10:30. A stop is not held for it: a
        # position through its stop is closed from the first minute, and the mirror
        # follows that close; nor is the side closed against a market swing.
        # "" trades everything from the open.
        "worker_trade_from": "10:30",
        # Every watched position's stop is also left at Alpaca as a day stop order,
        # so it acts between passes and when the worker is down (worker/protect.py).
        # Placed on the first pass after the open and lapsing at the close.
        "worker_broker_stops": True,
        # The earnings calendar (earnings.py): the next report of every name is told
        # to the agents, shown in the book and the bench, and said by the Watcher on
        # the day a held position goes into one. It bars nothing. False: no calendar.
        "earnings_calendar": True,
        "earnings_days_ahead": 21,
        # The book measured as one position before it is placed (book_risk.py): its
        # net market exposure by beta, its volatility, how its names move together
        # and which of them carry the risk. A reading, shown and logged; no rule.
        "book_risk": True,
        # The market guard (market_guard.py): SPY this far from its last close, or
        # this far from its close market_guard_days sessions back, is a market that
        # is running, and nothing new is opened against it: no long from the book
        # or the bench while it falls, no short while it rises. A falling market
        # is also when a net-long book is hedged with SPY puts. 0 turns a reading off.
        "market_guard": True,
        "market_guard_day_pct": 1.5,
        "market_guard_days": 5,
        "market_guard_period_pct": 3.0,
        # The session's own trend (the user's rule, 2026-12-08), read on SPY's
        # one-minute bars: the price and the fast average above a slow average that
        # is higher than it was market_intraday_slope minutes ago is an uptrend, and
        # the mirror a downtrend. While it trends, the trend and not the closes
        # decides what may be opened: no new short in an uptrend, no new long in a
        # downtrend. It closes nothing. False turns it off.
        "market_intraday": True,
        "market_intraday_fast": 10,
        "market_intraday_slow": 200,
        "market_intraday_slope": 30,
        # A turn of that trend against a position held (up against a short, down
        # against a long) pulls the position's stop in to this far from its price,
        # on the pass that first sees the turn. Never let out again. 0 turns it off.
        "market_turn_stop_pct": 1.0,
        # The gains banked before the close (worker/bank.py; the user's rule,
        # 2026-12-10): in the session's last bank_before_close_minutes the Watcher
        # closes every position up more than bank_gain_pct on its entry, long or
        # short, since no stop guards a gain overnight. From then on the desk
        # opens no new position: what is banked, stopped out or sold is not
        # replaced from the bench until tomorrow's book. 0 in either turns both off.
        "bank_gain_pct": 2.0,
        "bank_before_close_minutes": 30,
        # The market swing (worker/market.py): SPY this far from its last close, or
        # this far from its close market_guard_days sessions back, is a market that
        # has swung. A swing up has the Watcher close every short, at a profit or a
        # loss. A swing down closes the longs only when market_swing_closes_longs is
        # set: selling into one showed no edge over ten years of SPY, so by default
        # the longs keep their own stops. Larger than the guard's limits, so a market
        # that is merely running stops new positions before it closes old ones.
        # 0 turns a reading off.
        "market_swing_day_pct": 2.0,
        "market_swing_period_pct": 4.0,
        "market_swing_closes_longs": False,
        # The overnight futures (futures.py): while the market is shut the worker
        # reads the E-mini S&P 500 every futures_look_minutes, puts its move since
        # the cash close on SPY's last close, and judges that by the limits above.
        # A reading only: it is shown, said in the book email, and emailed when
        # what it implies changes; no order follows from it.
        "futures_watch": True,
        "futures_symbol": "ES=F",
        "futures_look_minutes": 15,
        # What a call must still clear at the live price when it is opened, from the
        # book or the bench, besides not being through its stop and having more
        # than min_target_pct left: its stop at least this far away (nearer, and
        # ordinary noise takes the position out), and the price not already run
        # more than this its own way from the close the call was sized on. 0 turns
        # a check off.
        "entry_min_stop_pct": 2.0,
        "entry_max_run_pct": 5.0,
        "worker_trim_fraction": 0.5,        # adverse, notable, unexpected news: sell this share of the position
        "worker_add_fraction": 0.25,        # favorable, urgent, unexpected news: add this share of it
        "worker_position_cap_pct": 10.0,    # an add never takes a position past this % of equity
        "worker_news_lookback_hours": 18,   # the first pass reads back this far, to the previous close
        "worker_symbols": None,             # comma-separated symbols to watch; None watches every equity position
        "worker_alert_email": None,         # None sends alerts to TRADINGAGENTS_SMTP_USER
        "worker_smtp_host": "smtp.gmail.com",
        "worker_smtp_port": 587,
        # Benchmark for alpha calculation in the reflection layer; None means SPY.
        "benchmark_ticker": None,
    })


DEFAULT_CONFIG = build_default_config()
