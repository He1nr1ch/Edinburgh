"""Shared pytest fixtures that prevent CI hangs when API keys are absent."""

import os
import socket

import pytest


def _blank_settings_overlay():
    """Blank every TRADINGAGENTS_* setting before the package is imported.

    The package loads .env on import and folds these variables into
    DEFAULT_CONFIG, so a contributor's own settings would become the defaults
    the suite asserts on. A blank value is still present, so load_dotenv leaves
    it alone, and the overlay reads it as unset. Tests of the overlay set their own.
    """
    from dotenv import dotenv_values, find_dotenv

    names = set(os.environ)
    for filename in (".env", ".env.enterprise"):
        names |= set(dotenv_values(find_dotenv(filename, usecwd=True)))
    for name in names:
        if name.startswith("TRADINGAGENTS_"):
            os.environ[name] = ""


_blank_settings_overlay()


def _own_file_locations():
    """Keep the suite's results, cache and memory log in a directory of its own.

    Set before the package is imported, whose defaults put them in the user's
    home: a test reading the user's cache would see what their runs fetched.
    """
    import tempfile

    home = tempfile.mkdtemp(prefix="tradingagents-tests-")
    os.environ["TRADINGAGENTS_RESULTS_DIR"] = os.path.join(home, "logs")
    os.environ["TRADINGAGENTS_CACHE_DIR"] = os.path.join(home, "cache")
    os.environ["TRADINGAGENTS_MEMORY_LOG_PATH"] = os.path.join(home, "memory", "trading_memory.md")
    # No PAIR for the suite, whatever this machine runs: the router's folder is a place that does not exist.
    os.environ["TRADINGAGENTS_PAIR_DIR"] = os.path.join(home, "no-pair")
    os.environ["TRADINGAGENTS_FEEDBACK_DB_URL"] = "sqlite:///" + os.path.join(home, "memory", "feedback.db")


_own_file_locations()


def _analysts_use_their_tools():
    """The suite's graph tests script the analysts' tool calls turn by turn, so they run with the
    briefing off (``analyst_briefing``); the briefing's own tests turn it on."""
    os.environ["TRADINGAGENTS_ANALYST_BRIEFING"] = "false"


_analysts_use_their_tools()


def _no_market_guard():
    """The suite's desks trade without the market guard, which would ask Alpaca
    for SPY on every placement and replacement; its own tests turn it on."""
    os.environ["TRADINGAGENTS_MARKET_GUARD"] = "false"


_no_market_guard()


def _no_calendar_or_book_risk():
    """Nor do they read the earnings calendar or measure the book, which ask
    Nasdaq and Alpaca; the tests of each turn it on with their own data."""
    os.environ["TRADINGAGENTS_EARNINGS_CALENDAR"] = "false"
    os.environ["TRADINGAGENTS_BOOK_RISK"] = "false"


_no_calendar_or_book_risk()


def _no_promise_ranking():
    """Nor do their sweeps rank the queue, which asks Alpaca for every name's bars; its own tests do."""
    os.environ["TRADINGAGENTS_SWEEP_BY_PROMISE"] = "false"


_no_promise_ranking()


def pytest_configure(config):
    for marker in ("unit", "integration", "smoke"):
        config.addinivalue_line("markers", f"{marker}: {marker}-level tests")


@pytest.fixture(autouse=True)
def _no_network(request, monkeypatch):
    """Tests do not reach the network; one that must is marked integration."""
    if request.node.get_closest_marker("integration"):
        return

    def refuse(*args, **kwargs):
        raise OSError(f"test tried to reach the network: {args[1:] or kwargs}")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: refuse(None, *a))


@pytest.fixture(autouse=True)
def _midday(monkeypatch):
    """Tests run as if at noon Eastern, inside the trading window (``worker_trade_from``),
    so none passes or fails by the hour it is run at. A test of the window gives its own time."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from tradingagents.worker import policy

    monkeypatch.setattr(policy, "_now", lambda: datetime(2026, 11, 16, 12, 0, tzinfo=ZoneInfo("America/New_York")))


@pytest.fixture(autouse=True)
def _at_a_terminal(monkeypatch):
    """Tests of the interactive steps run as if at a terminal; pytest's stdin is
    not one. A test of an unattended run sets isatty to False itself."""
    import sys

    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)


_API_KEY_ENV_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "ALPACA_API_KEY",
    "ALPACA_SECRET_KEY",
)


@pytest.fixture(autouse=True)
def _dummy_api_keys(monkeypatch):
    for env_var in _API_KEY_ENV_VARS:
        # `or` not a .get default: an env var present but empty (e.g. a key left
        # blank in a .env copied from .env.example) must still get the placeholder.
        monkeypatch.setenv(env_var, os.environ.get(env_var) or "placeholder")


@pytest.fixture(autouse=True)
def _isolate_config():
    """Reset the global dataflows config before and after each test.

    ``set_config`` merges (it never clears keys absent from the override), so a
    test that sets e.g. ``tool_vendors`` would otherwise leak into later tests
    and make routing behavior order-dependent. Replace the global outright so
    every test starts from a clean DEFAULT_CONFIG.
    """
    import copy

    import tradingagents.dataflows.config as config_module
    import tradingagents.default_config as default_config

    config_module._config = copy.deepcopy(default_config.DEFAULT_CONFIG)
    yield
    config_module._config = copy.deepcopy(default_config.DEFAULT_CONFIG)


@pytest.fixture
def free_text_contract(monkeypatch):
    """Run under the free-text opt-out, for tests whose fake model only speaks prose.

    The default closes a run whose agent gives no typed answer; these tests
    are about prompts and the prose readers, not the contract.
    """
    import tradingagents.dataflows.config as dataflows_config
    import tradingagents.default_config as default_config

    dataflows_config.initialize_config()
    for config in (default_config.DEFAULT_CONFIG, dataflows_config._config):
        monkeypatch.setitem(config, "contract_fallback", "free_text")
        monkeypatch.setitem(config, "analyst_verdicts", False)
