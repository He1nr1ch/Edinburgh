
from typing import Any

from .base_client import BaseLLMClient


def create_llm_client(
    provider: str,
    model: str,
    base_url: str | None = None,
    **kwargs,
) -> BaseLLMClient:
    """Create an LLM client for the specified provider.

    Provider modules are imported lazily so that simply importing this
    factory (e.g. during test collection) does not pull in heavy LLM SDKs
    or fail when their API keys are absent.

    Args:
        provider: LLM provider name
        model: Model name/identifier
        base_url: Optional base URL for API endpoint
        **kwargs: Additional provider-specific arguments

    Returns:
        Configured BaseLLMClient instance

    Raises:
        ValueError: If provider is not supported
    """
    provider_lower = provider.lower()

    # Anthropic and Ollama have their own APIs; everything else is
    # OpenAI-compatible and routes through the provider registry.
    if provider_lower == "anthropic":
        from .anthropic_client import AnthropicClient
        return AnthropicClient(model, base_url, **kwargs)

    if provider_lower == "ollama":
        from .ollama_client import OllamaClient
        return OllamaClient(model, base_url, **kwargs)

    from .openai_client import OpenAIClient, is_openai_compatible
    if is_openai_compatible(provider_lower):
        return OpenAIClient(model, base_url, provider=provider_lower, **kwargs)

    raise ValueError(f"Unsupported LLM provider: {provider}")


def _coerce_max_retries(value):
    """Validate an ``llm_max_retries`` value to a non-negative int.

    Accepts an int or a numeric string (env vars arrive as strings). Rejects
    booleans and negatives loudly so a misconfiguration fails at startup rather
    than silently disabling retries.
    """
    if isinstance(value, bool):
        raise ValueError(f"llm_max_retries must be an integer, not a boolean: {value!r}")
    try:
        n = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"llm_max_retries must be an integer, got {value!r}") from exc
    if n < 0:
        raise ValueError(f"llm_max_retries must be >= 0, got {n}")
    return n


def _coerce_max_tokens(value):
    """Validate a ``max_tokens`` value to a positive int (env vars are strings)."""
    if isinstance(value, bool):
        raise ValueError(f"max_tokens must be an integer, not a boolean: {value!r}")
    try:
        n = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"max_tokens must be an integer, got {value!r}") from exc
    if n <= 0:
        raise ValueError(f"max_tokens must be > 0, got {n}")
    return n


# Providers that take OpenAI's ``openai_reasoning_effort``.
REASONING_EFFORT_PROVIDERS = ("openai",)


def build_llm_kwargs(config: dict) -> dict[str, Any]:
    """Keyword arguments for ``create_llm_client`` from a TradingAgents config."""
    kwargs = {}
    provider = config.get("llm_provider", "").lower()

    if provider in REASONING_EFFORT_PROVIDERS:
        reasoning_effort = config.get("openai_reasoning_effort")
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort

    elif provider == "anthropic":
        effort = config.get("anthropic_effort")
        if effort:
            kwargs["effort"] = effort

    elif provider == "ollama":
        num_ctx = config.get("ollama_num_ctx")
        if num_ctx:
            kwargs["num_ctx"] = int(num_ctx)
        for key, name in (("ollama_idle_timeout", "idle_timeout"), ("ollama_call_timeout", "call_timeout")):
            if config.get(key):
                kwargs[name] = float(config[key])
        thinking = config.get("ollama_thinking")
        if thinking is not None and thinking != "":
            kwargs["reasoning"] = bool(thinking)

    # Sampling temperature is cross-provider: forward it whenever set.
    # float() here so a value coming from a TRADINGAGENTS_TEMPERATURE env
    # string ("0.2") works the same as a programmatic float.
    temperature = config.get("temperature")
    if temperature is not None and temperature != "":
        kwargs["temperature"] = float(temperature)

    # SDK retry budget is cross-provider. Forward it only when explicitly set
    # so each provider keeps its own default (usually 2) otherwise.
    max_retries = config.get("llm_max_retries")
    if max_retries is not None and max_retries != "":
        kwargs["max_retries"] = _coerce_max_retries(max_retries)

    max_tokens = config.get("max_tokens")
    if max_tokens is not None and max_tokens != "":
        kwargs["max_tokens"] = _coerce_max_tokens(max_tokens)

    return kwargs


def tier_provider(config: dict, tier: str) -> str:
    """The provider of the ``quick`` or ``deep`` model tier: its own, else ``llm_provider``."""
    return (config.get(f"{tier}_think_provider") or config["llm_provider"]).lower()


def create_tier_client(config: dict, tier: str, **extra) -> BaseLLMClient:
    """The client for the ``quick`` or ``deep`` model tier.

    A tier on its own provider gets that provider's settings (reasoning effort,
    effort level) and its own endpoint, else the provider's default:
    ``backend_url`` belongs to ``llm_provider``. An Ollama tier with an endpoint
    of its own is told so: on another host it is a machine called directly,
    past PAIR and the lane (see ``ollama_client``).
    """
    provider = tier_provider(config, tier)
    own_url = config.get(f"{tier}_think_backend_url")
    if provider == config["llm_provider"].lower():
        base_url = own_url or config.get("backend_url")
    else:
        base_url = own_url
    kwargs = build_llm_kwargs({**config, "llm_provider": provider})
    if provider == "ollama" and own_url:
        kwargs["own_endpoint"] = True
    return create_llm_client(provider=provider, model=config[f"{tier}_think_llm"], base_url=base_url,
                             **kwargs, **extra)


CALL_SETTINGS = ("model", "num_ctx", "timeout", "temperature", "url", "idle_timeout", "thinking", "max_tokens")

# The agents whose answer is one turn of a debate: a few hundred tokens, and
# passed on whole to the manager that judges it (see ``debate_max_tokens``).
DEBATERS = ("Bull Researcher", "Bear Researcher", "Aggressive Analyst", "Neutral Analyst", "Conservative Analyst")


def for_agent(llm: Any, config: dict, agent: str, tier: str) -> Any:
    """The client an agent calls with: the tier's, with the agent's own model, window, limits, temperature, thinking, answer length or machine if it has any.

    ``agent_calls`` in the config names them, by tier and by agent, the agent
    winning. A client that cannot vary its calls (another provider's) is
    returned as it is, and the setting is refused rather than silently dropped.
    A debater's answer is also held to ``debate_max_tokens`` unless
    ``agent_calls`` gives it a length of its own; that default asks nothing of
    a provider that cannot vary its calls.
    """
    calls = config.get("agent_calls") or {}
    settings = {**(calls.get(tier) or {}), **(calls.get(agent) or {})}
    unknown = set(settings) - set(CALL_SETTINGS)
    if unknown:
        raise ValueError(f"agent_calls[{agent!r}] has unknown setting(s) {sorted(unknown)}; use {', '.join(CALL_SETTINGS)}")
    if not hasattr(llm, "with_call"):
        if settings:
            raise ValueError(f"agent_calls is set for {agent!r}, but the {tier} tier's provider cannot vary its calls; it is an Ollama setting")
        return llm
    if agent in DEBATERS and "max_tokens" not in settings and config.get("debate_max_tokens"):
        settings["max_tokens"] = int(config["debate_max_tokens"])
    if not settings:
        return llm
    return llm.with_call(model=settings.get("model"), num_ctx=settings.get("num_ctx"), timeout=settings.get("timeout"),
                         temperature=settings.get("temperature"), url=settings.get("url"),
                         idle_timeout=settings.get("idle_timeout"), thinking=settings.get("thinking"),
                         max_tokens=settings.get("max_tokens"))
