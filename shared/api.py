"""Anthropic API wrapper with retry logic and cost tracking; the ``backend`` key in config.yaml selects "api" (default), "claude_code"
(the contributor's subscription) or "auto" (subscription first, falling back to the api key; empty-system calls always use the api so the plain-model arm stays exact).
Every cost-log record names the backend that served it. See README "Authentication"."""

import contextlib
import hashlib
import os
import json
import re
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime, UTC

import anthropic
import yaml
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from shared import sdf_run_layouts
from shared.api_keys import hide_environment_value_unless_environment_is_allowed, load_api_key, load_optional_api_key

_config: dict = {}
_client: anthropic.Anthropic | None = None
_cost_log_path: Path | None = None
_backend: str = "api"
# call_claude may run from worker threads (utils.parallel_map); the Anthropic
# client is thread-safe, but appends to the cost log must be serialized.
_cost_log_lock = threading.Lock()
# model_calls.jsonl (full record of every call) sits beside the cost log and is
# appended under the same lock; its system prompts are written once each to
# system_prompts/<sha256>.txt beside it.
_MODEL_CALLS_FILE_NAME = "model_calls.jsonl"
_SYSTEM_PROMPTS_DIRECTORY_NAME = "system_prompts"
_model_call_log_failure_warned = False
# True only for a run that gave init its own cost log path; evaluations share the global cost log and
# record no full model calls.
_record_model_calls = True

# Prices per million tokens (input, output); keys must cover every model id in config.yaml, since an unknown model falls back to $3/$15 with a warning and can misstate spend.
_PRICING = {
    "claude-sonnet-4-6": (3.00, 15.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-fable-5": (10.00, 50.00),
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    # haiku 5.5 prices rise to (0.50, 2.50) past 100K input tokens per request
    "claude-haiku-5-5": (0.10, 0.50),
}
# Cache-read price as a fraction of the input price. Default 0.10; models that
# differ are listed here (Opus 5.5 bills cache reads at $0.20/M = 0.05x of $4).
_DEFAULT_CACHE_READ_MULTIPLIER = 0.10
_CACHE_READ_MULTIPLIER_BY_MODEL = {
    "claude-opus-5-5": 0.05,
}
_UNPRICED_WARNED: set = set()

_BACKENDS = ("api", "claude_code", "auto")

# Optional `effort` in config.yaml: one level for every call, or a map from stage tag to level; sent as output_config.effort (Claude), reasoning.effort (OpenAI), thinkingConfig.thinkingLevel (Gemini).
# Unset, or a stage missing from the map, keeps the default (_HIDDEN_THINKING_EFFORT_BY_PREFIX, openai_api.DEFAULT_REASONING_EFFORT, the Gemini model's own).
_EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")


# Models whose reasoning cannot be turned off spend part of max_tokens on it, so
# every call to one gets `thinking_headroom` (config, default 8000) added to the
# stage's cap; otherwise a cap sized for the answer truncates the thinking.
_DEFAULT_THINKING_HEADROOM = 8000

# The `claude setup-token` token for the claude_code subprocess, loaded through
# shared/api_keys.py by init() for the claude_code and auto backends (None = not
# configured, so the CLI uses its own login). Never printed.
_claude_code_oauth_token: str | None = None

# auto backend: why the subscription path is currently out of play (None =
# still in play). Set once per run, loudly — after a demotion every remaining
# call is served by the api backend.
_cc_demoted: str | None = None

# Subscription-limit exhaustion must abort, not retry: the "usage limit reached|<reset>" window message and an org's "monthly spend limit" message.
# Deliberately narrow: a transient CLI "rate limit" must stay on the retried ClaudeCodeError path.
_LIMIT_PATTERN = re.compile(r"usage limit|spend limit", re.IGNORECASE)
# The CLI's content-policy refusal (observed: "Claude Code is unable to respond
# to this request, which appears to violate our Usage Policy", and "<model>'s
# safeguards flagged this message ... Claude Code can't respond to this message
# with <model>"). Distinct from
# the window-limit class: per-item, non-retryable, never a backend demotion.
_REFUSAL_PATTERN = re.compile(r"usage policy|unable to respond to this request|safeguards flagged this message",
                              re.IGNORECASE)

# Claude Code treats an empty --system-prompt as unset and substitutes its own agentic prompt, so stages with no system prompt get this neutral stand-in;
# an empty system prompt is therefore not reproducible on this backend (use backend: api where that matters).
_NEUTRAL_SYSTEM = "You are Claude, a helpful AI assistant. Respond directly to the user's message."
_neutral_system_warned = False
_temperature_warned = False

# Linux caps one argv string at 128 KiB, so the ~185 KB constitution would abort the spawn with E2BIG: system prompts over this many UTF-8 bytes go via --system-prompt-file.
_CC_SYSTEM_ARG_MAX_BYTES = 100_000


class UsageLimitExceeded(Exception):
    """Claude subscription usage window exhausted (claude_code backend); not retried, so the run continues later with ``--resume``."""


class ClaudeCodeError(Exception):
    """Transient claude_code backend failure; retried by tenacity."""


class ClaudeCodeRefusal(Exception):
    """The subscription path refused on content grounds: not retried, never demotes an auto run, and ``call_claude`` converts it to the api refusal shape."""


def init(config_path: str = "config.yaml", cost_log_path: str | Path | None = None) -> None:
    global _config, _client, _cost_log_path, _backend, _cc_demoted, _record_model_calls, _claude_code_oauth_token
    with open(config_path, encoding="utf-8") as f:
        _config = yaml.safe_load(f)
    _backend = _config.get("backend", "api")
    _cc_demoted = None
    if _backend not in _BACKENDS:
        raise ValueError(f"config backend must be one of {_BACKENDS}, got {_backend!r}")
    effort = _config.get("effort")
    for level in (effort.values() if isinstance(effort, dict) else [effort]):
        if level is not None and level not in _EFFORT_LEVELS:
            raise ValueError(f"config effort must be one of {_EFFORT_LEVELS} "
                             f"(or a stage -> level map), got {level!r}")
    # The api backend needs the key (fail here, not deep in a run); claude_code authenticates via the CLI; auto needs it too, as the fallback and for empty-system calls.
    if _backend in ("api", "auto"):
        load_api_key("ANTHROPIC_API_KEY")   # raises MissingApiKeyError (a KeyError) naming the .env path
    # CLAUDE_CODE_OAUTH_TOKEN is optional (an interactive login also works); load it by the same source rules as the other keys and hand it to the subprocess explicitly,
    # since in the default mode an exported token is hidden from the process.
    _claude_code_oauth_token = None
    if _backend in ("claude_code", "auto"):
        _claude_code_oauth_token = load_optional_api_key("CLAUDE_CODE_OAUTH_TOKEN")
        hide_environment_value_unless_environment_is_allowed("CLAUDE_CODE_OAUTH_TOKEN")
    _client = None  # constructed lazily; the claude_code backend needs no API key
    _cost_log_path = Path(cost_log_path or _config["outputs"]["cost_log"])
    _cost_log_path.parent.mkdir(parents=True, exist_ok=True)
    _record_model_calls = cost_log_path is not None


def init_cost_log_only(cost_log_path: str | Path) -> None:
    """Point the cost log at ``cost_log_path`` without reading config.yaml or needing an Anthropic key (for OpenAI-only callers)."""
    global _cost_log_path, _record_model_calls
    _cost_log_path = Path(cost_log_path)
    _cost_log_path.parent.mkdir(parents=True, exist_ok=True)
    _record_model_calls = True


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        api_key = load_api_key("ANTHROPIC_API_KEY")   # raises MissingApiKeyError if absent
        _client = anthropic.Anthropic(api_key=api_key)
    return _client


def _log_usage(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float | None = None,
    stage: str | None = None,
    item_id: str | None = None,
    duration_s: float | None = None,
    attempts: int | None = None,
    cache_creation_tokens: int = 0,
    cache_read_tokens: int = 0,
    backend: str | None = None,
    reasoning_tokens: int = 0,
) -> None:
    # claude_code passes Claude Code's own reported cost; the api backend leaves
    # cost_usd=None, so we price it from _PRICING with a loud fallback on unknown
    # models (a mispriced run shouldn't hide in the log).
    if cost_usd is None:
        prices = _PRICING.get(model)
        if prices is None:
            if model not in _UNPRICED_WARNED:
                _UNPRICED_WARNED.add(model)
                print(
                    f"  WARNING: model {model!r} is not in shared/api.py _PRICING — "
                    "estimating cost at the fallback rate ($3 input / $15 output per million tokens). Add the model "
                    "to _PRICING for accurate cost logs.",
                    file=sys.stderr,
                )
            prices = (3.00, 15.00)
        # Prompt-caching prices (Anthropic): a cache WRITE is 1.25x the input
        # rate, a cache READ is 0.1x (per-model exceptions above). Plain (uncached) calls pass 0 for both.
        cost_usd = (
            (input_tokens / 1_000_000) * prices[0]
            + (output_tokens / 1_000_000) * prices[1]
            + (cache_creation_tokens / 1_000_000) * prices[0] * 1.25
            + (cache_read_tokens / 1_000_000) * prices[0] * _CACHE_READ_MULTIPLIER_BY_MODEL.get(model, _DEFAULT_CACHE_READ_MULTIPLIER)
        )
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "model": model,
        # For claude_code, cost_usd is notional (API prices); billing is the subscription. ``backend`` is the one that served the call (auto logs the leg taken), else the configured one.
        "backend": backend or _backend,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": round(cost_usd, 6),
    }
    if cache_creation_tokens:
        record["cache_creation_tokens"] = cache_creation_tokens
    if cache_read_tokens:
        record["cache_read_tokens"] = cache_read_tokens
    if reasoning_tokens:  # OpenAI reasoning models; already included in output_tokens
        record["reasoning_tokens"] = reasoning_tokens
    if stage:
        record["stage"] = stage
    if item_id:
        record["item_id"] = item_id
    if duration_s is not None:
        record["duration_s"] = round(duration_s, 2)
    if attempts is not None:
        record["attempts"] = attempts
    with _cost_log_lock, open(_cost_log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _log_model_call(
    model: str,
    backend: str,
    system_prompt: str,
    user_messages: list[str],
    response_text: str | None,
    thinking_text: str | None = None,
    stop_reason: str | None = None,
    usage: dict | None = None,
    stage: str | None = None,
    item_id: str | None = None,
    attempts: int | None = None,
    error: str | None = None,
    log_path: Path | None = None,
    refusal_details: dict | None = None,
) -> None:
    """Append the full record of one model call (raw response, usage, attempts; system prompt stored once by hash) to model_calls.jsonl beside the cost log.
    A write failure is warned about once and ignored; nothing is written when the run has no cost log path."""
    log_path = log_path if log_path is not None else _cost_log_path
    if log_path is None or not _record_model_calls:
        return
    global _model_call_log_failure_warned
    try:
        run_directory = Path(log_path).parent
        system_prompt_sha256 = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "stage": stage,
            "item_id": item_id,
            "model": model,
            "backend": backend,
            "system_prompt_sha256": system_prompt_sha256,
            "user_messages": user_messages,
            "response_text": response_text,
            "thinking_text": thinking_text,
            "stop_reason": stop_reason,
            "usage": usage or {},
            "attempts": attempts,
            "error": error,
        }
        if refusal_details is not None:
            record["stop_details"] = refusal_details
        with _cost_log_lock:
            system_prompt_file = run_directory / _SYSTEM_PROMPTS_DIRECTORY_NAME / f"{system_prompt_sha256}.txt"
            if not system_prompt_file.exists():
                system_prompt_file.parent.mkdir(parents=True, exist_ok=True)
                # Write under a temporary name then rename, so a killed process never leaves a truncated
                # file at the hashed name (later calls skip the write whenever that name exists).
                temporary_prompt_file = system_prompt_file.with_name(f"{system_prompt_file.name}.{os.getpid()}.tmp")
                try:
                    temporary_prompt_file.write_text(system_prompt, encoding="utf-8")
                    os.replace(temporary_prompt_file, system_prompt_file)
                except BaseException:
                    temporary_prompt_file.unlink(missing_ok=True)
                    raise
            with open(run_directory / _MODEL_CALLS_FILE_NAME, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as write_error:
        # A diagnostic record must never fail (or mask the error of) a call that has already been paid for.
        if not _model_call_log_failure_warned:
            _model_call_log_failure_warned = True
            print(f"  WARNING: could not write the model call record ({type(write_error).__name__}: {write_error}); "
                  "continuing without it.", file=sys.stderr)


# Retry only transient failures (rate limits, 5xx, connection/timeout): APIStatusError also covers non-retryable 4xx, which would burn 8 backoff attempts.
_RETRYABLE_ERRORS = (
    anthropic.RateLimitError,
    anthropic.InternalServerError,
    anthropic.APIConnectionError,
)

# Attempt counter for the cost log. Thread-local because call_claude runs from
# parallel_map worker threads; tenacity's own .statistics is shared across
# threads and would misattribute counts.
_attempt_state = threading.local()


def refusal_category_of_last_call() -> str | None:
    """The ``stop_details`` category of this thread's last ``call_claude``; None unless an api-backend call was refused with one."""
    return getattr(_attempt_state, "refusal_category", None)


def _note_attempt(retry_state) -> None:
    _attempt_state.n = retry_state.attempt_number


@retry(
    retry=retry_if_exception_type(_RETRYABLE_ERRORS),
    wait=wait_exponential(multiplier=2, min=4, max=60),
    stop=stop_after_attempt(8),
    reraise=True,  # after the last attempt raise the call's own error, not tenacity's RetryError, so its message is shown
    before=_note_attempt,
)
def _call_with_retry(
    client: anthropic.Anthropic,
    model: str,
    max_tokens: int,
    system: str | list[dict],
    messages: list[dict],
    temperature: float,
    json_schema: dict | None = None,
    effort: str | None = None,
) -> anthropic.types.Message:
    # Thinking is requested OFF (training data should show user-facing reasoning), except for _ADAPTIVE_THINKING_PREFIXES, which 400 on `disabled`:
    # those get adaptive thinking with a summarized display and _response_text strips it, so they are for comparison/eval arms only, never corpus generation.
    kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        system=system,
        messages=messages,
    )
    # temperature/top_p/top_k are REMOVED on the Claude 5 family and Opus 4.7+ —
    # the API 400s if any is sent. Only send temperature to models that still
    # accept it; the rest run at default sampling (steer them via prompting).
    temperature_on_the_wire = _temperature_for_the_wire(model, temperature)
    if temperature_on_the_wire is not None:
        kwargs["temperature"] = temperature_on_the_wire
    # "summarized" makes the API return a summary of the hidden thinking, so it
    # can be recorded in model_calls.jsonl; _response_text still strips it.
    kwargs["thinking"] = _thinking_config(model)
    output_config: dict = {}
    effort = _effort_for_the_wire(model, effort)
    if effort is not None:
        output_config["effort"] = effort
    if json_schema is not None:
        # Schema-constrained output: the response text is JSON matching the schema.
        output_config["format"] = {"type": "json_schema", "schema": json_schema}
    if output_config:
        kwargs["output_config"] = output_config
    return client.messages.create(**kwargs)


# Models that cannot run with thinking disabled (400 at every effort level).
_ADAPTIVE_THINKING_PREFIXES = ("claude-fable", "claude-mythos", "claude-opus-5-5",
                               "claude-sonnet-5-5")

# Per-model effort sent as output_config.effort, to keep the hidden thinking of
# the models above short (Opus 5.5 defaults to "medium"). Models not listed get
# no effort setting, i.e. their own default.
_HIDDEN_THINKING_EFFORT_BY_PREFIX = {
    "claude-opus-5-5": "low",
}


def _requires_adaptive_thinking(model: str) -> bool:
    """These models cannot run with thinking disabled (400); callers request
    adaptive thinking for them and rely on _response_text to strip the blocks."""
    return model.startswith(_ADAPTIVE_THINKING_PREFIXES)


def _thinking_config(model: str) -> dict:
    """Disabled where allowed; otherwise adaptive with the thinking summary
    returned (display "summarized") so it can be recorded."""
    if _requires_adaptive_thinking(model):
        return {"type": "adaptive", "display": "summarized"}
    return {"type": "disabled"}


def _hidden_thinking_effort(model: str) -> str | None:
    for prefix, effort in _HIDDEN_THINKING_EFFORT_BY_PREFIX.items():
        if model.startswith(prefix):
            return effort
    return None


# Models that reject sampling parameters (temperature/top_p/top_k) with a 400:
# the Claude 5 family (Fable/Mythos/Sonnet 5) and Opus 4.7+. Older models
# (Opus 4.6/4.5, Sonnet 4.6/4.5, Haiku 4.5, …) still accept temperature.
_NO_SAMPLING_PREFIXES = (
    "claude-fable", "claude-mythos",
    "claude-opus-4-8", "claude-opus-4-7", "claude-opus-5",
    "claude-sonnet-5", "claude-haiku-5",
)


def _temperature_for_the_wire(model: str, temperature: float) -> float | None:
    """The temperature a Claude request carries: None (omitted) for a model that rejects it."""
    return temperature if _accepts_sampling_params(model) else None


def _effort_for_the_wire(model: str, configured_effort: str | None) -> str | None:
    """The reasoning effort a Claude request carries: the configured one, else the model's default."""
    return configured_effort or _hidden_thinking_effort(model)


def _accepts_sampling_params(model: str) -> bool:
    """False for models that 400 on temperature/top_p/top_k (Claude 5 family, Opus 4.7+)."""
    return not model.startswith(_NO_SAMPLING_PREFIXES)


def _refusal_details(response) -> dict | None:
    """``{"category", "explanation"}`` from a refused response's ``stop_details``; None when the response was not refused or carries none."""
    if response.stop_reason != "refusal":
        return None
    details = getattr(response, "stop_details", None)
    if details is None:
        return None
    return {"category": getattr(details, "category", None), "explanation": getattr(details, "explanation", None)}


def _response_thinking_text(response: anthropic.types.Message) -> str | None:
    """Concatenated thinking (summary) text of an api response, or None."""
    parts = [
        block.thinking for block in response.content
        if getattr(block, "type", None) == "thinking" and getattr(block, "thinking", None)
    ]
    return "\n\n".join(parts) if parts else None


def _response_text(response: anthropic.types.Message) -> str:
    """Concatenate the text blocks of a response, skipping any non-text blocks
    (e.g. a thinking block that slips through). Returns '' if there is no text."""
    return "".join(
        block.text for block in response.content
        if getattr(block, "type", None) == "text"
    )


def _classify_claude_code_error(message: str) -> Exception:
    if _LIMIT_PATTERN.search(message):
        return UsageLimitExceeded(
            f"Claude subscription usage limit reached: {message}\n"
            "Progress is checkpointed — wait for your usage window to reset, "
            "then continue this run with --resume."
        )
    if _REFUSAL_PATTERN.search(message):
        return ClaudeCodeRefusal(message)
    return ClaudeCodeError(message)


def _sdk_importable() -> bool:
    """True when the claude-agent-sdk package is importable (the subscription
    path's in-process requirement; the CLI itself is probed by the first call)."""
    import importlib.util
    return importlib.util.find_spec("claude_agent_sdk") is not None


def _demote_cc(reason: str) -> None:
    """auto backend: take the subscription path out of play for the rest of the run, loudly; every remaining call goes to the api."""
    global _cc_demoted
    if _cc_demoted is not None:
        return
    _cc_demoted = reason
    print(
        f"  NOTICE: backend 'auto' — subscription path unavailable ({reason}). "
        "Falling back to the Anthropic API (billed to ANTHROPIC_API_KEY) for the "
        "rest of this run. Each cost-log record names the backend that served it.",
        file=sys.stderr,
    )


def _resolve_cc_system(system: str) -> str:
    """Effective system prompt for claude_code: an empty system gets a neutral stand-in (Claude Code injects its own), warned once because it changes the DAD `plain` condition."""
    global _neutral_system_warned
    if system:
        return system
    if not _neutral_system_warned:
        _neutral_system_warned = True
        print(
            "  WARNING: backend 'claude_code' substitutes a neutral system prompt for "
            "empty-system calls (Claude Code injects its own agentic prompt otherwise). "
            "Stages that rely on a truly empty system prompt are not reproduced faithfully "
            "here — notably the DAD response steps. Use backend: api for those.",
            file=sys.stderr,
        )
    return _NEUTRAL_SYSTEM


def _run_claude_code_query(
    model: str,
    system: str,
    user_message: str,
    json_schema: dict | None = None,
) -> tuple[str, int, int, float | None, str | None]:
    """One Claude Code CLI turn, parsed into (text, input_tokens, output_tokens, notional_cost_usd, stop_reason); kept apart from the retry wrapper so tests can stub it."""
    try:
        import anyio
        from claude_agent_sdk import CLINotFoundError, ClaudeAgentOptions, query
        from claude_agent_sdk.types import AssistantMessage, ResultMessage, TextBlock, ThinkingBlock
    except ImportError as e:
        raise RuntimeError(
            "backend 'claude_code' requires the claude-agent-sdk package; "
            "run: pip install -r requirements.txt"
        ) from e

    resolved_system = _resolve_cc_system(system)
    system_file: str | None = None
    if len(resolved_system.encode("utf-8")) > _CC_SYSTEM_ARG_MAX_BYTES:
        fd, system_file = tempfile.mkstemp(prefix="claude_code_system_", suffix=".txt")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(resolved_system)

    option_kwargs = dict(
        model=model,
        system_prompt=(
            {"type": "file", "path": system_file}
            if system_file is not None
            else resolved_system
        ),
        tools=[],  # pure text generation: no file/bash/web access
        max_turns=1,
        # Thinking disabled, except adaptive + summarized for _ADAPTIVE_THINKING_PREFIXES (as the api backend does); their thinking blocks are stripped by the TextBlock filter below.
        # Hermetic run: otherwise the CLI loads the contributor's ~/.claude settings (agents, hooks, permission modes), which leaks agentic scaffolding into generated text.
        setting_sources=[],
        permission_mode="default",
        # Blank any key loaded from .env so the subprocess cannot silently bill the shared API key (an empty value is treated as unset, falling back to its own login or the token added below).
        env={"ANTHROPIC_API_KEY": "", "ANTHROPIC_AUTH_TOKEN": ""},
    )
    if _claude_code_oauth_token is not None:
        option_kwargs["env"]["CLAUDE_CODE_OAUTH_TOKEN"] = _claude_code_oauth_token
    option_kwargs["thinking"] = _thinking_config(model)
    effort = _hidden_thinking_effort(model)
    if effort is not None:
        option_kwargs["effort"] = effort
    if json_schema is not None:
        option_kwargs["output_format"] = {"type": "json_schema", "schema": json_schema}
    options = ClaudeAgentOptions(**option_kwargs)

    async def _run() -> tuple[list[str], list[str], object | None]:
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        result_msg = None
        stream = query(prompt=user_message, options=options)
        try:
            async for msg in stream:
                if isinstance(msg, AssistantMessage):
                    for block in msg.content:
                        if isinstance(block, TextBlock):
                            text_parts.append(block.text)
                        elif isinstance(block, ThinkingBlock) and block.thinking:
                            thinking_parts.append(block.thinking)
                elif isinstance(msg, ResultMessage):
                    # The result is final for single-turn calls: stop here, since reading past an is_error result turns the CLI's non-zero exit into a ProcessError that drops the CLI's actual error.
                    result_msg = msg
                    break
        finally:
            await stream.aclose()
        return text_parts, thinking_parts, result_msg

    try:
        text_parts, thinking_parts, result_msg = anyio.run(_run)
    except CLINotFoundError as e:
        raise RuntimeError(
            "backend 'claude_code' requires the Claude Code CLI "
            "(https://claude.com/claude-code); install it, then log in "
            "or put CLAUDE_CODE_OAUTH_TOKEN from `claude setup-token` in the repo-root .env "
            "(or export it and pass --find-dotenv)."
        ) from e
    except Exception as e:  # CLI failures surface as assorted exception types
        raise _classify_claude_code_error(str(e)) from e
    finally:
        if system_file is not None:
            with contextlib.suppress(OSError):
                os.unlink(system_file)

    # Side channel for call_claude's model_calls.jsonl record (the return tuple
    # is a stubbed seam); reset at the start of every call_claude.
    _attempt_state.thinking_text = "\n\n".join(thinking_parts) or None
    if result_msg is None:
        raise ClaudeCodeError("claude_code backend returned no result message")
    if result_msg.is_error:
        raise _classify_claude_code_error(
            result_msg.result or result_msg.subtype or "unknown claude_code error"
        )

    if json_schema is not None and result_msg.structured_output is not None:
        # The CLI validates against the schema and returns the object separately
        # from the prose result; serialize it so callers see the same JSON text
        # the api backend returns.
        text = json.dumps(result_msg.structured_output, ensure_ascii=False)
    else:
        # No structured_output (schema not requested, or the CLI did not produce
        # one): fall back to the prose result and let the caller's validation
        # reject it.
        if result_msg.result is not None:
            text = result_msg.result
        elif json_schema is not None:
            text = ""  # never join TextBlocks in schema mode: they hold a free-text preamble
        else:
            text = "".join(text_parts)
    usage = result_msg.usage or {}
    stop_reason = result_msg.stop_reason
    # a validated structured_output arrives via the CLI's output tool, so the
    # turn ends in tool_use; the output is complete, not truncated
    if json_schema is not None and result_msg.structured_output is not None:
        stop_reason = "end_turn"
    return (
        text,
        usage.get("input_tokens", 0),
        usage.get("output_tokens", 0),
        result_msg.total_cost_usd,
        stop_reason,
    )


@retry(
    retry=retry_if_exception_type(ClaudeCodeError),
    wait=wait_exponential(multiplier=2, min=4, max=60),
    stop=stop_after_attempt(8),
    reraise=True,  # after the last attempt raise the call's own error, not tenacity's RetryError, so its message is shown
    before=_note_attempt,
)
def _call_claude_code_with_retry(
    model: str,
    system: str,
    user_message: str,
    json_schema: dict | None = None,
) -> tuple[str, int, int, float | None, str | None]:
    """Retry wrapper around ``_run_claude_code_query`` (transient ClaudeCodeError only); the seam the test suite blocks."""
    if json_schema is None:
        return _run_claude_code_query(model, system, user_message)
    return _run_claude_code_query(model, system, user_message, json_schema=json_schema)


@dataclass(frozen=True)
class ResolvedRequestSettings:
    """Everything ``call_claude`` decides about a request before sending it."""
    provider: str                       # "anthropic", "openai" or "gemini": the route the model name selects
    model: str                          # after the config default
    max_tokens: int                     # includes the thinking headroom
    thinking_headroom_added: int        # 0 for a model that does not reason on every call
    requested_temperature: float        # what the caller or config asked for
    temperature: float | None           # what reaches the wire; None = omitted (some Claude models 400 on it)
    effort: str | None                  # reasoning effort on the wire; None = the model's own default
    effort_configured: str | None       # the part that came from the config alone (``_call_with_retry`` adds the model default)
    thinking: dict | None               # the Anthropic ``thinking`` field; None for OpenAI and Gemini
    structured_output: bool             # a JSON schema constrains the answer
    cache_system: bool                  # the caller's request; honoured on the Anthropic api backend with a non-empty system prompt


def resolve_request_settings(
    model: str | None,
    stage_tag: str | None,
    max_tokens: int | None,
    temperature: float | None,
    json_schema: dict | None = None,
    cache_system: bool = False,
    config: dict | None = None,
) -> ResolvedRequestSettings:
    """The lookups ``call_claude`` does before sending (model, max tokens, thinking headroom, temperature, effort by ``stage_tag``).
    Pure: it reads ``config`` and sends nothing, so a read-only command can print what a stage would send."""
    from shared import gemini_api, openai_api
    active_config = _config if config is None else config
    resolved_model = model or active_config.get("model", "claude-sonnet-5")
    resolved_max = max_tokens or active_config.get("max_tokens", 4000)
    requested_temperature = temperature if temperature is not None else active_config.get("temperature", 1.0)
    configured_effort = active_config.get("effort")
    if isinstance(configured_effort, dict):
        configured_effort = sdf_run_layouts.value_for_tag(configured_effort, stage_tag)

    headroom_added = 0
    if (_requires_adaptive_thinking(resolved_model) or openai_api.is_openai_model(resolved_model)
            or gemini_api.is_gemini_model(resolved_model)):
        headroom_added = active_config.get("thinking_headroom", _DEFAULT_THINKING_HEADROOM)

    if openai_api.is_openai_model(resolved_model):
        provider = "openai"
        wire_temperature = openai_api.SAMPLING_TEMPERATURE
        wire_effort = configured_effort or openai_api.DEFAULT_REASONING_EFFORT
        thinking = None
    elif gemini_api.is_gemini_model(resolved_model):
        provider = "gemini"
        wire_temperature = gemini_api.SAMPLING_TEMPERATURE
        wire_effort = configured_effort
        thinking = None
    else:
        provider = "anthropic"
        wire_temperature = _temperature_for_the_wire(resolved_model, requested_temperature)
        wire_effort = _effort_for_the_wire(resolved_model, configured_effort)
        thinking = _thinking_config(resolved_model)
    return ResolvedRequestSettings(
        provider=provider, model=resolved_model, max_tokens=resolved_max + headroom_added,
        thinking_headroom_added=headroom_added, requested_temperature=requested_temperature,
        temperature=wire_temperature, effort=wire_effort, effort_configured=configured_effort,
        thinking=thinking, structured_output=json_schema is not None, cache_system=cache_system)


def call_claude(
    user_message: str,
    system_prompt: str = "",
    injection: str = "",                  # appended to the system prompt
    model: str | None = None,             # falls back to the config value
    max_tokens: int | None = None,        # api backend only (Claude Code applies its own cap)
    return_stop_reason: bool = False,     # True: return (text, stop_reason) so callers can reject truncated or refused replies
    stage: str | None = None,             # stage tag written to the cost-log record
    temperature: float | None = None,     # falls back to the config value
    item_id: str | None = None,           # the record this call serves, for per-record cost stats
    cache_system: bool = False,           # api backend only: cache the system prompt; ignored when it is empty
    json_schema: dict | None = None,      # constrains the output; the return is JSON text that callers must still validate
) -> str | tuple[str, str | None]:
    """Call Claude and return the response text (or ``(text, stop_reason)`` when ``return_stop_reason``)."""
    _attempt_state.refusal_category = None
    settings = resolve_request_settings(model, stage, max_tokens, temperature,
                                        json_schema=json_schema, cache_system=cache_system)
    resolved_model = settings.model
    resolved_max = settings.max_tokens
    resolved_temp = settings.requested_temperature
    effort = settings.effort_configured

    full_system = system_prompt
    if injection:
        full_system = (full_system + "\n\n" + injection).strip()

    # OpenAI and Gemini models go straight to their own APIs whatever the backend; they reason on every call, as do the adaptive-thinking Claude models below, so all get the thinking headroom.
    from shared import gemini_api, openai_api
    if settings.provider == "openai":
        text, stop_reason = openai_api.call_openai(
            user_message, full_system, model=resolved_model, max_output_tokens=resolved_max,
            reasoning_effort=settings.effort,
            stage=stage, item_id=item_id, json_schema=json_schema)
        return (text, stop_reason) if return_stop_reason else text
    if settings.provider == "gemini":
        text, stop_reason = gemini_api.call_gemini(
            user_message, full_system, model=resolved_model, max_output_tokens=resolved_max,
            effort=effort, stage=stage, item_id=item_id, json_schema=json_schema)
        return (text, stop_reason) if return_stop_reason else text

    _attempt_state.n = 1  # _note_attempt overwrites this on every real attempt
    _attempt_state.thinking_text = None
    started = time.monotonic()

    # Backend routing: "auto" prefers claude_code and falls back to the api key when it cannot serve the call.
    # Empty-system calls (the DAD baseline arm) always use the api so the plain-model condition stays exact; once demoted, the rest of the run is served by the api.
    use_cc = _backend == "claude_code"
    if _backend == "auto":
        if _cc_demoted is None and not _sdk_importable():
            _demote_cc("claude-agent-sdk is not installed — pip install -r requirements.txt")
        use_cc = _cc_demoted is None and bool(full_system)

    if use_cc:
        # The Claude Code CLI has no temperature control, so only a deliberate non-default temperature warns (the config default 1.0 matches normal sampling).
        global _temperature_warned
        if resolved_temp != 1.0 and not _temperature_warned:
            _temperature_warned = True
            print(
                f"  WARNING: temperature={resolved_temp} requested, but backend "
                "'claude_code' cannot set sampling temperature — calls run at the "
                "CLI's default sampling. Use backend: api for temperature-sensitive runs.",
                file=sys.stderr,
            )
        try:
            cc_kwargs = {"json_schema": json_schema} if json_schema is not None else {}
            text, input_tokens, output_tokens, cost, stop_reason = _call_claude_code_with_retry(
                model=resolved_model,
                system=full_system,
                user_message=user_message,
                **cc_kwargs,
            )
        except ClaudeCodeRefusal as e:
            # A content/policy refusal is per-item, not backend health: surface it like the api leg's refusal (empty text, stop_reason='refusal'); one refused item must never abort a run or demote an auto backend.
            print(f"  WARNING: claude_code refused this request on policy grounds "
                  f"(model {resolved_model}) — surfaced as stop_reason='refusal'. "
                  f"{str(e).splitlines()[0][:160]}", file=sys.stderr)
            _log_usage(resolved_model, 0, 0, cost_usd=0.0, stage=stage,
                       item_id=item_id, duration_s=time.monotonic() - started,
                       attempts=_attempt_state.n, backend="claude_code")
            _log_model_call(resolved_model, "claude_code", full_system, [user_message],
                            response_text="", stop_reason="refusal", stage=stage,
                            item_id=item_id, attempts=_attempt_state.n,
                            error=str(e).splitlines()[0][:500] if str(e) else None)
            return ("", "refusal") if return_stop_reason else ""
        except (UsageLimitExceeded, ClaudeCodeError, RuntimeError) as e:
            if _backend != "auto":
                _log_model_call(resolved_model, "claude_code", full_system, [user_message],
                                response_text=None, stage=stage, item_id=item_id,
                                attempts=_attempt_state.n,
                                error=f"{type(e).__name__}: {str(e)[:500]}")
                raise
            # auto: the subscription can't serve this run any more (window
            # exhausted, CLI missing, or 8 straight transient failures) —
            # demote and re-serve THIS call via the api path below.
            _demote_cc(str(e).split("\n")[0])
            use_cc = False
        else:
            _log_usage(resolved_model, input_tokens, output_tokens, cost_usd=cost, stage=stage,
                       item_id=item_id, duration_s=time.monotonic() - started,
                       attempts=_attempt_state.n, backend="claude_code")
            _log_model_call(resolved_model, "claude_code", full_system, [user_message],
                            response_text=text,
                            thinking_text=getattr(_attempt_state, "thinking_text", None),
                            stop_reason=stop_reason,
                            usage={"input_tokens": input_tokens, "output_tokens": output_tokens},
                            stage=stage, item_id=item_id, attempts=_attempt_state.n)
            # Same suspect-stop-reason guard as the api path below; Claude Code
            # reports stop_reason on its ResultMessage (e.g. "end_turn").
            if stop_reason not in ("end_turn", "stop_sequence"):
                print(f"  WARNING: response stop_reason={stop_reason!r} "
                      f"(model {resolved_model}, backend claude_code) — output may be "
                      "truncated or refused.", file=sys.stderr)
            return (text, stop_reason) if return_stop_reason else text

    # A non-default temperature can't be honored on models that drop sampling
    # params — surface it once (mirrors the claude_code temperature warning).
    # _temperature_warned is already declared global earlier in this function.
    if resolved_temp != 1.0 and not _accepts_sampling_params(resolved_model) and not _temperature_warned:
        _temperature_warned = True
        print(f"  WARNING: temperature={resolved_temp} requested, but model "
              f"{resolved_model!r} does not accept sampling parameters (removed on the "
              "Claude 5 family / Opus 4.7+) — the call runs at default sampling.",
              file=sys.stderr)

    # Cache the (static, often constitution-sized) system prompt when asked, so
    # calls sharing it pay the cache-read rate after the first. An empty system
    # can't be cached.
    system_arg: str | list[dict] = full_system
    if cache_system and full_system:
        system_arg = [{
            "type": "text",
            "text": full_system,
            "cache_control": {"type": "ephemeral"},
        }]

    api_kwargs = {"json_schema": json_schema} if json_schema is not None else {}
    if effort is not None:
        api_kwargs["effort"] = effort
    try:
        response = _call_with_retry(
            client=_get_client(),
            model=resolved_model,
            max_tokens=resolved_max,
            system=system_arg,
            messages=[{"role": "user", "content": user_message}],
            temperature=resolved_temp,
            **api_kwargs,
        )
    except Exception as e:
        _log_model_call(resolved_model, "api", full_system, [user_message],
                        response_text=None, stage=stage, item_id=item_id,
                        attempts=_attempt_state.n,
                        error=f"{type(e).__name__}: {str(e)[:500]}")
        raise

    usage = response.usage
    _log_usage(resolved_model, usage.input_tokens, usage.output_tokens,
               stage=stage, item_id=item_id,
               duration_s=time.monotonic() - started, attempts=_attempt_state.n,
               cache_creation_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
               cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
               # auto runs demoted to this path are still served by the api
               backend="api")
    # A completion that stopped for any reason other than end_turn/stop_sequence is suspect (truncated or refused): warn loudly; training-record callers should also reject via return_stop_reason.
    refusal_details = _refusal_details(response)
    _attempt_state.refusal_category = refusal_details["category"] if refusal_details else None
    if response.stop_reason not in ("end_turn", "stop_sequence"):
        refusal_note = (f" (category {refusal_details['category']!r}, explanation {refusal_details['explanation']!r})"
                        if refusal_details else "")
        print(f"  WARNING: response stop_reason={response.stop_reason!r}{refusal_note} "
              f"(model {resolved_model}, max_tokens {resolved_max}) — output may be "
              "truncated or refused.", file=sys.stderr)
    text = _response_text(response)
    _log_model_call(
        resolved_model, "api", full_system, [user_message],
        response_text=text, thinking_text=_response_thinking_text(response),
        stop_reason=response.stop_reason,
        usage={"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
               "cache_creation_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
               "cache_read_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0},
        stage=stage, item_id=item_id, attempts=_attempt_state.n, refusal_details=refusal_details)
    return (text, response.stop_reason) if return_stop_reason else text


def get_total_cost() -> float:
    """Sum cost_usd from the cost log and return total."""
    if _cost_log_path is None or not _cost_log_path.exists():
        return 0.0
    total = 0.0
    with open(_cost_log_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                total += json.loads(line).get("cost_usd", 0.0)
    return round(total, 4)
