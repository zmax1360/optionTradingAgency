"""
retry_tools.py
~~~~~~~~~~~~~~
Retry infrastructure for CrewAI tool functions.

Design principles:
  - Tools NEVER raise. They return a structured error string so the agent
    can reason about the failure rather than crashing the whole crew run.
  - Exponential backoff with full jitter (avoids thundering-herd on
    concurrent tool calls hitting the same upstream, e.g. yfinance).
  - RetryConfig is a plain dataclass — easy to override per-tool or
    via environment variables without touching decorator code.

Usage
-----
Apply @with_retry to any plain function, then wrap it with @tool as usual:

    @tool("fetch_options_chain_summary")
    @with_retry()                          # default config
    def tool_options_chain(ticker: str) -> str:
        return fetch_options_chain_summary(ticker)

    @tool("fetch_news_and_context")
    @with_retry(RetryConfig(max_attempts=5, base_delay=2.0))
    def tool_news_context(ticker: str) -> str:
        return fetch_news_and_context(ticker)
"""

from __future__ import annotations

import functools
import logging
import os
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Tuple, Type

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Exceptions that warrant a retry vs those that should fail immediately
# ---------------------------------------------------------------------------

#: Transient errors — safe to retry (network hiccups, rate limits, timeouts).
_RETRYABLE_EXCEPTIONS: Tuple[Type[BaseException], ...] = (
    ConnectionError,
    TimeoutError,
    OSError,          # covers socket-level errors on some platforms
)

#: Permanent errors — retrying is pointless (bad ticker, auth failure, etc.).
_TERMINAL_EXCEPTIONS: Tuple[Type[BaseException], ...] = (
    ValueError,
    KeyError,
    TypeError,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RetryConfig:
    """
    Controls retry behaviour for a single tool.

    Attributes
    ----------
    max_attempts:
        Total number of attempts (1 = no retry, just one try).
    base_delay:
        Base sleep time in seconds before the first retry.
    max_delay:
        Upper bound on sleep time regardless of backoff multiplier.
    backoff_factor:
        Multiplier applied to base_delay each retry (exponential backoff).
    jitter:
        If True, adds full random jitter in [0, computed_delay] to spread
        concurrent retries.
    retryable_exceptions:
        Exception types that trigger a retry.  Terminal exceptions always
        short-circuit immediately.
    """
    max_attempts: int = int(os.getenv("TOOL_RETRY_MAX_ATTEMPTS", "3"))
    base_delay: float = float(os.getenv("TOOL_RETRY_BASE_DELAY", "1.0"))
    max_delay: float = float(os.getenv("TOOL_RETRY_MAX_DELAY", "15.0"))
    backoff_factor: float = float(os.getenv("TOOL_RETRY_BACKOFF", "2.0"))
    jitter: bool = True
    retryable_exceptions: Tuple[Type[BaseException], ...] = field(
        default_factory=lambda: _RETRYABLE_EXCEPTIONS
    )

    def sleep_for(self, attempt: int) -> float:
        """
        Compute sleep duration for the given attempt number (0-indexed).
        Returns 0.0 for the first attempt (no pre-sleep before the first try).
        """
        if attempt == 0:
            return 0.0
        raw = min(self.base_delay * (self.backoff_factor ** (attempt - 1)), self.max_delay)
        return random.uniform(0.0, raw) if self.jitter else raw


# ---------------------------------------------------------------------------
# Decorator
# ---------------------------------------------------------------------------

def with_retry(config: RetryConfig | None = None) -> Callable:
    """
    Decorator factory.  Wraps a function with retry logic described by
    *config* (defaults to RetryConfig() if not supplied).

    The decorated function NEVER raises — on exhausted retries it returns a
    structured error string that CrewAI agents can parse and reason about.

    Example error strings returned on failure:
        "[TOOL_ERROR | attempt 3/3] ConnectionError: timed out — fetch_multi_timeframe_market_data(TSLA)"
        "[TOOL_ERROR | terminal] ValueError: No price data found for 'ZZZZ' — tool_options_chain(ZZZZ)"
    """
    if config is None:
        config = RetryConfig()

    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args, **kwargs) -> str:
            tool_name = fn.__name__
            # Build a compact call signature for error messages
            sig_args = ", ".join(
                [repr(a) for a in args] +
                [f"{k}={v!r}" for k, v in kwargs.items()]
            )
            call_repr = f"{tool_name}({sig_args})"

            last_exc: BaseException | None = None

            for attempt in range(config.max_attempts):
                delay = config.sleep_for(attempt)
                if delay > 0:
                    logger.info(
                        "[retry] %s — attempt %d/%d, sleeping %.2fs",
                        call_repr,
                        attempt + 1,
                        config.max_attempts,
                        delay,
                    )
                    time.sleep(delay)

                try:
                    result = fn(*args, **kwargs)
                    if attempt > 0:
                        logger.info("[retry] %s succeeded on attempt %d.", call_repr, attempt + 1)
                    return result

                except _TERMINAL_EXCEPTIONS as exc:
                    # These are programming errors or bad inputs — no point retrying.
                    logger.warning("[tool] Terminal error in %s: %s", call_repr, exc)
                    return (
                        f"[TOOL_ERROR | terminal] {type(exc).__name__}: {exc} "
                        f"— {call_repr}"
                    )

                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    is_retryable = isinstance(exc, config.retryable_exceptions)
                    level = logging.WARNING if is_retryable else logging.ERROR
                    logger.log(
                        level,
                        "[tool] %s on attempt %d/%d in %s: %s",
                        "Retryable error" if is_retryable else "Non-retryable error",
                        attempt + 1,
                        config.max_attempts,
                        call_repr,
                        exc,
                    )

                    # Non-retryable unknown exceptions also short-circuit.
                    if not is_retryable:
                        return (
                            f"[TOOL_ERROR | non-retryable] {type(exc).__name__}: {exc} "
                            f"— {call_repr}"
                        )

            # Exhausted all attempts
            logger.error(
                "[tool] All %d attempts failed for %s. Last error: %s",
                config.max_attempts,
                call_repr,
                last_exc,
            )
            return (
                f"[TOOL_ERROR | attempt {config.max_attempts}/{config.max_attempts}] "
                f"{type(last_exc).__name__}: {last_exc} — {call_repr}"
            )

        return wrapper
    return decorator
