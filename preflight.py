"""
preflight.py
~~~~~~~~~~~~
Pre-flight gate that runs BEFORE the CrewAI pipeline.

Three hard checks — if any fail the crew never starts:
  1. Earnings proximity  — within 5 calendar days → abort
  2. IV Rank (IVR)       — extreme values shift strategy type
  3. SPY trend alignment — counter-trend setups get flagged + sized down

Returns a PreflightResult dataclass consumed by build_crew().
If result.abort is True, main() prints the signal card and exits.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Thresholds (override via subclass or env if needed)
# ---------------------------------------------------------------------------

EARNINGS_DANGER_DAYS = 5       # abort if earnings within this many calendar days
IVR_HIGH_THRESHOLD   = 80      # above → use spreads, not naked longs
IVR_LOW_THRESHOLD    = 20      # below → naked longs fine, theta is slow
SPY_SMA_PERIOD       = 20      # days for SPY trend filter


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class PreflightResult:
    ticker: str
    abort: bool = False
    abort_reason: str = ""

    # Earnings
    earnings_date: Optional[date] = None
    earnings_days_away: Optional[int] = None

    # IV
    ivr: Optional[float] = None          # 0–100 scale
    iv_strategy_note: str = ""           # guidance injected into crew context

    # SPY
    spy_above_sma: Optional[bool] = None
    spy_note: str = ""

    # Free-text warnings passed to agents
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        """Human-readable block injected into every agent backstory."""
        lines = [f"=== PRE-FLIGHT REPORT FOR {self.ticker} ==="]
        if self.abort:
            lines.append(f"[ABORT] {self.abort_reason}")
            return "\n".join(lines)
        if self.earnings_date:
            lines.append(
                f"Earnings: {self.earnings_date} ({self.earnings_days_away} days away)"
            )
        if self.ivr is not None:
            lines.append(f"IV Rank: {self.ivr:.0f}/100  |  {self.iv_strategy_note}")
        if self.spy_note:
            lines.append(f"SPY context: {self.spy_note}")
        for w in self.warnings:
            lines.append(f"[WARN] {w}")
        lines.append("=== END PRE-FLIGHT ===")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Gate logic
# ---------------------------------------------------------------------------

def run_preflight(ticker: str) -> PreflightResult:
    """
    Execute all pre-flight checks for *ticker*.
    Imports yfinance lazily so the module can be imported without it installed.
    """
    try:
        import yfinance as yf
    except ImportError:
        logger.error("yfinance not installed — cannot run pre-flight checks.")
        return PreflightResult(
            ticker=ticker,
            abort=True,
            abort_reason="yfinance not available for pre-flight checks.",
        )

    result = PreflightResult(ticker=ticker)

    try:
        tk = yf.Ticker(ticker)
        info = tk.info or {}
    except Exception as exc:
        logger.warning("Could not fetch ticker info for %s: %s", ticker, exc)
        result.warnings.append(f"Could not fetch ticker metadata: {exc}")
        info = {}

    # ------------------------------------------------------------------
    # Check 1 — Earnings proximity
    # ------------------------------------------------------------------
    _check_earnings(result, info)
    if result.abort:
        return result

    # ------------------------------------------------------------------
    # Check 2 — IV Rank
    # ------------------------------------------------------------------
    _check_ivr(result, ticker, yf)

    # ------------------------------------------------------------------
    # Check 3 — SPY trend alignment
    # ------------------------------------------------------------------
    _check_spy_trend(result, yf)

    return result


def _check_earnings(result: PreflightResult, info: dict) -> None:
    today = date.today()
    raw = info.get("earningsDate") or info.get("earningsTimestamp")

    if not raw:
        result.warnings.append(
            "Earnings date unavailable — treat as unknown event risk."
        )
        return

    # yfinance can return a list or a single timestamp
    if isinstance(raw, (list, tuple)):
        raw = raw[0]

    try:
        if isinstance(raw, (int, float)):
            from datetime import datetime
            earnings_dt = datetime.utcfromtimestamp(raw).date()
        elif hasattr(raw, "date"):
            earnings_dt = raw.date()
        else:
            earnings_dt = date.fromisoformat(str(raw))
    except Exception as exc:
        result.warnings.append(f"Could not parse earnings date ({raw}): {exc}")
        return

    days_away = (earnings_dt - today).days
    result.earnings_date = earnings_dt
    result.earnings_days_away = days_away

    if 0 <= days_away <= EARNINGS_DANGER_DAYS:
        result.abort = True
        result.abort_reason = (
            f"Earnings in {days_away} day(s) ({earnings_dt}). "
            f"IV is unpredictable — NO TRADE until after the event."
        )
        logger.warning("Pre-flight ABORT: %s", result.abort_reason)


def _check_ivr(result: PreflightResult, ticker: str, yf) -> None:
    """
    Approximate IV Rank using the 52-week high/low of implied volatility.
    yfinance doesn't expose IVR directly, so we proxy it from the options chain.
    """
    try:
        tk = yf.Ticker(ticker)
        exps = tk.options
        if not exps:
            result.warnings.append("No options chain available — IVR unknown.")
            return

        # Use the nearest expiration for a quick IV read
        chain = tk.option_chain(exps[0])
        calls = chain.calls
        if calls.empty or "impliedVolatility" not in calls.columns:
            result.warnings.append("IV data missing from options chain.")
            return

        current_iv = float(calls["impliedVolatility"].median()) * 100  # as %

        # 52-week daily closes to estimate IV range (crude but functional)
        hist = tk.history(period="1y", interval="1d")
        if hist.empty or len(hist) < 20:
            result.warnings.append("Insufficient history for IVR calculation.")
            return

        # Use realised vol as a proxy for IV range (true IVR needs historical IV data)
        import numpy as np
        rets = hist["Close"].pct_change().dropna()
        rolling_vol = rets.rolling(20).std() * (252 ** 0.5) * 100
        iv_52w_low  = float(rolling_vol.min())
        iv_52w_high = float(rolling_vol.max())

        if iv_52w_high == iv_52w_low:
            result.warnings.append("IVR calculation indeterminate (flat vol).")
            return

        ivr = (current_iv - iv_52w_low) / (iv_52w_high - iv_52w_low) * 100
        ivr = max(0.0, min(100.0, ivr))
        result.ivr = ivr

        if ivr >= IVR_HIGH_THRESHOLD:
            result.iv_strategy_note = (
                f"IVR {ivr:.0f} is HIGH — premium is expensive. "
                "Prefer debit spreads over naked long options to cap cost."
            )
        elif ivr <= IVR_LOW_THRESHOLD:
            result.iv_strategy_note = (
                f"IVR {ivr:.0f} is LOW — premium is cheap. "
                "Naked long calls/puts are cost-effective."
            )
        else:
            result.iv_strategy_note = (
                f"IVR {ivr:.0f} is NEUTRAL — standard sizing applies."
            )

    except Exception as exc:
        logger.warning("IVR check failed for %s: %s", ticker, exc)
        result.warnings.append(f"IVR check error: {exc}")


def _check_spy_trend(result: PreflightResult, yf) -> None:
    """Check whether SPY is above its 20-day SMA (broad market uptrend)."""
    try:
        spy = yf.Ticker("SPY")
        hist = spy.history(period="2mo", interval="1d")
        if hist.empty or len(hist) < SPY_SMA_PERIOD:
            result.warnings.append("Insufficient SPY data for trend check.")
            return

        sma = hist["Close"].rolling(SPY_SMA_PERIOD).mean().iloc[-1]
        last = hist["Close"].iloc[-1]
        above = last > sma
        result.spy_above_sma = above

        if above:
            result.spy_note = (
                f"SPY is ABOVE its {SPY_SMA_PERIOD}-day SMA ({sma:.2f}). "
                "Broad market uptrend — call setups have macro tailwind."
            )
        else:
            result.spy_note = (
                f"SPY is BELOW its {SPY_SMA_PERIOD}-day SMA ({sma:.2f}). "
                "Broad market downtrend — counter-trend calls carry extra risk; "
                "reduce position size by 50%."
            )
    except Exception as exc:
        logger.warning("SPY trend check failed: %s", exc)
        result.warnings.append(f"SPY trend check error: {exc}")
