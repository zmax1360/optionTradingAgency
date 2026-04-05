"""
explain.py
~~~~~~~~~~
Deterministic narrative explainer for signal scoring results.

No LLM, no API calls. Reads the SignalScore and PreflightResult already
computed by the pipeline and produces a plain-English breakdown that tells
the trader exactly:
  - What each signal value means in context
  - Why it passed or failed
  - What specific threshold would flip it
  - What to watch for before re-running

Used by the --explain flag in options_trading_crew.py.
"""

from __future__ import annotations

from signal_scoring import SignalScore, RSI_OVERSOLD, RSI_OVERBOUGHT, VOLUME_MULTIPLIER, MIN_SIGNALS
from preflight import PreflightResult


def explain_score(score: SignalScore, preflight: PreflightResult, ticker: str) -> str:
    """
    Build the full --explain narrative for *ticker* from already-computed results.
    Returns a markdown-ready string printed to stdout and appended to the report.
    """
    lines: list[str] = []

    lines.append(f"## Signal Explanation — {ticker}")
    lines.append("")
    lines.append(
        f"Score is **{score.total}/5** ({score.confidence} confidence). "
        f"Need **{MIN_SIGNALS}/5** to trigger a trade. "
        + (_gap_summary(score) if score.total < MIN_SIGNALS else "")
    )
    lines.append("")

    # Per-signal explanations
    lines.append("### Signal breakdown\n")
    lines.append(_explain_price_action(score))
    lines.append(_explain_rsi(score))
    lines.append(_explain_macd(score))
    lines.append(_explain_volume(score))
    lines.append(_explain_sr_oi(score))

    # Pre-flight context
    lines.append("### Pre-flight context\n")
    lines.append(_explain_preflight(preflight))

    # What to watch
    if score.verdict == "NO TRADE":
        lines.append("### What to watch for\n")
        lines.append(_watch_list(score, ticker))

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Per-signal narrators
# ---------------------------------------------------------------------------

def _explain_price_action(score: SignalScore) -> str:
    note = score.price_action_note
    passed = score.price_action is True

    if passed:
        return (
            f"**Price action `[+]`** — {note}.\n"
            "A full-body candle shows directional conviction — the session's open-to-close "
            "move dominated the wicks, meaning buyers (or sellers) were in control all day.\n"
        )

    # Parse body ratio from note if present
    ratio_str = ""
    if "body ratio" in note:
        try:
            ratio_str = note.split("body ratio")[1].split(")")[0].strip().lstrip("(")
        except Exception:
            pass

    return (
        f"**Price action `[-]`** — {note}.\n"
        f"The candle's body covered {ratio_str or 'less than 60%'} of its total range. "
        "A small body relative to the wicks signals indecision — buyers and sellers are "
        "fighting to a draw intraday. Entering options on an indecision candle means paying "
        "full premium for a move that the market itself isn't committed to.\n"
    )


def _explain_rsi(score: SignalScore) -> str:
    note = score.rsi_note
    passed = score.rsi is True

    # Extract RSI value from note
    rsi_val = None
    try:
        rsi_val = float(note.split("RSI")[1].split("—")[0].strip())
    except Exception:
        pass

    if passed:
        direction = "oversold — a bounce setup for calls" if rsi_val and rsi_val <= RSI_OVERSOLD \
            else "overbought — a fade setup for puts"
        return (
            f"**RSI `[+]`** — {note}.\n"
            f"RSI at {rsi_val:.1f} is {direction}. This is a mean-reversion edge: "
            "statistically, extreme RSI readings tend to snap back, making options cheaper "
            "relative to the expected move.\n"
        )

    neutral_val = f"{rsi_val:.1f}" if rsi_val else "neutral"
    return (
        f"**RSI `[-]`** — {note}.\n"
        f"RSI at {neutral_val} is in the middle of its range. There is no mean-reversion "
        f"edge here. Buying options with RSI near 50 means paying full premium when the "
        f"stock could drift either way. The filter requires RSI ≤{RSI_OVERSOLD:.0f} for "
        f"calls or ≥{RSI_OVERBOUGHT:.0f} for puts.\n"
    )


def _explain_macd(score: SignalScore) -> str:
    note = score.macd_note
    passed = score.macd is True

    if passed:
        return (
            f"**MACD `[+]`** — {note}.\n"
            "A fresh MACD crossover with an expanding histogram means momentum is just "
            "starting to shift — you're catching the move early, not chasing it.\n"
        )

    if "crossed but" in note.lower():
        return (
            f"**MACD `[-]`** — {note}.\n"
            "The lines crossed but the histogram bar shrank — momentum is stalling right "
            "at the crossover. This is a common false signal in choppy markets. "
            "Wait for the histogram to expand on the next candle before considering entry.\n"
        )

    # Parse MACD vs signal from note
    macd_val = signal_val = None
    try:
        macd_val   = float(note.split("MACD")[1].split("vs")[0].strip())
        signal_val = float(note.split("signal")[1].strip())
    except Exception:
        pass

    if macd_val is not None and signal_val is not None:
        gap    = abs(macd_val - signal_val)
        closer = "narrowing" if macd_val > signal_val else "still diverging"
        return (
            f"**MACD `[-]`** — {note}.\n"
            f"No crossover yet. The gap between MACD ({macd_val:.4f}) and signal "
            f"({signal_val:.4f}) is {gap:.4f} — {closer}. "
            "A crossover without an expanding histogram still won't pass; "
            "you need both simultaneously.\n"
        )

    return (
        f"**MACD `[-]`** — {note}.\n"
        "No fresh crossover detected. MACD confirms trend direction but not momentum "
        "shift — not enough to justify an options entry on its own.\n"
    )


def _explain_volume(score: SignalScore) -> str:
    note = score.volume_note
    passed = score.volume is True

    # Parse ratio from note
    ratio = None
    try:
        ratio = float(note.split("=")[1].split("×")[0].strip())
    except Exception:
        pass

    if passed:
        return (
            f"**Volume `[+]`** — {note}.\n"
            f"A volume spike of {ratio:.1f}× average confirms that institutional money "
            "is participating in the move — not just retail noise. High-volume breakouts "
            "and reversals are far more likely to follow through.\n"
        )

    ratio_str = f"{ratio:.1f}×" if ratio else "below threshold"
    needed    = f"{VOLUME_MULTIPLIER}×"
    return (
        f"**Volume `[-]`** — {note}.\n"
        f"Volume at {ratio_str} the 20-day average is routine flow, not conviction. "
        f"Low-volume moves on swing timeframes fail constantly — the stock drifts back "
        f"within a day or two and theta decay does the rest. "
        f"The filter requires {needed} the average.\n"
    )


def _explain_sr_oi(score: SignalScore) -> str:
    note = score.sr_oi_note
    passed = score.sr_oi is True

    if passed:
        return (
            f"**S/R + OI `[+]`** — {note}.\n"
            "Price is near a well-defined level with meaningful open interest at nearby "
            "strikes. Heavy OI creates a gravitational pull — market makers defending "
            "those strikes can act as both a ceiling (resistance) and a floor (support). "
            "A confirmed break of that level tends to accelerate.\n"
        )

    parts = []
    if "not within" in note:
        parts.append(
            "Price is not close enough to a key level (20-day high or low). "
            "Trading options away from structure means no natural magnet to pull "
            "the stock to your strike."
        )
    if "OI" in note and "unavailable" not in note and "contracts" in note:
        parts.append(
            "Near-ATM open interest is below the 500-contract threshold — "
            "thin OI means wide bid-ask spreads and poor fills on the option itself."
        )

    explanation = " ".join(parts) if parts else note

    return (
        f"**S/R + OI `[-]`** — {note}.\n"
        f"{explanation}\n"
    )


# ---------------------------------------------------------------------------
# Pre-flight narrative
# ---------------------------------------------------------------------------

def _explain_preflight(preflight: PreflightResult) -> str:
    lines = []

    if preflight.earnings_date:
        days = preflight.earnings_days_away
        if days is not None and days <= 14:
            lines.append(
                f"**Earnings in {days} day(s)** ({preflight.earnings_date}). "
                "IV is already pricing in the event — you may be buying inflated premium. "
                "If this is a pre-earnings play, size down to half."
            )
        else:
            lines.append(
                f"**Earnings:** {preflight.earnings_date} ({days} days away) — "
                "far enough out that IV is not materially inflated by the event."
            )
    else:
        lines.append("**Earnings:** date unavailable — treat as unknown event risk.")

    if preflight.ivr is not None:
        lines.append(f"**IVR:** {preflight.iv_strategy_note}")

    if preflight.spy_note:
        lines.append(f"**SPY:** {preflight.spy_note}")

    for w in preflight.warnings:
        lines.append(f"**Warning:** {w}")

    return "\n".join(f"- {l}" for l in lines) + "\n"


# ---------------------------------------------------------------------------
# Watch list
# ---------------------------------------------------------------------------

def _watch_list(score: SignalScore, ticker: str) -> str:
    items = []

    if not score.price_action:
        items.append(
            f"**Price action:** a daily close where the candle body is ≥60% of the day's "
            f"range — a clean directional candle, not a doji or spinning top."
        )

    if not score.rsi:
        items.append(
            f"**RSI:** a reading ≤{RSI_OVERSOLD:.0f} to set up a call, "
            f"or ≥{RSI_OVERBOUGHT:.0f} to set up a put. "
            "From RSI ~50, this typically takes 3–7 sessions of sustained directional movement."
        )

    if not score.macd:
        if "crossed but" in (score.macd_note or "").lower():
            items.append(
                "**MACD:** the crossover already happened — watch for the histogram bar "
                "to expand on the next session. If it does, that's your confirmation."
            )
        else:
            items.append(
                "**MACD:** a fresh signal-line crossover where the histogram bar is "
                "visibly larger than the prior bar. Both conditions must be true on the same candle."
            )

    if not score.volume:
        try:
            avg = float(score.volume_note.split("avg")[0].split("(")[1].replace(",", "").strip())
            needed = int(avg * VOLUME_MULTIPLIER)
            items.append(
                f"**Volume:** a session with ≥{needed:,} shares traded "
                f"({VOLUME_MULTIPLIER}× the ~{avg:,.0f} 20-day average). "
                "Usually driven by a catalyst — news, analyst upgrade, macro event."
            )
        except Exception:
            items.append(
                f"**Volume:** a session with ≥{VOLUME_MULTIPLIER}× the 20-day average. "
                "Usually driven by a catalyst."
            )

    if not score.sr_oi:
        items.append(
            "**S/R + OI:** price moving within 2% of the 20-day high or low, "
            "with near-ATM open interest ≥500 contracts. Check again after a multi-day trend."
        )

    if not items:
        return "All signals are close — re-run tomorrow after the next session closes.\n"

    result = f"Re-run `python options_trading_crew.py --ticker {ticker}` after:\n\n"
    result += "\n".join(f"- {item}" for item in items)
    result += "\n"
    return result


# ---------------------------------------------------------------------------
# Summary helper
# ---------------------------------------------------------------------------

def _gap_summary(score: SignalScore) -> str:
    needed = MIN_SIGNALS - score.total
    return f"Need **{needed} more signal{'s' if needed > 1 else ''}** to fire."
