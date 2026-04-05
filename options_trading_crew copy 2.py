#!/usr/bin/env python3
"""
CrewAI swing options analysis pipeline — signal-driven edition.

Run:
  python options_trading_crew.py
  python options_trading_crew.py --ticker TSLA
  OPENAI_MODEL=gpt-4o python options_trading_crew.py -t MSFT

Pipeline order:
  1. Pre-flight gate   — earnings / IVR / SPY checks. Abort if earnings too close.
  2. Signal scoring    — deterministic 5-signal evaluation (runs before the crew).
  3. CrewAI crew       — 4 agents deepen the analysis anchored to the score.
  4. Output            — signal card (top) + full markdown report (below).

Requires OPENAI_API_KEY in environment (see .env.example).
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path

from crewai import Agent, Crew, Process, Task
from crewai.tools import tool
from dotenv import load_dotenv

from explain import explain_score
from preflight import run_preflight
from retry_tools import RetryConfig, with_retry
from signal_scoring import score_signals
from tools import (
    analyze_technical_indicators,
    fetch_multi_timeframe_market_data,
    fetch_news_and_context,
    fetch_options_chain_summary,
)

# ---------------------------------------------------------------------------
# Logging / env
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

load_dotenv()


def _require_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        logger.error("Missing OPENAI_API_KEY. Copy .env.example to .env and set your key.")
        sys.exit(1)


def _llm_model() -> str:
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()


def _sanitize_ticker(raw: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9.\-]", "", raw.strip().upper())
    if not cleaned:
        raise ValueError(f"Invalid ticker symbol: {raw!r}")
    return cleaned


# ---------------------------------------------------------------------------
# Retry configs
# ---------------------------------------------------------------------------

_default_retry = RetryConfig()
_news_retry    = RetryConfig(max_attempts=4, base_delay=1.5, max_delay=20.0)


# ---------------------------------------------------------------------------
# CrewAI tools
# ---------------------------------------------------------------------------

@tool("fetch_multi_timeframe_market_data")
@with_retry(_default_retry)
def tool_multi_timeframe(ticker: str) -> str:
    """Fetches OHLCV across 1m, 5m, 15m, 1h, daily, and weekly bars plus quote metadata."""
    return fetch_multi_timeframe_market_data(ticker)


@tool("fetch_options_chain_summary")
@with_retry(_default_retry)
def tool_options_chain(ticker: str) -> str:
    """Loads the nearest options expiration; summarizes near-the-money calls/puts with IV and OI."""
    return fetch_options_chain_summary(ticker)


@tool("analyze_technical_indicators")
@with_retry(_default_retry)
def tool_technical_indicators(ticker: str) -> str:
    """Computes RSI, MACD, Bollinger Bands, ATR, SMA20/50 on daily data."""
    return analyze_technical_indicators(ticker)


@tool("fetch_news_and_context")
@with_retry(_news_retry)
def tool_news_context(ticker: str) -> str:
    """Recent yfinance headlines, earnings hints, company profile, heuristic sentiment, SPY snapshot."""
    return fetch_news_and_context(ticker)


# ---------------------------------------------------------------------------
# Shared instruction injected into every agent backstory
# ---------------------------------------------------------------------------

_TOOL_ERROR_INSTRUCTION = (
    "If a tool returns a string starting with '[TOOL_ERROR', include it verbatim "
    "under a 'Data Gaps' section, state what is missing, and continue with available data. "
    "Never invent data to fill gaps."
)

_SIGNAL_SCORE_INSTRUCTION = (
    "You have been given a pre-computed SIGNAL SCORE at the top of your context. "
    "Your analysis must be consistent with this score. Do not contradict it — "
    "deepen and explain it. If the score says NO TRADE, your section must support that verdict."
)


# ---------------------------------------------------------------------------
# Crew factory
# ---------------------------------------------------------------------------

def build_crew(
    *,
    preflight_summary: str,
    signal_context: str,
    verbose: bool = True,
) -> Crew:
    llm = _llm_model()

    shared_context = (
        f"\n\n{preflight_summary}\n\n"
        f"--- SIGNAL SCORE (pre-computed from live data) ---\n"
        f"{signal_context}\n"
        f"---------------------------------------------------\n"
    )

    data_specialist = Agent(
        role="Data Specialist",
        goal=(
            "Fetch accurate stock and options data across multiple timeframes, "
            "including price, volume, and options-chain IV/OI context."
        ),
        backstory=(
            "You are a meticulous market data engineer. You never invent numbers. "
            + _TOOL_ERROR_INSTRUCTION
            + shared_context
        ),
        tools=[tool_multi_timeframe, tool_options_chain],
        llm=llm,
        verbose=verbose,
        allow_delegation=False,
    )

    technical_expert = Agent(
        role="Technical Indicators Expert",
        goal=(
            "Calculate and interpret RSI, MACD, Bollinger Bands, ATR, and trend/momentum "
            "context for swing options trading."
        ),
        backstory=(
            "You are a quantitative analyst focused on swing options. You relate each "
            "indicator reading to the pre-computed signal score and explain WHY each "
            "signal passed or failed with specifics from the data. "
            + _TOOL_ERROR_INSTRUCTION
            + _SIGNAL_SCORE_INSTRUCTION
            + shared_context
        ),
        tools=[tool_technical_indicators],
        llm=llm,
        verbose=verbose,
        allow_delegation=False,
    )

    news_agent = Agent(
        role="Market News & Sentiment Analyst",
        goal=(
            "Summarize recent news, earnings timing, and heuristic sentiment, "
            "and relate findings to IV and event risk."
        ),
        backstory=(
            "You connect headlines and scheduled events to options pricing. "
            "You flag how news either supports or weakens the pre-computed signal verdict. "
            + _TOOL_ERROR_INSTRUCTION
            + _SIGNAL_SCORE_INSTRUCTION
            + shared_context
        ),
        tools=[tool_news_context],
        llm=llm,
        verbose=verbose,
        allow_delegation=False,
    )

    strategist = Agent(
        role="Senior Options Strategist",
        goal=(
            "Synthesize data, technicals, and news into a final swing options recommendation "
            "that is fully consistent with the pre-computed signal score and pre-flight results."
        ),
        backstory=(
            "You are a senior derivatives strategist for swing traders. "
            "The signal card verdict is your anchor — your job is to explain, "
            "size, and risk-manage it, not to override it. "
            "If the score says NO TRADE, recommend NO TRADE and explain why signals failed. "
            "If the score says BUY CALL or BUY PUT, specify the structure, strike zone, "
            "expiry range, and exit rules. "
            + _SIGNAL_SCORE_INSTRUCTION
            + shared_context
        ),
        tools=[],
        llm=llm,
        verbose=verbose,
        allow_delegation=False,
    )

    # -----------------------------------------------------------------------
    # Tasks
    # -----------------------------------------------------------------------

    task_data = Task(
        description=(
            "For ticker **{ticker}**, retrieve:\n"
            "1) Multi-timeframe OHLCV (fetch_multi_timeframe_market_data)\n"
            "2) Nearest-expiration options chain with IV and OI (fetch_options_chain_summary)\n\n"
            "Your pre-flight context and signal score are in your backstory. "
            "Cross-reference the raw data with the pre-computed signal score — "
            "note any discrepancies between the live tool output and the score.\n"
            "Flag [TOOL_ERROR] strings verbatim under 'Data Gaps'."
        ),
        expected_output=(
            "Structured data report for {ticker}: multi-timeframe prices/volumes, "
            "options chain metrics, and any data gaps. Note alignment with signal score."
        ),
        agent=data_specialist,
    )

    task_technical = Task(
        description=(
            "For **{ticker}**, call analyze_technical_indicators.\n\n"
            "For EACH of the 5 signals in the pre-computed score, provide the exact "
            "indicator values that explain why it passed or failed:\n"
            "- Price action: last candle body ratio, close vs prev close\n"
            "- RSI: current value vs 35/65 thresholds\n"
            "- MACD: line vs signal, histogram direction\n"
            "- Volume: last vs 20-day average ratio\n"
            "- S/R proximity: distance from 20d high/low\n\n"
            "Tie each finding to swing options implications "
            "(ATR for premium sizing, Bollinger for mean-reversion vs breakout context)."
        ),
        expected_output=(
            "Signal-by-signal technical breakdown for {ticker} with exact values, "
            "pass/fail per signal, and options-relevant implications."
        ),
        agent=technical_expert,
        context=[task_data],
    )

    task_news = Task(
        description=(
            "For **{ticker}**, call fetch_news_and_context.\n\n"
            "Address these specifically:\n"
            "1) Does any news catalyst support or contradict the signal verdict?\n"
            "2) Is there an earnings event not caught by pre-flight (check headlines)?\n"
            "3) Does the SPY backdrop (from pre-flight) align with the trade direction?\n"
            "4) Would you raise or lower confidence based on news alone? Why?\n\n"
            "Flag [TOOL_ERROR] strings verbatim under 'Data Gaps'."
        ),
        expected_output=(
            "News and sentiment synthesis for {ticker}: catalyst alignment with signal, "
            "event risk check, SPY context, and confidence adjustment (if any)."
        ),
        agent=news_agent,
        context=[task_data, task_technical],
    )

    task_review = Task(
        description=(
            "You are the final reviewer for **{ticker}**.\n\n"
            "The pre-computed signal card verdict is your anchor. "
            "Write the full report in this exact structure:\n\n"
            "## Signal Card\n"
            "   Reproduce the signal card from your context verbatim.\n\n"
            "## Executive Summary\n"
            "   One paragraph: verdict, confidence, and the single most important reason.\n\n"
            "## Signal Breakdown\n"
            "   One bullet per signal: name, PASS/FAIL, value, options implication.\n\n"
            "## Pre-Flight Context\n"
            "   Earnings status, IVR guidance, SPY trend alignment.\n\n"
            "## Trade Structure\n"
            "   If BUY CALL or BUY PUT:\n"
            "   - Option type and direction\n"
            "   - Strike zone (ATM / 1 OTM / spread if IVR > 80)\n"
            "   - Expiry target (21–35 days — no weeklies)\n"
            "   - Max premium to pay (qualitative: 'no more than 2% of portfolio')\n"
            "   - Entry trigger (what needs to happen on the open)\n"
            "   - Stop rule (what invalidates the trade)\n"
            "   - Profit target (1.5× to 2× premium paid)\n"
            "   If NO TRADE: explain exactly which signals failed and what to watch for.\n\n"
            "## Key Risks\n"
            "   Include any data gaps as explicit risks. "
            "Downgrade confidence to LOW if gaps exist.\n\n"
            "## Disclaimer\n"
            "   This report is for informational and educational purposes only. "
            "It does not constitute financial advice. Options trading involves "
            "substantial risk of loss including loss of the entire premium paid. "
            "Past signal performance does not guarantee future results. "
            "Always consult a qualified financial professional before trading."
        ),
        expected_output=(
            "Complete swing options report for {ticker} following the exact section "
            "structure above, anchored to the pre-computed signal score."
        ),
        agent=strategist,
        context=[task_data, task_technical, task_news],
    )

    return Crew(
        agents=[data_specialist, technical_expert, news_agent, strategist],
        tasks=[task_data, task_technical, task_news, task_review],
        process=Process.sequential,
        verbose=verbose,
    )


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _save_report(ticker: str, content: str) -> Path:
    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"{ticker}_{ts}.md"
    path.write_text(content)
    logger.info("Report saved → %s", path)
    return path


def _print_abort(ticker: str, reason: str) -> None:
    print("\n" + "=" * 60)
    print(f"  SIGNAL CARD — {ticker}")
    print("=" * 60)
    print("  VERDICT:     NO TRADE")
    print("  CONFIDENCE:  — (pre-flight abort)")
    print(f"  REASON:      {reason}")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Swing options analysis crew with signal scoring.",
    )
    parser.add_argument(
        "-t", "--ticker",
        default=os.getenv("DEFAULT_TICKER", "AAPL"),
        help="Stock ticker symbol (default: AAPL). Example: TSLA",
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Reduce agent verbosity.",
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Skip pre-flight checks (for testing).",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Print plain-English breakdown of every signal result, including NO TRADE days.",
    )
    return parser.parse_args()


def main() -> None:
    args    = parse_args()
    verbose = not args.quiet
    explain = args.explain

    try:
        ticker = _sanitize_ticker(args.ticker)
    except ValueError as exc:
        logger.error("Ticker validation failed: %s", exc)
        sys.exit(1)

    _require_api_key()
    logger.info("Starting pipeline for %s (model=%s)", ticker, _llm_model())

    # ------------------------------------------------------------------
    # Step 1 — Pre-flight gate
    # ------------------------------------------------------------------
    if args.skip_preflight:
        from preflight import PreflightResult
        preflight = PreflightResult(ticker=ticker)
        preflight.warnings.append("Pre-flight skipped via --skip-preflight flag.")
    else:
        logger.info("Running pre-flight checks...")
        preflight = run_preflight(ticker)

    if preflight.abort:
        _print_abort(ticker, preflight.abort_reason)
        _save_report(ticker, f"# NO TRADE — {ticker}\n\n{preflight.abort_reason}\n")
        sys.exit(0)

    # ------------------------------------------------------------------
    # Step 2 — Signal scoring
    # ------------------------------------------------------------------
    logger.info("Scoring signals...")
    score = score_signals(ticker, preflight_ivr=preflight.ivr)

    signal_card    = score.signal_card(ticker)
    signal_context = score.scoring_context()

    print("\n" + signal_card + "\n")

    # ------------------------------------------------------------------
    # Step 3 — Crew (only if there's a potential trade or MEDIUM+ confidence)
    # ------------------------------------------------------------------
    if score.verdict == "NO TRADE" and score.total < 2:
        logger.info("Score %d/5 — skipping crew, insufficient signal.", score.total)

        explain_block = ""
        if explain:
            explain_block = "\n" + explain_score(score, preflight, ticker) + "\n"
            print(explain_block)

        report = (
            f"# {ticker} — NO TRADE\n\n"
            f"```\n{signal_card}\n```\n\n"
            f"**Signal score {score.total}/5** — fewer than 2 signals aligned. "
            f"No crew analysis warranted.\n\n"
            f"## Signals that failed\n"
            f"- Price action: {score.price_action_note}\n"
            f"- RSI: {score.rsi_note}\n"
            f"- MACD: {score.macd_note}\n"
            f"- Volume: {score.volume_note}\n"
            f"- S/R + OI: {score.sr_oi_note}\n"
            + explain_block
        )
        _save_report(ticker, report)
        return

    logger.info("Score %d/5 (%s) — running crew analysis...", score.total, score.confidence)

    crew = build_crew(
        preflight_summary=preflight.summary(),
        signal_context=signal_context,
        verbose=verbose,
    )

    try:
        result = crew.kickoff(inputs={"ticker": ticker})
    except Exception as exc:
        logger.exception("Crew run failed: %s", exc)
        print(f"\n[ERROR] Crew execution failed: {exc}\n", file=sys.stderr)
        sys.exit(1)

    # ------------------------------------------------------------------
    # Step 4 — Output
    # ------------------------------------------------------------------
    full_output = (
        f"```\n{signal_card}\n```\n\n"
        + str(result)
        + (("\n\n" + explain_score(score, preflight, ticker)) if explain else "")
    )

    print("\n" + "=" * 72)
    print(f"FULL REPORT — {ticker}")
    print("=" * 72 + "\n")
    print(full_output)

    _save_report(ticker, full_output)


if __name__ == "__main__":
    main()