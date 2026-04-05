#!/usr/bin/env python3
"""
CrewAI multi-agent options analysis pipeline (sequential).

Run:
  python options_trading_crew.py
  python options_trading_crew.py --ticker TSLA
  OPENAI_MODEL=gpt-4o python options_trading_crew.py -t MSFT

Requires OPENAI_API_KEY in environment (see .env.example).

Retry tuning via environment variables (all optional):
  TOOL_RETRY_MAX_ATTEMPTS  — total attempts per tool call (default: 3)
  TOOL_RETRY_BASE_DELAY    — initial backoff in seconds (default: 1.0)
  TOOL_RETRY_MAX_DELAY     — backoff ceiling in seconds (default: 15.0)
  TOOL_RETRY_BACKOFF       — exponential multiplier (default: 2.0)
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys

from crewai import Agent, Crew, Process, Task
from crewai.tools import tool
from dotenv import load_dotenv

from retry_tools import RetryConfig, with_retry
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
        logger.error(
            "Missing OPENAI_API_KEY. Copy .env.example to .env and set your key."
        )
        sys.exit(1)


def _llm_model() -> str:
    """OpenAI model id for CrewAI (uses OPENAI_API_KEY from the environment)."""
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()


def _sanitize_ticker(raw: str) -> str:
    """
    Normalise and validate a ticker symbol.
    Allows A-Z, 0-9, dot, and hyphen (covers BRK.B, BF-B, etc.).
    Raises ValueError for empty or clearly invalid input.
    """
    cleaned = re.sub(r"[^A-Z0-9.\-]", "", raw.strip().upper())
    if not cleaned:
        raise ValueError(f"Invalid ticker symbol: {raw!r}")
    return cleaned


# ---------------------------------------------------------------------------
# Retry configs — tune per tool based on upstream reliability profile
# ---------------------------------------------------------------------------

#: Default config: 3 attempts, 1 s base, 2× backoff, 15 s ceiling, full jitter.
_default_retry = RetryConfig()

#: News tool hits external endpoints and tends to be flakier — give it more room.
_news_retry = RetryConfig(max_attempts=4, base_delay=1.5, max_delay=20.0)


# ---------------------------------------------------------------------------
# CrewAI tools — @with_retry applied BEFORE @tool so CrewAI sees a clean fn
# ---------------------------------------------------------------------------

@tool("fetch_multi_timeframe_market_data")
@with_retry(_default_retry)
def tool_multi_timeframe(ticker: str) -> str:
    """Fetches OHLCV across 1m, 5m, 15m, 1h, daily, and weekly bars plus quote metadata (52w range, volume)."""
    return fetch_multi_timeframe_market_data(ticker)


@tool("fetch_options_chain_summary")
@with_retry(_default_retry)
def tool_options_chain(ticker: str) -> str:
    """Loads the nearest options expiration; summarizes near-the-money calls/puts with implied volatility and open interest."""
    return fetch_options_chain_summary(ticker)


@tool("analyze_technical_indicators")
@with_retry(_default_retry)
def tool_technical_indicators(ticker: str) -> str:
    """Computes RSI, MACD, Bollinger Bands, ATR, SMA20/50 and recent returns on daily data for options context."""
    return analyze_technical_indicators(ticker)


@tool("fetch_news_and_context")
@with_retry(_news_retry)
def tool_news_context(ticker: str) -> str:
    """Recent yfinance headlines, earnings hints, company profile fields, heuristic headline tilt, and SPY snapshot."""
    return fetch_news_and_context(ticker)


# ---------------------------------------------------------------------------
# Agent error-awareness instructions (injected into backstory)
# ---------------------------------------------------------------------------

_TOOL_ERROR_INSTRUCTION = (
    "If a tool returns a string starting with '[TOOL_ERROR', log the error verbatim "
    "in your output under a 'Data Gaps' section, state clearly what data is missing, "
    "and continue with the information you do have. Never invent data to fill gaps."
)


# ---------------------------------------------------------------------------
# Crew factory
# ---------------------------------------------------------------------------

def build_crew(*, verbose: bool = True) -> Crew:
    """
    Four agents, four sequential tasks.
    """
    llm = _llm_model()

    data_specialist = Agent(
        role="Data Specialist",
        goal=(
            "Fetch accurate stock and options data across multiple timeframes (1m, 5m, 15m, 1h, "
            "daily, weekly), including price, volume, and options-chain IV/OI context."
        ),
        backstory=(
            "You are a meticulous market data engineer. You never invent numbers—you use tools, "
            "report what is returned, and clearly note gaps or errors from the data provider. "
            + _TOOL_ERROR_INSTRUCTION
        ),
        tools=[tool_multi_timeframe, tool_options_chain],
        llm=llm,
        verbose=verbose,
        allow_delegation=False,
    )

    technical_expert = Agent(
        role="Technical Indicators Expert",
        goal=(
            "Calculate and interpret RSI, MACD, Bollinger Bands, ATR, and trend/momentum context "
            "for options trading (overbought/oversold, volatility expansion/contraction)."
        ),
        backstory=(
            "You are a quantitative analyst focused on options. You relate indicator readings to "
            "volatility and directional risk, not generic stock tips. "
            + _TOOL_ERROR_INSTRUCTION
        ),
        tools=[tool_technical_indicators],
        llm=llm,
        verbose=verbose,
        allow_delegation=False,
    )

    news_agent = Agent(
        role="Market News & Sentiment Analyst",
        goal=(
            "Summarize recent news, earnings timing, and heuristic sentiment for the ticker "
            "and relate findings to implied volatility and event risk for options."
        ),
        backstory=(
            "You connect headlines and scheduled events to options pricing dynamics. You flag "
            "uncertainty, catalysts, and macro context (e.g. SPY) when relevant. "
            + _TOOL_ERROR_INSTRUCTION
        ),
        tools=[tool_news_context],
        llm=llm,
        verbose=verbose,
        allow_delegation=False,
    )

    strategist = Agent(
        role="Senior Options Strategist (Reviewer)",
        goal=(
            "Integrate data, technicals, and news; identify risks and opportunities; recommend "
            "specific options structures or a no-trade stance with rationale and risk controls."
        ),
        backstory=(
            "You are a senior derivatives strategist. You synthesize team outputs, challenge weak "
            "assumptions, and produce actionable, risk-aware trade ideas for retail-style readers. "
            "When prior agents report data gaps, explicitly factor those gaps into your confidence "
            "levels — missing data is a risk, not a footnote."
        ),
        tools=[],
        llm=llm,
        verbose=verbose,
        allow_delegation=False,
    )

    task_data = Task(
        description=(
            "For ticker **{ticker}**, use tools to retrieve:\n"
            "1) Multi-timeframe OHLCV and quote context (fetch_multi_timeframe_market_data).\n"
            "2) Nearest-expiration options chain summary with IV and OI (fetch_options_chain_summary).\n"
            "Call each tool once with the exact ticker symbol {ticker}.\n"
            "Produce a structured text summary: per-timeframe latest price/volume, data limitations, "
            "and options snapshot (ATM region, IV/OI highlights).\n"
            "If a tool returns a [TOOL_ERROR ...] string, include it verbatim under 'Data Gaps'."
        ),
        expected_output=(
            "A clear, factual data report for {ticker} with sections for multi-timeframe prices/volumes "
            "and options-chain metrics. Explicitly state if any interval or field is missing."
        ),
        agent=data_specialist,
    )

    task_technical = Task(
        description=(
            "For **{ticker}**, call analyze_technical_indicators with ticker {ticker}. "
            "Explain RSI, MACD vs signal, Bollinger location, ATR as % of price, and SMA20 vs SMA50 "
            "in plain language. Tie each insight to options-relevant implications (e.g. elevated ATR "
            "→ higher premium; overbought RSI → shorter-dated call risk).\n"
            "If a tool returns a [TOOL_ERROR ...] string, include it verbatim under 'Data Gaps' "
            "and note which indicators could not be computed."
        ),
        expected_output=(
            "Indicator interpretation for {ticker} with bullet-style signals: bias (bullish/bearish/neutral), "
            "volatility context, and what it suggests for option buyers vs sellers."
        ),
        agent=technical_expert,
        context=[task_data],
    )

    task_news = Task(
        description=(
            "For **{ticker}**, call fetch_news_and_context with {ticker}. Summarize headline themes, "
            "earnings or event risk, and the SPY backdrop. Comment on how news might affect IV and skew "
            "for this name versus a generic read.\n"
            "If a tool returns a [TOOL_ERROR ...] string, include it verbatim under 'Data Gaps' "
            "and clearly flag the elevated uncertainty this creates for sentiment analysis."
        ),
        expected_output=(
            "News and sentiment synthesis for {ticker}: key stories, event risk, heuristic sentiment, "
            "and likely impact on options pricing/volatility."
        ),
        agent=news_agent,
        context=[task_data, task_technical],
    )

    task_review = Task(
        description=(
            "You are the final reviewer for **{ticker}**. You have the outputs from data, technicals, "
            "and news in context. Synthesize them into one cohesive options-oriented report.\n\n"
            "Your report MUST include these sections with headings:\n"
            "## Executive Summary\n"
            "## Synthesis of Findings (Data + Technicals + News)\n"
            "## Key Risks\n"
            "   - Include data gaps flagged by prior agents as explicit risks\n"
            "## Opportunities\n"
            "## Recommended Strategy\n"
            "   - Name 1–3 concrete structures (e.g. long call/put, vertical spread, iron condor, straddle/strangle, calendar, or NO TRADE)\n"
            "   - For each: rationale tied to evidence, confidence (LOW / MEDIUM / HIGH), legs/strikes/expirations only as justified by data (use ranges if unsure)\n"
            "   - Downgrade confidence to LOW if any data gaps were reported\n"
            "## Risk Management & Position Sizing\n"
            "   - Max risk as % of portfolio (qualitative is fine), exit rules, vega/theta awareness\n"
            "## Disclaimer\n"
            "   This report is for informational purposes only and does not constitute financial advice. "
            "Options trading involves substantial risk of loss. Always consult a qualified financial "
            "professional before making investment decisions.\n\n"
            "Be explicit when data is thin or contradictory. If edge is weak, prefer NO TRADE."
        ),
        expected_output=(
            "A single markdown-ready analysis report for {ticker} with the sections above, including "
            "confidence levels and risk management notes."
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the CrewAI options analysis crew for a US equity ticker.",
    )
    parser.add_argument(
        "-t",
        "--ticker",
        default=os.getenv("DEFAULT_TICKER", "AAPL"),
        help='Stock ticker symbol (default: AAPL or DEFAULT_TICKER env). Example: "TSLA"',
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Reduce Crew/agent verbosity (logging still INFO).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    try:
        ticker = _sanitize_ticker(args.ticker)
    except ValueError as exc:
        logger.error("Ticker validation failed: %s", exc)
        sys.exit(1)

    verbose = not args.quiet

    _require_api_key()

    logger.info(
        "Starting crew for ticker=%s (model=%s)",
        ticker,
        os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    )

    crew = build_crew(verbose=verbose)

    try:
        result = crew.kickoff(inputs={"ticker": ticker})
    except Exception as exc:  # noqa: BLE001 — surface clean message to CLI
        logger.exception("Crew run failed: %s", exc)
        print(f"\n[ERROR] Crew execution failed: {exc}\n", file=sys.stderr)
        sys.exit(1)

    print("\n" + "=" * 72)
    print(f"FINAL OUTPUT — {ticker}")
    print("=" * 72 + "\n")
    print(result)


if __name__ == "__main__":
    main()
