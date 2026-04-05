#!/usr/bin/env python3
"""
CrewAI swing options analysis pipeline — Signal-Driven & Risk-First Edition.
"""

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

# Import your existing local modules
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
# Logging / Env / Helpers
# ---------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)
load_dotenv()

def _require_api_key():
    if not os.getenv("OPENAI_API_KEY"):
        logger.error("Missing OPENAI_API_KEY.")
        sys.exit(1)

def _llm_model():
    return os.getenv("OPENAI_MODEL", "gpt-4o").strip()

def _sanitize_ticker(raw: str) -> str:
    cleaned = re.sub(r"[^A-Z0-9.\-]", "", raw.strip().upper())
    if not cleaned: raise ValueError(f"Invalid ticker: {raw}")
    return cleaned

# ---------------------------------------------------------------------------
# CrewAI Tools (with Retry Wrappers)
# ---------------------------------------------------------------------------

_default_retry = RetryConfig()

@tool("fetch_multi_timeframe_market_data")
@with_retry(_default_retry)
def tool_multi_timeframe(ticker: str) -> str:
    """Fetches OHLCV across 1m, 5m, 15m, 1h, daily, and weekly bars."""
    return fetch_multi_timeframe_market_data(ticker)

@tool("fetch_options_chain_summary")
@with_retry(_default_retry)
def tool_options_chain(ticker: str) -> str:
    """Summarizes near-the-money calls/puts with IV, OI, and Bid/Ask spreads."""
    return fetch_options_chain_summary(ticker)

@tool("analyze_technical_indicators")
@with_retry(_default_retry)
def tool_technical_indicators(ticker: str) -> str:
    """Computes RSI, MACD, Bollinger Bands, and SMA20/50/200."""
    return analyze_technical_indicators(ticker)

@tool("fetch_news_and_context")
@with_retry(RetryConfig(max_attempts=4))
def tool_news_context(ticker: str) -> str:
    """Headlines, earnings hints, and SPY market backdrop."""
    return fetch_news_and_context(ticker)

# ---------------------------------------------------------------------------
# The Improved Crew Factory
# ---------------------------------------------------------------------------

def build_crew(*, preflight_summary: str, signal_context: str, verbose: bool = True) -> Crew:
    llm = _llm_model()

    shared_context = (
        f"\n\n{preflight_summary}\n\n"
        f"--- SIGNAL SCORE (pre-computed from live data) ---\n"
        f"{signal_context}\n"
        f"---------------------------------------------------\n"
    )

    # 1. Data & Liquidity Specialist
    data_specialist = Agent(
        role="Data & Liquidity Specialist",
        goal="Validate high-fidelity data and assess option liquidity (Bid/Ask spreads).",
        backstory="You are a data engineer. If Bid/Ask spreads are >5%, you flag it as a liquidity risk." + shared_context,
        tools=[tool_multi_timeframe, tool_options_chain],
        llm=llm,
        verbose=verbose,
    )

    # 2. Technical Confluence Analyst
    technical_expert = Agent(
        role="Technical Confluence Analyst",
        goal="Find alignment between indicators and timeframes (1h vs Daily).",
        backstory="You find confluence between RSI, MACD, and Price Action to support the signal." + shared_context,
        tools=[tool_technical_indicators],
        llm=llm,
        verbose=verbose,
    )

    # 3. Event Risk & Macro Analyst
    news_agent = Agent(
        role="Event Risk & Macro Analyst",
        goal="Identify catalysts (Earnings, CPI) and sector-wide trend contradictions.",
        backstory="You are the skeptic. You look for IV crush risks and macro reversals." + shared_context,
        tools=[tool_news_context],
        llm=llm,
        verbose=verbose,
    )

    # 4. Principal Options & Risk Strategist
    strategist = Agent(
        role="Principal Options & Risk Strategist",
        goal="Synthesize into a trade plan with strict 2:1 Reward/Risk math.",
        backstory="You are a veteran principal. You define the Point of Invalidation and strike selection." + shared_context,
        llm=llm,
        verbose=verbose,
        allow_delegation=True,
    )

    # Tasks
    task_data = Task(
        description="Fetch {ticker} data. Calculate ATM Bid-Ask spreads. Flag liquidity risks.",
        expected_output="Data report with spread analysis.",
        agent=data_specialist,
    )
    task_technical = Task(
        description="Analyze {ticker} technicals. Ensure 1h trend supports the Daily signal.",
        expected_output="Confluence report.",
        agent=technical_expert,
        context=[task_data],
    )
    task_news = Task(
        description="Check news for {ticker} and SPY. Identify any IV crush or sector risks.",
        expected_output="Risk synthesis.",
        agent=news_agent,
        context=[task_data, task_technical],
    )
    task_review = Task(
        description="Final Review for {ticker}. Provide exact Strike, Expiry, and 2:1 R/R math.",
        expected_output="Full professional swing trading plan.",
        agent=strategist,
        context=[task_data, task_technical, task_news],
    )

    return Crew(
        agents=[data_specialist, technical_expert, news_agent, strategist],
        tasks=[task_data, task_technical, task_news, task_review],
        process=Process.sequential,
        verbose=verbose,
        cache=True
    )

# ---------------------------------------------------------------------------
# Main Execution Loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--ticker", default="AAPL")
    args = parser.parse_args()

    _require_api_key()
    ticker = _sanitize_ticker(args.ticker)

    # 1. Pre-flight
    logger.info(f"Running pre-flight for {ticker}...")
    preflight = run_preflight(ticker)
    if preflight.abort:
        print(f"ABORT: {preflight.abort_reason}")
        return

    # 2. Scoring
    logger.info("Scoring signals...")
    score = score_signals(ticker, preflight_ivr=preflight.ivr)
    print(f"\n{score.signal_card(ticker)}\n")

    if score.verdict == "NO TRADE" and score.total < 2:
        logger.info("Insufficient signals. Skipping crew.")
        return

    # 3. Crew Analysis
    logger.info("Running crew analysis...")
    crew = build_crew(
        preflight_summary=preflight.summary(),
        signal_context=score.scoring_context()
    )
    
    result = crew.kickoff(inputs={"ticker": ticker})
    print("\n--- FINAL REPORT ---\n")
    print(result)

if __name__ == "__main__":
    main()