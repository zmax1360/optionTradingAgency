
# Option Trading Agency — AI / Crew README

This file is for humans and **AI coding agents**: what the repo does, how it runs, and where to change behavior.

## What this project is

A **CrewAI** pipeline for **swing-style options research** on a single US equity ticker. It combines:

1. **Deterministic gates** (pre-flight + signal score) so the LLM is **anchored** to live data, not free‑hand narratives.
2. A **sequential crew** of four agents that deepen the same thesis (or NO TRADE) with data, technicals, news, and a final structured report.
3. **yfinance** + **pandas-ta** behind Crew tools; outputs can be saved under `reports/`.

**Not financial advice.** Educational / research tooling only.

---

## Entry point

| Item | Role |
|------|------|
| `options_trading_crew.py` | CLI, orchestration, report save |
| `tools.py` | Market data + indicators (no Crew dependency) |
| `preflight.py` | Pre-flight gate: earnings proximity, IV rank hints, SPY context |
| `signal_scoring.py` | 5-signal score, verdict, text injected into the crew |
| `retry_tools.py` | `@with_retry` on tool implementations (transient failures) |
| `explain.py` | Optional `--explain`: plain-English breakdown of the score |

---

## Run order (pipeline)

```
Ticker sanitize → OPENAI_API_KEY check
       → preflight (unless --skip-preflight)
       → if abort: print NO TRADE, save minimal report, exit 0
       → score_signals()
       → print signal card
       → if NO TRADE and total < 2: skip crew, optional explain, save report, return
       → else: build_crew(...) → kickoff → print + save full report
```

Reports: `reports/{TICKER}_{YYYYMMDD_HHMMSS}.md` (see root `.gitignore` for what is tracked).

---

## CLI

```bash
python options_trading_crew.py
python options_trading_crew.py --ticker TSLA
python options_trading_crew.py -t MSFT --explain
python options_trading_crew.py -t AAPL --quiet
python options_trading_crew.py -t AAPL --skip-preflight   # testing only
```

Environment:

- `OPENAI_API_KEY` — required.
- `OPENAI_MODEL` — optional; default in code is `gpt-4o-mini` (see `options_trading_crew.py` → `_llm_model`).
- `DEFAULT_TICKER` — optional default when `-t` is omitted.

Copy `.env.example` → `.env`.

---

## Crew layout

| Agent | Tools | Role (short) |
|-------|--------|----------------|
| Data Specialist | multi-timeframe OHLCV, options chain summary | Data fidelity, IV/OI, gaps |
| Technical Expert | indicators (RSI, MACD, BB, ATR, SMAs) | Maps indicators to the 5 signals |
| News & Sentiment | news + profile + SPY snippet | Catalysts vs verdict |
| Senior Strategist | none | Final markdown report; must follow template in `task_review` |

**Process:** `Process.sequential`. **Context:** later tasks see earlier task outputs via `context=[...]`.

**Shared injection:** Every agent backstory includes `preflight.summary()` and `signal_context` from `score.scoring_context()` so the model does not contradict the deterministic score.

**LLM type:** CrewAI expects the agent `llm` to be a **model id string** (OpenAI when `OPENAI_API_KEY` is set), not a raw LangChain `ChatOpenAI` instance.

---

## Tools (Crew-facing)

Decorators apply **bottom-up**: `@tool` then `@with_retry` wraps the function body (see `options_trading_crew.py`).

| Tool name | Implementation |
|-----------|----------------|
| `fetch_multi_timeframe_market_data` | `tools.fetch_multi_timeframe_market_data` |
| `fetch_options_chain_summary` | `tools.fetch_options_chain_summary` |
| `analyze_technical_indicators` | `tools.analyze_technical_indicators` |
| `fetch_news_and_context` | `tools.fetch_news_and_context` |

Tool errors: agents are instructed to surface strings starting with `[TOOL_ERROR` under **Data Gaps** and not invent numbers.

---

## Dependencies

See `requirements.txt` (CrewAI, pandas, pandas-ta, yfinance, python-dotenv, LangChain-related pins as listed).

Suggested setup:

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

---

## Editing safely

- **Thresholds:** `preflight.py` (earnings window, IVR bands, SPY SMA) and `signal_scoring.py` (RSI, volume multiple, min signals, etc.).
- **Report template:** `task_review` description in `build_crew()` inside `options_trading_crew.py`.
- **Data source quirks:** `tools.py` — yfinance is unofficial; empty chains or stale IV are normal for some symbols.

---

## Housekeeping

- Root `.gitignore`: `.env`, `.venv/`, Python caches, IDE folders, `reports/*` with `!reports/.gitkeep`.
- Backup scripts like `options_trading_crew copy*.py` / `option2.py` are not the canonical entry point unless you rename them.

---

## Disclaimer (summary)

Options can result in **total loss of premium**; short or multi-leg structures carry additional risks. This software does not execute trades and does not provide personalized advice. Verify all data with your broker before acting.
