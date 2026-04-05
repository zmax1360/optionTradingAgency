"""
Custom CrewAI tools for stock/options data, technical analysis, and news.

All tools return concise string summaries suitable for LLM context. They use
yfinance and pandas-ta with defensive handling for missing data or API quirks.
"""

from __future__ import annotations

import io
import json
import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import pandas_ta as ta
import yfinance as yf

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# yfinance helpers
# -----------------------------------------------------------------------------


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize MultiIndex columns (common for single-ticker yfinance downloads)."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


def _safe_download(
    ticker: str,
    period: str,
    interval: str,
) -> pd.DataFrame:
    """Download OHLCV with consistent flat columns; empty DataFrame on failure."""
    try:
        raw = yf.download(
            ticker,
            period=period,
            interval=interval,
            progress=False,
            auto_adjust=True,
            threads=False,
        )
        if raw is None or raw.empty:
            return pd.DataFrame()
        return _flatten_columns(raw)
    except Exception as exc:  # noqa: BLE001 — surface as empty; caller logs
        logger.warning("yfinance download failed for %s %s %s: %s", ticker, period, interval, exc)
        return pd.DataFrame()


def _last_row_summary(df: pd.DataFrame, label: str) -> str:
    """One-line summary of the most recent bar."""
    if df.empty or "Close" not in df.columns:
        return f"{label}: no data."
    last = df.iloc[-1]
    close = float(last["Close"])
    vol = float(last["Volume"]) if "Volume" in df.columns and pd.notna(last.get("Volume")) else None
    prev_close = float(df["Close"].iloc[-2]) if len(df) > 1 else close
    pct = ((close - prev_close) / prev_close * 100) if prev_close else 0.0
    vol_s = f", volume={vol:,.0f}" if vol is not None else ""
    return f"{label}: close={close:.4f}, chg_vs_prev={pct:+.2f}%{vol_s}"


# -----------------------------------------------------------------------------
# Tool: multi-timeframe market data
# -----------------------------------------------------------------------------


def fetch_multi_timeframe_market_data(ticker: str) -> str:
    """
    Fetch OHLCV across multiple intervals (1m, 5m, 15m, 1h, daily, weekly).

    Intraday ranges follow yfinance limits (e.g. 1m ~ last 7 days).
    Returns a human-readable summary string.
    """
    symbol = ticker.strip().upper()
    lines: list[str] = [f"=== Multi-timeframe data for {symbol} ==="]

    # (interval, period, label) — periods chosen to stay within yfinance limits
    specs: list[tuple[str, str, str]] = [
        ("1m", "5d", "1-minute (last ~5 sessions)"),
        ("5m", "1mo", "5-minute"),
        ("15m", "1mo", "15-minute"),
        ("1h", "3mo", "1-hour"),
        ("1d", "1y", "daily"),
        ("1wk", "2y", "weekly"),
    ]

    for interval, period, desc in specs:
        df = _safe_download(symbol, period=period, interval=interval)
        lines.append(_last_row_summary(df, f"{desc} [{interval}, period={period}]"))

    # Ticker info: price, market cap, beta, etc.
    try:
        t = yf.Ticker(symbol)
        info = t.info or {}
        price = info.get("regularMarketPrice") or info.get("currentPrice") or info.get("previousClose")
        name = info.get("shortName") or info.get("longName") or symbol
        avg_vol = info.get("averageVolume") or info.get("averageVolume10days")
        lines.append("")
        lines.append("=== Quote / metadata (yfinance info) ===")
        lines.append(f"Name: {name}")
        if price is not None:
            lines.append(f"Regular/previous price context: {price}")
        if avg_vol is not None:
            lines.append(f"Avg volume (from profile): {avg_vol:,.0f}")
        fifty_two = info.get("fiftyTwoWeekHigh"), info.get("fiftyTwoWeekLow")
        if fifty_two[0] is not None and fifty_two[1] is not None:
            lines.append(f"52-week range: {fifty_two[1]:.2f} – {fifty_two[0]:.2f}")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Ticker info failed for %s: %s", symbol, exc)
        lines.append("(Could not load full ticker info.)")

    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Tool: options chain summary
# -----------------------------------------------------------------------------


def fetch_options_chain_summary(ticker: str) -> str:
    """
    Summarize nearest expiration options: strikes near spot, IV, open interest.

    Uses the first available expiration from yfinance.
    """
    symbol = ticker.strip().upper()
    lines: list[str] = [f"=== Options chain summary for {symbol} ==="]

    try:
        t = yf.Ticker(symbol)
        expirations = list(t.options) if t.options else []
        if not expirations:
            lines.append("No option expirations returned (illiquid symbol or no listings).")
            return "\n".join(lines)

        exp = expirations[0]
        lines.append(f"Nearest expiration: {exp} (total expirations available: {len(expirations)})")

        spot = None
        try:
            fast = t.fast_info
            if isinstance(fast, dict):
                spot = fast.get("last_price") or fast.get("regular_market_price")
            else:
                spot = getattr(fast, "last_price", None)
        except Exception:  # noqa: BLE001
            spot = None
        if spot is None:
            try:
                spot = (t.info or {}).get("regularMarketPrice") or (t.info or {}).get("currentPrice")
            except Exception:  # noqa: BLE001
                spot = None

        chain = t.option_chain(exp)
        calls = chain.calls
        puts = chain.puts

        def _pick_near_money(df: pd.DataFrame, is_call: bool) -> pd.DataFrame:
            if df.empty or spot is None or "strike" not in df.columns:
                return df.head(5)
            df = df.copy()
            df["_dist"] = (df["strike"] - float(spot)).abs()
            return df.sort_values("_dist").head(8)

        lines.append(f"Spot reference used: {spot if spot is not None else 'unknown'}")

        if not calls.empty:
            near_c = _pick_near_money(calls, True)
            buf = io.StringIO()
            cols = [c for c in ("strike", "lastPrice", "bid", "ask", "impliedVolatility", "openInterest", "volume") if c in near_c.columns]
            if cols:
                near_c[cols].to_string(buf, index=False)
            else:
                buf.write(str(near_c.head().to_dict()))
            lines.append("")
            lines.append("Near-the-money CALLS (sample):")
            lines.append(buf.getvalue())
        else:
            lines.append("Calls table empty.")

        if not puts.empty:
            near_p = _pick_near_money(puts, False)
            buf = io.StringIO()
            cols = [c for c in ("strike", "lastPrice", "bid", "ask", "impliedVolatility", "openInterest", "volume") if c in near_p.columns]
            if cols:
                near_p[cols].to_string(buf, index=False)
            else:
                buf.write(str(near_p.head().to_dict()))
            lines.append("")
            lines.append("Near-the-money PUTS (sample):")
            lines.append(buf.getvalue())
        else:
            lines.append("Puts table empty.")

        # Aggregate IV / OI hints
        for name, df in ("Calls", calls), ("Puts", puts):
            if df.empty:
                continue
            iv_col = "impliedVolatility" if "impliedVolatility" in df.columns else None
            oi_col = "openInterest" if "openInterest" in df.columns else None
            parts = []
            if iv_col and pd.api.types.is_numeric_dtype(df[iv_col]):  # type: ignore[attr-defined]
                valid = df[iv_col].dropna()
                if not valid.empty:
                    parts.append(f"IV mean≈{float(valid.mean()):.4f}, median≈{float(valid.median()):.4f}")
            if oi_col and pd.api.types.is_numeric_dtype(df[oi_col]):  # type: ignore[attr-defined]
                oi_sum = float(df[oi_col].sum(skipna=True))
                parts.append(f"total OI≈{oi_sum:,.0f}")
            if parts:
                lines.append(f"{name} aggregate: {', '.join(parts)}")

    except Exception as exc:  # noqa: BLE001
        logger.exception("Options chain failed for %s", symbol)
        lines.append(f"Error loading options chain: {exc}")

    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Tool: technical indicators (pandas-ta)
# -----------------------------------------------------------------------------


def _compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Append RSI, MACD, Bollinger, ATR columns to OHLCV dataframe."""
    out = df.copy()
    close = out["Close"]
    high = out["High"] if "High" in out.columns else close
    low = out["Low"] if "Low" in out.columns else close

    out.ta.rsi(length=14, append=True)
    macd_df = ta.macd(close)
    if macd_df is not None and not macd_df.empty:
        out = pd.concat([out, macd_df], axis=1)
    bb = ta.bbands(close, length=20)
    if bb is not None and not bb.empty:
        out = pd.concat([out, bb], axis=1)
    out.ta.atr(length=14, append=True)

    return out


def analyze_technical_indicators(ticker: str) -> str:
    """
    Load daily history, compute RSI, MACD, Bollinger Bands, ATR via pandas-ta,
    and return interpretation-oriented summary for options traders.
    """
    symbol = ticker.strip().upper()
    lines: list[str] = [f"=== Technical indicators for {symbol} (daily, ~1y) ==="]

    df = _safe_download(symbol, period="1y", interval="1d")
    if df.empty or len(df) < 30:
        lines.append("Insufficient daily bars for reliable indicators.")
        return "\n".join(lines)

    try:
        ind = _compute_indicators(df)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Indicator computation failed for %s", symbol)
        lines.append(f"Indicator error: {exc}")
        return "\n".join(lines)

    last = ind.iloc[-1]
    prev = ind.iloc[-2] if len(ind) > 1 else last

    def _get(col: str) -> Any:
        return last[col] if col in ind.columns and pd.notna(last.get(col)) else None

    close = float(last["Close"])
    lines.append(f"Last close: {close:.4f}")

    rsi_col = next((c for c in ind.columns if str(c).startswith("RSI_")), None)
    if rsi_col:
        rsi = float(last[rsi_col])
        tag = "overbought territory" if rsi > 70 else "oversold territory" if rsi < 30 else "neutral"
        lines.append(f"RSI(14): {rsi:.2f} ({tag})")

    macd_line = next((c for c in ind.columns if str(c).startswith("MACD_") and "MACDh" not in str(c) and "MACDs" not in str(c)), None)
    macd_sig = next((c for c in ind.columns if str(c).startswith("MACDs_")), None)
    if macd_line and macd_sig:
        m, s = float(last[macd_line]), float(last[macd_sig])
        cross = "bullish vs signal" if m > s else "bearish vs signal"
        lines.append(f"MACD vs signal: {cross} (MACD={m:.4f}, signal={s:.4f})")

    bb_lower = next((c for c in ind.columns if str(c).startswith("BBL_")), None)
    bb_upper = next((c for c in ind.columns if str(c).startswith("BBU_")), None)
    bb_mid = next((c for c in ind.columns if str(c).startswith("BBM_")), None)
    if bb_lower and bb_upper:
        bl, bu = float(last[bb_lower]), float(last[bb_upper])
        pos = (close - bl) / (bu - bl) if bu != bl else 0.5
        lines.append(f"Bollinger(20,2): lower={bl:.4f}, upper={bu:.4f}, band position≈{pos:.2f} (0=lower,1=upper)")
        if bb_mid:
            lines.append(f"BB middle: {float(last[bb_mid]):.4f}")

    atr_col = next((c for c in ind.columns if str(c).startswith("ATRr_")), None)
    if atr_col:
        atr = float(last[atr_col])
        lines.append(f"ATR(14): {atr:.4f} (~{(atr/close*100 if close else 0):.2f}% of price, volatility context)")

    # Short trend: SMA20 vs SMA50
    ind["SMA20"] = ind["Close"].rolling(20).mean()
    ind["SMA50"] = ind["Close"].rolling(50).mean()
    last2 = ind.iloc[-1]
    if pd.notna(last2.get("SMA20")) and pd.notna(last2.get("SMA50")):
        s20, s50 = float(last2["SMA20"]), float(last2["SMA50"])
        trend = "short-term above mid-term SMA" if s20 > s50 else "short-term below mid-term SMA"
        lines.append(f"Trend (SMA20 vs SMA50): {trend} (SMA20={s20:.4f}, SMA50={s50:.4f})")

    # Recent momentum: 5d and 20d return
    if len(ind) > 5:
        c_5 = float(ind["Close"].iloc[-6])
        ret5 = (close - c_5) / c_5 * 100
        lines.append(f"5-day return: {ret5:+.2f}%")
    if len(ind) > 20:
        c_20 = float(ind["Close"].iloc[-21])
        ret20 = (close - c_20) / c_20 * 100
        lines.append(f"20-day return: {ret20:+.2f}%")

    lines.append("")
    lines.append("(Indicators are for education; not investment advice.)")

    return "\n".join(lines)


# -----------------------------------------------------------------------------
# Tool: news, earnings calendar, sentiment hints
# -----------------------------------------------------------------------------


def fetch_news_and_context(ticker: str) -> str:
    """
    Recent headlines from yfinance, earnings dates if available, and key info fields.

    Sentiment is heuristic from headline text (simple keyword scoring), not a paid API.
    """
    symbol = ticker.strip().upper()
    lines: list[str] = [f"=== News & context for {symbol} ==="]
    lines.append(f"Generated at (UTC): {datetime.now(timezone.utc).isoformat()}")

    try:
        t = yf.Ticker(symbol)
        info = t.info or {}

        lines.append("")
        lines.append("--- Company / market profile (subset) ---")
        for key in (
            "longName",
            "sector",
            "industry",
            "marketCap",
            "beta",
            "trailingEps",
            "forwardEps",
            "earningsQuarterlyGrowth",
        ):
            if key in info and info[key] is not None:
                lines.append(f"{key}: {info[key]}")

        # Earnings dates
        lines.append("")
        lines.append("--- Earnings dates (if provided) ---")
        cal = None
        try:
            cal = t.calendar
        except Exception:  # noqa: BLE001
            cal = None
        cal_shown = False
        if cal is not None:
            if isinstance(cal, pd.DataFrame) and not cal.empty:
                lines.append(cal.to_string())
                cal_shown = True
            elif isinstance(cal, dict) and cal:
                lines.append(json.dumps(cal, default=str, indent=2))
                cal_shown = True
            elif cal is not None and not (isinstance(cal, pd.DataFrame) and cal.empty):
                lines.append(str(cal))
                cal_shown = True
        if not cal_shown:
            earn = info.get("earningsTimestamp") or info.get("earningsTimestampStart")
            if earn:
                lines.append(f"Next earnings hint: {earn}")
            else:
                lines.append("No structured earnings calendar returned.")

        # News
        lines.append("")
        lines.append("--- Recent headlines (yfinance) ---")
        news = []
        try:
            news = t.news or []
        except Exception as exc:  # noqa: BLE001
            lines.append(f"Could not fetch news: {exc}")
        if not news:
            lines.append("No news items returned.")
        else:
            pos_kw = ("beat", "growth", "upgrade", "surge", "record", "win", "positive", "strong")
            neg_kw = ("miss", "lawsuit", "downgrade", "weak", "concern", "fall", "loss", "investigation")
            for item in news[:12]:
                title = item.get("title") or ""
                pub = item.get("publisher") or ""
                ts = item.get("providerPublishTime") or item.get("pubDate")
                tline = f"- {title} [{pub}]"
                if ts:
                    tline += f" ({ts})"
                lines.append(tline)
                low = title.lower()
                score = sum(1 for k in pos_kw if k in low) - sum(1 for k in neg_kw if k in low)
                if score != 0:
                    lines.append(f"  (heuristic headline tilt: {'+' if score > 0 else ''}{score})")

        # Broader market proxy
        lines.append("")
        lines.append("--- Broad market snapshot (SPY, same API) ---")
        spy = _safe_download("SPY", period="5d", interval="1d")
        lines.append(_last_row_summary(spy, "SPY daily"))

    except Exception as exc:  # noqa: BLE001
        logger.exception("News/context failed for %s", symbol)
        lines.append(f"Error: {exc}")

    return "\n".join(lines)


