"""
signal_scoring.py
~~~~~~~~~~~~~~~~~
Deterministic signal scoring for the swing options crew.

The strategist agent receives the raw tool outputs and produces a narrative.
This module runs BEFORE the strategist and produces a structured score that
is injected into the strategist's task description, anchoring its output to
the actual data rather than letting it drift into vague generalities.

Scoring rules (each signal: 0 or 1 point):
  1. Price action  — daily close broke key level with full-body candle confirmation
  2. RSI           — below 35 (call) or above 65 (put)
  3. MACD          — signal line crossed + histogram expanding in trade direction
  4. Volume        — last volume >= 1.5× 20-day average
  5. S/R + OI      — price near a key S/R level AND near-ATM OI >= threshold

Confidence:
  5/5  → HIGH
  3–4  → MEDIUM
  1–2  → LOW  (strategist must recommend NO TRADE)
  0    → NO TRADE

Direction is determined by which signals fire: bullish count vs bearish count.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

RSI_OVERSOLD       = 35.0    # below → bullish signal
RSI_OVERBOUGHT     = 65.0    # above → bearish signal
VOLUME_MULTIPLIER  = 1.5     # vs 20-day avg
OI_MIN_CONTRACTS   = 500     # near-ATM OI to count as confirmed
SR_PROXIMITY_PCT   = 0.02    # within 2% of a key level counts as "near"
MIN_SIGNALS        = 3       # below this → NO TRADE


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SignalScore:
    direction: str = "NEUTRAL"     # "BULLISH" | "BEARISH" | "NEUTRAL"
    total: int = 0                 # 0–5
    confidence: str = "LOW"        # "HIGH" | "MEDIUM" | "LOW"
    verdict: str = "NO TRADE"      # "BUY CALL" | "BUY PUT" | "NO TRADE"

    # Individual signal results
    price_action:  Optional[bool] = None
    rsi:           Optional[bool] = None
    macd:          Optional[bool] = None
    volume:        Optional[bool] = None
    sr_oi:         Optional[bool] = None

    # Notes per signal for the signal card
    price_action_note: str = ""
    rsi_note:          str = ""
    macd_note:         str = ""
    volume_note:       str = ""
    sr_oi_note:        str = ""

    # Options parameters computed from data
    suggested_strike:  str = ""
    suggested_expiry:  str = ""
    ivr_note:          str = ""

    errors: list[str] = field(default_factory=list)

    def signal_card(self, ticker: str) -> str:
        """
        Produces the clean signal card that sits at the top of the crew output.
        This is the first thing a trader reads.
        """
        checks = {
            "Price action": self.price_action,
            "RSI":          self.rsi,
            "MACD":         self.macd,
            "Volume":       self.volume,
            "S/R + OI":     self.sr_oi,
        }
        check_line = "  ".join(
            f"{'[+]' if v else '[-]' if v is False else '[?]'} {k}"
            for k, v in checks.items()
        )

        lines = [
            "=" * 60,
            f"  SIGNAL CARD — {ticker}",
            "=" * 60,
            f"  VERDICT:     {self.verdict}",
            f"  CONFIDENCE:  {self.confidence} ({self.total}/5 signals)",
            f"  DIRECTION:   {self.direction}",
            "-" * 60,
            f"  {check_line}",
            "-" * 60,
        ]

        if self.verdict != "NO TRADE":
            lines += [
                f"  STRIKE:      {self.suggested_strike or 'see report'}",
                f"  EXPIRY:      {self.suggested_expiry or '21–35 days out'}",
                f"  MAX RISK:    1–2% of portfolio (one premium)",
                f"  STOP:        Exit if price reverses through entry level",
            ]
            if self.ivr_note:
                lines.append(f"  IV NOTE:     {self.ivr_note}")

        lines.append("=" * 60)
        return "\n".join(lines)

    def scoring_context(self) -> str:
        """
        Structured block injected into the strategist task so the LLM
        is anchored to real computed values, not its own interpretation.
        """
        return (
            f"SIGNAL SCORE: {self.total}/5  |  "
            f"DIRECTION: {self.direction}  |  "
            f"CONFIDENCE: {self.confidence}  |  "
            f"VERDICT: {self.verdict}\n"
            f"Price action: {'PASS' if self.price_action else 'FAIL' if self.price_action is False else 'UNKNOWN'} — {self.price_action_note}\n"
            f"RSI:          {'PASS' if self.rsi else 'FAIL' if self.rsi is False else 'UNKNOWN'} — {self.rsi_note}\n"
            f"MACD:         {'PASS' if self.macd else 'FAIL' if self.macd is False else 'UNKNOWN'} — {self.macd_note}\n"
            f"Volume:       {'PASS' if self.volume else 'FAIL' if self.volume is False else 'UNKNOWN'} — {self.volume_note}\n"
            f"S/R + OI:     {'PASS' if self.sr_oi else 'FAIL' if self.sr_oi is False else 'UNKNOWN'} — {self.sr_oi_note}\n"
            + (f"ERRORS: {'; '.join(self.errors)}\n" if self.errors else "")
        )


# ---------------------------------------------------------------------------
# Scoring engine
# ---------------------------------------------------------------------------

def score_signals(ticker: str, preflight_ivr: Optional[float] = None) -> SignalScore:
    """
    Pull live data for *ticker* and evaluate all 5 signals.
    Returns a SignalScore whether or not all data is available —
    missing data degrades confidence but doesn't crash.
    """
    try:
        import numpy as np
        import yfinance as yf
    except ImportError as exc:
        score = SignalScore()
        score.errors.append(f"Missing dependency: {exc}")
        return score

    score = SignalScore()

    try:
        tk  = yf.Ticker(ticker)
        hist = tk.history(period="3mo", interval="1d")
        if hist.empty or len(hist) < 30:
            score.errors.append("Insufficient price history for scoring.")
            return score
    except Exception as exc:
        score.errors.append(f"Data fetch failed: {exc}")
        return score

    close  = hist["Close"]
    volume = hist["Volume"]

    # ------------------------------------------------------------------
    # Signal 1 — Price action
    # Full-body candle confirmation of a level break
    # ------------------------------------------------------------------
    try:
        last_close  = float(close.iloc[-1])
        last_open   = float(hist["Open"].iloc[-1])
        prev_close  = float(close.iloc[-2])
        last_high   = float(hist["High"].iloc[-1])
        last_low    = float(hist["Low"].iloc[-1])

        body_size  = abs(last_close - last_open)
        total_range = last_high - last_low
        body_ratio  = body_size / total_range if total_range > 0 else 0

        bullish_candle = last_close > last_open and body_ratio >= 0.6 and last_close > prev_close
        bearish_candle = last_close < last_open and body_ratio >= 0.6 and last_close < prev_close

        if bullish_candle:
            score.price_action = True
            score.price_action_note = (
                f"Full bullish body ({body_ratio:.0%} of range), "
                f"close {last_close:.2f} > prev {prev_close:.2f}"
            )
        elif bearish_candle:
            score.price_action = True
            score.price_action_note = (
                f"Full bearish body ({body_ratio:.0%} of range), "
                f"close {last_close:.2f} < prev {prev_close:.2f}"
            )
        else:
            score.price_action = False
            score.price_action_note = (
                f"No full-body confirmation (body ratio {body_ratio:.0%}, "
                f"need >= 60%)"
            )
    except Exception as exc:
        score.errors.append(f"Price action scoring: {exc}")

    # ------------------------------------------------------------------
    # Signal 2 — RSI
    # ------------------------------------------------------------------
    try:
        delta  = close.diff()
        gain   = delta.clip(lower=0).rolling(14).mean()
        loss   = (-delta.clip(upper=0)).rolling(14).mean()
        rs     = gain / loss.replace(0, float("nan"))
        rsi    = 100 - (100 / (1 + rs))
        rsi_val = float(rsi.iloc[-1])

        if rsi_val <= RSI_OVERSOLD:
            score.rsi = True
            score.rsi_note = f"RSI {rsi_val:.1f} — oversold, supports CALL setup"
        elif rsi_val >= RSI_OVERBOUGHT:
            score.rsi = True
            score.rsi_note = f"RSI {rsi_val:.1f} — overbought, supports PUT setup"
        else:
            score.rsi = False
            score.rsi_note = (
                f"RSI {rsi_val:.1f} — neutral zone "
                f"(need <={RSI_OVERSOLD} or >={RSI_OVERBOUGHT})"
            )
    except Exception as exc:
        score.errors.append(f"RSI scoring: {exc}")

    # ------------------------------------------------------------------
    # Signal 3 — MACD
    # EMA12 - EMA26, signal = EMA9 of MACD, histogram = MACD - signal
    # ------------------------------------------------------------------
    try:
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd_line   = ema12 - ema26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        histogram   = macd_line - signal_line

        cross_up   = (macd_line.iloc[-1] > signal_line.iloc[-1] and
                      macd_line.iloc[-2] <= signal_line.iloc[-2])
        cross_down = (macd_line.iloc[-1] < signal_line.iloc[-1] and
                      macd_line.iloc[-2] >= signal_line.iloc[-2])
        hist_expanding = abs(histogram.iloc[-1]) > abs(histogram.iloc[-2])

        if (cross_up or cross_down) and hist_expanding:
            score.macd = True
            direction  = "bullish" if cross_up else "bearish"
            score.macd_note = (
                f"MACD {direction} cross confirmed, "
                f"histogram expanding ({histogram.iloc[-1]:.4f})"
            )
        elif cross_up or cross_down:
            score.macd = False
            score.macd_note = (
                "MACD crossed but histogram not expanding — weak signal"
            )
        else:
            score.macd = False
            score.macd_note = (
                f"No MACD cross. MACD {macd_line.iloc[-1]:.4f} vs "
                f"signal {signal_line.iloc[-1]:.4f}"
            )
    except Exception as exc:
        score.errors.append(f"MACD scoring: {exc}")

    # ------------------------------------------------------------------
    # Signal 4 — Volume spike
    # ------------------------------------------------------------------
    try:
        avg_vol  = float(volume.rolling(20).mean().iloc[-1])
        last_vol = float(volume.iloc[-1])
        ratio    = last_vol / avg_vol if avg_vol > 0 else 0

        if ratio >= VOLUME_MULTIPLIER:
            score.volume = True
            score.volume_note = (
                f"Volume {last_vol:,.0f} = {ratio:.1f}× 20-day avg "
                f"({avg_vol:,.0f}) — confirmed spike"
            )
        else:
            score.volume = False
            score.volume_note = (
                f"Volume {last_vol:,.0f} = {ratio:.1f}× avg — "
                f"need >= {VOLUME_MULTIPLIER}×"
            )
    except Exception as exc:
        score.errors.append(f"Volume scoring: {exc}")

    # ------------------------------------------------------------------
    # Signal 5 — S/R proximity + OI confirmation
    # S/R: 20-day high and low as key levels
    # OI: near-ATM options open interest
    # ------------------------------------------------------------------
    try:
        last_close_val = float(close.iloc[-1])
        hi_20 = float(close.rolling(20).max().iloc[-1])
        lo_20 = float(close.rolling(20).min().iloc[-1])

        near_hi = abs(last_close_val - hi_20) / hi_20 <= SR_PROXIMITY_PCT
        near_lo = abs(last_close_val - lo_20) / lo_20 <= SR_PROXIMITY_PCT
        near_sr = near_hi or near_lo

        oi_confirmed = False
        oi_note_part = "OI data unavailable"
        try:
            exps = tk.options
            if exps:
                chain = tk.option_chain(exps[0])
                calls = chain.calls
                puts  = chain.puts
                atm_calls = calls[
                    (calls["strike"] >= last_close_val * 0.97) &
                    (calls["strike"] <= last_close_val * 1.03)
                ]
                atm_puts = puts[
                    (puts["strike"] >= last_close_val * 0.97) &
                    (puts["strike"] <= last_close_val * 1.03)
                ]
                max_call_oi = int(atm_calls["openInterest"].max()) if not atm_calls.empty else 0
                max_put_oi  = int(atm_puts["openInterest"].max()) if not atm_puts.empty else 0
                best_oi = max(max_call_oi, max_put_oi)
                oi_confirmed = best_oi >= OI_MIN_CONTRACTS
                oi_note_part = f"near-ATM OI {best_oi:,} contracts"
        except Exception as oi_exc:
            score.errors.append(f"OI fetch: {oi_exc}")

        if near_sr and oi_confirmed:
            score.sr_oi = True
            level = f"20d-high {hi_20:.2f}" if near_hi else f"20d-low {lo_20:.2f}"
            score.sr_oi_note = f"Near {level}, {oi_note_part} >= {OI_MIN_CONTRACTS}"
        else:
            score.sr_oi = False
            reasons = []
            if not near_sr:
                reasons.append(
                    f"price not within {SR_PROXIMITY_PCT:.0%} of "
                    f"20d-hi {hi_20:.2f} or 20d-lo {lo_20:.2f}"
                )
            if not oi_confirmed:
                reasons.append(oi_note_part)
            score.sr_oi_note = "; ".join(reasons)

    except Exception as exc:
        score.errors.append(f"S/R+OI scoring: {exc}")

    # ------------------------------------------------------------------
    # Tally, direction, confidence, verdict
    # ------------------------------------------------------------------
    _finalise(score, ticker, preflight_ivr)
    return score


def _finalise(score: SignalScore, ticker: str, ivr: Optional[float]) -> None:
    """Compute totals, direction, confidence, verdict, and option parameters."""
    # Count passing signals
    signals = [score.price_action, score.rsi, score.macd, score.volume, score.sr_oi]
    score.total = sum(1 for s in signals if s is True)

    # Direction from RSI + price action (most directional signals)
    bullish_hints = 0
    bearish_hints = 0
    if score.price_action and "bullish" in score.price_action_note.lower():
        bullish_hints += 1
    if score.price_action and "bearish" in score.price_action_note.lower():
        bearish_hints += 1
    if score.rsi and "call" in score.rsi_note.lower():
        bullish_hints += 1
    if score.rsi and "put" in score.rsi_note.lower():
        bearish_hints += 1
    if score.macd and "bullish" in score.macd_note.lower():
        bullish_hints += 1
    if score.macd and "bearish" in score.macd_note.lower():
        bearish_hints += 1

    if bullish_hints > bearish_hints:
        score.direction = "BULLISH"
    elif bearish_hints > bullish_hints:
        score.direction = "BEARISH"
    else:
        score.direction = "NEUTRAL"

    # Confidence
    if score.total == 5:
        score.confidence = "HIGH"
    elif score.total >= MIN_SIGNALS:
        score.confidence = "MEDIUM"
    else:
        score.confidence = "LOW"

    # Verdict
    if score.total < MIN_SIGNALS or score.direction == "NEUTRAL":
        score.verdict = "NO TRADE"
    elif score.direction == "BULLISH":
        score.verdict = "BUY CALL"
    else:
        score.verdict = "BUY PUT"

    # IV note for signal card
    if ivr is not None:
        if ivr >= 80:
            score.ivr_note = f"IVR {ivr:.0f} — use debit spread, not naked long"
        elif ivr <= 20:
            score.ivr_note = f"IVR {ivr:.0f} — premium cheap, naked long OK"
        else:
            score.ivr_note = f"IVR {ivr:.0f} — standard sizing"

    # Option parameter guidance
    if score.verdict != "NO TRADE":
        score.suggested_strike = "ATM or 1 strike OTM"
        score.suggested_expiry = "21–35 calendar days (avoid weeklies on swing)"
