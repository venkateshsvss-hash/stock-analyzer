"""
Technical Analysis Module.
Calculates technical indicators, identifies key support/resistance levels,
and computes a composite technical signal score.
"""

from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np

class TechnicalAnalyzer:
    """Computes technical indicators and generates a quantitative technical signal."""

    def __init__(self, price_df: pd.DataFrame, currency_symbol: str = "$"):
        self.df = price_df.copy()
        self.curr_sym = currency_symbol or "$"
        if not self.df.empty:
            self._compute_all_indicators()

    def _compute_all_indicators(self):
        """Compute SMAs, EMAs, RSI, MACD, Bollinger Bands, and ATR."""
        close = self.df["Close"]
        high = self.df["High"]
        low = self.df["Low"]

        # Simple & Exponential Moving Averages
        self.df["SMA_20"] = close.rolling(window=20, min_periods=1).mean()
        self.df["SMA_50"] = close.rolling(window=50, min_periods=1).mean()
        self.df["SMA_200"] = close.rolling(window=200, min_periods=1).mean()
        self.df["EMA_12"] = close.ewm(span=12, adjust=False).mean()
        self.df["EMA_26"] = close.ewm(span=26, adjust=False).mean()

        # MACD (12, 26, 9)
        self.df["MACD"] = self.df["EMA_12"] - self.df["EMA_26"]
        self.df["MACD_Signal"] = self.df["MACD"].ewm(span=9, adjust=False).mean()
        self.df["MACD_Hist"] = self.df["MACD"] - self.df["MACD_Signal"]

        # RSI (14-period)
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=14, min_periods=14).mean()
        avg_loss = loss.rolling(window=14, min_periods=14).mean()

        # Exponential smoothing for RSI (Wilder's RSI)
        for i in range(14, len(delta)):
            avg_gain.iloc[i] = (avg_gain.iloc[i - 1] * 13 + gain.iloc[i]) / 14
            avg_loss.iloc[i] = (avg_loss.iloc[i - 1] * 13 + loss.iloc[i]) / 14

        rs = avg_gain / avg_loss.replace(0, np.nan)
        self.df["RSI"] = 100 - (100 / (1 + rs))
        self.df["RSI"] = self.df["RSI"].fillna(50.0)

        # Bollinger Bands (20-period, 2 std)
        rolling_std = close.rolling(window=20, min_periods=1).std().fillna(0)
        self.df["BB_Upper"] = self.df["SMA_20"] + (2 * rolling_std)
        self.df["BB_Lower"] = self.df["SMA_20"] - (2 * rolling_std)
        bb_range = self.df["BB_Upper"] - self.df["BB_Lower"]
        self.df["BB_PctB"] = np.where(
            bb_range > 0,
            (close - self.df["BB_Lower"]) / bb_range,
            0.5
        )

        # Average True Range (ATR 14)
        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        self.df["ATR"] = tr.rolling(window=14, min_periods=1).mean()

        # Volume Metrics
        if "Volume" in self.df.columns:
            self.df["Volume_SMA20"] = self.df["Volume"].rolling(window=20, min_periods=1).mean()
            self.df["Volume_Ratio"] = np.where(
                self.df["Volume_SMA20"] > 0,
                self.df["Volume"] / self.df["Volume_SMA20"],
                1.0
            )
        else:
            self.df["Volume_SMA20"] = 0
            self.df["Volume_Ratio"] = 1.0

    def get_latest_indicators(self) -> Dict[str, Any]:
        """Extract the most recent indicator readings."""
        if self.df.empty:
            return {}

        latest = self.df.iloc[-1]
        prev = self.df.iloc[-2] if len(self.df) > 1 else latest

        close = float(latest["Close"])
        sma_20 = float(latest["SMA_20"])
        sma_50 = float(latest["SMA_50"])
        sma_200 = float(latest["SMA_200"])
        rsi = float(latest["RSI"])
        macd = float(latest["MACD"])
        macd_signal = float(latest["MACD_Signal"])
        macd_hist = float(latest["MACD_Hist"])
        bb_upper = float(latest["BB_Upper"])
        bb_lower = float(latest["BB_Lower"])
        bb_pct = float(latest["BB_PctB"])
        atr = float(latest["ATR"])
        volume_ratio = float(latest.get("Volume_Ratio", 1.0))

        # Recent Support & Resistance (past 60 periods)
        lookback = min(60, len(self.df))
        recent_window = self.df.iloc[-lookback:]
        resistance = float(recent_window["High"].max())
        support = float(recent_window["Low"].min())

        return {
            "current_price": close,
            "sma_20": sma_20,
            "sma_50": sma_50,
            "sma_200": sma_200,
            "rsi": rsi,
            "macd": macd,
            "macd_signal": macd_signal,
            "macd_hist": macd_hist,
            "bb_upper": bb_upper,
            "bb_lower": bb_lower,
            "bb_pct": bb_pct,
            "atr": atr,
            "volume_ratio": volume_ratio,
            "support": support,
            "resistance": resistance,
            "golden_cross": sma_50 > sma_200,
            "price_above_sma50": close > sma_50,
            "price_above_sma200": close > sma_200,
        }

    def evaluate_signals(self) -> Dict[str, Any]:
        """
        Evaluate individual indicators and return weighted technical score (-100 to +100),
        along with explanatory bullet points.
        """
        if self.df.empty:
            return {
                "score": 0,
                "label": "Neutral",
                "signals": [],
                "details": {}
            }

        latest = self.get_latest_indicators()
        close = latest["current_price"]
        signals = []
        score = 0.0

        # 1. Moving Average Trends (Max +35 / -35)
        # Price vs 200 SMA (Long term trend)
        if close > latest["sma_200"]:
            score += 15
            signals.append({"name": "200-Day SMA", "signal": "Bullish", "desc": f"Price ({self.curr_sym}{close:.2f}) is trading above the long-term 200 SMA ({self.curr_sym}{latest['sma_200']:.2f})."})
        else:
            score -= 15
            signals.append({"name": "200-Day SMA", "signal": "Bearish", "desc": f"Price ({self.curr_sym}{close:.2f}) is below the long-term 200 SMA ({self.curr_sym}{latest['sma_200']:.2f})."})

        # Price vs 50 SMA (Medium term trend)
        if close > latest["sma_50"]:
            score += 10
            signals.append({"name": "50-Day SMA", "signal": "Bullish", "desc": f"Price is above the 50 SMA ({self.curr_sym}{latest['sma_50']:.2f}), confirming medium-term upward momentum."})
        else:
            score -= 10
            signals.append({"name": "50-Day SMA", "signal": "Bearish", "desc": f"Price is below the 50 SMA ({self.curr_sym}{latest['sma_50']:.2f}), indicating downward pressure."})

        # Golden Cross / Death Cross
        if latest["golden_cross"]:
            score += 10
            signals.append({"name": "Golden/Death Cross", "signal": "Bullish", "desc": "50 SMA is above 200 SMA (Golden Cross state - macro uptrend)."})
        else:
            score -= 10
            signals.append({"name": "Golden/Death Cross", "signal": "Bearish", "desc": "50 SMA is below 200 SMA (Death Cross state - macro downtrend)."})

        # 2. RSI Momentum (Max +15 / -15; avoid catching falling knives below 200 SMA)
        rsi = latest["rsi"]
        in_macro_uptrend = close > latest["sma_200"]
        if rsi < 30:
            if in_macro_uptrend:
                score += 15
                signals.append({"name": "RSI (14)", "signal": "Bullish Dip (Oversold in Uptrend)", "desc": f"RSI is {rsi:.1f} (< 30) while still above 200 SMA, signaling a mean-reversion dip opportunity."})
            else:
                signals.append({"name": "RSI (14)", "signal": "Neutral/Caution (Oversold in Downtrend)", "desc": f"RSI is {rsi:.1f} (< 30) while below 200 SMA — wait for reversal confirmation rather than buying a falling trend."})
        elif 30 <= rsi < 45:
            score -= 5
            signals.append({"name": "RSI (14)", "signal": "Weak Bearish", "desc": f"RSI is {rsi:.1f}, indicating sluggish buying momentum."})
        elif 45 <= rsi <= 65:
            score += 8
            signals.append({"name": "RSI (14)", "signal": "Bullish", "desc": f"RSI is healthy at {rsi:.1f}, reflecting steady upward price action."})
        elif 65 < rsi <= 75:
            signals.append({"name": "RSI (14)", "signal": "Strong Momentum / Near Overbought", "desc": f"RSI is {rsi:.1f}, showing strong momentum but approaching overbought territory."})
        else: # > 75
            score -= 15
            signals.append({"name": "RSI (14)", "signal": "Bearish (Overbought)", "desc": f"RSI is extreme at {rsi:.1f} (above 75), warning of elevated short-term pullback risk."})

        # 3. MACD Momentum (Max +25 / -25)
        macd = latest["macd"]
        macd_signal = latest["macd_signal"]
        macd_hist = latest["macd_hist"]

        if macd > macd_signal and macd_hist > 0:
            score += 20
            signals.append({"name": "MACD", "signal": "Bullish", "desc": f"MACD line ({macd:.2f}) is above Signal line ({macd_signal:.2f}) with expanding positive histogram."})
        elif macd > macd_signal and macd_hist <= 0:
            score += 5
            signals.append({"name": "MACD", "signal": "Weak Bullish", "desc": "MACD is above signal line but momentum is decelerating."})
        elif macd < macd_signal and macd_hist < 0:
            score -= 20
            signals.append({"name": "MACD", "signal": "Bearish", "desc": f"MACD line ({macd:.2f}) is below Signal line ({macd_signal:.2f}) with negative momentum."})
        else:
            score -= 5
            signals.append({"name": "MACD", "signal": "Neutral/Weak Bearish", "desc": "MACD histogram is flat or consolidating."})

        # 4. Bollinger Bands & Volatility (Max +10 / -10)
        bb_pct = latest["bb_pct"]
        if bb_pct <= 0.05:
            if in_macro_uptrend:
                score += 10
                signals.append({"name": "Bollinger Bands", "signal": "Bullish Reversal", "desc": "Price is testing lower Bollinger Band in a macro uptrend, suggesting support bounce potential."})
            else:
                signals.append({"name": "Bollinger Bands", "signal": "Caution (Lower Band Test)", "desc": "Price is hugging the lower Bollinger Band below 200 SMA; wait for stabilization."})
        elif bb_pct >= 0.95:
            score -= 10
            signals.append({"name": "Bollinger Bands", "signal": "Overextended", "desc": "Price is hugging the upper Bollinger Band, indicating stretched valuation."})
        else:
            signals.append({"name": "Bollinger Bands", "signal": "Neutral", "desc": f"Price is trading comfortably inside bands (Band %: {bb_pct*100:.1f}%)."})

        # Clamp score between -100 and +100
        score = max(-100.0, min(100.0, score))

        if score >= 50:
            label = "Strong Bullish"
        elif score >= 15:
            label = "Bullish"
        elif score > -15:
            label = "Neutral"
        elif score > -50:
            label = "Bearish"
        else:
            label = "Strong Bearish"

        return {
            "score": round(score, 1),
            "label": label,
            "signals": signals,
            "details": latest,
        }
