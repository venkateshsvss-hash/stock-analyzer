"""
Fundamental Analysis Module.
Analyzes financial statements, valuation multiples, profitability,
solvency, and growth with visual Safe vs. Outside Limit indicators (Green/Red).
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np

class FundamentalAnalyzer:
    """Evaluates company fundamentals against institutional safe limit benchmarks."""

    def __init__(self, info: Dict[str, Any], financials: Dict[str, pd.DataFrame] = None):
        self.info = info or {}
        self.financials = financials or {}

    def _is_banking_stock(self) -> bool:
        """Identify banking equities so Price-to-Book uses banking-specific valuation thresholds."""
        sector = str(self.info.get("sector") or "").lower()
        industry = str(self.info.get("industry") or "").lower()
        name = str(self.info.get("longName") or self.info.get("shortName") or "").lower()
        sym = str(self.info.get("symbol") or "").lower()
        if "bank" in industry:
            return True
        if "financial" in sector and ("bank" in name or "bank" in sym):
            return True
        return False

    def analyze(self) -> Dict[str, Any]:
        """Perform comprehensive fundamental analysis with green/red safe limit benchmarks."""
        val_score = 0.0
        prof_score = 0.0
        solv_score = 0.0
        growth_score = 0.0

        strengths = []
        risks = []
        detailed_benchmarks = []

        safe_count = 0
        moderate_count = 0
        risk_count = 0

        # Helper to classify and record metric
        def evaluate_metric(name, category, value_raw, formatted_val, safe_benchmark, status, verdict):
            nonlocal safe_count, moderate_count, risk_count
            if status == "SAFE":
                indicator = "🟢 Within Safe Limit"
                color = "#10B981"
                safe_count += 1
            elif status == "MODERATE":
                indicator = "🟡 Moderate"
                color = "#F59E0B"
                moderate_count += 1
            else:
                indicator = "🔴 Outside Safe Limit (Risk)"
                color = "#EF4444"
                risk_count += 1

            return {
                "name": name,
                "category": category,
                "value": formatted_val,
                "raw_value": value_raw,
                "benchmark": safe_benchmark,
                "status": status,
                "indicator": indicator,
                "color": color,
                "verdict": verdict,
            }

        # ==========================================
        # 1. VALUATION MULTIPLES (Weight: 30%)
        # ==========================================
        val_items = []
        pe = self.info.get("trailingPE")
        if pe is not None:
            if pe > 0 and pe <= 25.0:
                s, v, pts = "SAFE", f"Trailing P/E of {pe:.1f}x is well within the safe boundary (< 25x). Favorable entry valuation.", 15
                strengths.append(f"Valuation: Attractive P/E ({pe:.1f}x) is within the safe limit (< 25x).")
            elif pe > 25.0 and pe <= 38.0:
                s, v, pts = "MODERATE", f"Trailing P/E of {pe:.1f}x reflects a growth premium, acceptable for high-quality market leaders.", 0
            else:
                s = "RISK"
                v = f"Trailing P/E of {pe:.1f}x exceeds safe ceiling (> 38x), posing valuation compression risk." if pe > 0 else "Unprofitable: Negative P/E indicates net loss over trailing 12 months."
                pts = -15
                risks.append(f"Valuation: Elevated P/E of {pe:.1f}x is outside the conservative safe limit.")
            val_score += pts
            val_items.append(evaluate_metric("Trailing P/E", "Valuation", pe, f"{pe:.1f}x", "< 25.0x", s, v))

        fwd_pe = self.info.get("forwardPE")
        if fwd_pe is not None:
            if fwd_pe > 0 and fwd_pe <= 22.0:
                s, v = "SAFE", f"Forward P/E of {fwd_pe:.1f}x indicates projected earnings comfortably justify the price."
                val_score += 10
            elif fwd_pe > 22.0 and fwd_pe <= 32.0:
                s, v = "MODERATE", f"Forward P/E of {fwd_pe:.1f}x is moderately priced against projected forward growth."
            else:
                s, v = "RISK", f"Forward P/E of {fwd_pe:.1f}x exceeds safe limit (> 32x), leaving minimal margin of safety."
                val_score -= 8
            val_items.append(evaluate_metric("Forward P/E", "Valuation", fwd_pe, f"{fwd_pe:.1f}x", "< 22.0x", s, v))

        peg = self.info.get("pegRatio")
        if peg is not None and peg > 0:
            if peg < 1.2:
                s, v, pts = "SAFE", f"PEG of {peg:.2f} is under safe limit (< 1.2), indicating stock is undervalued relative to projected growth.", 10
                strengths.append(f"Growth Value: Favorable PEG ratio ({peg:.2f} < 1.2) shows undervalued earnings growth.")
            elif peg <= 1.8:
                s, v, pts = "MODERATE", f"PEG of {peg:.2f} indicates fair valuation in line with earnings expansion.", 0
            else:
                s, v, pts = "RISK", f"PEG of {peg:.2f} exceeds safe threshold (> 1.8), signaling premium pricing relative to growth rate.", -8
                risks.append(f"Valuation: High PEG ratio ({peg:.2f}) indicates price outpaces growth expectation.")
            val_score += pts
            val_items.append(evaluate_metric("PEG Ratio", "Valuation", peg, f"{peg:.2f}", "< 1.20", s, v))

        is_bank = self._is_banking_stock()
        pb = self.info.get("priceToBook")
        if pb is not None and pb > 0:
            if is_bank:
                pb_limit = "< 2.2x (Bank)"
                if pb <= 2.2:
                    s = "SAFE"
                    v = f"Bank P/B of {pb:.2f}x is attractively valued within conservative banking safe limit (< 2.2x book)."
                    val_score += 15
                    strengths.append(f"Bank Valuation: Attractive Price-to-Book ({pb:.2f}x < 2.2x) offers strong margin of safety.")
                elif pb <= 3.5:
                    s = "MODERATE"
                    v = f"Bank P/B of {pb:.2f}x reflects a quality banking franchise trading above conservative 2.2x book value."
                else:
                    s = "RISK"
                    v = f"Bank P/B of {pb:.2f}x exceeds banking safe ceiling (> 3.5x), leaving minimal valuation margin of safety."
                    val_score -= 12
                    risks.append(f"Bank Valuation: Elevated P/B ({pb:.2f}x > 3.5x) is expensive relative to banking book value.")
            else:
                pb_limit = "< 3.5x"
                if pb <= 3.5:
                    s, v = "SAFE", f"P/B of {pb:.2f}x provides solid net asset backing."
                    val_score += 5
                elif pb <= 10.0:
                    s, v = "MODERATE", f"P/B of {pb:.2f}x reflects standard brand and intellectual property goodwill."
                else:
                    s, v = "RISK", f"P/B of {pb:.2f}x is significantly higher than physical tangible book value."
                    val_score -= 6
                    risks.append(f"Valuation: Elevated Price-to-Book ({pb:.2f}x > 10x) leaves limited asset backing.")
            val_items.append(evaluate_metric("Price-to-Book (P/B)", "Valuation", pb, f"{pb:.2f}x", pb_limit, s, v))

        detailed_benchmarks.append({"category": "Valuation Multiples", "items": val_items})

        # ==========================================
        # 2. PROFITABILITY & MARGINS (Weight: 30%)
        # ==========================================
        prof_items = []
        net_margin = self.info.get("profitMargins")
        if net_margin is not None:
            nm_pct = net_margin * 100.0
            if nm_pct >= 12.0:
                s, v, pts = "SAFE", f"Net Margin of {nm_pct:.1f}% is comfortably within safe territory (> 12%), demonstrating strong pricing power.", 15
                strengths.append(f"High Profitability: Robust net profit margin of {nm_pct:.1f}% (> 12% safe limit).")
            elif nm_pct >= 5.0:
                s, v, pts = "MODERATE", f"Net Margin of {nm_pct:.1f}% indicates healthy, sustainable operating profits.", 0
            else:
                s, v, pts = "RISK", f"Net Margin of {nm_pct:.1f}% is below safe limit (< 5%), signaling vulnerable profitability.", -15
                risks.append(f"Margins: Subpar net margin ({nm_pct:.1f}%), vulnerable to cost inflation.")
            prof_score += pts
            prof_items.append(evaluate_metric("Net Profit Margin", "Profitability", nm_pct, f"{nm_pct:.1f}%", "> 12.0%", s, v))

        op_margin = self.info.get("operatingMargins")
        if op_margin is not None:
            op_pct = op_margin * 100.0
            if op_pct >= 15.0:
                s, v = "SAFE", f"Operating margin of {op_pct:.1f}% exceeds safe benchmark (> 15%), showing efficient core operations."
                prof_score += 10
            elif op_pct >= 7.0:
                s, v = "MODERATE", f"Operating margin of {op_pct:.1f}% is acceptable."
            else:
                s, v = "RISK", f"Operating margin of {op_pct:.1f}% is thin (< 7%), leaving narrow operational cushion."
                prof_score -= 8
            prof_items.append(evaluate_metric("Operating Margin", "Profitability", op_pct, f"{op_pct:.1f}%", "> 15.0%", s, v))

        roe = self.info.get("returnOnEquity")
        if roe is not None:
            roe_pct = roe * 100.0
            if roe_pct >= 15.0:
                s, v, pts = "SAFE", f"ROE of {roe_pct:.1f}% is superior (> 15% safe benchmark), generating exceptional return on shareholder equity.", 15
                strengths.append(f"Capital Efficiency: ROE of {roe_pct:.1f}% exceeds institutional safe benchmark (> 15%).")
            elif roe_pct >= 8.0:
                s, v, pts = "MODERATE", f"ROE of {roe_pct:.1f}% represents satisfactory capital productivity.", 0
            else:
                s, v, pts = "RISK", f"ROE of {roe_pct:.1f}% is weak (< 8% safe benchmark) or negative, indicating poor capital returns.", -12
                risks.append(f"ROE: Weak Return on Equity ({roe_pct:.1f}%), trailing institutional targets.")
            prof_score += pts
            prof_items.append(evaluate_metric("Return on Equity (ROE)", "Profitability", roe_pct, f"{roe_pct:.1f}%", "> 15.0%", s, v))

        detailed_benchmarks.append({"category": "Profitability & Quality", "items": prof_items})

        # ==========================================
        # 3. BALANCE SHEET & SOLVENCY (Weight: 20%)
        # ==========================================
        solv_items = []
        de = self.info.get("debtToEquity")
        if de is not None:
            de_ratio = de if de < 10 else de / 100.0
            if de_ratio <= 0.80:
                s, v, pts = "SAFE", f"Debt-to-Equity of {de_ratio:.2f} is well within fortress safety limit (< 0.80), implying negligible debt distress risk.", 15
                strengths.append(f"Financial Health: Low Debt-to-Equity of {de_ratio:.2f} ensures fortress balance sheet safety.")
            elif de_ratio <= 1.60:
                s, v, pts = "MODERATE", f"Debt-to-Equity of {de_ratio:.2f} represents moderate, manageable balance sheet leverage.", 0
            else:
                s, v, pts = "RISK", f"Debt-to-Equity of {de_ratio:.2f} breaches safe limits (> 1.60), creating high sensitivity to interest rate spikes.", -15
                risks.append(f"Debt Risk: High Debt-to-Equity ratio ({de_ratio:.2f}) is outside conservative safety boundaries.")
            solv_score += pts
            solv_items.append(evaluate_metric("Debt-to-Equity", "Solvency", de_ratio, f"{de_ratio:.2f}x", "< 0.80x", s, v))

        cr = self.info.get("currentRatio")
        if cr is not None:
            if cr >= 1.30:
                s, v, pts = "SAFE", f"Current ratio of {cr:.2f}x provides strong buffer to cover short-term working capital liabilities.", 10
                strengths.append(f"Liquidity Buffer: Current Ratio of {cr:.2f}x easily satisfies short-term obligations.")
            elif cr >= 1.0:
                s, v, pts = "MODERATE", f"Current ratio of {cr:.2f}x meets short-term obligations but has narrow buffer.", 0
            else:
                s, v, pts = "RISK", f"Current ratio of {cr:.2f}x (< 1.0) is outside safe limit, indicating a potential working capital squeeze.", -12
                risks.append(f"Liquidity Risk: Current Ratio ({cr:.2f}x < 1.0) indicates working capital strain.")
            solv_score += pts
            solv_items.append(evaluate_metric("Current Ratio (Liquidity)", "Solvency", cr, f"{cr:.2f}x", "> 1.30x", s, v))

        fcf = self.info.get("freeCashflow")
        curr_sym = self.info.get("currencySymbol", "$")
        if fcf is not None:
            if fcf > 0:
                s, v = "SAFE", f"Positive Free Cash Flow generation ({curr_sym}{fcf/1e9:.2f}B) funds expansion, R&D, and dividends without dilutive debt."
                solv_score += 10
                strengths.append(f"Cash Generation: Substantial positive Free Cash Flow of {curr_sym}{(fcf/1e9):.2f}B.")
            else:
                s, v = "RISK", f"Negative Free Cash Flow burn ({curr_sym}{abs(fcf/1e9):.2f}B) creates ongoing cash depletion."
                solv_score -= 10
                risks.append("Cash Flow: Negative Free Cash Flow requires external financing.")
            solv_items.append(evaluate_metric("Free Cash Flow", "Solvency", fcf, f"{curr_sym}{fcf/1e9:.2f}B", f"Positive (> {curr_sym}0)", s, v))

        detailed_benchmarks.append({"category": "Solvency & Balance Sheet", "items": solv_items})

        # ==========================================
        # 4. GROWTH DYNAMICS (Weight: 20%)
        # ==========================================
        growth_items = []
        rev_g = self.info.get("revenueGrowth")
        if rev_g is not None:
            rg_pct = rev_g * 100.0
            if rg_pct >= 10.0:
                s, v, pts = "SAFE", f"Top-line revenue grew {rg_pct:.1f}% YoY, demonstrating strong product market demand.", 12
                strengths.append(f"Top-Line Growth: Revenue expanded by {rg_pct:.1f}% YoY (> 10% safe benchmark).")
            elif rg_pct >= 2.0:
                s, v, pts = "MODERATE", f"Revenue grew {rg_pct:.1f}% YoY, keeping pace with baseline economic growth.", 0
            else:
                s, v, pts = "RISK", f"Revenue contracted by {abs(rg_pct):.1f}% YoY, signaling top-line business headwinds.", -12
                risks.append(f"Top-Line Contraction: Revenue fell {abs(rg_pct):.1f}% YoY.")
            growth_score += pts
            growth_items.append(evaluate_metric("Revenue Growth (YoY)", "Growth", rg_pct, f"{rg_pct:.1f}%", "> 10.0%", s, v))

        earn_g = self.info.get("earningsGrowth")
        if earn_g is not None:
            eg_pct = earn_g * 100.0
            if eg_pct >= 12.0:
                s, v, pts = "SAFE", f"Bottom-line earnings grew {eg_pct:.1f}% YoY, reflecting expanding profitability.", 12
                strengths.append(f"Bottom-Line Growth: Earnings grew {eg_pct:.1f}% YoY.")
            elif eg_pct >= 0.0:
                s, v, pts = "MODERATE", f"Earnings grew {eg_pct:.1f}% YoY, remaining stable.", 0
            else:
                s, v, pts = "RISK", f"Earnings contracted by {abs(eg_pct):.1f}% YoY.", -10
                risks.append(f"Earnings Contraction: Profits fell {abs(eg_pct):.1f}% YoY.")
            growth_score += pts
            growth_items.append(evaluate_metric("Earnings Growth (YoY)", "Growth", eg_pct, f"{eg_pct:.1f}%", "> 12.0%", s, v))

        detailed_benchmarks.append({"category": "Growth Momentum", "items": growth_items})

        # Calculate composite fundamental score (max raw SAFE sum ~139 -> scaled proportionally to 100)
        raw_score = val_score + prof_score + solv_score + growth_score
        total_score = max(-100.0, min(100.0, raw_score * 0.72))

        total_checked = safe_count + moderate_count + risk_count
        safety_pct = round((safe_count / total_checked * 100), 1) if total_checked > 0 else 50.0

        if total_score >= 45:
            label = "Strong Fundamentals"
        elif total_score >= 15:
            label = "Solid Fundamentals"
        elif total_score > -15:
            label = "Mixed / Neutral Fundamentals"
        elif total_score > -45:
            label = "Weak Fundamentals"
        else:
            label = "High Fundamental Risk"

        return {
            "score": round(total_score, 1),
            "label": label,
            "is_banking": is_bank,
            "safety_rate": safety_pct,
            "safe_count": safe_count,
            "moderate_count": moderate_count,
            "risk_count": risk_count,
            "total_metrics": total_checked,
            "detailed_benchmarks": detailed_benchmarks,
            "strengths": strengths[:5],
            "risks": risks[:5],
            "category_scores": {
                "Valuation": round(val_score, 1),
                "Profitability": round(prof_score, 1),
                "Solvency": round(solv_score, 1),
                "Growth": round(growth_score, 1),
            }
        }
