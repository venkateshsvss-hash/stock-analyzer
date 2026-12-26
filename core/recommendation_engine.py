"""
Investment Recommendation Engine.
Synthesizes Technical, Fundamental, Sentiment, and Dividend metrics into an
actionable investment recommendation (Strong Buy, Buy, Hold, Sell, Strong Sell),
target price estimation, stop loss, and explicit "Reasons to Buy / Sell / Hold".
"""

from typing import Dict, Any, List

class InvestmentRecommendationEngine:
    """Calculates weighted multi-factor investment score and detailed thesis."""

    def __init__(
        self,
        technical_result: Dict[str, Any],
        fundamental_result: Dict[str, Any],
        sentiment_result: Dict[str, Any],
        info: Dict[str, Any],
        dividend_data: Dict[str, Any] = None,
        tech_weight: float = 0.35,
        fund_weight: float = 0.45,
        sent_weight: float = 0.20,
    ):
        self.technical = technical_result or {}
        self.fundamental = fundamental_result or {}
        self.sentiment = sentiment_result or {}
        self.info = info or {}
        self.dividend = dividend_data or {}

        # Normalize weights
        total_w = tech_weight + fund_weight + sent_weight
        if total_w <= 0:
            total_w = 1.0
        self.tech_w = tech_weight / total_w
        self.fund_w = fund_weight / total_w
        self.sent_w = sent_weight / total_w

    def generate_recommendation(self) -> Dict[str, Any]:
        """Compute the composite rating, target price, risk level, and executive rationale."""
        tech_score = float(self.technical.get("score", 0.0))
        fund_score = float(self.fundamental.get("score", 0.0))
        sent_score = float(self.sentiment.get("score", 0.0))

        # Composite score (-100 to +100)
        composite_score = (
            (self.fund_w * fund_score) +
            (self.tech_w * tech_score) +
            (self.sent_w * sent_score)
        )
        composite_score = round(max(-100.0, min(100.0, composite_score)), 1)

        # Recommendation categorization
        if composite_score >= 50:
            recommendation = "STRONG BUY"
            rec_color = "#10B981"  # Emerald Green
            action_desc = "High conviction accumulation. Fundamentals, technical momentum, and sentiment are all firmly aligned."
        elif composite_score >= 15:
            recommendation = "BUY"
            rec_color = "#34D399"  # Light Green
            action_desc = "Favorable risk-reward profile. Bullish catalysts outweigh current market risks."
        elif composite_score > -15:
            recommendation = "HOLD"
            rec_color = "#F59E0B"  # Amber
            action_desc = "Balanced risk-reward. Maintain current positions; await clearer directional breakout or valuation repricing."
        elif composite_score > -50:
            recommendation = "SELL"
            rec_color = "#F87171"  # Light Red
            action_desc = "Defensive posture recommended. Rising technical weakness or fundamental valuation headwinds."
        else:
            recommendation = "STRONG SELL"
            rec_color = "#EF4444"  # Red
            action_desc = "Significant downside risk. Severe fundamental deterioration and bearish momentum."

        # Confidence level calculation
        signs = [s > 5 for s in [tech_score, fund_score, sent_score]]
        neg_signs = [s < -5 for s in [tech_score, fund_score, sent_score]]
        if all(signs) or all(neg_signs):
            confidence = "High (Three-Pillar Alignment)"
        elif sum(signs) >= 2 or sum(neg_signs) >= 2:
            confidence = "Moderate (Majority Consensus)"
        else:
            confidence = "Divergent (Mixed Signals Across Pillars)"

        # Target Price & Stop-Loss Calculation
        current_price = float(self.info.get("currentPrice", 0.0))
        target_mean = self.info.get("targetMeanPrice")
        tech_details = self.technical.get("details", {})
        support = tech_details.get("support", current_price * 0.9)
        resistance = tech_details.get("resistance", current_price * 1.1)
        atr = tech_details.get("atr", current_price * 0.03)

        # Estimate model target price
        if target_mean and target_mean > 0:
            score_factor = 1.0 + (composite_score / 300.0)
            model_target = (target_mean * 0.6) + (current_price * score_factor * 0.4)
        else:
            model_target = current_price * (1.0 + (composite_score / 200.0))

        model_target = round(max(current_price * 0.4, model_target), 2)
        upside_pct = round(((model_target - current_price) / current_price * 100), 2) if current_price else 0.0

        # Suggested Stop Loss
        if recommendation in ["STRONG BUY", "BUY"]:
            suggested_stop = round(max(support * 0.98, current_price - (2 * atr)), 2)
        else:
            suggested_stop = round(current_price * 0.95, 2)

        # Risk Assessment
        beta = self.info.get("beta", 1.0)
        risk_level = "Medium"
        if beta > 1.4 or composite_score < -30:
            risk_level = "High"
        elif beta < 0.85 and fund_score > 30:
            risk_level = "Low"

        # --- SPECIFIC STRUCTURED REASONS TO BUY / HOLD / SELL ---
        core_reasons = []
        curr_sym = self.info.get("currencySymbol", "$")

        if recommendation in ["STRONG BUY", "BUY"]:
            # 1. Fundamental Safety & Quality
            safe_cnt = self.fundamental.get("safe_count", 0)
            tot_cnt = self.fundamental.get("total_metrics", 1)
            safety_rate = self.fundamental.get("safety_rate", 0)
            if safety_rate >= 60:
                core_reasons.append({
                    "pillar": "Fundamental Health",
                    "badge": "🟢 Safe Fundamentals",
                    "title": f"Strong Balance Sheet & Safety Margin ({safe_cnt} of {tot_cnt} metrics safe)",
                    "detail": f"{safety_rate}% of monitored fundamental criteria (valuation, profitability, debt, liquidity) are within conservative institutional safe limits."
                })

            for s in self.fundamental.get("strengths", [])[:2]:
                core_reasons.append({
                    "pillar": "Fundamental Strength",
                    "badge": "🟢 High Quality",
                    "title": s.split(":")[0] if ":" in s else "Fundamental Advantage",
                    "detail": s
                })

            # 2. Dividend Payouts & Yield
            if self.dividend.get("has_dividends"):
                div_yield = self.dividend.get("dividend_yield", 0.0)
                div_rate = self.dividend.get("dividend_rate", 0.0)
                payout = self.dividend.get("payout_ratio", 0.0)
                core_reasons.append({
                    "pillar": "Dividend Income",
                    "badge": "💰 Shareholder Cash Flow",
                    "title": f"Reliable Cash Return (Yield: {div_yield:.2f}%)",
                    "detail": f"Provides recurring cash dividends of {curr_sym}{div_rate:.2f}/share annually with a sustainable {payout:.1f}% payout ratio."
                })

            # 3. Technical Momentum
            for sig in self.technical.get("signals", []):
                if "Bullish" in sig.get("signal", ""):
                    core_reasons.append({
                        "pillar": "Technical Momentum",
                        "badge": "📈 Upward Momentum",
                        "title": f"{sig['name']} ({sig['signal']})",
                        "detail": sig["desc"]
                    })
                    break

            # 4. Upside Projection
            if upside_pct > 0:
                core_reasons.append({
                    "pillar": "Valuation Upside",
                    "badge": "🎯 Target Upside",
                    "title": f"Projected Return of +{upside_pct:.1f}%",
                    "detail": f"Multi-factor target price is {curr_sym}{model_target:,.2f} versus current price of {curr_sym}{current_price:,.2f}, offering favorable risk-to-reward."
                })

            # 5. Media Sentiment
            if sent_score > 10:
                core_reasons.append({
                    "pillar": "Market Sentiment",
                    "badge": "📣 Positive Catalyst",
                    "title": "Favorable News Flow",
                    "detail": self.sentiment.get("summary", "Media headlines indicate positive investor reception.")
                })

        elif recommendation == "HOLD":
            core_reasons.append({
                "pillar": "Balanced Risk-Reward",
                "badge": "🟡 Neutral Wait & Watch",
                "title": "Mixed Fundamental & Technical Signals",
                "detail": "Valuation and momentum metrics are in equilibrium. Maintain existing positions and await an earnings beat or technical breakout."
            })
            for s in self.fundamental.get("strengths", [])[:1]:
                core_reasons.append({"pillar": "Supportive Factor", "badge": "🟢 Strength", "title": "Solid Anchor", "detail": s})
            for r in self.fundamental.get("risks", [])[:1]:
                core_reasons.append({"pillar": "Cautionary Factor", "badge": "🔴 Risk", "title": "Headwind to Monitor", "detail": r})

        else: # SELL or STRONG SELL
            core_reasons.append({
                "pillar": "Elevated Risk",
                "badge": "🔴 Defensive Caution",
                "title": "Severe Headwinds & Momentum Deterioration",
                "detail": f"Composite quantitative rating of {composite_score:+.1f} indicates negative risk-reward skew. Capital preservation recommended."
            })
            for r in self.fundamental.get("risks", [])[:2]:
                core_reasons.append({"pillar": "Fundamental Risk", "badge": "🔴 Outside Safe Limit", "title": "Fundamental Headwind", "detail": r})
            for sig in self.technical.get("signals", []):
                if "Bearish" in sig.get("signal", ""):
                    core_reasons.append({"pillar": "Technical Breakdown", "badge": "📉 Downside Momentum", "title": sig["name"], "detail": sig["desc"]})
                    break

        return {
            "recommendation": recommendation,
            "badge_color": rec_color,
            "action_desc": action_desc,
            "composite_score": composite_score,
            "confidence": confidence,
            "current_price": current_price,
            "target_price": model_target,
            "upside_percent": upside_pct,
            "suggested_stop_loss": suggested_stop,
            "risk_level": risk_level,
            "time_horizon": "6 - 12 Months (Medium to Long Term)" if recommendation in ["BUY", "STRONG BUY", "HOLD"] else "Tactical / Short Term",
            "factor_scores": {
                "Fundamental": fund_score,
                "Technical": tech_score,
                "Sentiment": sent_score,
            },
            "weights": {
                "Fundamental": round(self.fund_w * 100),
                "Technical": round(self.tech_w * 100),
                "Sentiment": round(self.sent_w * 100),
            },
            "core_reasons": core_reasons[:6],
            "bullish_catalysts": self.fundamental.get("strengths", [])[:4],
            "bearish_headwinds": self.fundamental.get("risks", [])[:4],
        }
