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

    def _apply_recommendation_gates(
        self,
        composite_score: float,
        tech_score: float,
        fund_score: float,
        sent_score: float,
    ):
        """Classify score with tighter thresholds plus bearish-trend and recent-news guardrails."""
        if composite_score >= 55:
            recommendation = "STRONG BUY"
            rec_color = "#10B981"
            action_desc = "High conviction accumulation. Fundamentals, technical momentum, and sentiment are all firmly aligned."
        elif composite_score >= 28:
            recommendation = "BUY"
            rec_color = "#34D399"
            action_desc = "Favorable risk-reward profile. Bullish fundamentals, trend, and recent news outweigh market risks."
        elif composite_score > -15:
            recommendation = "HOLD"
            rec_color = "#F59E0B"
            action_desc = "Balanced or mixed signals. Maintain existing positions and wait for clearer trend or news alignment."
        elif composite_score > -45:
            recommendation = "SELL"
            rec_color = "#F87171"
            action_desc = "Defensive posture recommended. Rising technical weakness, bad news flow, or valuation headwinds."
        else:
            recommendation = "STRONG SELL"
            rec_color = "#EF4444"
            action_desc = "Significant downside risk. Severe fundamental deterioration and bearish momentum."

        recent_good = int(self.sentiment.get("recent_good_count") or 0)
        recent_bad = int(self.sentiment.get("recent_bad_count") or 0)
        recent_news_score = float(self.sentiment.get("recent_news_score", sent_score) or 0.0)
        safety_rate = float(self.fundamental.get("safety_rate", 50.0) or 0.0)
        guardrail_notes: List[str] = []

        # Gate 1: Bearish trend veto (do not issue BUY while price is in a strong downtrend)
        if recommendation in ("STRONG BUY", "BUY") and tech_score < -15.0:
            recommendation = "HOLD"
            rec_color = "#F59E0B"
            note = f"Signal capped at HOLD because technical momentum is bearish ({tech_score:+.1f}); wait for trend reversal confirmation."
            guardrail_notes.append(note)
            action_desc = f"Solid fundamentals, but technical trend is bearish ({tech_score:+.1f}). Hold / accumulate only after reversal."

        # Gate 2: Recent bad-news guardrail
        if recent_bad > recent_good and (recent_news_score <= -20.0 or sent_score <= -20.0):
            if recommendation == "STRONG BUY":
                if recent_news_score <= -30.0 or (recent_bad >= 2 and recent_good == 0):
                    recommendation = "HOLD"
                    rec_color = "#F59E0B"
                else:
                    recommendation = "BUY"
                    rec_color = "#34D399"
                note = f"Downgraded from STRONG BUY to {recommendation} due to recent negative news ({recent_bad} bad vs {recent_good} good articles)."
                guardrail_notes.append(note)
                action_desc = f"{note} Monitor incoming headlines before adding capital."
            elif recommendation == "BUY" and (recent_news_score <= -25.0 or (recent_bad >= 2 and recent_good == 0)):
                recommendation = "HOLD"
                rec_color = "#F59E0B"
                note = f"Downgraded from BUY to HOLD due to recent negative news headwinds ({recent_bad} bad vs {recent_good} good articles)."
                guardrail_notes.append(note)
                action_desc = f"{note} Wait for sentiment stabilization."

        # Gate 3: Fundamental safety floor for BUY
        if recommendation in ("STRONG BUY", "BUY") and fund_score < 0 and safety_rate < 45.0:
            recommendation = "HOLD"
            rec_color = "#F59E0B"
            note = f"Capped at HOLD because fundamental safety rate ({safety_rate:.0f}%) is below 45%."
            guardrail_notes.append(note)
            action_desc = f"{note} Balance-sheet or profitability metrics remain weak."

        # Gate 4: Recent good-news confirmation when fundamentals & trend are supportive
        if (
            recommendation == "HOLD"
            and not guardrail_notes
            and composite_score >= 22.0
            and tech_score >= 0.0
            and fund_score >= 20.0
            and recent_good >= 2
            and recent_bad == 0
            and recent_news_score >= 20.0
        ):
            recommendation = "BUY"
            rec_color = "#34D399"
            note = f"Upgraded to BUY: {recent_good} strong recent positive news catalyst(s) backed by healthy fundamentals and chart."
            guardrail_notes.append(note)
            action_desc = note

        return recommendation, rec_color, action_desc, " ".join(guardrail_notes)

    def _compute_positive_condition_projection(
        self,
        current_price: float,
        composite_score: float,
        tech_score: float,
        fund_score: float,
        sent_score: float,
        curr_sym: str,
    ) -> Dict[str, Any]:
        """Compute base target price and a 12M projected price driven by verified positive conditions."""
        if current_price <= 0:
            return {
                "target_price": 0.0,
                "upside_percent": 0.0,
                "positive_projected_price": 0.0,
                "positive_upside_percent": 0.0,
                "projection_horizon": "12 Months (Positive-Condition Scenario)",
                "positive_drivers": [],
            }

        target_mean = float(self.info.get("targetMeanPrice") or 0.0)
        target_high = float(self.info.get("targetHighPrice") or 0.0)
        earn_g = float(self.info.get("earningsGrowth") or 0.0)
        rev_g = float(self.info.get("revenueGrowth") or 0.0)
        roe = float(self.info.get("returnOnEquity") or 0.0)
        safety_rate = float(self.fundamental.get("safety_rate") or 0.0)
        div_yield = float(self.dividend.get("dividend_yield") or 0.0) if self.dividend.get("has_dividends") else 0.0

        tech_details = self.technical.get("details", {})
        sma_200 = float(tech_details.get("sma_200") or current_price)
        resistance = float(tech_details.get("resistance") or current_price)
        recent_good = int(self.sentiment.get("recent_good_count") or 0)
        recent_bad = int(self.sentiment.get("recent_bad_count") or 0)
        recent_news_score = float(self.sentiment.get("recent_news_score", sent_score) or 0.0)

        # Base fair-value target price (6-12M balanced model)
        if target_mean > 0:
            score_factor = 1.0 + (composite_score / 300.0)
            model_target = (target_mean * 0.6) + (current_price * score_factor * 0.4)
        else:
            model_target = current_price * (1.0 + (composite_score / 220.0))

        # Apply slight realistic discount when active chart or news is bearish
        if tech_score < -15.0 or (recent_bad > recent_good and recent_news_score <= -20.0):
            model_target = min(model_target, current_price * (1.0 + max(-0.08, composite_score / 300.0)))

        model_target = round(max(current_price * 0.4, model_target), 2)
        upside_pct = round(((model_target - current_price) / current_price * 100), 2)

        # Positive-condition future drivers (12M upside projection when positive catalysts play out)
        drivers: List[Dict[str, Any]] = []

        if earn_g > 0.02 or rev_g > 0.03:
            blended_g = 0.6 * min(0.35, max(0.0, earn_g)) + 0.4 * min(0.30, max(0.0, rev_g))
            g_boost = round(min(18.0, blended_g * 75.0), 1)
            if g_boost >= 1.5:
                drivers.append({
                    "condition": "Earnings & Revenue Growth",
                    "impact_pct": g_boost,
                    "detail": f"Revenue ({rev_g*100:+.1f}% YoY) & Earnings ({earn_g*100:+.1f}% YoY) expansion supports +{g_boost:.1f}% compounding upside."
                })

        if fund_score >= 20 or safety_rate >= 60:
            q_boost = round(min(10.0, max(2.0, (max(0.0, fund_score) / 100.0) * 9.0)), 1)
            drivers.append({
                "condition": "Strong Fundamental Balance Sheet",
                "impact_pct": q_boost,
                "detail": f"{safety_rate:.0f}% fundamental safe limits (ROE {roe*100:.1f}%) justify +{q_boost:.1f}% quality valuation support."
            })

        if recent_good > 0 and (recent_news_score > 5.0 or sent_score > 5.0):
            news_boost = round(min(7.5, max(1.5, (max(recent_news_score, sent_score) / 100.0) * 6.5 + recent_good * 0.5)), 1)
            drivers.append({
                "condition": "Positive Recent News Catalysts",
                "impact_pct": news_boost,
                "detail": f"{recent_good} recent bullish headline(s) contribute +{news_boost:.1f}% sentiment catalyst upside."
            })

        if tech_score >= 15.0:
            res_gap = ((resistance - current_price) / current_price * 100.0) if resistance > current_price else 0.0
            t_boost = round(min(10.0, max(2.5, res_gap * 0.6 + (tech_score / 100.0) * 5.0)), 1)
            drivers.append({
                "condition": "Bullish Technical Breakout Trend",
                "impact_pct": t_boost,
                "detail": f"Positive technical momentum ({tech_score:+.1f}) adds +{t_boost:.1f}% breakout upside potential."
            })
        elif sma_200 > current_price * 1.03 and fund_score >= 25.0:
            rec_gap = (sma_200 - current_price) / current_price * 100.0
            t_boost = round(min(10.0, rec_gap * 0.55), 1)
            drivers.append({
                "condition": "Mean-Reversion Recovery to 200 SMA",
                "impact_pct": t_boost,
                "detail": f"Trading {rec_gap:.1f}% below 200 SMA; if trend reverses positive, recovery adds +{t_boost:.1f}% upside."
            })

        if target_mean > current_price * 1.02:
            a_gap = (target_mean - current_price) / current_price * 100.0
            a_boost = round(min(12.0, a_gap * 0.35), 1)
            drivers.append({
                "condition": "Analyst Consensus Target Support",
                "impact_pct": a_boost,
                "detail": f"Analyst mean target of {curr_sym}{target_mean:,.2f} (+{a_gap:.1f}%) supports +{a_boost:.1f}% re-rating potential."
            })

        if div_yield >= 1.0:
            d_boost = round(min(4.0, div_yield * 0.5), 1)
            drivers.append({
                "condition": "Dividend Income Cushion",
                "impact_pct": d_boost,
                "detail": f"{div_yield:.2f}% annual dividend yield adds +{d_boost:.1f}% total-return support."
            })

        raw_pos_upside = sum(d["impact_pct"] for d in drivers)
        pos_upside_pct = round(min(45.0, max(3.0, raw_pos_upside)), 1) if drivers else 2.0
        pos_proj_price = round(current_price * (1.0 + pos_upside_pct / 100.0), 2)

        if target_high > pos_proj_price and target_high <= current_price * 1.65 and len(drivers) >= 2:
            pos_proj_price = round((pos_proj_price * 0.65) + (target_high * 0.35), 2)
            pos_upside_pct = round(((pos_proj_price - current_price) / current_price * 100.0), 1)

        if pos_proj_price < model_target and drivers:
            pos_proj_price = round(model_target * 1.05, 2)
            pos_upside_pct = round(((pos_proj_price - current_price) / current_price * 100.0), 1)

        return {
            "target_price": model_target,
            "upside_percent": upside_pct,
            "positive_projected_price": pos_proj_price,
            "positive_upside_percent": pos_upside_pct,
            "projection_horizon": "12 Months (Positive-Condition Scenario)" if drivers else "Baseline (Limited Positive Catalysts)",
            "positive_drivers": drivers,
        }

    def generate_recommendation(self) -> Dict[str, Any]:
        """Compute the composite rating, target price, positive-condition projection, risk level, and executive rationale."""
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

        recommendation, rec_color, action_desc, guardrail_note = self._apply_recommendation_gates(
            composite_score, tech_score, fund_score, sent_score
        )

        # Confidence level calculation
        signs = [s > 5 for s in [tech_score, fund_score, sent_score]]
        neg_signs = [s < -5 for s in [tech_score, fund_score, sent_score]]
        if all(signs) or all(neg_signs):
            confidence = "High (Three-Pillar Alignment)"
        elif sum(signs) >= 2 or sum(neg_signs) >= 2:
            confidence = "Moderate (Majority Consensus)"
        else:
            confidence = "Divergent (Mixed Signals Across Pillars)"

        # Target Price, Positive-Condition Projection & Stop-Loss Calculation
        current_price = float(self.info.get("currentPrice", 0.0))
        tech_details = self.technical.get("details", {})
        support = tech_details.get("support", current_price * 0.9)
        atr = tech_details.get("atr", current_price * 0.03)
        curr_sym = self.info.get("currencySymbol", "$")

        proj = self._compute_positive_condition_projection(
            current_price, composite_score, tech_score, fund_score, sent_score, curr_sym
        )
        model_target = proj["target_price"]
        upside_pct = proj["upside_percent"]
        pos_proj_price = proj["positive_projected_price"]
        pos_upside_pct = proj["positive_upside_percent"]
        pos_drivers = proj["positive_drivers"]

        # Suggested Stop Loss
        if recommendation in ["STRONG BUY", "BUY"]:
            suggested_stop = round(max(support * 0.98, current_price - (2 * atr)), 2)
        else:
            suggested_stop = round(current_price * 0.95, 2)

        # Risk Assessment
        beta = float(self.info.get("beta") or 1.0)
        risk_level = "Medium"
        if beta > 1.4 or composite_score < -30 or self.sentiment.get("recent_bad_count", 0) > self.sentiment.get("recent_good_count", 0) + 1:
            risk_level = "High"
        elif beta < 0.85 and fund_score > 30 and tech_score >= 0:
            risk_level = "Low"

        # --- SPECIFIC STRUCTURED REASONS TO BUY / HOLD / SELL ---
        core_reasons = []
        if guardrail_note:
            core_reasons.append({
                "pillar": "Strategy Guardrail",
                "badge": "🟡 Signal Guardrail" if recommendation == "HOLD" else "🟢 News Confirmation",
                "title": "Trend & Recent News Gate Applied",
                "detail": guardrail_note,
            })

        recent_good = self.sentiment.get("good_news", [])
        recent_bad = self.sentiment.get("bad_news", [])
        good_cnt = int(self.sentiment.get("recent_good_count") or len(recent_good))
        bad_cnt = int(self.sentiment.get("recent_bad_count") or len(recent_bad))
        news_verdict = self.sentiment.get("news_verdict") or "Neutral / Limited Recent News"

        if recommendation in ["STRONG BUY", "BUY"]:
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

            for sig in self.technical.get("signals", []):
                if "Bullish" in sig.get("signal", ""):
                    core_reasons.append({
                        "pillar": "Technical Momentum",
                        "badge": "📈 Upward Momentum",
                        "title": f"{sig['name']} ({sig['signal']})",
                        "detail": sig["desc"]
                    })
                    break

            if upside_pct > 0:
                core_reasons.append({
                    "pillar": "Valuation Upside",
                    "badge": "🎯 Target Upside",
                    "title": f"Base Target {curr_sym}{model_target:,.2f} (Bull Projection {curr_sym}{pos_proj_price:,.2f})",
                    "detail": f"Base fair-value return is +{upside_pct:.1f}%, and positive-condition 12M projection reaches {curr_sym}{pos_proj_price:,.2f} (+{pos_upside_pct:.1f}%)."
                })

        elif recommendation == "HOLD":
            core_reasons.append({
                "pillar": "Balanced Risk-Reward",
                "badge": "🟡 Neutral Wait & Watch",
                "title": "Mixed Fundamental, Trend & News Signals",
                "detail": "Hold existing shares and await aligned technical momentum and net-positive recent news before committing new capital."
            })
            for s in self.fundamental.get("strengths", [])[:1]:
                core_reasons.append({"pillar": "Supportive Factor", "badge": "🟢 Strength", "title": "Solid Anchor", "detail": s})
            for r in self.fundamental.get("risks", [])[:1]:
                core_reasons.append({"pillar": "Cautionary Factor", "badge": "🔴 Risk", "title": "Headwind to Monitor", "detail": r})

        else:  # SELL or STRONG SELL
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

        # Explicit Recent Good vs Bad News Impact Card (shown across all ratings)
        if recent_good or recent_bad:
            top_good = f" Good highlight: \"{recent_good[0]['title']}\"." if recent_good else ""
            top_bad = f" Risk highlight: \"{recent_bad[0]['title']}\"." if recent_bad else ""
            n_badge = "🟢 Good News Driven" if good_cnt > bad_cnt else ("🔴 Bad News Risk" if bad_cnt > good_cnt else "🟡 Mixed News Flow")
            core_reasons.append({
                "pillar": "Recent Good & Bad News",
                "badge": n_badge,
                "title": f"{news_verdict} ({good_cnt} Good vs {bad_cnt} Bad Recent Articles)",
                "detail": f"Recent news score: {sent_score:+.1f}/100.{top_good}{top_bad}"
            })

        return {
            "recommendation": recommendation,
            "badge_color": rec_color,
            "action_desc": action_desc,
            "guardrail_note": guardrail_note,
            "composite_score": composite_score,
            "confidence": confidence,
            "current_price": current_price,
            "target_price": model_target,
            "upside_percent": upside_pct,
            "positive_projected_price": pos_proj_price,
            "positive_upside_percent": pos_upside_pct,
            "projection_horizon": proj["projection_horizon"],
            "positive_projection_drivers": pos_drivers,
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
            "core_reasons": core_reasons[:7],
            "bullish_catalysts": self.fundamental.get("strengths", [])[:4],
            "bearish_headwinds": self.fundamental.get("risks", [])[:4],
        }
