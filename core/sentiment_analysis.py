"""
Sentiment Analysis Module.
Analyzes financial news headlines, article summaries, and market sentiment
using a domain-tuned financial lexicon and polarity scoring engine.
"""

from typing import List, Dict, Any
import re

# Domain-specific financial dictionary
POSITIVE_TERMS = {
    "surge": 2.0, "soar": 2.0, "skyrocket": 2.5, "jump": 1.5, "gain": 1.2,
    "rally": 1.8, "climb": 1.2, "rise": 1.0, "record": 1.5, "all-time high": 2.5,
    "beat": 2.0, "beats": 2.0, "exceed": 1.5, "exceeded": 1.8, "outperform": 2.0,
    "upgrade": 2.0, "upgraded": 2.0, "buy": 1.5, "strong buy": 2.5, "bullish": 2.0,
    "growth": 1.3, "profit": 1.4, "profitable": 1.5, "revenue jump": 2.0, "profit surge": 2.2, "record revenue": 2.0,
    "dividend increase": 1.8, "dividend hike": 2.0, "share buyback": 1.8, "buyback": 1.6,
    "partnership": 1.3, "breakthrough": 2.0, "expansion": 1.4, "approval": 1.6, "order win": 2.0, "contract": 1.5,
    "approved": 1.6, "win": 1.2, "wins": 1.4, "award": 1.3, "milestone": 1.5,
    "guidance raise": 2.2, "target hike": 1.8, "margin expansion": 1.8,
    "optimistic": 1.4, "promising": 1.4, "rebound": 1.5, "recovery": 1.4,
    "boost": 1.4, "boosts": 1.4, "solid": 1.2, "robust": 1.5, "innovation": 1.3
}

NEGATIVE_TERMS = {
    "plunge": -2.2, "tumble": -2.0, "slump": -2.0, "drop": -1.3, "fall": -1.2,
    "crash": -2.5, "sink": -1.8, "loss": -1.6, "losses": -1.8, "miss": -1.8,
    "misses": -1.8, "missed": -1.8, "fall short": -1.8, "downgrade": -2.0,
    "downgraded": -2.0, "sell": -1.5, "bearish": -2.0, "underperform": -1.8,
    "lawsuit": -2.0, "sued": -1.8, "investigation": -2.0, "probe": -1.8,
    "layoff": -1.5, "layoffs": -1.7, "cut": -1.2, "cuts": -1.4, "warning": -1.6,
    "warns": -1.8, "fraud": -3.0, "scandal": -2.5, "default": -2.8,
    "bankruptcy": -3.0, "debt crisis": -2.5, "fine": -1.5, "penalty": -1.8,
    "regulatory": -1.4, "tariff": -1.5, "recall": -2.0, "resignation": -1.8, "resign": -1.6,
    "profit drop": -2.2, "profit fall": -2.0, "margin pressure": -1.8, "weak demand": -1.8,
    "guidance cut": -2.2, "target cut": -1.8,
    "recession": -2.0, "inflation": -1.2, "headwind": -1.4, "headwinds": -1.5,
    "struggle": -1.5, "struggles": -1.6, "delay": -1.2, "halt": -1.6,
    "weak": -1.4, "weakness": -1.5, "decline": -1.3, "declining": -1.4
}

INTENSIFIERS = {
    "significantly": 1.5, "sharply": 1.5, "massively": 1.8, "substantially": 1.4,
    "strongly": 1.4, "huge": 1.5, "major": 1.3, "extreme": 1.6, "historic": 1.5
}

NEGATIONS = {
    "not", "no", "never", "failed", "fails", "failing", "neither", "hardly", "barely",
    "haven't", "hasn't", "hadn't", "didn't", "doesn't", "don't", "won't", "can't",
    "couldn't", "wouldn't", "shouldn't", "isn't", "aren't", "without"
}

class SentimentAnalyzer:
    """Computes sentiment polarity and aggregate scores from financial news."""

    def __init__(self, news_items: List[Dict[str, Any]]):
        self.news_items = news_items or []

    def _score_text(self, text: str) -> float:
        """Calculate normalized polarity score for a single headline/text chunk."""
        if not text:
            return 0.0

        words = re.findall(r"\b[\w'-]+\b", text.lower())
        total_score = 0.0
        n_words = len(words)

        i = 0
        while i < n_words:
            word = words[i]
            # Check 2-word combinations first (e.g. "record profit", "all-time high")
            two_word = f"{word} {words[i+1]}" if i + 1 < n_words else ""
            match_score = 0.0
            step = 1

            if two_word in POSITIVE_TERMS:
                match_score = POSITIVE_TERMS[two_word]
                step = 2
            elif two_word in NEGATIVE_TERMS:
                match_score = NEGATIVE_TERMS[two_word]
                step = 2
            elif word in POSITIVE_TERMS:
                match_score = POSITIVE_TERMS[word]
            elif word in NEGATIVE_TERMS:
                match_score = NEGATIVE_TERMS[word]

            if match_score != 0.0:
                # Check for preceding negation (up to 2 words prior)
                negated = False
                for lookback in [1, 2]:
                    if i - lookback >= 0 and words[i - lookback] in NEGATIONS:
                        negated = True
                        break

                # Check for preceding intensifier
                multiplier = 1.0
                if i - 1 >= 0 and words[i - 1] in INTENSIFIERS:
                    multiplier = INTENSIFIERS[words[i - 1]]

                final_val = match_score * multiplier
                if negated:
                    final_val = -final_val * 0.8

                total_score += final_val
                i += step
            else:
                i += 1

        # Normalize score into range [-1.0, 1.0]
        denom = max(1.0, min(5.0, len(words) / 3))
        normalized = total_score / denom
        return max(-1.0, min(1.0, normalized))

    def analyze(self) -> Dict[str, Any]:
        """Analyze all news items, apply time-decay weighting for buy/sell safety, and tag age."""
        if not self.news_items:
            return {
                "score": 0.0,
                "label": "Neutral",
                "bullish_pct": 0,
                "neutral_pct": 100,
                "bearish_pct": 0,
                "fresh_count": 0,
                "moderate_count": 0,
                "old_count": 0,
                "fresh_good_count": 0,
                "fresh_bad_count": 0,
                "recent_good_count": 0,
                "recent_bad_count": 0,
                "recent_news_score": 0.0,
                "news_verdict": "Neutral / No Recent News",
                "good_news": [],
                "bad_news": [],
                "total_articles": 0,
                "analyzed_articles": [],
                "summary": "No recent news articles found for this ticker."
            }

        import time, email.utils, datetime
        now_ts = time.time()

        analyzed_articles = []
        scores = []
        weights = []
        bullish_count = 0
        bearish_count = 0
        neutral_count = 0

        fresh_count = 0     # <= 7 days (today / within a week)
        moderate_count = 0  # 8 - 15 days
        old_count = 0       # > 15 days

        for item in self.news_items:
            title = item.get("title", "")
            raw_score = self._score_text(title)
            scores.append(raw_score)

            ts = item.get("timestamp") or 0
            dt_str = item.get("date", "Recent")

            # Fallback date parsing if timestamp is missing
            if not ts and dt_str and dt_str != "Recent":
                try:
                    dt = email.utils.parsedate_to_datetime(dt_str)
                    ts = int(dt.timestamp())
                except Exception:
                    pass

            if ts > 0:
                days_ago = max(0.0, (now_ts - ts) / 86400.0)
            else:
                days_ago = 0.0

            # Freshness Classification & Time-Decay Weighting
            # Requirement: prioritize today or within a week news for safer buy/sell side.
            # Old news before 15 days (> 15 days) is marked for easy understanding with decayed weight.
            if days_ago < 1.0:
                age_category = "TODAY"
                age_badge = "🟢 Fresh (Today)"
                is_fresh = True
                is_old = False
                weight = 1.0
                fresh_count += 1
            elif days_ago <= 7.0:
                age_category = "THIS_WEEK"
                age_badge = f"🟢 Within a Week ({int(days_ago)}d ago)"
                is_fresh = True
                is_old = False
                weight = 1.0
                fresh_count += 1
            elif days_ago <= 15.0:
                age_category = "PRIOR_WEEK"
                age_badge = f"🟡 8–15 Days ({int(days_ago)}d ago)"
                is_fresh = False
                is_old = False
                weight = 0.5
                moderate_count += 1
            else:
                age_category = "OLD_NEWS"
                age_badge = f"⏳ Old News (> 15 Days: {int(days_ago)}d ago)"
                is_fresh = False
                is_old = True
                weight = 0.1  # Decayed weight: provides historical context without skewing trading signal
                old_count += 1

            weights.append(weight)

            if raw_score >= 0.2:
                label = "Bullish"
                bullish_count += 1
            elif raw_score <= -0.2:
                label = "Bearish"
                bearish_count += 1
            else:
                label = "Neutral"
                neutral_count += 1

            analyzed_articles.append({
                "title": title,
                "publisher": item.get("publisher", "Financial Media"),
                "date": dt_str,
                "timestamp": ts,
                "days_ago": round(days_ago, 1),
                "age_category": age_category,
                "age_badge": age_badge,
                "is_fresh": is_fresh,
                "is_old": is_old,
                "weight": weight,
                "sentiment_score": round(raw_score, 2),
                "sentiment_label": label,
                "link": item.get("link", "#")
            })

        # Sort articles so fresh news appears first and historical news at the bottom
        analyzed_articles.sort(key=lambda x: (1 if x["is_old"] else 0, x["days_ago"]))

        total = len(scores)

        # Time-weighted aggregate score prioritizing fresh news
        total_w = sum(weights)
        if total_w > 0:
            weighted_avg = sum(s * w for s, w in zip(scores, weights)) / total_w
        else:
            weighted_avg = sum(scores) / total if total > 0 else 0.0

        scaled_score = weighted_avg * 100.0

        bullish_pct = round((bullish_count / total) * 100) if total > 0 else 0
        bearish_pct = round((bearish_count / total) * 100) if total > 0 else 0
        neutral_pct = 100 - bullish_pct - bearish_pct

        if scaled_score >= 35:
            overall_label = "Strongly Bullish"
        elif scaled_score >= 10:
            overall_label = "Bullish"
        elif scaled_score > -10:
            overall_label = "Neutral"
        elif scaled_score > -35:
            overall_label = "Bearish"
        else:
            overall_label = "Strongly Bearish"

        if old_count > 0:
            summary = (
                f"Analyzed {total} news articles ({fresh_count} within 7 days, {old_count} older than 15 days). "
                f"Market sentiment is currently {overall_label} ({bullish_pct}% Bullish, {neutral_pct}% Neutral, {bearish_pct}% Bearish). "
                f"Trading signals prioritize fresh news (≤ 7 days) for safer buy/sell decisions, while older articles (> 15 days) provide historical context."
            )
        else:
            summary = (
                f"Analyzed {total} recent news articles (all within 15 days). "
                f"Market sentiment is currently {overall_label} ({bullish_pct}% Bullish, {neutral_pct}% Neutral, {bearish_pct}% Bearish)."
            )

        # Classify explicit Recent Good vs Bad News (prioritize <= 15 days recent articles)
        recent_articles = [a for a in analyzed_articles if not a["is_old"]]
        pool = recent_articles if recent_articles else analyzed_articles

        good_news = sorted(
            [a for a in pool if a["sentiment_label"] == "Bullish"],
            key=lambda x: (-x["sentiment_score"], x["days_ago"])
        )[:6]
        bad_news = sorted(
            [a for a in pool if a["sentiment_label"] == "Bearish"],
            key=lambda x: (x["sentiment_score"], x["days_ago"])
        )[:6]

        fresh_good_count = sum(1 for a in analyzed_articles if a["is_fresh"] and a["sentiment_label"] == "Bullish")
        fresh_bad_count = sum(1 for a in analyzed_articles if a["is_fresh"] and a["sentiment_label"] == "Bearish")
        recent_good_count = sum(1 for a in recent_articles if a["sentiment_label"] == "Bullish")
        recent_bad_count = sum(1 for a in recent_articles if a["sentiment_label"] == "Bearish")

        recent_w = sum(a["weight"] for a in recent_articles)
        if recent_w > 0:
            recent_news_score = round((sum(self._score_text(a["title"]) * a["weight"] for a in recent_articles) / recent_w) * 100.0, 1)
        else:
            recent_news_score = round(scaled_score, 1)

        if recent_good_count > recent_bad_count and scaled_score >= 20:
            news_verdict = "Predominantly Good Recent News"
        elif recent_good_count > recent_bad_count:
            news_verdict = "Net Positive Recent News"
        elif recent_bad_count > recent_good_count and scaled_score <= -20:
            news_verdict = "Predominantly Bad Recent News"
        elif recent_bad_count > recent_good_count:
            news_verdict = "Net Negative Recent News"
        elif recent_good_count > 0 and recent_bad_count > 0:
            news_verdict = "Mixed Recent Good & Bad News"
        else:
            news_verdict = "Neutral / Limited Recent News"

        return {
            "score": round(scaled_score, 1),
            "label": overall_label,
            "bullish_pct": bullish_pct,
            "neutral_pct": neutral_pct,
            "bearish_pct": bearish_pct,
            "fresh_count": fresh_count,
            "moderate_count": moderate_count,
            "old_count": old_count,
            "fresh_good_count": fresh_good_count,
            "fresh_bad_count": fresh_bad_count,
            "recent_good_count": recent_good_count,
            "recent_bad_count": recent_bad_count,
            "recent_news_score": recent_news_score,
            "news_verdict": news_verdict,
            "good_news": good_news,
            "bad_news": bad_news,
            "total_articles": total,
            "analyzed_articles": analyzed_articles,
            "summary": summary,
        }
