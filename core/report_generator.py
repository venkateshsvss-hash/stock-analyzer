"""
Report Generator Module.
Formats an institutional-grade equity research report in Markdown.
"""

from typing import Dict, Any
import datetime

class ReportGenerator:
    """Generates detailed investment reports in Markdown format."""

    def __init__(
        self,
        info: Dict[str, Any],
        rec_data: Dict[str, Any],
        tech_data: Dict[str, Any],
        fund_data: Dict[str, Any],
        sent_data: Dict[str, Any],
        dividend_data: Dict[str, Any] = None,
    ):
        self.info = info
        self.rec = rec_data
        self.tech = tech_data
        self.fund = fund_data
        self.sent = sent_data
        self.div = dividend_data or {}

    def generate_markdown(self) -> str:
        """Create structured Markdown investment report."""
        symbol = self.info.get("symbol", "UNKNOWN")
        name = self.info.get("longName", symbol)
        current_price = self.info.get("currentPrice", 0.0)
        curr = self.info.get("currency", "USD")
        curr_sym = self.info.get("currencySymbol") or ("₹" if curr == "INR" else ("¥" if curr == "JPY" else "$"))
        today = datetime.datetime.now().strftime("%B %d, %Y")

        rec = self.rec.get("recommendation", "HOLD")
        target = self.rec.get("target_price", 0.0)
        upside = self.rec.get("upside_percent", 0.0)
        proj_price = self.rec.get("positive_projected_price", target)
        proj_upside = self.rec.get("positive_upside_percent", upside)
        stop_loss = self.rec.get("suggested_stop_loss", 0.0)
        risk = self.rec.get("risk_level", "Medium")
        score = self.rec.get("composite_score", 0.0)

        tech_score = self.rec.get("factor_scores", {}).get("Technical", 0.0)
        fund_score = self.rec.get("factor_scores", {}).get("Fundamental", 0.0)
        sent_score = self.rec.get("factor_scores", {}).get("Sentiment", 0.0)

        md = f"""# Equity Research & Investment Analysis Report
**Ticker:** `{symbol}` | **Company:** {name} | **Date:** {today}  
**Sector:** {self.info.get('sector', 'N/A')} | **Industry:** {self.info.get('industry', 'N/A')} | **Exchange:** {self.info.get('exchange', 'N/A')}

---

## 1. Executive Summary & Recommendation

| Rating | Composite Score | Target Price ({curr}) | Positive-Condition 12M Projection ({curr}) | Stop-Loss | Risk Level |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **{rec}** | **{score:+.1f} / 100** | **{curr_sym}{target:,.2f} ({upside:+.1f}%)** | **{curr_sym}{proj_price:,.2f} ({proj_upside:+.1f}%)** | **{curr_sym}{stop_loss:,.2f}** | **{risk}** |

> **Analyst Consensus:** {self.rec.get('action_desc', '')}  
> **Confidence Level:** {self.rec.get('confidence', 'Moderate')}  
> **Recommended Time Horizon:** {self.rec.get('time_horizon', 'Medium Term')}

### Multi-Pillar Score Breakdown:
- **Fundamental Quality:** `{fund_score:+.1f} / 100` ({self.fund.get('label', 'Neutral')}) — *{self.fund.get('safety_rate', 0)}% within Safe Limits*
- **Technical Momentum:** `{tech_score:+.1f} / 100` ({self.tech.get('label', 'Neutral')})
- **Market Sentiment:** `{sent_score:+.1f} / 100` ({self.sent.get('label', 'Neutral')})

---

## 2. Core Investment Rationale: Why {rec}?

"""
        for r in self.rec.get("core_reasons", []):
            md += f"### {r.get('badge', '')} — {r.get('title', '')}\n{r.get('detail', '')}\n\n"

        md += f"""---

## 3. Dividend Profile & Shareholder Returns
"""
        if self.div.get("has_dividends"):
            md += f"""- **Dividend Status:** Active Dividend Payer ({self.div.get('frequency', 'Quarterly')} distributions)
- **Annual Dividend Rate:** {curr_sym}{self.div.get('dividend_rate', 0):.2f} per share
- **Dividend Yield:** {self.div.get('dividend_yield', 0):.2f}%
- **Payout Ratio:** {self.div.get('payout_ratio', 0):.1f}%
- **Ex-Dividend Date:** {self.div.get('ex_dividend_date', 'N/A')}
- **Summary:** {self.div.get('summary', '')}

### Historical Dividend Payouts (Per Year):
| Year | Total Dividend Paid Per Share ({curr_sym}) | Payout Count |
| :---: | :---: | :---: |
"""
            yearly_df = self.div.get("yearly_history")
            if yearly_df is not None and not yearly_df.empty:
                for _, row in yearly_df.head(6).iterrows():
                    md += f"| {int(row['Year'])} | {curr_sym}{row['total_dividend']:.3f} | {int(row['payout_count'])} |\n"
        else:
            md += "- **Dividend Status:** Non-Dividend Paying Stock. Earnings are reinvested for capital growth and operations.\n"

        pe_snap = f"{float(self.info['trailingPE']):.1f}x" if self.info.get("trailingPE") else "N/A"
        pb_snap = f"{float(self.info['priceToBook']):.2f}x" if self.info.get("priceToBook") else "N/A"
        bv_snap = f"{curr_sym}{float(self.info['bookValue']):,.2f}" if self.info.get("bookValue") else "N/A"

        md += f"""
---

## 4. Fundamental Health & Institutional Safe Limit Benchmarks

> **Safety Rate:** {self.fund.get('safety_rate', 0)}% of metrics are within safe limits ({self.fund.get('safe_count', 0)} Safe, {self.fund.get('moderate_count', 0)} Moderate, {self.fund.get('risk_count', 0)} Risk).
> **Valuation Snapshot:** Trailing P/E `{pe_snap}` | Price-to-Book (P/B) `{pb_snap}` | Book Value `{bv_snap}`

"""
        for cat in self.fund.get("detailed_benchmarks", []):
            md += f"### {cat['category']}\n"
            md += "| Metric | Current Value | Safe Benchmark Limit | Status | Analysis / Verdict |\n| :--- | :--- | :--- | :--- | :--- |\n"
            for item in cat.get("items", []):
                md += f"| {item['name']} | `{item['value']}` | `{item['benchmark']}` | {item['indicator']} | {item['verdict']} |\n"
            md += "\n"

        md += f"""
---

## 5. Technical Analysis & Price Momentum

- **Current Price:** {curr_sym}{current_price:,.2f}
- **50-Day SMA:** {curr_sym}{self.tech.get('details', {}).get('sma_50', 0):,.2f}
- **200-Day SMA:** {curr_sym}{self.tech.get('details', {}).get('sma_200', 0):,.2f}
- **14-Day RSI:** {self.tech.get('details', {}).get('rsi', 50):.1f}
- **MACD (12, 26, 9):** {self.tech.get('details', {}).get('macd', 0):.2f} (Signal: {self.tech.get('details', {}).get('macd_signal', 0):.2f})
- **Support Level:** {curr_sym}{self.tech.get('details', {}).get('support', 0):,.2f}
- **Resistance Level:** {curr_sym}{self.tech.get('details', {}).get('resistance', 0):,.2f}

### Technical Signals Summary:
"""
        for sig in self.tech.get("signals", []):
            md += f"- **{sig['name']}** ({sig['signal']}): {sig['desc']}\n"

        md += f"""
### Positive-Condition Future Price Drivers ({curr_sym}{proj_price:,.2f} Projected):
"""
        drivers = self.rec.get("positive_projection_drivers", [])
        if drivers:
            for d in drivers:
                md += f"- **{d.get('condition')} (+{d.get('impact_pct', 0):.1f}%)**: {d.get('detail')}\n"
        else:
            md += "- Limited positive conditions identified; projection stays near baseline support.\n"

        md += f"""
---

## 6. News & Media Sentiment (Good vs Bad Recent News)

- **Overall Sentiment:** {self.sent.get('label', 'Neutral')} ({self.sent.get('score', 0):+.1f} / 100) — **{self.sent.get('news_verdict', 'Neutral')}**
- **Recent Good vs Bad News:** {self.sent.get('recent_good_count', 0)} Good | {self.sent.get('recent_bad_count', 0)} Bad (within 15 days)
- **News Breakdown:** {self.sent.get('bullish_pct', 0)}% Bullish | {self.sent.get('neutral_pct', 0)}% Neutral | {self.sent.get('bearish_pct', 0)}% Bearish

### Recent Articles:
"""
        for article in self.sent.get("analyzed_articles", [])[:5]:
            md += f"- **[{article['sentiment_label'].upper()}]** [{article['title']}]({article['link']}) — *{article['publisher']}* ({article['date']})\n"

        md += """
---

## 7. Disclaimer
*This report is generated automatically by an algorithmic quantitative analysis engine for informational and research purposes only. It does not constitute financial, investment, legal, or tax advice. Always conduct your own due diligence before making investment decisions.*
"""
        return md.strip()
