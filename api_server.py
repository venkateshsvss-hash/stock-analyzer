"""
Live Stock Market REST API Bridge
Serves real-time stock quotes, technical analysis, fundamentals, and recommendations
with full CORS support for the HTML dashboard.
"""

from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import json
import os
import urllib.parse
import traceback
import time
import datetime
import concurrent.futures
from typing import Dict, Any

from core.data_fetcher import (
    StockDataFetcher,
    search_company_by_name,
    resolve_canonical_symbol,
    get_currency_symbol,
    format_currency,
    format_market_cap,
    get_market_timing
)
from core.technical_analysis import TechnicalAnalyzer
from core.fundamental_analysis import FundamentalAnalyzer
from core.sentiment_analysis import SentimentAnalyzer
from core.recommendation_engine import InvestmentRecommendationEngine

# In-memory fast cache
CACHE: Dict[str, Dict[str, Any]] = {}
CACHE_TTL = 3  # 3-second cache so every 5s live tick fetches fresh exchange quotes
FUNDAMENTALS_CACHE: Dict[str, Dict[str, Any]] = {}
FUNDAMENTALS_TTL = 600  # 10 minutes
HISTORY_CACHE: Dict[str, Dict[str, Any]] = {}
HISTORY_TTL = 60  # 60s for full historical bars; live quote patches the latest bar


def get_cached_stock_payload(symbol: str, period: str = "1y", w_fund: float = 0.45, w_tech: float = 0.35, w_sent: float = 0.20) -> Dict[str, Any]:
    resolved_symbol = resolve_canonical_symbol(symbol)
    cache_key = f"{resolved_symbol}_{period}_{w_fund}_{w_tech}_{w_sent}"
    now = time.time()

    if cache_key in CACHE:
        cached_entry = CACHE[cache_key]
        if now - cached_entry["time"] < CACHE_TTL:
            return cached_entry["data"]

    fetcher = StockDataFetcher(resolved_symbol)
    hist_key = f"{resolved_symbol}_{period}"
    need_fund = not (resolved_symbol in FUNDAMENTALS_CACHE and (now - FUNDAMENTALS_CACHE[resolved_symbol]["time"] < FUNDAMENTALS_TTL))
    need_hist = not (hist_key in HISTORY_CACHE and (now - HISTORY_CACHE[hist_key]["time"] < HISTORY_TTL))

    # Execute uncached remote fetches in parallel to keep latency ~0.3s (tick) / ~2s (cold start)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        fut_info = ex.submit(fetcher.get_info)
        fut_price = ex.submit(fetcher.get_price_history, period=period) if need_hist else None
        fut_fin = ex.submit(fetcher.get_financial_statements) if need_fund else None
        fut_news = ex.submit(fetcher.get_recent_news) if need_fund else None
        fut_div = ex.submit(fetcher.get_dividend_data) if need_fund else None

        info = fut_info.result()
        if fut_price is not None:
            price_df = fut_price.result()
            if not price_df.empty:
                HISTORY_CACHE[hist_key] = {"time": now, "data": price_df}
        else:
            price_df = HISTORY_CACHE[hist_key]["data"].copy()

        if need_fund:
            fin = fut_fin.result()
            news = fut_news.result()
            divs = fut_div.result()
            FUNDAMENTALS_CACHE[resolved_symbol] = {"time": now, "data": (fin, news, divs)}
        else:
            fin, news, divs = FUNDAMENTALS_CACHE[resolved_symbol]["data"]

    # Patch latest historical bar with live real-time price & day range when live price > 0
    live_p = float(info.get("currentPrice") or 0.0)
    if live_p > 0 and not price_df.empty:
        price_df = price_df.copy()
        last_idx = price_df.index[-1]
        price_df.loc[last_idx, "Close"] = live_p
        if info.get("dayHigh"):
            price_df.loc[last_idx, "High"] = max(float(price_df.loc[last_idx, "High"] or live_p), float(info["dayHigh"]))
        if info.get("dayLow"):
            price_df.loc[last_idx, "Low"] = min(float(price_df.loc[last_idx, "Low"] or live_p), float(info["dayLow"]))

    curr_code = str(info.get("currency") or "USD").upper().strip()
    curr_sym = info.get("currencySymbol") or get_currency_symbol(curr_code, resolved_symbol)

    tech_analyzer = TechnicalAnalyzer(price_df, currency_symbol=curr_sym)
    tech_result = tech_analyzer.evaluate_signals()
    tech_details = tech_result.get("details", {})

    fund_analyzer = FundamentalAnalyzer(info, fin)
    fund_result = fund_analyzer.analyze()

    sent_analyzer = SentimentAnalyzer(news)
    sent_result = sent_analyzer.analyze()

    rec_engine = InvestmentRecommendationEngine(
        technical_result=tech_result,
        fundamental_result=fund_result,
        sentiment_result=sent_result,
        info=info,
        dividend_data=divs,
        tech_weight=w_tech,
        fund_weight=w_fund,
        sent_weight=w_sent,
    )
    rec_result = rec_engine.generate_recommendation()
    timing = get_market_timing(resolved_symbol)

    curr_price = float(info.get("currentPrice") or 0.0)
    if curr_price == 0.0 and not price_df.empty:
        curr_price = float(price_df["Close"].iloc[-1])
    if curr_price == 0.0 and info.get("regularMarketPrice"):
        curr_price = float(info.get("regularMarketPrice"))
    prev_close = float(info.get("previousClose") or curr_price)
    if prev_close == 0.0 and len(price_df) >= 2:
        prev_close = float(price_df["Close"].iloc[-2])
    elif prev_close == 0.0:
        prev_close = curr_price
    p_change = curr_price - prev_close
    p_pct = (p_change / prev_close * 100) if prev_close else 0.0

    # Build OHLC chart data
    ohlc_data = {
        "dates": [d.strftime("%Y-%m-%d") for d in price_df.index] if not price_df.empty else [],
        "open": [round(float(v), 2) for v in price_df["Open"]] if not price_df.empty else [],
        "high": [round(float(v), 2) for v in price_df["High"]] if not price_df.empty else [],
        "low": [round(float(v), 2) for v in price_df["Low"]] if not price_df.empty else [],
        "close": [round(float(v), 2) for v in price_df["Close"]] if not price_df.empty else [],
    }

    # Format 10 recent closing prices for sparkline
    chart_history = ohlc_data["close"][-10:] if len(ohlc_data["close"]) >= 10 else ohlc_data["close"]

    # Format dividend history safely
    div_schedule = []
    yearly_div_history = []  # Raw data for bar chart in HTML (10 most recent years, chronological)
    yearly_df = divs.get("yearly_history")
    if yearly_df is not None and not (hasattr(yearly_df, 'empty') and yearly_df.empty):
        records = yearly_df.to_dict(orient="records") if hasattr(yearly_df, "to_dict") else list(yearly_df)
        norm_records = []
        for r in records:
            yr = int(r.get("Year") or r.get("year") or 0)
            if yr > 0:
                tot = float(r.get("total_dividend", 0) or 0)
                cnt = int(r.get("payout_count") or r.get("payments_count") or 1)
                norm_records.append({"year": yr, "total_dividend": round(tot, 3), "payments_count": cnt})

        # Sort descending (newest first) for summary table
        records_desc = sorted(norm_records, key=lambda x: x["year"], reverse=True)
        for y_item in records_desc:
            div_schedule.append({
                "year": str(y_item["year"]),
                "amount": f"{y_item['total_dividend']:,.2f}",
                "count": str(y_item["payments_count"]),
                "status": "🟢 Regular Distribution"
            })

        # 10 most recent years sorted ascending (chronological) for the bar chart
        yearly_div_history = sorted(records_desc[:10], key=lambda x: x["year"])

    recent_payouts_list = []
    recent_p_df = divs.get("recent_payouts")
    if recent_p_df is not None and not (hasattr(recent_p_df, 'empty') and recent_p_df.empty):
        rp_records = recent_p_df.to_dict(orient="records") if hasattr(recent_p_df, "to_dict") else list(recent_p_df)
        for rp in rp_records[:10]:
            recent_payouts_list.append({
                "date": str(rp.get("Date") or ""),
                "amount": f"{curr_sym}{float(rp.get('Amount', 0) or 0):,.2f}"
            })

    # Detailed benchmarks from FundamentalAnalyzer
    benchmarks_list = []
    categorized_benchmarks = []
    for cat in fund_result.get("detailed_benchmarks", []):
        cat_name = cat.get("category", "")
        cat_items = []
        for item in cat.get("items", []):
            m_dict = {
                "metric": item.get("name", ""),
                "category": cat_name,
                "value": item.get("value", "N/A"),
                "safeLimit": item.get("benchmark") or item.get("safe_limit") or "",
                "status": item.get("status", ""),
                "indicator": item.get("indicator", ""),
                "verdict": item.get("verdict") or item.get("analysis") or ""
            }
            benchmarks_list.append(m_dict)
            cat_items.append(m_dict)
        categorized_benchmarks.append({"category": cat_name, "items": cat_items})

    # Recommendation thesis reasons (Clean string extraction to avoid [object Object])
    raw_reasons = rec_result.get("core_reasons", [])
    reasons = []
    for r in raw_reasons:
        if isinstance(r, dict):
            detail_val = r.get("detail", "")
            if isinstance(detail_val, dict):
                detail_val = detail_val.get("detail", str(detail_val))
            reasons.append({
                "pillar": r.get("pillar", ""),
                "badge": r.get("badge") or ("🟢 Positive Catalyst" if "BUY" in rec_result["recommendation"] else "🔴 Risk Factor"),
                "title": r.get("title") or "Key Driver",
                "detail": str(detail_val)
            })
        elif isinstance(r, str):
            reasons.append({
                "pillar": "Key Driver",
                "badge": "🟢 Positive Catalyst" if "BUY" in rec_result["recommendation"] else "🔴 Risk Factor",
                "title": r.split(":")[0] if ":" in r else "Key Driver",
                "detail": r
            })

    if not reasons:
        reasons = [
            {"pillar": "Valuation", "badge": "🟢 Valuation", "title": "P/E Rationale", "detail": f"Trailing P/E of {info.get('trailingPE', 'N/A')}x."},
            {"pillar": "Technical", "badge": "📈 Technical", "title": "Trend Momentum", "detail": f"RSI reading at {tech_details.get('rsi', 50):.1f} with moving average alignment."}
        ]

    # Compute dynamic live dividend yield against current price
    has_div = bool(divs.get("has_dividends", False))
    div_rate_val = float(divs.get("dividend_rate") or 0.0) if has_div else 0.0
    div_yield_val = float(divs.get("dividend_yield") or 0.0) if has_div else 0.0
    if has_div and div_rate_val > 0 and curr_price > 0:
        div_yield_val = round((div_rate_val / curr_price) * 100.0, 2)
    payout_val = round(float(divs.get("payout_ratio") or 0.0), 1) if has_div else 0.0

    has_valid_data = (curr_price > 0.0) or (not price_df.empty)
    payload = {
        "success": bool(has_valid_data),
        "error": None if has_valid_data else f"No pricing data found for '{resolved_symbol}'. Please verify the symbol.",
        "symbol": resolved_symbol,
        "querySymbol": symbol,
        "canonicalSymbol": resolved_symbol,
        "name": info.get("longName") or info.get("shortName") or resolved_symbol,
        "sector": info.get("sector") or "General Equities",
        "industry": info.get("industry") or "General Commercial",
        "exchange": info.get("exchange") or "Exchange",
        "currency": curr_code,
        "currSym": curr_sym,
        "price": curr_price,
        "prevClose": prev_close,
        "priceChange": round(p_change, 2),
        "priceChangePercent": round(p_pct, 2),
        "dayHigh": float(info.get("dayHigh") or curr_price),
        "dayLow": float(info.get("dayLow") or curr_price),
        "pe": float(info.get("trailingPE") or 0.0),
        "fwdPe": float(info.get("forwardPE") or 0.0),
        "pb": round(float(info.get("priceToBook") or 0.0), 2),
        "bookValue": round(float(info.get("bookValue") or 0.0), 2),
        "isBanking": bool(fund_result.get("is_banking", False)),
        "eps": float(info.get("trailingEps") or 0.0),
        "fwdEps": float(info.get("forwardEps") or 0.0),
        "mcap": float(info.get("marketCap") or 0.0),
        "mcapStr": format_market_cap(info.get("marketCap", 0), curr_code, curr_sym),
        "pctFrom52wHigh": round(float(info.get("fiftyTwoWeekHighChangePercent") or 0.0), 1),
        # Use dynamically computed dividend yield & rate against live price
        "divYield": div_yield_val,
        "divRate": round(div_rate_val, 2),
        "payoutRatio": payout_val,
        "exDividendDate": str(divs.get("ex_dividend_date") or "N/A"),
        "divFrequency": str(divs.get("frequency") or ""),
        "hasDividends": bool(divs.get("has_dividends", False)),
        "divSchedule": div_schedule,
        "yearlyDivHistory": yearly_div_history,
        "recentPayouts": recent_payouts_list,
        "divSummary": str(divs.get("summary") or ""),
        # Technicals
        "sma20": float(tech_details.get("sma_20") or curr_price),
        "sma50": float(tech_details.get("sma_50") or curr_price),
        "sma200": float(tech_details.get("sma_200") or curr_price),
        "rsi": float(tech_details.get("rsi") or 50.0),
        "macd": float(tech_details.get("macd") or 0.0),
        "macdSig": float(tech_details.get("macd_signal") or 0.0),
        "macdHist": float(tech_details.get("macd_hist") or 0.0),
        "goldenCross": bool(tech_details.get("golden_cross", False)),
        "support": float(tech_details.get("support") or (curr_price * 0.92)),
        "resistance": float(tech_details.get("resistance") or (curr_price * 1.08)),
        "atr": float(tech_details.get("atr") or (curr_price * 0.02)),
        # Recommendation
        "recommendation": rec_result["recommendation"],
        "score": rec_result["composite_score"],
        "color": rec_result["badge_color"],
        "desc": rec_result["action_desc"],
        "guardrailNote": rec_result.get("guardrail_note", ""),
        "targetPrice": rec_result["target_price"],
        "stopLoss": rec_result["suggested_stop_loss"],
        "upside": rec_result["upside_percent"],
        "projectedPrice": rec_result.get("positive_projected_price", rec_result["target_price"]),
        "projectedUpside": rec_result.get("positive_upside_percent", rec_result["upside_percent"]),
        "projectionHorizon": rec_result.get("projection_horizon", "12 Months (Positive-Condition Scenario)"),
        "positiveDrivers": rec_result.get("positive_projection_drivers", []),
        "risk": rec_result["risk_level"],
        "fundScore": fund_result.get("score", 0.0),
        "techScore": tech_result.get("score", 0.0),
        "sentScore": sent_result.get("score", 0.0),
        "techLabel": str(tech_result.get("label") or "Neutral"),
        # Fundamental Health Safety Metrics
        "fundSafetyRate": round(float(fund_result.get("safety_rate") or 0.0), 1),
        "fundSafeCount": int(fund_result.get("safe_count") or 0),
        "fundModerateCount": int(fund_result.get("moderate_count") or 0),
        "fundRiskCount": int(fund_result.get("risk_count") or 0),
        "fundTotalMetrics": int(fund_result.get("total_metrics") or len(benchmarks_list)),
        "fundLabel": str(fund_result.get("label") or "Mixed / Neutral Fundamentals"),
        "categorizedBenchmarks": categorized_benchmarks,
        # Sentiment Detailed Breakdown
        "sentLabel": str(sent_result.get("label") or "Neutral"),
        "sentSummary": str(sent_result.get("summary") or ""),
        "sentBullishPct": float(sent_result.get("bullish_pct") or 0.0),
        "sentNeutralPct": float(sent_result.get("neutral_pct") or 0.0),
        "sentBearishPct": float(sent_result.get("bearish_pct") or 0.0),
        "sentFreshCount": int(sent_result.get("fresh_count", 0)),
        "sentModerateCount": int(sent_result.get("moderate_count", 0)),
        "sentOldCount": int(sent_result.get("old_count", 0)),
        "sentFreshGoodCount": int(sent_result.get("fresh_good_count", 0)),
        "sentFreshBadCount": int(sent_result.get("fresh_bad_count", 0)),
        "sentRecentGoodCount": int(sent_result.get("recent_good_count", 0)),
        "sentRecentBadCount": int(sent_result.get("recent_bad_count", 0)),
        "sentRecentNewsScore": float(sent_result.get("recent_news_score", sent_result.get("score", 0.0))),
        "newsVerdict": str(sent_result.get("news_verdict") or "Neutral / Limited Recent News"),
        "goodNews": sent_result.get("good_news", []),
        "badNews": sent_result.get("bad_news", []),
        "sentTotalArticles": int(sent_result.get("total_articles", len(sent_result.get("analyzed_articles", [])))),
        "analyzedArticles": sent_result.get("analyzed_articles", []),
        # Details & Reasons
        "reasons": reasons,
        "benchmarks": benchmarks_list,
        "news": news[:6],
        "marketTiming": timing,
        "ohlc": ohlc_data,
        "ohlcData": ohlc_data,
        "chartHistory": chart_history,
        "serverTime": datetime.datetime.now().strftime("%H:%M:%S")
    }

    CACHE[cache_key] = {"time": now, "data": payload}
    return payload


class StockAPIRequestHandler(BaseHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
            if os.path.exists(html_path):
                with open(html_path, "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content)
                return

        if path == "/plotly.min.js":
            js_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plotly.min.js")
            if os.path.exists(js_path):
                with open(js_path, "rb") as f:
                    content = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(content)
                return

        if path == "/api/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"status": "ok", "service": "Stock Intelligence API Bridge"}')
            return

        if path == "/api/search":
            q = query.get("q", [""])[0].strip()
            results = search_company_by_name(q, max_results=8) if q else []
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(results).encode("utf-8"))
            return

        if path == "/api/stock":
            raw_sym = query.get("symbol", ["COALINDIA.NS"])[0].strip()
            symbol = resolve_canonical_symbol(raw_sym)
            period = query.get("period", ["1y"])[0].strip()
            w_fund = float(query.get("w_fund", [45])[0]) / 100.0
            w_tech = float(query.get("w_tech", [35])[0]) / 100.0
            w_sent = float(query.get("w_sent", [20])[0]) / 100.0

            try:
                data = get_cached_stock_payload(symbol, period, w_fund, w_tech, w_sent)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(data).encode("utf-8"))
            except Exception as e:
                traceback.print_exc()
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"success": False, "error": str(e)}).encode("utf-8"))
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, format, *args):
        # Suppress noisy request logs
        pass


def _get_lan_ip() -> str:
    try:
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def run_server(port: int = 8502):
    # Bind to 0.0.0.0 so iPad / mobile / LAN devices on the same Wi-Fi can connect cleanly
    server_address = ("0.0.0.0", port)
    httpd = ThreadingHTTPServer(server_address, StockAPIRequestHandler)
    lan_ip = _get_lan_ip()
    print(f"🚀 Stock Market Analysis REST API Bridge & HTML App running on:")
    print(f"   Local:   http://127.0.0.1:{port}/")
    print(f"   Network: http://{lan_ip}:{port}/ (for iPad / mobile on same Wi-Fi)")
    httpd.serve_forever()


if __name__ == "__main__":
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8502
    run_server(port)
